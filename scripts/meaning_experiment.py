#!/usr/bin/env python3
"""补充实验：向高维扩展对“思考”有没有帮助，能测量的部分。

运行：python3 scripts/meaning_experiment.py
依赖：numpy、pillow。会读取已有规则（scripts/lift_experiment.py），不改动已有结果文件。
输出：results/meaning_*.csv、results/meaning_summary.json、figures/path_readable_vs_projection_depth4.png

测量的问题：
1. 路径能不能从坐标直接读出来（解码成功率）。
2. 左右选择是否对应不同方向。
3. 深度增加时，节点是否仍然可以区分（不同位置数 / 节点数）。
4. 投影回二维、三维后还剩多少信息（能唯一确定节点的比例、平均剩余不确定性的位数）。
5. 要记住一个节点，坐标表示和路径字符串各需要多少个符号。
"""
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import lift_experiment as le  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
MAX_DEPTH = 10


# ------------------------------------------------------------ 解码：从坐标读回路径
def decode_A(vec):
    """主定义 A 的解码规则（见 docs/definition.md 3.3）：
    x1 是开头连续 L 的个数；之后每个非零坐标对应一次右拐，该段 L 的个数 = 坐标 - 1。"""
    vec = [int(round(v)) for v in vec]
    last = 0
    for i, v in enumerate(vec):
        if v != 0:
            last = i
    path = "L" * vec[0]
    for j in range(1, last + 1):
        path += "R" + "L" * (vec[j] - 1)
    return path


def decode_planar(x, y, D):
    """平面布局的解码：深度 d = -y；由横坐标和 D 反推路径的二进制编号。"""
    d = int(round(-y))
    w = 2 ** (D - d)
    idx = int(round((x - (w - 1) / 2.0) / w))
    return "".join("L" if b == "0" else "R" for b in format(idx, f"0{d}b")) if d > 0 else ""


def decode_success(P, decode_fn):
    ok = sum(1 for p, q in zip(P, decode_fn) if p == q)
    return ok, len(P)


# ------------------------------------------------------------ 信息量
def ambiguity_stats(P, X, tol=6):
    """按位置分组。返回：不同位置数、能被位置唯一确定的节点比例、
    平均剩余不确定性（知道位置后，还需要多少比特才能确定是哪个节点；按节点平均）。"""
    groups = defaultdict(int)
    keys = []
    for row in X:
        k = tuple(np.round(np.asarray(row, float), tol))
        groups[k] += 1
        keys.append(k)
    n = len(P)
    unique_nodes = sum(1 for k in keys if groups[k] == 1)
    residual_bits = sum(math.log2(groups[k]) for k in keys) / n
    total_bits = math.log2(n)
    return {
        "distinct_positions": len(groups),
        "uniquely_identifiable_fraction": unique_nodes / n,
        "residual_bits_mean": residual_bits,
        "bits_needed_to_name_a_node": total_bits,
        "information_kept_fraction": 1 - residual_bits / total_bits if total_bits > 0 else 1.0,
    }


# ------------------------------------------------------------ 方向
def edge_directions(P, X):
    idx = {p: i for i, p in enumerate(P)}
    left, right = set(), set()
    zero_left = zero_right = 0
    n_left = n_right = 0
    for p in P:
        if not p:
            continue
        v = X[idx[p]] - X[idx[p[:-1]]]
        nv = np.linalg.norm(v)
        if p[-1] == "L":
            n_left += 1
        else:
            n_right += 1
        if nv < 1e-9:
            if p[-1] == "L":
                zero_left += 1
            else:
                zero_right += 1
            continue
        u = tuple(np.round(v / nv, 6))
        (left if p[-1] == "L" else right).add(u)
    return {
        "left_edges": n_left, "right_edges": n_right,
        "distinct_left_directions": len(left),
        "distinct_right_directions": len(right),
        "directions_used_by_both": len(left & right),
        "left_edges_projected_to_zero_length": zero_left,
        "right_edges_projected_to_zero_length": zero_right,
    }


# ------------------------------------------------------------ 符号数
def symbol_counts(P, D):
    """表示一个节点所需的符号数：
    - 路径字符串：每个 L/R 一个符号，长度 = 深度；
    - A 的完整坐标：固定写 D+1 个数（含 0）；
    - A 的紧凑写法：只写到最后一个非零坐标为止的个数。
    """
    rows = []
    for d in range(1, D + 1):
        nodes = [p for p in P if len(p) == d]
        compact = []
        for p in nodes:
            v = le.to_vec(le.rule_direct(p), D + 1)
            last = max([i + 1 for i, x in enumerate(v) if x != 0] or [1])
            compact.append(last)
        rows.append((d, len(nodes), d, D + 1, float(np.mean(compact))))
    return rows


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def r(x, k=4):
    return round(float(x), k)


def main():
    decode_rows, info_rows, dir_rows, sym_rows = [], [], [], []
    for D in range(2, MAX_DEPTH + 1):
        P = le.all_paths(D)
        XA = le.matrix(P, le.rule_direct, D + 1)
        XP = le.planar_layout(P, D)
        views = {
            "A_full": XA,
            "A_axes_1_2": XA[:, :2],
            "A_axes_1_2_3": XA[:, :3],
            "A_pca_2d": le.pca(XA, 2)[0],
            "A_pca_3d": le.pca(XA, 3)[0],
            "planar": XP,
        }
        # 1. 解码
        okA, n = decode_success(P, [decode_A(v) for v in XA])
        okP, _ = decode_success(P, [decode_planar(x, y, D) for x, y in XP])
        # 投影后：用 A 的解码规则，缺失的坐标当作 0
        padded2 = np.zeros_like(XA); padded2[:, :2] = XA[:, :2]
        padded3 = np.zeros_like(XA); padded3[:, :3] = XA[:, :3]
        ok2, _ = decode_success(P, [decode_A(v) for v in padded2])
        ok3, _ = decode_success(P, [decode_A(v) for v in padded3])
        decode_rows.append({
            "depth": D, "nodes": n,
            "A_full_decoded_correctly": okA,
            "planar_decoded_correctly": okP,
            "A_axes_1_2_decoded_correctly": ok2,
            "A_axes_1_2_decode_success_rate": r(ok2 / n),
            "A_axes_1_2_3_decoded_correctly": ok3,
            "A_axes_1_2_3_decode_success_rate": r(ok3 / n),
        })
        # 3/4. 可区分性与信息
        for name, X in views.items():
            s = ambiguity_stats(P, X)
            info_rows.append({"depth": D, "nodes": n, "view": name,
                              **{k: (r(v) if isinstance(v, float) else v) for k, v in s.items()}})
        # 2. 方向
        for name in ["A_full", "A_axes_1_2", "A_axes_1_2_3", "A_pca_2d", "planar"]:
            d = edge_directions(P, views[name])
            dir_rows.append({"depth": D, "view": name, **d})
        # 5. 符号数
        for d, cnt, path_len, full_len, compact in symbol_counts(P, D):
            if d == D:
                sym_rows.append({"tree_depth": D, "nodes_at_deepest_level": cnt,
                                 "path_string_length": path_len,
                                 "A_full_coordinate_numbers": full_len,
                                 "A_compact_numbers_mean_deepest_level": r(compact, 3)})
    # 所有层平均的紧凑长度（深度 10）
    D = MAX_DEPTH
    P = le.all_paths(D)
    comp, plen = [], []
    for p in P:
        v = le.to_vec(le.rule_direct(p), D + 1)
        comp.append(max([i + 1 for i, x in enumerate(v) if x != 0] or [1]))
        plen.append(len(p))
    symbol_overall = {"tree_depth": D, "mean_compact_numbers_all_nodes": r(np.mean(comp), 3),
                      "mean_path_length_all_nodes": r(np.mean(plen), 3)}

    write_csv(os.path.join(RESULTS, "meaning_decoding.csv"), decode_rows)
    write_csv(os.path.join(RESULTS, "meaning_information_after_projection.csv"), info_rows)
    write_csv(os.path.join(RESULTS, "meaning_directions.csv"), dir_rows)
    write_csv(os.path.join(RESULTS, "meaning_symbol_counts.csv"), sym_rows)
    with open(os.path.join(RESULTS, "meaning_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"decoding": decode_rows, "information": info_rows, "directions": dir_rows,
                   "symbols": sym_rows, "symbols_overall": symbol_overall}, fh, ensure_ascii=False, indent=1)
    fig = make_figure()
    print("symbol_overall", symbol_overall)
    print("figure", fig)


# ------------------------------------------------------------ 图
def make_figure():
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    fp = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fb = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    f = lambda s, b=False: ImageFont.truetype(fb if b else fp, s, index=2)
    D = 4
    P = le.all_paths(D)
    XA = le.matrix(P, le.rule_direct, D + 1)
    idx = {p: i for i, p in enumerate(P)}

    W, H = 1600, 1180
    im = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(im)
    dr.text((30, 20), "高维坐标里，路径可以直接读出来；只看前两个坐标轴时，信息会丢失", fill=(20, 20, 20), font=f(28, True))

    # 上半部分：坐标表
    cols = ["节点（路径）", "x1", "x2", "x3", "x4", "x5", "从坐标读回的路径", "只看 (x1, x2)", "只看 (x1, x2) 时可能是哪些节点"]
    xs = [30, 190, 240, 290, 340, 390, 460, 680, 830]
    y = 80
    for x, c in zip(xs, cols):
        dr.text((x, y), c, fill=(20, 20, 20), font=f(18, True))
    y += 32
    groups12 = defaultdict(list)
    for p, v in zip(P, XA):
        groups12[(int(v[0]), int(v[1]))].append(le.label(p))
    show = ["LRL", "LRRL", "LRRR", "RRL", "RRRL", "RRRR", "RLRL", "LLRR"]
    for p in show:
        v = [int(t) for t in XA[idx[p]]]
        dec = decode_A(v)
        pad2 = v[:2] + [0, 0, 0]
        dec2 = decode_A(pad2)
        cand = groups12[(v[0], v[1])]
        vals = [p, *map(str, v), dec if dec == p else dec + "（错）",
                f"({v[0]}, {v[1]})", "、".join(cand) if len(cand) > 1 else "只有它自己"]
        col = (170, 30, 30) if len(cand) > 1 else (30, 30, 30)
        for x, t in zip(xs, vals):
            dr.text((x, y), t, fill=col if x >= 680 else (30, 30, 30), font=f(18))
        y += 30
    dr.text((30, y + 6), "读法：x1 是开头连续向左的次数；之后每个非零坐标代表一次向右拐，再向左走（该坐标 − 1）次。", fill=(60, 60, 60), font=f(17))
    dr.text((30, y + 32), "红字：只看前两个坐标时，多个节点的 (x1, x2) 相同，无法判断是哪一个。", fill=(170, 30, 30), font=f(17))

    # 下半部分：两个图
    top = y + 110
    edges = [(idx[p[:-1]], idx[p], p[-1]) for p in P if p]

    def draw(X, box, title):
        x0, y0, x1, y1 = box
        dr.rectangle(box, outline=(210, 210, 210))
        dr.text((x0, y0 - 32), title, fill=(20, 20, 20), font=f(21, True))
        X = np.asarray(X, float)
        mn, mx = X.min(0), X.max(0)
        span = np.maximum(mx - mn, 1e-9)
        pad = 60
        s = min((x1 - x0 - 2 * pad) / span[0], (y1 - y0 - 2 * pad) / span[1])
        cx = (x0 + x1) / 2 - s * (mn[0] + mx[0]) / 2
        cy = (y0 + y1) / 2 + s * (mn[1] + mx[1]) / 2
        scr = [(cx + s * q[0], cy - s * q[1]) for q in X]
        for i, j, side in edges:
            if np.hypot(scr[i][0] - scr[j][0], scr[i][1] - scr[j][1]) < 1e-6:
                continue
            dr.line([scr[i], scr[j]], fill=(70, 110, 200) if side == "L" else (220, 90, 60), width=2)
        groups = defaultdict(list)
        for p, q in zip(P, scr):
            groups[(round(q[0], 3), round(q[1], 3))].append(le.label(p))
        for (x, yy), names in groups.items():
            multi = len(names) > 1
            rr = 11
            dr.ellipse([x - rr, yy - rr, x + rr, yy + rr], fill=(190, 60, 60) if multi else (40, 110, 170), outline=(255, 255, 255))
            t = str(len(names))
            w = dr.textlength(t, font=f(13, True))
            dr.text((x - w / 2, yy - 9), t, fill=(255, 255, 255), font=f(13, True))
        return groups

    X3 = XA[:, :3]
    iso = np.stack([X3[:, 0] + 0.5 * X3[:, 2], X3[:, 1] + 0.35 * X3[:, 2]], axis=1)
    draw(iso, (30, top, 780, H - 60), "前三个坐标轴（斜投影）：圆里的数字 = 该点上的节点数")
    draw(XA[:, :2], (820, top, 1570, H - 60), "只看坐标轴 1、2：圆里的数字 = 该点上的节点数")
    dr.text((30, H - 45), "蓝色边 = 左孩子，红色边 = 右孩子。红色圆点表示多个节点落在同一位置。深度 4，共 31 个节点。", fill=(60, 60, 60), font=f(17))
    out = os.path.join(FIGURES, "path_readable_vs_projection_depth4.png")
    im.save(out)
    return out


if __name__ == "__main__":
    main()
