#!/usr/bin/env python3
"""二叉树“维度抬升”构造的坐标生成与检查。

运行：python3 scripts/lift_experiment.py
输出：results/ 下的 CSV、JSON，results/coordinates_depth4.csv 坐标表，
      figures/ 下的 PNG 图。
依赖：numpy、pillow（只用标准库也可以跑计算部分，但画图需要 pillow）。
"""
import csv
import itertools
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

MAX_DEPTH = 10          # 检查到的最大深度（深度 10 的完全二叉树有 2047 个节点）
FIG_DEPTH = 4           # 画图用的深度


# ---------------------------------------------------------------- 树与路径
def all_paths(D):
    """深度不超过 D 的完全二叉树的所有节点，用从根出发的路径字符串表示，'' 是根。"""
    out = [""]
    for d in range(1, D + 1):
        out += ["".join(p) for p in itertools.product("LR", repeat=d)]
    return out


def label(p):
    return "root" if p == "" else p


# ---------------------------------------------------------------- 各种坐标规则
def rule_direct(p):
    """主定义 A（对用户原话的直接解释）。
    每个节点记住自己的“当前轴” k，根的当前轴是 1。
    左孩子：沿当前轴 e_k 前进 1，当前轴不变（留在自己的维度）。
    右孩子：沿下一条轴 e_{k+1} 前进 1，当前轴变成 k+1（去往高一级的维度）。
    """
    x = defaultdict(int)
    k = 1
    for s in p:
        if s == "L":
            x[k] += 1
        else:
            k += 1
            x[k] += 1
    return dict(x)


def rule_literal_stay(p):
    """字面读法 B：“留在自己的维度”理解为左孩子位置不变。右孩子仍沿新轴前进 1。"""
    x = defaultdict(int)
    k = 1
    for s in p:
        if s == "R":
            k += 1
            x[k] += 1
    return dict(x)


def rule_depth_axis(p):
    """变体 C：左孩子沿当前轴前进 1；右孩子沿“第 深度+1 条轴”前进 1，并把当前轴改成它。"""
    x = defaultdict(int)
    k = 1
    for d, s in enumerate(p, start=1):
        if s == "L":
            x[k] += 1
        else:
            k = d + 1
            x[k] += 1
    return dict(x)


def to_vec(xd, dim):
    return [xd.get(i, 0) for i in range(1, dim + 1)]


def used_dims(coords):
    """用到的维度数 = 所有节点中最大的非零坐标轴编号。"""
    m = 0
    for xd in coords:
        for i, v in xd.items():
            if v != 0:
                m = max(m, i)
    return m


def matrix(P, rule, dim):
    return np.array([to_vec(rule(p), dim) for p in P], dtype=float)


def planar_layout(P, D):
    """普通平面布局：相邻两层垂直距离 1；最深层的叶子从左到右等间距排开，间距 1；
    内部节点的横坐标是它两个孩子横坐标的平均值。"""
    pts = []
    for p in P:
        d = len(p)
        idx = int("".join("0" if s == "L" else "1" for s in p) or "0", 2)
        w = 2 ** (D - d)
        x = idx * w + (w - 1) / 2.0
        pts.append((x, -float(d)))
    return np.array(pts, dtype=float)


# ---------------------------------------------------------------- 度量
def pdist(X):
    return np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))


def collision_info(P, X, tol=1e-9):
    groups = defaultdict(list)
    for p, row in zip(P, X):
        groups[tuple(np.round(row, 9))].append(label(p))
    coll = [v for v in groups.values() if len(v) > 1]
    coll.sort(key=lambda v: -len(v))
    return {
        "distinct_positions": len(groups),
        "colliding_groups": len(coll),
        "nodes_sharing_position": sum(len(v) for v in coll),
        "largest_group": len(coll[0]) if coll else 1,
        "examples": coll[:3],
    }


def edge_pairs(P):
    idx = {p: i for i, p in enumerate(P)}
    out = []
    for p in P:
        if p:
            out.append((idx[p[:-1]], idx[p]))
    return idx, out


def layout_stats(P, X):
    Dm = pdist(X)
    n = len(P)
    idx, edges = edge_pairs(P)
    mask = np.ones((n, n), bool)
    np.fill_diagonal(mask, False)
    nonedge = mask.copy()
    for i, j in edges:
        nonedge[i, j] = nonedge[j, i] = False
    el = np.array([Dm[i, j] for i, j in edges])
    nn = np.where(mask, Dm, np.inf).min(1)
    sib = [Dm[idx[p + "L"], idx[p + "R"]] for p in P if p + "L" in idx and p + "R" in idx]
    iu = np.triu_indices(n, 1)
    # 兄弟夹角
    angs = []
    for p in P:
        if p + "L" in idx and p + "R" in idx:
            u = X[idx[p + "L"]] - X[idx[p]]
            v = X[idx[p + "R"]] - X[idx[p]]
            if np.linalg.norm(u) < 1e-12 or np.linalg.norm(v) < 1e-12:
                continue  # 字面读法 B 的左孩子边长为 0，夹角没有定义
            c = np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
            angs.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    ext = X.max(0) - X.min(0)
    bbox_diag = float(np.sqrt((ext ** 2).sum()))
    min_pair = float(Dm[iu].min())
    # 不同分支之间距离为 1 的点对（排除父子）
    close_nonedge = int(np.sum((Dm < 1 - 1e-9) & nonedge) // 2)
    unit_nonedge = int(np.sum((np.abs(Dm - 1) < 1e-9) & nonedge) // 2)
    return {
        "min_pair_distance": min_pair,
        "min_non_edge_distance": float(Dm[nonedge].min()),
        "mean_nearest_neighbor": float(nn.mean()),
        "edge_length_min": float(el.min()),
        "edge_length_max": float(el.max()),
        "edge_length_median": float(np.median(el)),
        "sibling_distance_min": float(min(sib)),
        "sibling_distance_mean": float(np.mean(sib)),
        "sibling_angle_min_deg": float(min(angs)),
        "sibling_angle_mean_deg": float(np.mean(angs)),
        "non_edge_pairs_at_distance_1": unit_nonedge,
        "non_edge_pairs_closer_than_1": close_nonedge,
        "bbox_extent": [float(e) for e in ext],
        "bbox_diagonal": bbox_diag,
        "min_pair_distance_scaled_to_unit_bbox": min_pair / bbox_diag,
        "diameter": float(Dm[iu].max()),
    }


def pca(X, m):
    Y = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Y, full_matrices=False)
    return Y @ Vt[:m].T, S


def subtree_bbox_overlaps(P, X):
    """对每个有两个孩子的节点，检查左子树与右子树的轴对齐包围盒是否相交。"""
    idx = {p: i for i, p in enumerate(P)}
    cnt = tot = 0
    for p in P:
        if p + "L" in idx and p + "R" in idx:
            Ls = [i for q, i in idx.items() if q.startswith(p + "L")]
            Rs = [i for q, i in idx.items() if q.startswith(p + "R")]
            a, b = X[Ls], X[Rs]
            tot += 1
            if np.all(a.min(0) <= b.max(0) + 1e-12) and np.all(b.min(0) <= a.max(0) + 1e-12):
                cnt += 1
    return cnt, tot


def r4(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        return [r4(x) for x in v]
    return v


# ---------------------------------------------------------------- 主流程
def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    rules = {
        "A_direct": rule_direct,
        "B_literal_stay": rule_literal_stay,
        "C_depth_axis": rule_depth_axis,
    }
    summary = {"max_depth": MAX_DEPTH, "rules": {}, "by_depth": []}

    # 1) 维度与碰撞
    coll_rows = []
    for D in range(1, MAX_DEPTH + 1):
        P = all_paths(D)
        for name, f in rules.items():
            coords = [f(p) for p in P]
            dim = used_dims(coords)
            X = np.array([to_vec(c, max(dim, 1)) for c in coords], dtype=float)
            ci = collision_info(P, X)
            coll_rows.append({
                "depth": D, "nodes": len(P), "rule": name, "dimensions_used": dim,
                "distinct_positions": ci["distinct_positions"],
                "colliding_groups": ci["colliding_groups"],
                "nodes_sharing_position": ci["nodes_sharing_position"],
                "largest_group": ci["largest_group"],
                "examples": short_examples(ci["examples"]),
            })
    write_csv(os.path.join(RESULTS, "dimensions_and_collisions.csv"), coll_rows)

    # 2) 距离与平面布局对比
    dist_rows = []
    proj_rows = []
    for D in range(2, MAX_DEPTH + 1):
        P = all_paths(D)
        layouts = {
            "A_direct": matrix(P, rule_direct, D + 1),
            "C_depth_axis": matrix(P, rule_depth_axis, D + 1),
            "planar": planar_layout(P, D),
        }
        rec = {"depth": D, "nodes": len(P)}
        for name, X in layouts.items():
            s = layout_stats(P, X)
            ov = subtree_bbox_overlaps(P, X)
            row = {"depth": D, "nodes": len(P), "layout": name}
            row.update({k: r4(v) for k, v in s.items() if k != "bbox_extent"})
            row["bbox_extent"] = " x ".join(f"{e:g}" for e in s["bbox_extent"])
            row["sibling_subtree_bbox_overlaps"] = f"{ov[0]}/{ov[1]}"
            dist_rows.append(row)
            rec[name] = {k: r4(v) for k, v in s.items()}
            rec[name]["sibling_subtree_bbox_overlaps"] = list(ov)
        # 3) 投影到低维以后
        Xa = layouts["A_direct"]
        for pname, Y in [
            ("A_axes_1_2", Xa[:, :2]),
            ("A_axes_1_2_3", Xa[:, :3]),
            ("A_pca_2d", pca(Xa, 2)[0]),
            ("A_pca_3d", pca(Xa, 3)[0]),
        ]:
            ci = collision_info(P, Y)
            s = layout_stats(P, Y)
            proj_rows.append({
                "depth": D, "nodes": len(P), "projection": pname,
                "distinct_positions": ci["distinct_positions"],
                "colliding_groups": ci["colliding_groups"],
                "nodes_sharing_position": ci["nodes_sharing_position"],
                "largest_group": ci["largest_group"],
                "min_pair_distance": r4(s["min_pair_distance"]),
                "min_pair_distance_scaled_to_unit_bbox": r4(s["min_pair_distance_scaled_to_unit_bbox"]),
                "examples": short_examples(ci["examples"]),
            })
        summary["by_depth"].append(rec)
    write_csv(os.path.join(RESULTS, "distances_vs_planar.csv"), dist_rows)
    write_csv(os.path.join(RESULTS, "projections.csv"), proj_rows)

    # 4) 深度 4 的坐标表
    D = FIG_DEPTH
    P = all_paths(D)
    rows = []
    pl = planar_layout(P, D)
    for i, p in enumerate(P):
        a = to_vec(rule_direct(p), D + 1)
        rows.append({
            "node": label(p), "depth": len(p),
            "right_turns": p.count("R"),
            "current_axis": 1 + p.count("R"),
            **{f"A_x{j+1}": a[j] for j in range(D + 1)},
            "planar_x": pl[i, 0], "planar_y": pl[i, 1],
        })
    write_csv(os.path.join(RESULTS, "coordinates_depth4.csv"), rows)

    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"collisions": coll_rows, "distances": dist_rows, "projections": proj_rows},
                  fh, ensure_ascii=False, indent=1)

    figs = make_figures(coll_rows, dist_rows, proj_rows)
    print("done; figures:", figs)
    return coll_rows, dist_rows, proj_rows


def short_examples(groups, keep=6):
    out = []
    for g in groups:
        t = "=".join(g[:keep])
        if len(g) > keep:
            t += f"=...（共 {len(g)} 个）"
        out.append(t)
    return " ; ".join(out)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- 画图（Pillow）
def make_figures(coll_rows, dist_rows, proj_rows):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("pillow 不可用，跳过画图")
        return []
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    bold_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

    def font(sz, bold=False):
        try:
            return ImageFont.truetype(bold_path if bold else font_path, sz, index=2)  # index 2: SC
        except Exception:
            return ImageFont.load_default()

    out = []
    D = FIG_DEPTH
    P = all_paths(D)
    idx = {p: i for i, p in enumerate(P)}
    edges = [(idx[p[:-1]], idx[p], p[-1]) for p in P if p]
    depth_colors = [(31, 58, 104), (40, 110, 170), (60, 150, 120), (220, 140, 40), (190, 60, 60)]

    def draw_layout(dr, pts, box, title, labels=None, node_r=9, title_font=None, lab_font=None, color_edges=True):
        x0, y0, x1, y1 = box
        dr.rectangle(box, outline=(210, 210, 210))
        dr.text((x0, y0 - 34), title, fill=(20, 20, 20), font=title_font)
        current_proj[0] = proj_name
        pts = np.asarray(pts, float)
        mn = pts.min(0); mx = pts.max(0)
        span = np.maximum(mx - mn, 1e-9)
        pad = 40
        sx = (x1 - x0 - 2 * pad) / span[0]
        sy = (y1 - y0 - 2 * pad) / span[1]
        s = min(sx, sy)
        cx = (x0 + x1) / 2 - s * (mn[0] + mx[0]) / 2
        cy = (y0 + y1) / 2 + s * (mn[1] + mx[1]) / 2
        scr = [(cx + s * p[0], cy - s * p[1]) for p in pts]
        for i, j, side in edges:
            col = ((70, 110, 200) if side == "L" else (220, 90, 60)) if color_edges else (120, 120, 120)
            dr.line([scr[i], scr[j]], fill=col, width=2)
        for i, p in enumerate(P):
            x, y = scr[i]
            c = depth_colors[len(p) % len(depth_colors)]
            dr.ellipse([x - node_r, y - node_r, x + node_r, y + node_r], fill=c, outline=(255, 255, 255))
            if labels is not None:
                dr.text((x + node_r + 2, y - node_r - 8), labels[i], fill=(30, 30, 30), font=lab_font)
        return scr

    projection_groups = {}
    current_proj = [None]

    def draw_layout(pts, box, title, show_labels=False, node_r=9, proj_name=None):
        x0, y0, x1, y1 = box
        dr.rectangle(box, outline=(210, 210, 210))
        dr.text((x0, y0 - 36), title, fill=(20, 20, 20), font=tf)
        current_proj[0] = proj_name
        pts = np.asarray(pts, float)
        mn = pts.min(0); mx = pts.max(0)
        span = np.maximum(mx - mn, 1e-9)
        pad = 70
        s_ = min((x1 - x0 - 2 * pad) / span[0], (y1 - y0 - 2 * pad) / span[1])
        cx = (x0 + x1) / 2 - s_ * (mn[0] + mx[0]) / 2
        cy = (y0 + y1) / 2 + s_ * (mn[1] + mx[1]) / 2
        scr = [(cx + s_ * p[0], cy - s_ * p[1]) for p in pts]
        for i, j, side in edges:
            col = (70, 110, 200) if side == "L" else (220, 90, 60)
            dr.line([scr[i], scr[j]], fill=col, width=2)
        for i, p in enumerate(P):
            x, y = scr[i]
            c = depth_colors[len(p) % len(depth_colors)]
            dr.ellipse([x - node_r, y - node_r, x + node_r, y + node_r], fill=c, outline=(255, 255, 255))
        if show_labels == "ids":
            # 投影图：每个位置只标一个编号，位置上有哪些节点见 results/projection_groups_depth4.csv
            groups = defaultdict(list)
            for i, q in enumerate(scr):
                groups[(round(q[0], 3), round(q[1], 3))].append(i)
            keys = sorted(groups, key=lambda k: (k[0], -k[1]))
            for gid, key in enumerate(keys, start=1):
                x, y = key
                names = groups[key]
                txt = str(gid)
                col = (170, 30, 30) if len(names) > 1 else (30, 30, 30)
                dr.text((x + node_r + 3, y - node_r - 14), txt, fill=col, font=sf)
                projection_groups.setdefault(current_proj[0], []).append(
                    (gid, ",".join(label(P[i]) for i in names), len(names)))
        return scr

    Xa = matrix(P, rule_direct, D + 1)
    Xp = planar_layout(P, D)

    # 图 1：平面布局 vs 主定义投影到前两个坐标轴
    W, H = 1500, 800
    im = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(im)
    tf, lf, sf = font(24, True), font(14), font(18)
    draw_layout(Xp, (30, 120, 740, 720), "普通平面布局（深度 4）")
    draw_layout(Xa[:, :2], (770, 120, 1480, 740), "主定义 A 投影到坐标轴 1、2（深度 4）", show_labels="ids", proj_name="axes12")
    dr.text((30, 20), "蓝色边 = 左孩子（留在当前轴），红色边 = 右孩子（沿下一条轴抬升）", fill=(60, 60, 60), font=sf)
    dr.text((30, 50), "节点颜色表示深度：", fill=(60, 60, 60), font=sf)
    lx = 30 + dr.textlength("节点颜色表示深度：", font=sf) + 6
    for d, name in enumerate(["根", "1", "2", "3", "4"]):
        c = depth_colors[d]
        dr.ellipse([lx, 54, lx + 14, 68], fill=c)
        dr.text((lx + 18, 50), name, fill=(60, 60, 60), font=sf)
        lx += 18 + dr.textlength(name, font=sf) + 18
    dr.text((770, 752), "数字是位置编号，红字表示此处有多个节点重合", fill=(60, 60, 60), font=sf)
    dr.text((770, 776), "每个编号对应哪些节点，见 results/projection_groups_depth4.csv", fill=(60, 60, 60), font=sf)
    p1 = os.path.join(FIGURES, "planar_vs_lift_projection_depth4.png")
    im.save(p1); out.append(p1)

    # 图 2：主定义 A 的前三个坐标轴，斜投影
    W, H = 1100, 900
    im = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(im)
    X3 = Xa[:, :3]
    iso = np.stack([X3[:, 0] + 0.5 * X3[:, 2], X3[:, 1] + 0.35 * X3[:, 2]], axis=1)
    draw_layout(iso, (30, 120, 1070, 830), "主定义 A 的前三个坐标轴（斜投影，深度 4）", show_labels="ids", proj_name="axes123")
    ox, oy = 110, 800
    dr.line([(ox, oy), (ox + 80, oy)], fill=(0, 0, 0), width=3)
    dr.line([(ox, oy), (ox, oy - 80)], fill=(0, 0, 0), width=3)
    dr.line([(ox, oy), (ox + 40, oy - 28)], fill=(0, 0, 0), width=3)
    dr.text((ox + 84, oy - 12), "轴 1", fill=(0, 0, 0), font=sf)
    dr.text((ox - 16, oy - 108), "轴 2", fill=(0, 0, 0), font=sf)
    dr.text((ox + 44, oy - 52), "轴 3", fill=(0, 0, 0), font=sf)
    dr.text((30, 20), "深度 4 用到 5 个维度，这里只画前 3 个；第 4、5 维被压掉了", fill=(60, 60, 60), font=sf)
    dr.text((30, 845), "数字是位置编号，红字表示此处有多个节点重合；对应关系见 results/projection_groups_depth4.csv。", fill=(60, 60, 60), font=sf)
    p2 = os.path.join(FIGURES, "lift_axes123_depth4.png")
    im.save(p2); out.append(p2)

    # 图 3：随深度变化的曲线
    W, H = 1500, 660
    im = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(im)
    depths = list(range(2, MAX_DEPTH + 1))

    def series(layout, key):
        return [r[key] for r in dist_rows if r["layout"] == layout]

    def chart(box, title, lines, logy=False, yticks=None):
        x0, y0, x1, y1 = box
        dr.text((x0, y0 - 42), title, fill=(20, 20, 20), font=tf)
        dr.rectangle(box, outline=(180, 180, 180))
        vals = [v for _, ys, _ in lines for v in ys]
        tv = [math.log10(v) for v in vals] if logy else vals
        vmin, vmax = min(tv), max(tv)
        if not logy:
            vmin = 0
        rng = max(vmax - vmin, 1e-9)
        vmax += 0.08 * rng; rng = vmax - vmin

        def X(d):
            return x0 + 70 + (d - depths[0]) / (depths[-1] - depths[0]) * (x1 - x0 - 100)

        def Y(v):
            v = math.log10(v) if logy else v
            return y1 - 40 - (v - vmin) / rng * (y1 - y0 - 70)
        for d in depths:
            dr.text((X(d) - 6, y1 - 32), str(d), fill=(60, 60, 60), font=sf)
        if yticks is None:
            yticks = [vmin + rng * t / 5 for t in range(6)]
            if logy:
                yticks = [10 ** v for v in yticks]
        for v in yticks:
            yy = Y(v)
            if yy < y0 or yy > y1 - 38:
                continue
            txt = f"{v:g}"
            dr.text((x0 + 6, yy - 10), txt, fill=(90, 90, 90), font=font(14))
            dr.line([(x0 + 66, yy), (x1 - 10, yy)], fill=(235, 235, 235))
        for k, (name, ys, col) in enumerate(lines):
            pts = [(X(d), Y(v)) for d, v in zip(depths, ys)]
            dr.line(pts, fill=col, width=3)
            for q in pts:
                dr.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], fill=col)
            dr.text((x0 + 90, y0 + 10 + 24 * k), name, fill=col, font=sf)
        dr.text(((x0 + x1) / 2 - 20, y1 - 4), "深度", fill=(60, 60, 60), font=sf)

    chart((40, 100, 730, 590), "包围盒对角线缩放到 1 后，最近两个节点的距离（对数刻度）",
          [("主定义 A（高维）", series("A_direct", "min_pair_distance_scaled_to_unit_bbox"), (200, 70, 50)),
           ("变体 C（高维，按深度选轴）", series("C_depth_axis", "min_pair_distance_scaled_to_unit_bbox"), (60, 150, 90)),
           ("普通平面布局", series("planar", "min_pair_distance_scaled_to_unit_bbox"), (50, 90, 180))],
          logy=True, yticks=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    chart((800, 100, 1470, 590), "用到的维度数",
          [("主定义 A", [r["dimensions_used"] for r in coll_rows if r["rule"] == "A_direct" and r["depth"] >= 2], (200, 70, 50)),
           ("平面布局", [2] * len(depths), (50, 90, 180))],
          yticks=[0, 2, 4, 6, 8, 10, 12])
    p3 = os.path.join(FIGURES, "metrics_vs_depth.png")
    im.save(p3); out.append(p3)
    rows = []
    for proj, items in projection_groups.items():
        for gid, names, cnt in items:
            rows.append({"projection": proj, "position_id": gid, "nodes_at_position": names, "count": cnt})
    if rows:
        write_csv(os.path.join(RESULTS, "projection_groups_depth4.csv"), rows)
    return out


if __name__ == "__main__":
    main()
