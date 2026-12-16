#!/usr/bin/env python3
"""变体 C 的一般性检验 + 双曲（庞加莱圆盘）布局对比。

运行：python3 scripts/variant_C_and_hyperbolic.py
输出：
  results/variant_C_proof_check.csv
  results/hyperbolic_vs_others.csv
  results/hyperbolic_summary.json
  figures/hyperbolic_poincare_depth4.png
  figures/hyperbolic_metrics_vs_depth.png
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

MAX_DEPTH_C_CHECK = 14          # 邻域检查到的最大深度（节点数 2^(D+1)-1）
MAX_DEPTH_COMPARE = 10          # 与 A/C/平面对比的最大深度
FIG_DEPTH = 4
HYP_EDGE = 0.6                  # 双曲边长（曲率 -1 的庞加莱模型）


# ---------------------------------------------------------------- 路径与规则
def all_paths(D):
    out = [""]
    for d in range(1, D + 1):
        out += ["".join(p) for p in itertools.product("LR", repeat=d)]
    return out


def label(p):
    return "root" if p == "" else p


def rule_A(p):
    x = defaultdict(int)
    k = 1
    for s in p:
        if s == "L":
            x[k] += 1
        else:
            k += 1
            x[k] += 1
    return dict(x)


def rule_C(p):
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


def matrix(P, rule, dim):
    return np.array([to_vec(rule(p), dim) for p in P], dtype=float)


def planar_layout(P, D):
    pts = []
    for p in P:
        d = len(p)
        idx = int("".join("0" if s == "L" else "1" for s in p) or "0", 2)
        w = 2 ** (D - d)
        x = idx * w + (w - 1) / 2.0
        pts.append((x, -float(d)))
    return np.array(pts, dtype=float)


# ---------------------------------------------------------------- 变体 C：解码（证明用的左逆）
def decode_C(coords_tuple):
    """由 C 的坐标还原路径；若不满足合法性条件则返回 None。"""
    n = int(sum(coords_tuple))
    if n == 0:
        return ""
    coords = list(coords_tuple)
    x1 = coords[0]
    dR = [j - 1 for j, v in enumerate(coords, start=1) if j >= 2 and v > 0]
    if not dR:
        if x1 == n and all(v == 0 for v in coords[1:]):
            return "L" * n
        return None
    if x1 != dR[0] - 1:
        return None
    parts = ["L" * x1]
    for i, d in enumerate(dR):
        if d > n:
            return None
        parts.append("R")
        ai = coords[d] - 1  # axis d+1 is index d
        if ai < 0:
            return None
        if i + 1 < len(dR):
            if ai != dR[i + 1] - d - 1:
                return None
        else:
            if ai != n - d:
                return None
        parts.append("L" * ai)
    path = "".join(parts)
    return path if len(path) == n else None


def coord_tuple_C(p, dim):
    return tuple(to_vec(rule_C(p), dim))


# ---------------------------------------------------------------- 双曲：庞加莱圆盘布局
def poincare_add(a, w):
    """庞加莱圆盘等距：把 0 映到 a 的莫比乌斯变换作用在 w 上。
    T_a(w) = (a + w) / (1 + conj(a) w)，a、w 为复数。"""
    return (a + w) / (1 + np.conj(a) * w)


def hyperbolic_poincare_layout(P, edge_hyp=HYP_EDGE):
    """完全二叉树的庞加莱圆盘嵌入。

    构造（曲率 -1）：
    1. 根在原点 0。
    2. 每个节点带一个可用角度扇区 [θ0, θ1)；根的扇区是 [0, 2π)。
    3. 左孩子占用 [θ0, mid)，右孩子占用 [mid, θ1)，mid = (θ0+θ1)/2。
    4. 从父节点出发，沿该孩子扇区的角平分线方向，在切空间中走双曲距离 edge_hyp：
       先在原点处取 w = tanh(edge_hyp/2) * exp(i·φ)，再用把 0 送到父节点的
       莫比乌斯变换 T_parent(w) 得到孩子在圆盘中的位置。
    5. 因此每条树边的双曲长度恰好是 edge_hyp；左右子树分到不相交的角度扇区。

    返回：欧氏坐标 (x, y)（圆盘内），以及用于度量的双曲距离矩阵所需的复坐标。
    """
    # 先按路径字典序处理，确保父先于子
    pos = {}  # path -> complex
    sector = {"": (0.0, 2 * math.pi)}
    pos[""] = 0j
    rho = math.tanh(edge_hyp / 2.0)

    # 按深度递增放置
    max_d = max(len(p) for p in P)
    by_depth = [[] for _ in range(max_d + 1)]
    for p in P:
        by_depth[len(p)].append(p)

    for d in range(max_d + 1):
        for p in by_depth[d]:
            if p == "":
                continue
            parent = p[:-1]
            th0, th1 = sector[parent]
            mid = 0.5 * (th0 + th1)
            if p[-1] == "L":
                a0, a1 = th0, mid
            else:
                a0, a1 = mid, th1
            sector[p] = (a0, a1)
            phi = 0.5 * (a0 + a1)
            w = rho * np.exp(1j * phi)
            pos[p] = poincare_add(pos[parent], w)

    Z = np.array([pos[p] for p in P], dtype=np.complex128)
    XY = np.column_stack([Z.real, Z.imag])
    return XY, Z, sector


def poincare_dist(z, w):
    """庞加莱圆盘中两点的双曲距离：d(z,w) = 2 artanh(|(z-w)/(1-conj(z)w)|)
    等价于 arcosh(1 + 2|z-w|^2 / ((1-|z|^2)(1-|w|^2)))."""
    z = np.asarray(z, dtype=np.complex128)
    w = np.asarray(w, dtype=np.complex128)
    # pairwise
    diff = z[:, None] - w[None, :]
    denom = 1 - np.conj(z)[:, None] * w[None, :]
    abs_moeb = np.abs(diff / denom)
    abs_moeb = np.clip(abs_moeb, 0, 1 - 1e-15)
    return 2 * np.arctanh(abs_moeb)


def euclidean_pdist(X):
    return np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))


# ---------------------------------------------------------------- 度量
def edge_pairs(P):
    idx = {p: i for i, p in enumerate(P)}
    edges = []
    for p in P:
        if p:
            edges.append((idx[p[:-1]], idx[p]))
    return idx, edges


def layout_stats_from_dist(P, Dm):
    n = len(P)
    idx, edges = edge_pairs(P)
    mask = np.ones((n, n), bool)
    np.fill_diagonal(mask, False)
    nonedge = mask.copy()
    for i, j in edges:
        nonedge[i, j] = nonedge[j, i] = False
    el = np.array([Dm[i, j] for i, j in edges])
    nn = np.where(mask, Dm, np.inf).min(1)
    sib = []
    angs = []  # only meaningful for Euclidean embeddings; caller may skip
    for p in P:
        if p + "L" in idx and p + "R" in idx:
            sib.append(Dm[idx[p + "L"], idx[p + "R"]])
    iu = np.triu_indices(n, 1)
    min_pair = float(Dm[iu].min())
    unit_nonedge = int(np.sum((np.abs(Dm - 1) < 1e-6) & nonedge) // 2)
    close_nonedge = int(np.sum((Dm < 1 - 1e-6) & nonedge) // 2)
    return {
        "min_pair_distance": min_pair,
        "min_non_edge_distance": float(Dm[nonedge].min()),
        "mean_nearest_neighbor": float(nn.mean()),
        "edge_length_min": float(el.min()),
        "edge_length_max": float(el.max()),
        "edge_length_median": float(np.median(el)),
        "sibling_distance_min": float(min(sib)) if sib else float("nan"),
        "sibling_distance_mean": float(np.mean(sib)) if sib else float("nan"),
        "non_edge_pairs_at_distance_1": unit_nonedge,
        "non_edge_pairs_closer_than_1": close_nonedge,
        "diameter": float(Dm[iu].max()),
    }


def euclidean_layout_stats(P, X):
    Dm = euclidean_pdist(X)
    s = layout_stats_from_dist(P, Dm)
    idx, _ = edge_pairs(P)
    angs = []
    for p in P:
        if p + "L" in idx and p + "R" in idx:
            u = X[idx[p + "L"]] - X[idx[p]]
            v = X[idx[p + "R"]] - X[idx[p]]
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 1e-12 or nv < 1e-12:
                continue
            c = float(np.dot(u, v) / nu / nv)
            angs.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    ext = X.max(0) - X.min(0)
    bbox_diag = float(np.sqrt((ext ** 2).sum()))
    s["sibling_angle_min_deg"] = float(min(angs)) if angs else float("nan")
    s["sibling_angle_mean_deg"] = float(np.mean(angs)) if angs else float("nan")
    s["bbox_extent"] = [float(e) for e in ext]
    s["bbox_diagonal"] = bbox_diag
    s["min_pair_distance_scaled_to_unit_bbox"] = (
        s["min_pair_distance"] / bbox_diag if bbox_diag > 0 else float("nan")
    )
    # subtree bbox overlaps
    cnt = tot = 0
    for p in P:
        if p + "L" in idx and p + "R" in idx:
            Ls = [i for q, i in idx.items() if q.startswith(p + "L")]
            Rs = [i for q, i in idx.items() if q.startswith(p + "R")]
            a, b = X[Ls], X[Rs]
            tot += 1
            if np.all(a.min(0) <= b.max(0) + 1e-12) and np.all(b.min(0) <= a.max(0) + 1e-12):
                cnt += 1
    s["sibling_subtree_bbox_overlaps"] = f"{cnt}/{tot}"
    return s


def r4(v):
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else v
    if isinstance(v, list):
        return [r4(x) for x in v]
    return v


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in keys})


# ---------------------------------------------------------------- 变体 C 检验
def check_C_depth(D):
    t0 = time.time()
    P = all_paths(D)
    dim = D + 1
    coords = [coord_tuple_C(p, dim) for p in P]
    # 碰撞
    seen = {}
    collisions = 0
    coll_ex = []
    for p, c in zip(P, coords):
        if c in seen:
            collisions += 1
            if len(coll_ex) < 3:
                coll_ex.append(f"{seen[c]}={label(p)}")
        else:
            seen[c] = label(p)
    # 解码往返
    decode_fail = 0
    for p, c in zip(P, coords):
        if decode_C(c) != p:
            decode_fail += 1
    # 距离 1 的非父子对：只检查网格邻居
    index = {c: p for p, c in zip(P, coords)}
    nonedge = 0
    edge1 = 0
    examples = []
    for p, c in zip(P, coords):
        cl = list(c)
        for j in range(dim):
            for delta in (+1, -1):
                nl = cl.copy()
                nl[j] += delta
                if nl[j] < 0:
                    continue
                nt = tuple(nl)
                q = index.get(nt)
                if q is None or p >= q:
                    continue
                is_edge = (p == q[:-1]) or (q == p[:-1])
                if is_edge:
                    edge1 += 1
                else:
                    nonedge += 1
                    if len(examples) < 5:
                        examples.append(f"{label(p)}~{label(q)}")
    # 兄弟是否达到 √2
    sqrt2 = 0
    for p in P:
        pl, pr = p + "L", p + "R"
        if len(p) < D and pl in index.values():  # noqa — use set of paths
            pass
    path_set = set(P)
    for p in P:
        if p + "L" in path_set and p + "R" in path_set:
            a = np.array(coord_tuple_C(p + "L", dim), float)
            b = np.array(coord_tuple_C(p + "R", dim), float)
            d2 = float(((a - b) ** 2).sum())
            if abs(d2 - 2.0) < 1e-9:
                sqrt2 += 1
    return {
        "depth": D,
        "nodes": len(P),
        "collisions": collisions,
        "collision_examples": "; ".join(coll_ex),
        "decode_roundtrip_failures": decode_fail,
        "edge_pairs_at_dist_1": edge1,
        "nonedge_pairs_at_dist_1": nonedge,
        "nonedge_examples": "; ".join(examples),
        "sibling_pairs_at_sqrt2": sqrt2,
        "seconds": round(time.time() - t0, 4),
    }


# ---------------------------------------------------------------- 画图
def try_pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont
        return Image, ImageDraw, ImageFont
    except ImportError:
        return None


def draw_hyperbolic_figure(P, XY, Z, edges, path):
    pil = try_pillow()
    if not pil:
        return None
    Image, ImageDraw, ImageFont = pil
    W = H = 900
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    cx = cy = W // 2
    R = 400
    # disk boundary
    dr.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(30, 30, 30), width=2)
    # edges
    idx = {p: i for i, p in enumerate(P)}
    for i, j in edges:
        x0 = cx + XY[i, 0] * R
        y0 = cy - XY[i, 1] * R
        x1 = cx + XY[j, 0] * R
        y1 = cy - XY[j, 1] * R
        dr.line([(x0, y0), (x1, y1)], fill=(100, 140, 200), width=2)
    # nodes
    for i, p in enumerate(P):
        x = cx + XY[i, 0] * R
        y = cy - XY[i, 1] * R
        r = 5 if p else 7
        color = (200, 60, 50) if not p else (40, 40, 40)
        dr.ellipse([x - r, y - r, x + r, y + r], fill=color)
        if len(p) <= 2:
            dr.text((x + 6, y - 6), label(p), fill=(20, 20, 20))
    dr.text((20, 20), f"庞加莱圆盘布局（深度 {FIG_DEPTH}，双曲边长 {HYP_EDGE}）", fill=(0, 0, 0))
    dr.text((20, 45), "每条树边双曲长度固定；左右子树占用不相交角度扇区", fill=(80, 80, 80))
    im.save(path)
    return path


def draw_metrics_figure(rows, path):
    pil = try_pillow()
    if not pil:
        return None
    Image, ImageDraw, ImageFont = pil
    W, H = 1500, 700
    im = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.text((20, 15), "非父子最小距离随深度的变化（几何度量，不代表更易思考）", fill=(0, 0, 0))

    def series(layout, key):
        return [r[key] for r in rows if r["layout"] == layout]

    depths = sorted({r["depth"] for r in rows})

    def chart(box, title, lines, yticks, logy=False):
        x0, y0, x1, y1 = box
        dr.rectangle([x0, y0, x1, y1], outline=(180, 180, 180))
        dr.text((x0 + 8, y0 - 22), title, fill=(40, 40, 40))
        if not depths:
            return
        vals = [v for _, ys, _ in lines for v in ys if v is not None and math.isfinite(v) and v > 0]
        if not vals:
            return
        ymin, ymax = min(yticks), max(yticks)

        def Y(v):
            if logy:
                v = max(v, ymin)
                return y1 - (math.log(v) - math.log(ymin)) / (math.log(ymax) - math.log(ymin)) * (y1 - y0 - 40) - 20
            return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0 - 40) - 20

        def X(d):
            return x0 + 50 + (d - depths[0]) / max(1, depths[-1] - depths[0]) * (x1 - x0 - 80)

        for yt in yticks:
            yy = Y(yt)
            if y0 < yy < y1 - 10:
                dr.text((x0 + 4, yy - 8), f"{yt:g}", fill=(90, 90, 90))
                dr.line([(x0 + 48, yy), (x1 - 10, yy)], fill=(235, 235, 235))
        for k, (name, ys, col) in enumerate(lines):
            pts = [(X(d), Y(v)) for d, v in zip(depths, ys) if v is not None and math.isfinite(v)]
            if len(pts) >= 2:
                dr.line(pts, fill=col, width=3)
            for q in pts:
                dr.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], fill=col)
            dr.text((x0 + 60, y0 + 8 + 22 * k), name, fill=col)

    # Left: Euclidean min non-edge distance for A, C, planar, hyp-disk-Euclidean
    chart(
        (40, 80, 730, 640),
        "欧氏嵌入中的非父子最小距离",
        [
            ("主定义 A", series("A_direct", "min_non_edge_distance"), (200, 70, 50)),
            ("变体 C", series("C_depth_axis", "min_non_edge_distance"), (60, 150, 90)),
            ("平面布局", series("planar", "min_non_edge_distance"), (50, 90, 180)),
            ("双曲→圆盘欧氏", series("hyperbolic_disk_euclidean", "min_non_edge_distance"), (160, 90, 180)),
        ],
        yticks=[0.05, 0.1, 0.2, 0.5, 1, 1.5, 2],
        logy=True,
    )
    # Right: hyperbolic metric for poincare + edge length reference
    chart(
        (800, 80, 1470, 640),
        "双曲距离下的非父子最小距离（边长固定为 %.2f）" % HYP_EDGE,
        [
            ("庞加莱双曲距离", series("hyperbolic_poincare", "min_non_edge_distance"), (160, 90, 180)),
            ("边长参考线", [HYP_EDGE] * len(depths), (180, 180, 180)),
        ],
        yticks=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0],
        logy=False,
    )
    im.save(path)
    return path


# ---------------------------------------------------------------- 主流程
def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)

    # ----- 1) 变体 C 检验 -----
    c_rows = []
    for D in range(1, MAX_DEPTH_C_CHECK + 1):
        row = check_C_depth(D)
        c_rows.append(row)
        print("C check", {k: row[k] for k in ("depth", "nodes", "collisions", "decode_roundtrip_failures",
                                               "nonedge_pairs_at_dist_1", "sibling_pairs_at_sqrt2", "seconds")})
        if row["collisions"] or row["decode_roundtrip_failures"] or row["nonedge_pairs_at_dist_1"]:
            print("COUNTEREXAMPLE", row)
            break
    write_csv(os.path.join(RESULTS, "variant_C_proof_check.csv"), c_rows)

    # ----- 2) 布局对比含双曲 -----
    compare_rows = []
    summary_by_depth = []
    for D in range(2, MAX_DEPTH_COMPARE + 1):
        P = all_paths(D)
        idx, edges = edge_pairs(P)
        layouts_eucl = {
            "A_direct": matrix(P, rule_A, D + 1),
            "C_depth_axis": matrix(P, rule_C, D + 1),
            "planar": planar_layout(P, D),
        }
        XY_h, Z_h, _sector = hyperbolic_poincare_layout(P, HYP_EDGE)
        layouts_eucl["hyperbolic_disk_euclidean"] = XY_h

        rec = {"depth": D, "nodes": len(P)}
        for name, X in layouts_eucl.items():
            s = euclidean_layout_stats(P, X)
            row = {"depth": D, "nodes": len(P), "layout": name, "metric": "euclidean"}
            for k, v in s.items():
                if k == "bbox_extent":
                    row[k] = " x ".join(f"{e:g}" for e in v)
                else:
                    row[k] = r4(v) if isinstance(v, (float, list)) else v
            compare_rows.append(row)
            rec[name] = {k: row[k] for k in row if k not in ("depth", "nodes", "layout", "metric")}

        # 双曲距离矩阵
        Dm_h = poincare_dist(Z_h, Z_h)
        # 数值对称化 / 对角清零
        Dm_h = 0.5 * (Dm_h + Dm_h.T)
        np.fill_diagonal(Dm_h, 0.0)
        sh = layout_stats_from_dist(P, Dm_h)
        # 边长应全是 HYP_EDGE
        row = {"depth": D, "nodes": len(P), "layout": "hyperbolic_poincare", "metric": "hyperbolic"}
        for k, v in sh.items():
            row[k] = r4(v) if isinstance(v, float) else v
        row["sibling_angle_min_deg"] = ""
        row["sibling_angle_mean_deg"] = ""
        row["bbox_extent"] = ""
        row["bbox_diagonal"] = ""
        row["min_pair_distance_scaled_to_unit_bbox"] = ""
        row["sibling_subtree_bbox_overlaps"] = ""
        row["configured_edge_hyp_length"] = HYP_EDGE
        compare_rows.append(row)
        rec["hyperbolic_poincare"] = {k: row[k] for k in row if k not in ("depth", "nodes", "layout", "metric")}
        summary_by_depth.append(rec)
        print(f"D={D}: C min_nonedge={rec['C_depth_axis']['min_non_edge_distance']}, "
              f"A={rec['A_direct']['min_non_edge_distance']}, "
              f"planar={rec['planar']['min_non_edge_distance']}, "
              f"hyp={rec['hyperbolic_poincare']['min_non_edge_distance']}, "
              f"disk_eucl={rec['hyperbolic_disk_euclidean']['min_non_edge_distance']}")

    write_csv(os.path.join(RESULTS, "hyperbolic_vs_others.csv"), compare_rows)

    # 深度 4 图
    P4 = all_paths(FIG_DEPTH)
    XY4, Z4, _ = hyperbolic_poincare_layout(P4, HYP_EDGE)
    _, edges4 = edge_pairs(P4)
    fig1 = os.path.join(FIGURES, "hyperbolic_poincare_depth4.png")
    draw_hyperbolic_figure(P4, XY4, Z4, edges4, fig1)
    fig2 = os.path.join(FIGURES, "hyperbolic_metrics_vs_depth.png")
    draw_metrics_figure(compare_rows, fig2)

    out = {
        "variant_C_check_max_depth": MAX_DEPTH_C_CHECK,
        "variant_C_check": c_rows,
        "hyperbolic_edge_length": HYP_EDGE,
        "hyperbolic_construction": (
            "Poincaré disk, curvature -1; root at 0; each child placed by Möbius "
            "translate of length HYP_EDGE along the bisector of an equal angular "
            "sector split (left/right get disjoint halves of the parent's sector)."
        ),
        "comparison_by_depth": summary_by_depth,
        "figures": [fig1, fig2],
    }
    with open(os.path.join(RESULTS, "hyperbolic_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("done")
    return out


if __name__ == "__main__":
    main()
