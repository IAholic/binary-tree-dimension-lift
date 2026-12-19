"""高维二叉树的低维显示：颜色与切片能恢复多少“由位置唯一确定节点”的比例。

运行（在仓库根目录）：
    python3 scripts/display_experiment.py
输出：
    results/display_uniqueness.csv
    results/slice_uniqueness.csv
    figures/display_uniqueness.png
    figures/display_slices_A_depth4.png
只依赖标准库；坐标规则与 scripts/variant_C_and_hyperbolic.py 中的主定义 A、变体 C 相同。
"""
import csv
import itertools
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")


def paths(D):
    out = [""]
    for d in range(1, D + 1):
        out += ["".join(p) for p in itertools.product("LR", repeat=d)]
    return out


def coord_A(p, dim):
    x = [0] * dim
    k = 1
    for s in p:
        if s == "L":
            x[k - 1] += 1
        else:
            k += 1
            x[k - 1] += 1
    return tuple(x)


def coord_C(p, dim):
    x = [0] * dim
    k = 1
    for d, s in enumerate(p, start=1):
        if s == "L":
            x[k - 1] += 1
        else:
            k = d + 1
            x[k - 1] += 1
    return tuple(x)


RULES = {"A": coord_A, "C": coord_C}


def coords(rule, D):
    return [(p, RULES[rule](p, D + 1)) for p in paths(D)]


def unique_fraction(keys):
    cnt = defaultdict(int)
    for kkey in keys:
        cnt[kkey] += 1
    return sum(1 for kkey in keys if cnt[kkey] == 1) / len(keys)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    rows, srows = [], []
    for D in range(2, 11):
        for rule in "AC":
            cs = coords(rule, D)
            n = len(cs)
            for kk in (2, 3):
                pos = [c[:kk] for _, c in cs]
                extra = [c[kk:] for _, c in cs]
                groups = defaultdict(list)
                for p_ in pos:
                    groups[p_].append(1)
                row = dict(
                    rule=rule, depth=D, nodes=n, proj_axes=kk,
                    unique_by_position=round(unique_fraction(pos), 4),
                    unique_by_position_plus_sum_extra=round(unique_fraction(list(zip(pos, [sum(e) for e in extra]))), 4),
                    unique_by_position_plus_weighted_extra=round(unique_fraction(list(zip(pos, [sum((j + 1) * v for j, v in enumerate(e)) for e in extra]))), 4),
                    unique_by_position_plus_full_extra=round(unique_fraction(list(zip(pos, extra))), 4),
                    max_nodes_sharing_position=max(len(g) for g in groups.values()),
                    occupied_positions=len(groups),
                )
                rows.append(row)
                slices = defaultdict(list)
                for p_, e in zip(pos, extra):
                    slices[e].append(p_)
                inside = 0
                for e, ps in slices.items():
                    cnt = defaultdict(int)
                    for p_ in ps:
                        cnt[p_] += 1
                    inside += sum(1 for p_ in ps if cnt[p_] == 1)
                best_axis, best_inside = "", 0
                for a in range(kk, D + 1):
                    sl = defaultdict(list)
                    for p_, c in zip(pos, [c for _, c in cs]):
                        sl[c[a]].append(p_)
                    u = 0
                    for v, ps in sl.items():
                        cnt = defaultdict(int)
                        for p_ in ps:
                            cnt[p_] += 1
                        u += sum(1 for p_ in ps if cnt[p_] == 1)
                    if u > best_inside:
                        best_axis, best_inside = a + 1, u
                srows.append(dict(rule=rule, depth=D, nodes=n, proj_axes=kk,
                                  full_extra_slices=len(slices),
                                  nodes_unique_within_full_extra_slice=inside,
                                  best_single_extra_axis=best_axis,
                                  nodes_unique_within_best_single_axis_slice=best_inside))
    for name, data in (("display_uniqueness.csv", rows), ("slice_uniqueness.csv", srows)):
        with open(os.path.join(RESULTS, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow 不可用，跳过画图")
        return
    draw_curves(rows, Image, ImageDraw, ImageFont)
    draw_slices(Image, ImageDraw, ImageFont)
    print("done")


def font(ImageFont, size):
    for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_curves(rows, Image, ImageDraw, ImageFont):
    W, H = 1200, 520
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    f = font(ImageFont, 16)
    fs = font(ImageFont, 13)
    idx = {(r["rule"], r["depth"], r["proj_axes"]): r for r in rows}
    series = [
        ("unique_by_position", "只看位置", (60, 60, 60)),
        ("unique_by_position_plus_sum_extra", "位置 + 颜色（额外坐标之和）", (40, 110, 190)),
        ("unique_by_position_plus_weighted_extra", "位置 + 额外坐标加权和", (210, 120, 30)),
    ]
    panels = [("A", 3, "主定义 A，投影到前 3 轴"), ("C", 3, "变体 C，投影到前 3 轴")]
    for pi, (rule, kk, title) in enumerate(panels):
        L = 70 + pi * 600
        T, R, B = 60, L + 500, 440
        dr.text((L, 25), title, fill="black", font=f)
        for t in range(0, 11, 2):
            y = B - (B - T) * t / 10
            dr.line((L, y, R, y), fill=(230, 230, 230))
            dr.text((L - 42, y - 8), f"{t*10}%", fill="black", font=fs)
        for D in range(2, 11):
            x = L + (R - L) * (D - 2) / 8
            dr.text((x - 4, B + 6), str(D), fill="black", font=fs)
        dr.text(((L + R) / 2 - 16, B + 28), "深度", fill="black", font=fs)
        dr.rectangle((L, T, R, B), outline="black")
        for key, label, col in series:
            pts = []
            for D in range(2, 11):
                v = idx[(rule, D, kk)][key]
                pts.append((L + (R - L) * (D - 2) / 8, B - (B - T) * v))
            dr.line(pts, fill=col, width=3)
            for p in pts:
                dr.ellipse((p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3), fill=col)
        dr.line((L, T, R, T), fill=(30, 140, 60), width=2)
        dr.text((R - 250, T + 4), "按全部额外坐标切片：切片内 100%", fill=(30, 140, 60), font=fs)
        for i, (key, label, col) in enumerate(series):
            y = T + 24 + i * 20
            dr.line((L + 12, y + 8, L + 40, y + 8), fill=col, width=3)
            dr.text((L + 46, y), label, fill="black", font=fs)
    img.save(os.path.join(FIGURES, "display_uniqueness.png"))


def draw_slices(Image, ImageDraw, ImageFont):
    D = 4
    cs = coords("A", D)
    kk = 3
    slices = defaultdict(list)
    for p, c in cs:
        slices[c[kk:]].append((p, c))
    keys = sorted(slices)
    cell = 380
    cap = 30
    cols = 2
    rows_n = (len(keys) + cols - 1) // cols
    W, H = cols * cell + 40, rows_n * (cell + cap) + 60
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    f = font(ImageFont, 18)
    fs = font(ImageFont, 12)
    dr.text((20, 15), "主定义 A，深度 4：按额外坐标 (x4, x5) 切片，投影到前 3 轴", fill="black", font=f)
    parent = {p: p[:-1] for p, _ in cs}
    cmap = {p: c for p, c in cs}
    for i, e in enumerate(keys):
        ox = 20 + (i % cols) * cell
        oy = 50 + (i // cols) * (cell + cap)
        items = slices[e]
        dr.text((ox + 6, oy + 4), f"额外坐标 (x4, x5) = {tuple(e)}，{len(items)} 个节点", fill="black", font=fs)
        inslice = {p for p, _ in items}

        def proj(c):
            x, y, z = c[0], c[1], c[2]
            return (x - 0.5 * y, -(z + 0.5 * y))
        pts = [proj(c) for _, c in items] + [proj((0, 0, 0))]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1)
        s = (cell - 110) / max(span, 4)
        cx = ox + 50 - s * min(xs)
        cy = oy + 60 - s * min(ys)

        def S(c):
            px, py = proj(c)
            return (cx + s * px, cy + s * py)
        o = S((0, 0, 0))
        for a, name in (((4.4, 0, 0), "x1"), ((0, 4.4, 0), "x2"), ((0, 0, 4.4), "x3")):
            q = S(a)
            dr.line((o, q), fill=(190, 190, 190))
            dr.text((q[0] + 2, q[1] - 6), name, fill=(120, 120, 120), font=fs)
        for p, c in items:
            pp = parent[p]
            if pp in inslice:
                col = (40, 90, 170) if p.endswith("L") else (200, 90, 30)
                dr.line((S(cmap[pp]), S(c)), fill=col, width=2)
        for p, c in items:
            q = S(c)
            dr.ellipse((q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5), fill=(70, 100, 170), outline=(30, 30, 30))
            dr.text((q[0] + 7, q[1] - 6), p or "root", fill="black", font=fs)
        dr.rectangle((ox, oy, ox + cell - 10, oy + cell + cap - 6), outline=(220, 220, 220))
    img.save(os.path.join(FIGURES, "display_slices_A_depth4.png"))


if __name__ == "__main__":
    main()
