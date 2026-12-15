#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
t4 稳健性作图：平行趋势图与安慰剂图（PNG）。
仅依赖 pandas/numpy/Pillow（不需要 duckdb）；可用内置 Python 运行：
  <bundled python> plot_robustness.py [--dir DIR]

输入（同目录）：event_study_coefs.csv, placebo_series.csv, robustness.csv, did_results.json
输出：../figures/parallel_trend.png, ../figures/placebo.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "results"
FIGDIR = HERE.parent / "figures"
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def load_font(size: int, bold: bool = False):
    candidates = ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + FONT_CANDIDATES
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


COL_PRE = (31, 78, 156)
COL_NEAR = (204, 132, 0)
COL_REF = (110, 110, 110)
COL_POST = (192, 57, 43)
COL_GRID = (232, 232, 232)
COL_AXIS = (90, 90, 90)
COL_TEXT = (35, 35, 35)
COL_SUB = (90, 90, 90)
SHADE_PRE = (233, 241, 255)
SHADE_NEAR = (255, 244, 224)


def nice_ticks(lo, hi, n=6):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in [1, 2, 2.5, 5, 10]:
        step = m * mag
        if step >= raw:
            break
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def draw_axes(d, box, xlim, ylim, xticks, yticks, xfmt, yfmt, font_tick, font_label, xlabel, ylabel):
    L, T, R, B = box

    def X(v):
        return L + (v - xlim[0]) / (xlim[1] - xlim[0]) * (R - L)

    def Y(v):
        return B - (v - ylim[0]) / (ylim[1] - ylim[0]) * (B - T)

    yticks = [v for v in yticks if ylim[0] - 1e-12 <= v <= ylim[1] + 1e-12]
    xticks = [v for v in xticks if xlim[0] - 1e-12 <= v <= xlim[1] + 1e-12]
    for yv in yticks:
        d.line([(L, Y(yv)), (R, Y(yv))], fill=COL_GRID, width=1)
        d.text((L - 12, Y(yv)), yfmt(yv), font=font_tick, fill=COL_SUB, anchor="rm")
    for xv in xticks:
        d.line([(X(xv), T), (X(xv), B)], fill=(240, 240, 240), width=1)
        d.text((X(xv), B + 12), xfmt(xv), font=font_tick, fill=COL_SUB, anchor="ma")
    d.line([(L, T), (L, B), (R, B)], fill=COL_AXIS, width=2)
    d.text((L, T - 42), ylabel, font=font_label, fill=COL_TEXT, anchor="la")
    d.text(((L + R) / 2, B + 58), xlabel, font=font_label, fill=COL_TEXT, anchor="ma")
    return X, Y


def draw_legend(d, items, x0, y0, font):
    """items: [(label, color, shape)]; shape in {'dot','line'}"""
    x = x0
    y = y0
    for label, color, shape in items:
        if shape == "dot":
            d.ellipse([x, y - 6, x + 12, y + 6], fill=color)
            x += 20
        else:
            d.line([(x, y), (x + 26, y)], fill=color, width=3)
            x += 32
        d.text((x, y), label, font=font, fill=COL_TEXT, anchor="lm")
        bb = d.textbbox((x, y), label, font=font, anchor="lm")
        x = bb[2] + 26


def errorbar(d, x, y, lo, hi, color, cap=6, width=2):
    d.line([(x, lo), (x, hi)], fill=color, width=width)
    d.line([(x - cap, lo), (x + cap, lo)], fill=color, width=width)
    d.line([(x - cap, hi), (x + cap, hi)], fill=color, width=width)


# =============================================================================
# 图 1：平行趋势
# =============================================================================
def plot_parallel(outdir: Path):
    co = pd.read_csv(outdir / "event_study_coefs.csv")
    cs = co[co["spec"] == "ar_inv_k"].sort_values("rel_day").reset_index(drop=True)
    cs = cs[(cs["rel_day"] >= -60) & (cs["rel_day"] <= 60)]
    x = cs["rel_day"].to_numpy(dtype=float)
    coef = cs["coef"].to_numpy(dtype=float)
    se = cs["se"].to_numpy(dtype=float)
    lo = coef - 1.96 * se
    hi = coef + 1.96 * se
    ymin = min(lo.min(), 0.0)
    ymax = max(hi.max(), 0.0)
    pad = 0.12 * (ymax - ymin if ymax > ymin else 1e-3)
    ylim = (ymin - pad, ymax + pad)
    xlim = (-62, 62)

    W, H = 1600, 940
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = load_font(38, bold=True)
    f_sub = load_font(23)
    f_tick = load_font(22)
    f_label = load_font(24, bold=True)
    f_note = load_font(20)
    f_legend = load_font(21)

    d.text((W / 2, 26), "ST 戴帽事件研究：平行趋势与动态系数（相对 τ=-1，95% CI）",
           font=f_title, fill=COL_TEXT, anchor="ma")
    d.text((W / 2, 78),
           "匹配 CAR 口径（treated − 同事件同行业匹配对照，1/k 权重，按 treated symbol 聚类）；T-1 全部停牌",
           font=f_sub, fill=COL_SUB, anchor="ma")

    box = (120, 180, W - 70, H - 150)
    L, T, R, B = box

    def X(v):
        return L + (v - xlim[0]) / (xlim[1] - xlim[0]) * (R - L)

    def Y(v):
        return B - (v - ylim[0]) / (ylim[1] - ylim[0]) * (B - T)

    # 阴影：pre_far 与 pre_near
    for (a, b, col) in [(-60, -11, SHADE_PRE), (-10, -2, SHADE_NEAR)]:
        d.rectangle([X(a), T, X(b), B], fill=col)

    xticks = list(range(-60, 61, 10))
    yticks_all = np.arange(
        math.floor(ylim[0] / 0.02) * 0.02, math.ceil(ylim[1] / 0.02) * 0.02 + 1e-9, 0.02
    )
    yticks = [round(float(v), 4) for v in yticks_all]
    Xa, Ya = draw_axes(
        d, box, xlim, ylim, xticks, yticks,
        lambda v: f"{int(v)}", lambda v: f"{v*100:.0f}%",
        f_tick, f_label, "相对事件日 τ（交易日）", "日均异常收益系数",
    )

    # 零线 / 事件日竖线 / 参考日
    d.line([(L, Y(0)), (R, Y(0))], fill=(150, 150, 150), width=2)
    d.line([(X(0), T), (X(0), B)], fill=(170, 170, 170), width=2)
    # 参考日 tau=-1 虚线
    xr = X(-1)
    for yy in range(int(T), int(B), 12):
        d.line([(xr, yy), (xr, yy + 6)], fill=(170, 170, 170), width=2)

    # 连线（pre / post 分别）
    pre_mask = x <= -2
    post_mask = x >= 0
    for mask, col in [(pre_mask, (150, 175, 215)), (post_mask, (225, 160, 150))]:
        pts = [(X(xi), Y(ci)) for xi, ci in zip(x[mask], coef[mask])]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)

    # 误差棒与点
    for xi, ci, li, hi_, si in zip(x, coef, lo, hi, se):
        if xi <= -11:
            col = COL_PRE
        elif xi <= -2:
            col = COL_NEAR
        elif xi == -1:
            col = COL_REF
        else:
            col = COL_POST
        if xi == -1:
            d.ellipse([X(xi) - 6, Y(ci) - 6, X(xi) + 6, Y(ci) + 6], fill=col)
            continue
        errorbar(d, X(xi), Y(ci), Y(li), Y(hi_), col, cap=4, width=2)
        d.ellipse([X(xi) - 4, Y(ci) - 4, X(xi) + 4, Y(ci) + 4], fill=col)

    # 区域标注
    d.text(((X(-60) + X(-11)) / 2, T + 10), "pre_far [-60,-11]", font=f_note, fill=COL_PRE, anchor="ma")
    d.text(((X(-10) + X(-2)) / 2, T + 10), "pre_near [-10,-2]", font=f_note, fill=COL_NEAR, anchor="ma")
    d.text((X(30), T + 10), "post [0,+60]", font=f_note, fill=COL_POST, anchor="ma")
    d.text((X(0) - 8, B - 26), "τ=0（戴帽复牌首日）", font=f_note, fill=COL_SUB, anchor="ra")

    # 图例
    draw_legend(
        d,
        [("pre_far", COL_PRE, "dot"), ("pre_near", COL_NEAR, "dot"),
         ("参考日 τ=-1", COL_REF, "dot"), ("post", COL_POST, "dot")],
        L + 14, B - 40, f_legend,
    )

    # 关键数值注释（从 parallel_trend_summary.csv 读取，避免硬编码不一致）
    pt_path = outdir / "parallel_trend_summary.csv"
    if pt_path.exists():
        pt = pd.read_csv(pt_path).set_index("item")["value"]
        pre_car = float(pt["pre_car_m60_m11_coef"]) * 100
        pre_t = float(pt["pre_car_m60_m11_t"])
        wald = float(pt["wald_chi2"])
        wp = float(pt["wald_p"])
        k3 = float(pt.get("pre_car_m60_m11_k_3", np.nan)) * 100
        note1 = (f"全样本 pre CAR[-60,-11] = {pre_car:+.2f}%（t={pre_t:.2f}）；"
                 f"联合 Wald χ²(50) = {wald:.2f}（p={wp:.4f}）；严格 1:3 pre CAR = {k3:+.2f}%")
    else:
        note1 = "pre 期系数与联合 Wald 见 parallel_trend_summary.csv"
    d.text((L, H - 62), note1, font=f_note, fill=COL_TEXT, anchor="la")
    d.text((L, H - 34),
           "注：误差棒为 95% CI；系数为相对参考日 τ=-1 的日均异常收益差；T-1 停牌日 treated 收益记 0；"
           "pre 期部分股票存在停牌日（收益 0）会使系数向 0 衰减。",
           font=f_note, fill=COL_SUB, anchor="la")

    out = FIGDIR / "parallel_trend.png"
    img.save(out, "PNG")
    print(f"[plot] {out}")


# =============================================================================
# 图 2：安慰剂
# =============================================================================
def plot_placebo(outdir: Path):
    pl = pd.read_csv(outdir / "placebo_series.csv").sort_values("pseudo_rel_day").reset_index(drop=True)
    px = pl["pseudo_rel_day"].to_numpy(dtype=float)
    pcoef = pl["coef"].to_numpy(dtype=float)
    pse = pl["se"].to_numpy(dtype=float)
    plo = pcoef - 1.96 * pse
    phi = pcoef + 1.96 * pse

    with open(outdir / "did_results.json", encoding="utf-8") as fh:
        t3 = json.load(fh)
    true_coef = float(t3["metrics"]["att_car_20"])
    true_se = float(t3["metrics"]["att_car_20_se"])
    rob = pd.read_csv(outdir / "robustness.csv")
    r60 = rob[(rob["category"] == "placebo") & (rob["spec"] == "pseudo_T_minus_60")]
    r60_inv = r60[r60["weight_scheme"] == "inv_k"].iloc[0]
    r60_eq = r60[r60["weight_scheme"] == "equal"].iloc[0]

    W, H = 1600, 980
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = load_font(36, bold=True)
    f_sub = load_font(22)
    f_tick = load_font(21)
    f_label = load_font(23, bold=True)
    f_small = load_font(20)
    f_legend = load_font(20)

    d.text((W / 2, 24), "安慰剂检验：伪事件日 T-60（交易日）", font=f_title, fill=COL_TEXT, anchor="ma")
    d.text((W / 2, 74),
           "伪窗口 [-1,+20] 对应真实 τ ∈ [-61,-40]；真实 ATT 为 t3 主结果 CAR[-1,+20]",
           font=f_sub, fill=COL_SUB, anchor="ma")

    # ---------------- 左图：安慰剂事件研究 ----------------
    boxL = (100, 190, 790, H - 200)
    yminL = min(plo.min(), 0.0)
    ymaxL = max(phi.max(), 0.0)
    padL = 0.15 * (ymaxL - yminL if ymaxL > yminL else 1e-3)
    ylimL = (yminL - padL, ymaxL + padL)
    xlimL = (-21, 21)
    xtL = list(range(-20, 21, 5))
    ytL = nice_ticks(ylimL[0], ylimL[1], n=5)
    XL, YL = draw_axes(
        d, boxL, xlimL, ylimL, xtL, ytL,
        lambda v: f"{int(v)}", lambda v: f"{v*100:.1f}%",
        f_tick, f_label, "伪相对日 τ_p（伪事件日 T-60 为 0）", "日均异常收益系数",
    )
    d.text(((boxL[0] + boxL[2]) / 2, 108), "安慰剂事件研究（参考伪 τ=-1，即真实 τ=-61）",
           font=load_font(23, bold=True), fill=COL_TEXT, anchor="ma")
    d.line([(boxL[0], YL(0)), (boxL[2], YL(0))], fill=(150, 150, 150), width=2)
    d.line([(XL(0), boxL[1]), (XL(0), boxL[3])], fill=(170, 170, 170), width=2)
    pre_m = px <= -2
    post_m = px >= 0
    for mask, col in [(pre_m, (150, 175, 215)), (post_m, (225, 160, 150))]:
        pts = [(XL(xi), YL(ci)) for xi, ci in zip(px[mask], pcoef[mask])]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
    for xi, ci, li, hi_ in zip(px, pcoef, plo, phi):
        col = COL_PRE if xi <= -2 else (COL_REF if xi == -1 else COL_POST)
        if xi == -1:
            d.ellipse([XL(xi) - 6, YL(ci) - 6, XL(xi) + 6, YL(ci) + 6], fill=col)
            continue
        errorbar(d, XL(xi), YL(ci), YL(li), YL(hi_), col, cap=4, width=2)
        d.ellipse([XL(xi) - 4, YL(ci) - 4, XL(xi) + 4, YL(ci) + 4], fill=col)
    draw_legend(d, [("伪事件前", COL_PRE, "dot"), ("参考伪 τ=-1", COL_REF, "dot"),
                    ("伪事件后", COL_POST, "dot")],
                boxL[0] + 12, boxL[3] - 32, f_legend)

    # ---------------- 右图：真实 ATT vs 安慰剂 ATT ----------------
    boxR = (920, 190, W - 60, H - 200)
    bars = [
        ("真实 ATT (1/k)", true_coef, true_se, COL_POST),
        ("安慰剂 T-60 (1/k)", float(r60_inv["coef"]), float(r60_inv["se"]), COL_NEAR),
        ("安慰剂 T-60 (equal)", float(r60_eq["coef"]), float(r60_eq["se"]), COL_REF),
    ]
    vals = [b[1] for b in bars]
    cis = [1.96 * b[2] for b in bars]
    yminR = min(v - c for v, c in zip(vals, cis))
    ymaxR = max(v + c for v, c in zip(vals, cis))
    padR = 0.15 * (ymaxR - yminR)
    ylimR = (yminR - padR, max(ymaxR + padR, 0.02))
    ytR = nice_ticks(ylimR[0], ylimR[1], n=6)
    # 自定义坐标轴（类别轴）
    L2, T2, R2, B2 = boxR

    def X2(i):
        return L2 + (i + 0.5) / len(bars) * (R2 - L2)

    def Y2(v):
        return B2 - (v - ylimR[0]) / (ylimR[1] - ylimR[0]) * (B2 - T2)

    for yv in ytR:
        d.line([(L2, Y2(yv)), (R2, Y2(yv))], fill=COL_GRID, width=1)
        d.text((L2 - 12, Y2(yv)), ("0%" if abs(yv) < 1e-12 else f"{yv*100:.0f}%"), font=f_tick, fill=COL_SUB, anchor="rm")
    for xv in [L2, R2]:
        d.line([(xv, T2), (xv, B2)], fill=COL_GRID, width=1)
    d.line([(L2, T2), (L2, B2), (R2, B2)], fill=COL_AXIS, width=2)
    d.line([(L2, Y2(0)), (R2, Y2(0))], fill=(150, 150, 150), width=2)
    d.text((L2, T2 - 42), "ATT / CAR（%）", font=f_label, fill=COL_TEXT, anchor="la")
    d.text(((L2 + R2) / 2, B2 + 58), "估计", font=f_label, fill=COL_TEXT, anchor="ma")
    d.text(((boxR[0] + boxR[2]) / 2, 108), "真实 ATT 与安慰剂 ATT（95% CI）",
           font=load_font(23, bold=True), fill=COL_TEXT, anchor="ma")
    bar_w = 0.42 * (R2 - L2) / len(bars)
    for i, (label, v, se, col) in enumerate(bars):
        xc = X2(i)
        y0 = Y2(0)
        yv = Y2(v)
        d.rectangle([xc - bar_w / 2, min(y0, yv), xc + bar_w / 2, max(y0, yv)], fill=col)
        # 误差棒
        d.line([(xc, Y2(v - 1.96 * se)), (xc, Y2(v + 1.96 * se))], fill=(50, 50, 50), width=2)
        d.line([(xc - 8, Y2(v - 1.96 * se)), (xc + 8, Y2(v - 1.96 * se))], fill=(50, 50, 50), width=2)
        d.line([(xc - 8, Y2(v + 1.96 * se)), (xc + 8, Y2(v + 1.96 * se))], fill=(50, 50, 50), width=2)
        # 数值标签：放在置信区间外侧（负值在下方、正值在上方）
        if v >= 0:
            ytxt = Y2(v + 1.96 * se) - 28
        else:
            ytxt = Y2(v - 1.96 * se) + 8
        d.text((xc, ytxt), f"{v*100:+.2f}%", font=f_small, fill=COL_TEXT, anchor="ma")
        d.text((xc, B2 + 10), label, font=load_font(17), fill=COL_TEXT, anchor="ma")

    d.text((L2, H - 100),
           f"T-60 安慰剂：1/k  {float(r60_inv['coef'])*100:+.2f}%（t={float(r60_inv['t_stat']):.2f}，p={float(r60_inv['p_value']):.3f}）",
           font=f_small, fill=COL_TEXT, anchor="la")
    d.text((L2, H - 70),
           f"equal  {float(r60_eq['coef'])*100:+.2f}%（t={float(r60_eq['t_stat']):.2f}，p={float(r60_eq['p_value']):.3f}）",
           font=f_small, fill=COL_TEXT, anchor="la")
    d.text((100, H - 38),
           "注：T-60 安慰剂在 1/k 与 equal 权重下均不显著（通过检验）；其他前移日（40–50、70–100）部分显著，pre 期并非平坦，"
           "平行趋势仅部分成立（详见 robustness.md）。",
           font=load_font(18), fill=COL_SUB, anchor="la")

    out = FIGDIR / "placebo.png"
    img.save(out, "PNG")
    print(f"[plot] {out}")


def main():
    global FIGDIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="结果目录（results）")
    ap.add_argument("--figdir", type=Path, default=FIGDIR, help="图目录（figures）")
    args = ap.parse_args()
    outdir = args.dir.resolve()
    FIGDIR = args.figdir.resolve()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    plot_parallel(outdir)
    plot_placebo(outdir)


if __name__ == "__main__":
    main()
