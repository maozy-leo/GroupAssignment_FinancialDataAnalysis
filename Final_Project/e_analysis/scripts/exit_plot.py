#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t16 图形：exit_parallel_trend.png 与 exit_compare_enter_exit.png。
用 bundled Python（含 Pillow）运行：
  <bundled python> e_analysis/scripts/exit_plot.py
读取 exit_event_study_coefs.csv、exit_results.json、exit_compare_enter_exit.csv。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent
RESULTS_DIR = E_ROOT / "results"
OUT = E_ROOT / "figures"
OUT.mkdir(exist_ok=True)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def font(size, bold=False):
    cands = ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + FONT_CANDIDATES
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw = span / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= n + 2:
            break
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks


def fmt_tick(v, step):
    if abs(v) < 1e-12:
        return "0"
    if step >= 1:
        return f"{v:.0f}"
    if step >= 0.1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def draw_axes(d, box, xlim, ylim, xf, yf, y_ticks=None, y_label="", x_label=""):
    x0, y0, x1, y1 = box

    def X(v):
        return x0 + (v - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)

    def Y(v):
        return y1 - (v - ylim[0]) / (ylim[1] - ylim[0]) * (y1 - y0)

    # grid/y ticks
    if y_ticks is None:
        y_ticks = nice_ticks(ylim[0], ylim[1], 6)
    stepy = (y_ticks[1] - y_ticks[0]) if len(y_ticks) > 1 else 1.0
    for yv in y_ticks:
        if not (ylim[0] - 1e-9 <= yv <= ylim[1] + 1e-9):
            continue
        yy = Y(yv)
        d.line([(x0, yy), (x1, yy)], fill=(228, 232, 238), width=1)
        d.text((x0 - 10, yy), fmt_tick(yv, stepy), font=font(17), fill=(60, 60, 60), anchor="rm")
    d.rectangle([x0, y0, x1, y1], outline=(60, 60, 60), width=1)
    # x ticks
    for xv in xf:
        xx = X(xv)
        d.line([(xx, y1), (xx, y1 + 5)], fill=(60, 60, 60), width=1)
        d.text((xx, y1 + 8), str(xv), font=font(15), fill=(60, 60, 60), anchor="ma")
    if x_label:
        d.text(((x0 + x1) / 2, y1 + 34), x_label, font=font(18), fill=(40, 40, 40), anchor="ma")
    if y_label:
        d.text((x0, y0 - 30), y_label, font=font(18), fill=(40, 40, 40), anchor="la")
    return X, Y


def filled(d, X, Y, xs, y_lo, y_hi, color):
    pts = [(X(x), Y(y)) for x, y in zip(xs, y_hi)] + [(X(x), Y(y)) for x, y in zip(xs[::-1], y_lo[::-1])]
    d.polygon(pts, fill=color)


def plot_parallel():
    es = pd.read_csv(RESULTS_DIR / "exit_event_study_coefs.csv")
    o = json.load(open(RESULTS_DIR / "exit_results.json", encoding="utf-8"))
    m = o["metrics"]
    df = es[es["spec"] == "ar_inv_k"].sort_values("rel_day").reset_index(drop=True)
    tau = df["rel_day"].to_numpy(float)
    raw = df["ar_mean"].to_numpy() * 100
    raw_se = df["ar_mean_se"].to_numpy() * 100
    coef = df["coef"].to_numpy() * 100
    se = df["se"].to_numpy() * 100

    W, H = 1720, 850
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((W / 2, 28), "ST 摘帽事件研究：平行趋势与参考日（匹配样本，N=229 事件）", font=font(30, True), fill=(20, 30, 50), anchor="ma")
    d.text((W / 2, 70), "左：原始日均异常收益 AR（不相对 τ=-1 归一化，不受参考日偏移）    右：相对 τ=-1 的归一化系数（含参考日 AR 的机械偏移）",
           font=font(19), fill=(70, 70, 70), anchor="ma")

    xlim = (-62, 62)
    xf = [-60, -40, -20, -10, -1, 0, 20, 40, 60]
    for panel, (yvals, yerr, ylabel, title, note1, note2) in enumerate([
        (raw, raw_se, "日均异常收益 AR（%）", "原始 AR 均值与 95% CI", "pre CAR[-60,-11] = %+.3f%%（t=%.2f）" % (m["pre_car_m60_m11"] * 100, m["pre_car_m60_m11_t"]),
         "raw-level Wald χ²(50)=%.2f，p=%.4f" % (m["pre_wald_raw_chi2"], m["pre_wald_raw_p"])),
        (coef, se, "相对 τ=-1 的系数（%）", "归一化系数与 95% CI", "归一化 Wald χ²(50)=%.2f，p=%.2e" % (m["pre_wald_chi2"], m["pre_wald_p"]),
         "T-1 参考日 AR=%.3f%%（treated 停牌收益 0）" % (m["ar_at_reference_day"] * 100)),
    ]):
        x0 = 95 if panel == 0 else 975
        x1 = 810 if panel == 0 else 1690
        box = (x0, 135, x1, 690)
        lo = min(np.nanmin(yvals - 1.96 * yerr), np.nanmin(yvals), 0.0)
        hi = max(np.nanmax(yvals + 1.96 * yerr), np.nanmax(yvals), 0.0)
        pad = (hi - lo) * 0.12
        ylim = (lo - pad, hi + pad)
        X, Y = draw_axes(d, box, xlim, ylim, xf, None, x_label="事件时间 τ（交易日，0=摘帽后首个非 ST 可交易日）", y_label=ylabel)
        # shade pre & near
        for a, b, col in [(-60, -11, (235, 241, 251)), (-10, -2, (255, 246, 229))]:
            d.rectangle([X(a), box[1], X(b), box[3]], fill=col)
        d.line([(X(0), box[1]), (X(0), box[3])], fill=(180, 180, 180), width=1)
        # error bars & line
        for t, y, e in zip(tau, yvals, yerr):
            if not np.isfinite(y):
                continue
            d.line([(X(t), Y(y - 1.96 * e)), (X(t), Y(y + 1.96 * e))], fill=(150, 160, 175), width=1)
        pts = [(X(t), Y(y)) for t, y in zip(tau, yvals) if np.isfinite(y)]
        d.line(pts, fill=(25, 70, 140) if panel == 0 else (150, 65, 20), width=2)
        # zero line
        d.line([(box[0], Y(0)), (box[2], Y(0))], fill=(90, 90, 90), width=1)
        # reference day marker / labels
        if panel == 0:
            yref = raw[tau == -1][0]
            d.ellipse([X(-1) - 4, Y(yref) - 4, X(-1) + 4, Y(yref) + 4], fill=(190, 30, 30))
            d.text((X(-1) + 12, Y(yref) - 14), "T-1 参考日 AR=%.2f%%" % yref, font=font(15), fill=(160, 30, 30), anchor="la")
        else:
            d.ellipse([X(-1) - 4, Y(0) - 4, X(-1) + 4, Y(0) + 4], fill=(190, 30, 30))
        d.text((box[0] + 12, box[1] + 10), title, font=font(21, True), fill=(20, 30, 50))
        d.text((box[0] + 12, box[3] - 58), note1, font=font(17), fill=(45, 45, 45))
        d.text((box[0] + 12, box[3] - 32), note2, font=font(17), fill=(45, 45, 45))
        # legend
        d.line([(box[2] - 160, box[1] + 20), (box[2] - 115, box[1] + 20)], fill=(25, 70, 140) if panel == 0 else (150, 65, 20), width=2)
        d.text((box[2] - 108, box[1] + 20), "均值", font=font(15), fill=(50, 50, 50), anchor="lm")
        d.rectangle([box[2] - 168, box[1] + 36, box[2] - 150, box[1] + 50], fill=(235, 241, 251))
        d.text((box[2] - 145, box[1] + 43), "pre [-60,-11]", font=font(14), fill=(50, 50, 50), anchor="lm")
        d.rectangle([box[2] - 168, box[1] + 54, box[2] - 150, box[1] + 68], fill=(255, 246, 229))
        d.text((box[2] - 145, box[1] + 61), "near [-10,-2]", font=font(14), fill=(50, 50, 50), anchor="lm")
    d.text((W / 2, 790), "注：T-1 全部停牌，treated 收益按 0；参考日 AR = − 对照加权均值（+1.016%）→ −1.016%。50 个 pre 归一化系数全部 p<0.05 主要由该偏移驱动。",
           font=font(16), fill=(80, 80, 80), anchor="ma")
    d.text((W / 2, 818), "来源：exit_event_study_coefs.csv（spec=ar_inv_k，参考 did_estimate 核心）、exit_results.json；N=229 events / 586 controls / 224 treated symbols。",
           font=font(15), fill=(100, 100, 100), anchor="ma")
    img.save(OUT / "exit_parallel_trend.png")
    print("[plot] ../figures/exit_parallel_trend.png")


def plot_compare():
    c = pd.read_csv(RESULTS_DIR / "exit_compare_enter_exit.csv").set_index("metric")
    def v(metric):
        return float(c.loc[metric, "enter_value"]), float(c.loc[metric, "exit_value"])
    att_e, att_x = v("att_car_m1_p20")
    att_se_e, att_se_x = v("att_car_m1_p20_se")
    att_p_e, att_p_x = v("p_value")
    did_e, did_x = v("did_coef")
    did_se_e, did_se_x = v("did_se")
    did_p_e, did_p_x = v("did_p")
    W, H = 1460, 720
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((W / 2, 26), "戴帽 vs 摘帽：匹配样本 ATT 与双向 FE DID 对比", font=font(30, True), fill=(20, 30, 50), anchor="ma")
    d.text((W / 2, 68), "同一 did_estimate 核心、window=[-1,+20]、weighting=inv_k、按 treated symbol 聚类 CR1；样本不同（戴帽 355/923 vs 摘帽 229/586）",
           font=font(18), fill=(70, 70, 70), anchor="ma")
    panels = [
        ("匹配超额收益 ATT（CAR[-1,+20]，%）", att_e * 100, att_x * 100, att_se_e * 100, att_se_x * 100, att_p_e, att_p_x, "ATT（%）"),
        ("双向 FE DID 日均效应（%/日）", did_e * 100, did_x * 100, did_se_e * 100, did_se_x * 100, did_p_e, did_p_x, "日均效应（%/日）"),
    ]
    for i, (title, ve, vx, se_e, se_x, pe, px, ylab) in enumerate(panels):
        x0 = 95 if i == 0 else 800
        x1 = 680 if i == 0 else 1385
        box = (x0, 145, x1, 620)
        vals = [ve, vx]
        errs = [1.96 * se_e, 1.96 * se_x]
        lo = min(ve - 1.96 * se_e, vx - 1.96 * se_x, 0.0)
        hi = max(ve + 1.96 * se_e, vx + 1.96 * se_x, 0.0)
        pad = (hi - lo) * 0.16
        ylim = (lo - pad, hi + pad)
        yticks = nice_ticks(ylim[0], ylim[1], 6)
        # custom bar axes: x categories at 0.28, 0.72
        X = lambda v: x0 + v * (x1 - x0)
        Y = lambda v: box[3] - (v - ylim[0]) / (ylim[1] - ylim[0]) * (box[3] - box[1])
        step = (yticks[1] - yticks[0]) if len(yticks) > 1 else 1.0
        for yv in yticks:
            if ylim[0] - 1e-9 <= yv <= ylim[1] + 1e-9:
                yy = Y(yv)
                d.line([(box[0], yy), (box[2], yy)], fill=(228, 232, 238), width=1)
                d.text((box[0] - 10, yy), fmt_tick(yv, step), font=font(17), fill=(60, 60, 60), anchor="rm")
        d.rectangle(box, outline=(60, 60, 60), width=1)
        d.line([(box[0], Y(0)), (box[2], Y(0))], fill=(90, 90, 90), width=2)
        centers = [0.30, 0.70]
        colors = [(52, 100, 170), (196, 105, 35)]
        labels = ["戴帽（enter）", "摘帽（exit）"]
        for j, (val, err, center, col, lab, pv) in enumerate(zip(vals, errs, centers, colors, labels, [pe, px])):
            xc = X(center)
            bw = 95
            ya, yb = Y(val), Y(0)
            y_top, y_bot = min(ya, yb), max(ya, yb)
            d.rectangle([xc - bw / 2, y_top, xc + bw / 2, y_bot], fill=col, outline=(40, 40, 40))
            # error bar (symmetric on value; cap)
            yl, yh = Y(val - err), Y(val + err)
            d.line([(xc, yl), (xc, yh)], fill=(30, 30, 30), width=2)
            d.line([(xc - 16, yl), (xc + 16, yl)], fill=(30, 30, 30), width=2)
            d.line([(xc - 16, yh), (xc + 16, yh)], fill=(30, 30, 30), width=2)
            ytxt = (yh - 8) if val >= 0 else (yl + 8)
            d.text((xc, ytxt), f"{val:+.3f}%", font=font(20, True), fill=(20, 20, 20), anchor="mb" if val >= 0 else "mt")
            d.text((xc, box[3] + 12), lab, font=font(18), fill=(30, 30, 30), anchor="ma")
            d.text((xc, box[3] + 40), "p=" + (f"{pv:.2e}" if pv < 1e-3 else f"{pv:.3f}"), font=font(15), fill=(90, 90, 90), anchor="ma")
        d.text((box[0] + 10, box[1] + 10), title, font=font(20, True), fill=(20, 30, 50))
        # y label
        d.text((box[0], box[1] - 28), ylab, font=font(18), fill=(40, 40, 40), anchor="la")
        d.text((box[0] + 10, box[3] - 28), "误差条：±1.96×SE", font=font(15), fill=(90, 90, 90))
    d.text((W / 2, 694), "戴帽方向显著为负、摘帽方向为正但 t≈1.98 且对一字涨停/极端复牌事件敏感；量能：戴帽缩量、摘帽放量（详见 E_报告_摘帽.md）。",
           font=font(17), fill=(80, 80, 80), anchor="ma")
    img.save(OUT / "exit_compare_enter_exit.png")
    print("[plot] ../figures/exit_compare_enter_exit.png")


if __name__ == "__main__":
    plot_parallel()
    plot_compare()
