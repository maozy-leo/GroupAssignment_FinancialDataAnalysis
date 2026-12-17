#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t32 图：figures/extra_att_windows.png、figures/extra_event_study.png（Pillow）。"""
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
FIGURES_DIR = E_ROOT / "figures"
GROUPS = ["suspend_resume", "limit_up", "limit_down", "extreme_move_pos", "extreme_move_neg"]
LABELS = {"suspend_resume": "停牌复牌", "limit_up": "涨停", "limit_down": "跌停",
          "extreme_move_pos": "极端上涨", "extreme_move_neg": "极端下跌"}
FONT_CANDIDATES = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]
COLORS = [(48, 112, 188), (214, 93, 55), (85, 150, 95), (147, 91, 173), (182, 143, 45)]


def font(size, bold=False):
    for p in ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def ticks(lo, hi, n=6):
    if hi <= lo:
        hi = lo + 1
    span = hi - lo
    raw = span / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= n + 2:
            break
    start = math.floor(lo / step) * step
    out = []
    v = start
    while v <= hi + step * 0.5:
        out.append(round(v, 10))
        v += step
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    o = json.load(open(RESULTS_DIR / "extra_results.json", encoding="utf-8"))
    m = o["metrics"]
    FIGURES_DIR.mkdir(exist_ok=True)

    # ---------------- Figure 1: ATT bars (three windows) ----------------
    W, H = 1720, 900
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((W / 2, 28), "补充事件研究：事件窗 ATT（inv_k，按 treated symbol 聚类）", font=font(30, True), fill=(20, 30, 50), anchor="ma")
    d.text((W / 2, 70), "柱：ATT；误差线：±1.96×SE。涨跌停 T 日收益/极端事件 T 日收益受价格限制与事件定义影响，仅为描述性关联。", font=font(18), fill=(75, 75, 75), anchor="ma")
    x0, x1, y0, y1 = 120, 1660, 160, 730
    vals = []
    for g in GROUPS:
        for k in ["att_car_0_p5", "att_car_0_p20", "att_car_1_p20"]:
            vals.append((m[g][k], m[g][k + "_se"]))
    ymin = min(v - 1.96 * s for v, s in vals)
    ymax = max(v + 1.96 * s for v, s in vals)
    pad = (ymax - ymin) * 0.12
    yl, yh = ymin - pad, ymax + pad
    yt = ticks(yl, yh, 7)

    def X(v):
        return x0 + (v - yl) / (yh - yl) * (x1 - x0)

    def Y(v):
        return y1 - (v - yl) / (yh - yl) * (y1 - y0)

    for yv in yt:
        if yl - 1e-9 <= yv <= yh + 1e-9:
            yy = Y(yv)
            d.line([(x0, yy), (x1, yy)], fill=(230, 234, 240), width=1)
            d.text((x0 - 10, yy), f"{yv*100:+.2f}%", font=font(16), fill=(60, 60, 60), anchor="rm")
    d.rectangle([x0, y0, x1, y1], outline=(60, 60, 60), width=1)
    d.line([(x0, Y(0)), (x1, Y(0))], fill=(80, 80, 80), width=2)
    group_w = (x1 - x0) / len(GROUPS)
    win_specs = [("att_car_0_p5", "ATT[0,+5]"), ("att_car_0_p20", "ATT[0,+20]"), ("att_car_1_p20", "ATT[1,+20]")]
    bar_colors = [(48, 112, 188), (214, 93, 55), (120, 130, 145)]
    bw = group_w * 0.22
    for gi, g in enumerate(GROUPS):
        cx = x0 + group_w * (gi + 0.5)
        for wi, (k, lab) in enumerate(win_specs):
            v = m[g][k]
            s = m[g][k + "_se"]
            xx = cx + (wi - 1) * bw
            yv = Y(v)
            yzero = Y(0)
            top, bot = (yv, yzero) if yv <= yzero else (yzero, yv)
            d.rectangle([xx - bw * 0.42, top, xx + bw * 0.42, bot], fill=bar_colors[wi])
            d.line([(xx, Y(v - 1.96 * s)), (xx, Y(v + 1.96 * s))], fill=(50, 50, 50), width=2)
            d.line([(xx - 6, Y(v - 1.96 * s)), (xx + 6, Y(v - 1.96 * s))], fill=(50, 50, 50), width=2)
            d.line([(xx - 6, Y(v + 1.96 * s)), (xx + 6, Y(v + 1.96 * s))], fill=(50, 50, 50), width=2)
        d.text((cx, y1 + 14), f"{LABELS[g]}\n({g})", font=font(17), fill=(40, 40, 40), anchor="ma")
    d.text((x0, y0 - 30), "ATT（%）", font=font(18), fill=(40, 40, 40), anchor="la")
    # legend
    lx, ly = x0 + 10, y0 + 12
    for wi, (k, lab) in enumerate(win_specs):
        d.rectangle([lx, ly + wi * 26, lx + 22, ly + wi * 26 + 14], fill=bar_colors[wi])
        d.text((lx + 30, ly + wi * 26 + 7), lab, font=font(16), fill=(40, 40, 40), anchor="lm")
    d.text((W / 2, H - 52), "注：ATT=事件层 treated−同事件日匹配对照 1/k 均值；inv_k；按 treated symbol 聚类 CR1。极端的 ATT[0,+5]/[0,+20] 含 T 日 >=15% 的机械跳变；涨跌停含 T 日价格截断。",
           font=font(16), fill=(80, 80, 80), anchor="ma")
    d.text((W / 2, H - 24), "来源：results/extra_results.json、extra_table.csv；t31 匹配样本；t32 extra_plot.py。", font=font(15), fill=(100, 100, 100), anchor="ma")
    img.save(FIGURES_DIR / "extra_att_windows.png")
    print("[plot] ../figures/extra_att_windows.png")

    # ---------------- Figure 2: raw event-study AR around T ([-10,+10]) ----------------
    es = pd.read_csv(RESULTS_DIR / "extra_event_study_coefs.csv")
    W, H = 1600, 880
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((W / 2, 26), "补充事件研究：事件窗口逐日原始 AR 均值（[-10,+10]）", font=font(30, True), fill=(20, 30, 50), anchor="ma")
    d.text((W / 2, 68), "AR=treated 日收益−同事件日匹配对照 1/k 均值；未相对 τ=-1 归一化。涨跌停 T 日被限价截断；停牌复牌 T-1/T-2 停牌收益记 0。", font=font(17), fill=(75, 75, 75), anchor="ma")
    x0, x1, y0, y1 = 110, 1540, 160, 720
    lam = -10
    hi = 10
    sub = es[(es["rel_day"] >= lam) & (es["rel_day"] <= hi)]
    ymin = float(sub["ar_mean"].min() * 100) - 0.5
    ymax = float(sub["ar_mean"].max() * 100) + 0.5
    yt = ticks(ymin, ymax, 7)

    def X(v):
        return x0 + (v - lam) / (hi - lam) * (x1 - x0)

    def Y(v):
        return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)

    for yv in yt:
        if ymin - 1e-9 <= yv <= ymax + 1e-9:
            yy = Y(yv)
            d.line([(x0, yy), (x1, yy)], fill=(230, 234, 240), width=1)
            d.text((x0 - 10, yy), f"{yv:+.1f}%", font=font(16), fill=(60, 60, 60), anchor="rm")
    d.rectangle([x0, y0, x1, y1], outline=(60, 60, 60), width=1)
    d.line([(x0, Y(0)), (x1, Y(0))], fill=(80, 80, 80), width=2)
    d.line([(X(0), y0), (X(0), y1)], fill=(150, 150, 150), width=1)
    for v in range(lam, hi + 1, 2):
        d.line([(X(v), y1), (X(v), y1 + 5)], fill=(60, 60, 60), width=1)
        d.text((X(v), y1 + 8), str(v), font=font(15), fill=(60, 60, 60), anchor="ma")
    d.text(((x0 + x1) / 2, y1 + 34), "事件时间 τ（交易日，0=事件日 T）", font=font(19), fill=(40, 40, 40), anchor="ma")
    d.text((x0, y0 - 28), "原始 AR 均值（%）", font=font(18), fill=(40, 40, 40), anchor="la")
    for gi, g in enumerate(GROUPS):
        s = sub[sub["group"] == g].sort_values("rel_day")
        pts = [(X(t), Y(v * 100)) for t, v in zip(s["rel_day"], s["ar_mean"]) if np.isfinite(v)]
        d.line(pts, fill=COLORS[gi], width=3)
        d.ellipse([X(0) - 4, Y(float(s.loc[s.rel_day == 0, "ar_mean"].iloc[0]) * 100) - 4,
                   X(0) + 4, Y(float(s.loc[s.rel_day == 0, "ar_mean"].iloc[0]) * 100) + 4], fill=COLORS[gi])
    lx, ly = x0 + 12, y0 + 12
    for gi, g in enumerate(GROUPS):
        d.line([(lx, ly + gi * 28), (lx + 38, ly + gi * 28)], fill=COLORS[gi], width=4)
        d.text((lx + 48, ly + gi * 28), LABELS[g], font=font(17), fill=(40, 40, 40), anchor="lm")
    d.text((W / 2, H - 50), "注：事件日 T 的原始 AR 含涨跌停截断/极端跳变/复牌跳变；事件层 covariate 与参考日 τ=-1 的事件研究系数见 extra_event_study_coefs.csv。",
           font=font(16), fill=(80, 80, 80), anchor="ma")
    d.text((W / 2, H - 22), "来源：results/extra_event_study_coefs.csv（t32 extra_estimate.py）；t31 匹配样本。", font=font(15), fill=(100, 100, 100), anchor="ma")
    img.save(FIGURES_DIR / "extra_event_study.png")
    print("[plot] ../figures/extra_event_study.png")


if __name__ == "__main__":
    main()
