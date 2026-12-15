#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t20 图：../figures/exit_st_parallel_trend.png（用 bundled Python + Pillow 运行）。"""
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
FONT_CANDIDATES = [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]


def font(size, bold=False):
    for p in ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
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
    df = pd.read_csv(RESULTS_DIR / "exit_st_event_study_coefs.csv").sort_values("rel_day").reset_index(drop=True)
    m = json.load(open(RESULTS_DIR / "exit_st_results.json", encoding="utf-8"))["metrics"]
    tau = df["rel_day"].to_numpy(float)
    raw = df["ar_mean"].to_numpy() * 100
    raw_se = df["ar_mean_se"].to_numpy() * 100
    coef = df["coef"].to_numpy() * 100
    se = df["se"].to_numpy() * 100
    W, H = 1720, 850
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((W / 2, 28), "ST 摘帽 × 仍 ST 对照（t21 V4，157 事件 1:1）：平行趋势与参考日", font=font(28, True), fill=(20, 30, 50), anchor="ma")
    d.text((W / 2, 68), "左：原始日均异常收益 AR（不相对 τ=-1 归一化）    右：相对 τ=-1 的归一化系数（含参考日 AR 的机械偏移）", font=font(18), fill=(70, 70, 70), anchor="ma")
    xlim = (-62, 62)
    xf = [-60, -40, -20, -10, -1, 0, 20, 40, 60]
    panels = [
        (raw, raw_se, "原始 AR 均值与 95% CI", "日均异常收益 AR（%）", (25, 70, 140), (150, 65, 20),
         f"pre CAR[-60,-11] = {m['pre_car_m60_m11']*100:+.3f}%（t={m['pre_car_m60_m11_t']:.2f}）",
         f"raw AR Wald χ²(50)={m['pre_wald_raw_chi2']:.2f}，p={m['pre_wald_raw_p']:.4f}"),
        (coef, se, "归一化系数与 95% CI", "相对 τ=-1 的系数（%）", (25, 70, 140), (150, 65, 20),
         f"归一化 Wald χ²(50)={m['pre_wald_chi2']:.2f}，p={m['pre_wald_p']:.2e}",
         f"参考日 AR={m['ar_at_reference_day']*100:.3f}%（对照 T-1 均值 {m['control_mean_return_T_minus_1']*100:+.3f}%）"),
    ]
    for panel, (yv, ye, title, ylab, c1, c2, note1, note2) in enumerate(panels):
        x0, x1 = (95, 810) if panel == 0 else (975, 1690)
        box = (x0, 135, x1, 690)
        lo = min(float(np.nanmin(yv - 1.96 * ye)), float(np.nanmin(yv)), 0.0)
        hi = max(float(np.nanmax(yv + 1.96 * ye)), float(np.nanmax(yv)), 0.0)
        pad = (hi - lo) * 0.12
        ylim = (lo - pad, hi + pad)
        yt = ticks(ylim[0], ylim[1], 6)
        step = (yt[1] - yt[0]) if len(yt) > 1 else 1

        def X(v):
            return x0 + (v - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)

        def Y(v):
            return box[3] - (v - ylim[0]) / (ylim[1] - ylim[0]) * (box[3] - box[1])

        for a, b, col in [(-60, -11, (235, 241, 251)), (-10, -2, (255, 246, 229))]:
            d.rectangle([X(a), box[1], X(b), box[3]], fill=col)
        for yv_ in yt:
            if ylim[0] - 1e-9 <= yv_ <= ylim[1] + 1e-9:
                yy = Y(yv_)
                d.line([(x0, yy), (x1, yy)], fill=(228, 232, 238), width=1)
                lab = "0" if abs(yv_) < 1e-12 else (f"{yv_:.0f}" if step >= 1 else f"{yv_:.1f}")
                d.text((x0 - 10, yy), lab, font=font(16), fill=(60, 60, 60), anchor="rm")
        d.rectangle(box, outline=(60, 60, 60), width=1)
        for xv in xf:
            xx = X(xv)
            d.line([(xx, box[3]), (xx, box[3] + 5)], fill=(60, 60, 60), width=1)
            d.text((xx, box[3] + 8), str(xv), font=font(15), fill=(60, 60, 60), anchor="ma")
        d.text((x0, box[1] - 30), ylab, font=font(18), fill=(40, 40, 40), anchor="la")
        d.text(((x0 + x1) / 2, box[3] + 34), "事件时间 τ（交易日，0=摘帽后首个非 ST 可交易日）", font=font(18), fill=(40, 40, 40), anchor="ma")
        d.line([(x0, Y(0)), (x1, Y(0))], fill=(90, 90, 90), width=1)
        for t, y_, e_ in zip(tau, yv, ye):
            if not np.isfinite(y_):
                continue
            d.line([(X(t), Y(y_ - 1.96 * e_)), (X(t), Y(y_ + 1.96 * e_))], fill=(150, 160, 175), width=1)
        pts = [(X(t), Y(y_)) for t, y_ in zip(tau, yv) if np.isfinite(y_)]
        d.line(pts, fill=c1 if panel == 0 else c2, width=2)
        d.text((x0 + 12, box[1] + 10), title, font=font(21, True), fill=(20, 30, 50))
        d.text((x0 + 12, box[3] - 58), note1, font=font(17), fill=(45, 45, 45))
        d.text((x0 + 12, box[3] - 32), note2, font=font(17), fill=(45, 45, 45))
        d.line([(x1 - 160, box[1] + 20), (x1 - 115, box[1] + 20)], fill=c1 if panel == 0 else c2, width=2)
        d.text((x1 - 108, box[1] + 20), "均值", font=font(15), fill=(50, 50, 50), anchor="lm")
        d.rectangle([x1 - 168, box[1] + 36, x1 - 150, box[1] + 50], fill=(235, 241, 251))
        d.text((x1 - 145, box[1] + 43), "pre [-60,-11]", font=font(14), fill=(50, 50, 50), anchor="lm")
        d.rectangle([x1 - 168, box[1] + 54, x1 - 150, box[1] + 68], fill=(255, 246, 229))
        d.text((x1 - 145, box[1] + 61), "near [-10,-2]", font=font(14), fill=(50, 50, 50), anchor="lm")
        if panel == 0:
            yref = raw[int(np.where(tau == -1)[0][0])]
            d.ellipse([X(-1) - 4, Y(yref) - 4, X(-1) + 4, Y(yref) + 4], fill=(190, 30, 30))
            d.text((X(-1) + 12, Y(yref) - 14), f"T-1 参考日 AR={yref:.2f}%", font=font(15), fill=(160, 30, 30), anchor="la")
        else:
            d.ellipse([X(-1) - 4, Y(0) - 4, X(-1) + 4, Y(0) + 4], fill=(190, 30, 30))
    d.text((W / 2, 790), f"注：仍 ST 对照=事件日及 [T,T+20] 21 行均 is_st=true；t21 V4（1:1，after max|SMD|={m['max_abs_smd_after']:.3f}）。T-1 停牌 {m['n_events_t_minus_1_suspended']}/{m['n_events']}，参考日 AR={m['ar_at_reference_day']*100:.3f}%。",
           font=font(16), fill=(80, 80, 80), anchor="ma")
    d.text((W / 2, 818), "来源：exit_st_event_study_coefs.csv（spec=ar_inv_k，did_estimate 核心）、exit_st_results.json；样本 157 事件/157 对照/151 treated symbols。",
           font=font(15), fill=(100, 100, 100), anchor="ma")
    img.save(OUT / "exit_st_parallel_trend.png")
    print("[plot] ../figures/exit_st_parallel_trend.png")


if __name__ == "__main__":
    main()
