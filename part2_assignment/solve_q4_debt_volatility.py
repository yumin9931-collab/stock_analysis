#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_SECTOR = "IT서비스"
EXCLUDE_PREFERRED = True
PRICE_DIR = Path("/home/s202423331/parquet")
FIN_DIR = Path("/home/s202423331/fin_parquet")
OUT_DIR = Path("/home/s202423331/output_part2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams["axes.unicode_minus"] = False

def corr_p(x, y, rank=False):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(d)
    if n < 3:
        return np.nan, np.nan
    xv = d["x"].rank().to_numpy(float) if rank else d["x"].to_numpy(float)
    yv = d["y"].rank().to_numpy(float) if rank else d["y"].to_numpy(float)
    r = float(np.corrcoef(xv, yv)[0, 1])
    if abs(r) >= 1.0:
        return r, 0.0
    t = r * math.sqrt((n - 2) / (1.0 - r * r))
    df = n - 2
    z = abs(t) * math.sqrt((df - 2 / 3) / (df - 1 / 6)) if df > 2 else abs(t)
    return r, float(min(max(math.erfc(z / math.sqrt(2)), 0.0), 1.0))

def welch_t(s1, s2):
    a = pd.to_numeric(s1, errors="coerce").dropna().to_numpy(float)
    b = pd.to_numeric(s2, errors="coerce").dropna().to_numpy(float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
    se = math.sqrt(v1 / len(a) + v2 / len(b))
    if se == 0:
        return np.nan, np.nan
    t = (np.mean(a) - np.mean(b)) / se
    df = ((v1 / len(a) + v2 / len(b)) ** 2) / (((v1 / len(a)) ** 2) / (len(a) - 1) + ((v2 / len(b)) ** 2) / (len(b) - 1))
    z = abs(t) * math.sqrt((df - 2 / 3) / (df - 1 / 6)) if df > 2 else abs(t)
    return float(t), float(min(max(math.erfc(z / math.sqrt(2)), 0.0), 1.0))

def load_sector_data():
    p_files = sorted(PRICE_DIR.glob("*.parquet"))
    p_cols_all = pd.read_parquet(p_files[0]).columns.tolist()
    pbr_col = next((c for c in p_cols_all if c.lower() == "pbr"), None)
    use_cols = [c for c in ["date", "code", "name", "sector", "close", "mktcap_100mn"] if c in p_cols_all] + ([pbr_col] if pbr_col else [])
    px = pd.concat([pd.read_parquet(f, columns=use_cols) for f in p_files], ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    px["code"] = px["code"].astype(str).str.strip()
    px["close"] = pd.to_numeric(px["close"], errors="coerce")
    if "mktcap_100mn" in px.columns:
        px["mktcap_100mn"] = pd.to_numeric(px["mktcap_100mn"], errors="coerce")
    if pbr_col:
        px["pbr_price"] = pd.to_numeric(px[pbr_col], errors="coerce")
    px = px.dropna(subset=["close"]).query("close > 0").sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    mmdd = px["date"].dt.month * 100 + px["date"].dt.day
    px = px[~((px["close"] >= 1010000) & (px["close"] <= 12312359) & ((px["close"] // 10000) == mmdd))].copy()
    px["ret"] = px.groupby("code")["close"].pct_change()
    px = px[px["ret"].abs().fillna(0) <= 0.35].sort_values(["code", "date"]).reset_index(drop=True)
    px["ret"] = px.groupby("code")["close"].pct_change()
    px.loc[px["ret"].abs() > 0.35, "ret"] = np.nan

    mkt_src = px.dropna(subset=["ret"]).copy()
    mkt_src["w"] = mkt_src["mktcap_100mn"].fillna(0).clip(lower=0) if "mktcap_100mn" in mkt_src.columns else 1.0
    mkt = mkt_src.groupby("date", as_index=False).apply(lambda g: pd.Series({"mkt_ret_vw": np.average(g["ret"], weights=g["w"]) if g["w"].sum() > 0 else g["ret"].mean()}), include_groups=False).sort_values("date")
    mkt["regime"] = np.where(mkt["mkt_ret_vw"] <= mkt["mkt_ret_vw"].quantile(0.05), "Crash", "Normal")

    sec_ret = px.dropna(subset=["sector", "ret"]).groupby(["sector", "date"], as_index=False).agg(sec_ret=("ret", "mean"))
    px = px.merge(sec_ret, on=["sector", "date"], how="left").merge(mkt, on="date", how="left")
    px["abn_ret"] = px["ret"] - px["sec_ret"]

    sec_px = px[px["sector"] == TARGET_SECTOR].copy()
    if EXCLUDE_PREFERRED:
        sec_px = sec_px[sec_px["code"].str.endswith("0")].copy()
    sec_px = sec_px.sort_values(["code", "date"]).reset_index(drop=True)
    sec_px["t_idx"] = sec_px.groupby("code").cumcount()

    codes = set(sec_px["code"].unique())
    fin = pd.concat([pd.read_parquet(f, columns=["date", "code", "name", "period", "metric", "value"]) for f in sorted(FIN_DIR.glob("*.parquet"))], ignore_index=True)
    fin["code"] = fin["code"].astype(str).str.strip()
    fin = fin[fin["code"].isin(codes)].copy()
    fin["date"] = pd.to_datetime(fin["date"])
    fin["m"] = fin["metric"].astype(str).str.strip()
    fin["v"] = pd.to_numeric(fin["value"], errors="coerce")
    best_p = fin.assign(_r=fin["period"].map({"IFRS연결": 0, "IFRS별도": 1}).fillna(9)).sort_values(["code", "_r"]).drop_duplicates("code")[["code", "period"]]
    fin = fin.merge(best_p, on=["code", "period"], how="inner")
    fin["slot"] = fin.groupby(["code", "m", "date"]).cumcount()
    fin["n_slot"] = fin.groupby(["code", "m", "date"])["slot"].transform("count")
    return sec_px, fin

if __name__ == "__main__":
    sec_px, fin = load_sector_data()
    debt = fin[(fin["m"] == "부채비율") & (fin["v"] > 0) & (fin["v"] <= 2000) & (fin["slot"] <= 8)].groupby(["code", "name"], as_index=False).agg(debt_mean=("v", "mean"))
    rows = []
    for c_id, g in sec_px.groupby("code"):
        r = g.sort_values("date")["ret"].dropna()
        if len(r) < 60:
            continue
        gc = g[g["regime"] == "Crash"]["ret"].dropna()
        gn = g[g["regime"] == "Normal"]["ret"].dropna()
        cum = (1.0 + r).cumprod()
        rows.append({
            "code": c_id,
            "ann_vol": float(r.std(ddof=1)) * math.sqrt(252) * 100,
            "mdd": float((cum / cum.cummax() - 1.0).min()) * 100,
            "vol_norm": float(gn.std(ddof=1)) * math.sqrt(252) * 100 if len(gn) >= 20 else np.nan,
            "vol_crash": float(gc.std(ddof=1)) * math.sqrt(252) * 100 if len(gc) >= 5 else np.nan,
            "crash_ret": float(gc.mean()) * 100 if len(gc) >= 5 else np.nan,
        })
    df = debt.merge(pd.DataFrame(rows), on="code").sort_values("debt_mean", ascending=False)
    r_p, p_p = corr_p(df["debt_mean"], df["ann_vol"])
    r_s, p_s = corr_p(df["debt_mean"], df["ann_vol"], rank=True)
    print(f"=== [Q4] {TARGET_SECTOR} 부채비율과 수익률 변동성 (n={len(df)}) ===")
    print(f"상관관계: Pearson r={r_p:.3f} (p={p_p:.4f}) | Spearman rho={r_s:.3f} (p={p_s:.4f})")

    med_d = df["debt_mean"].median()
    df["grp"] = np.where(df["debt_mean"] >= med_d, f"High Debt (>= {med_d:.1f}%)", f"Low Debt (< {med_d:.1f}%)")
    print("\n[고부채 vs 저부채: 보통 구간 vs 시장 급락 구간(하위 5%) 비교]")
    print(df.groupby("grp", as_index=False).agg(n=("code", "count"), debt=("debt_mean", "mean"), ann_vol=("ann_vol", "mean"), vol_norm=("vol_norm", "mean"), vol_crash=("vol_crash", "mean"), crash_ret=("crash_ret", "mean"), mdd=("mdd", "mean")).round(2).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    axes[0].scatter(df["debt_mean"], df["ann_vol"], alpha=0.75, color="#d62728")
    axes[0].set_title(f"Debt Ratio vs Volatility (rho={r_s:.2f}, p={p_s:.3f})")
    axes[0].set_xlabel("Debt Ratio (%)"); axes[0].set_ylabel("Annualized Volatility (%)"); axes[0].grid(True, alpha=0.3)
    g_ord = [f"High Debt (>= {med_d:.1f}%)", f"Low Debt (< {med_d:.1f}%)"]
    x = np.arange(2); w = 0.34
    axes[1].bar(x - w/2, [df[df["grp"] == g]["vol_norm"].mean() for g in g_ord], w, label="Normal Regime")
    axes[1].bar(x + w/2, [df[df["grp"] == g]["vol_crash"].mean() for g in g_ord], w, label="Crash Regime (Worst 5%)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(["High Debt", "Low Debt"]); axes[1].set_title("Normal vs Crash Volatility"); axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend()
    plt.tight_layout(); plt.savefig(OUT_DIR / "q4_debt_vol.png", dpi=200)
