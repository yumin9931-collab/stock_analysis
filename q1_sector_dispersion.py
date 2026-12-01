import glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 1. 데이터 로드 및 표준화
files = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet")))
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
df.columns = [c.lower() for c in df.columns]

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str)
df["sec"] = df["sector"].astype(str).str.strip()
df.loc[df["sec"].isin(["", "nan", "None", "미분류"]), "sec"] = np.nan
df["close"] = pd.to_numeric(df["close"], errors="coerce")
df["mcap"] = pd.to_numeric(df["mktcap_100mn"], errors="coerce") if "mktcap_100mn" in df.columns else np.nan

df = df.dropna(subset=["date", "code", "sec", "close"])
df = df[df["close"] > 0].sort_values(["code", "date"]).reset_index(drop=True)

# 2. 종목별 일별 수익률 및 전일 시가총액 가중치
df["ret"] = df.groupby("code")["close"].pct_change()
df["prev_mcap"] = df.groupby("code")["mcap"].shift(1)
df_ret = df.dropna(subset=["ret"])
df_ret = df_ret[df_ret["ret"].abs() < 0.35]

def sec_row(g):
    w = g["prev_mcap"]
    ok = w.notna() & (w > 0)
    return pd.Series({
        "n_stocks": len(g),
        "ret_ew": g["ret"].mean(),
        "ret_vw": np.average(g.loc[ok, "ret"], weights=w.loc[ok]) if ok.any() else np.nan,
    })

sec_daily = df_ret.groupby(["date", "sec"], as_index=False).apply(sec_row, include_groups=False)
sec_daily = sec_daily[sec_daily["n_stocks"] >= 3].sort_values(["sec", "date"]).reset_index(drop=True)

# 3. 업종별 누적 수익률(동일가중 / 시가총액가중)
sec_cum = (
    sec_daily.groupby("sec", as_index=False)
    .apply(
        lambda g: pd.Series({
            "days": len(g),
            "avg_stocks": round(g["n_stocks"].mean(), 1),
            "cum_ret_ew": np.prod(1.0 + g["ret_ew"].to_numpy()) - 1.0,
            "cum_ret_vw": np.prod(1.0 + g["ret_vw"].dropna().to_numpy()) - 1.0 if g["ret_vw"].notna().any() else np.nan,
        }),
        include_groups=False,
    )
    .sort_values("cum_ret_ew", ascending=False)
    .reset_index(drop=True)
)

print("\n=== [1] 상위 10 / 하위 10 ===")
print(sec_cum.head(10).to_string(index=False))
print(sec_cum.tail(10).to_string(index=False))

# 4. 업종 간 일별 산포(CSD SD) 및 누적 경로 산포(CUM SD)
sec_daily["cum_path_ew"] = sec_daily.groupby("sec")["ret_ew"].transform(lambda s: (1.0 + s).cumprod() - 1.0)
disp = pd.merge(
    sec_daily.groupby("date", as_index=False).agg(csd_sd=("ret_ew", lambda s: np.std(s, ddof=1))),
    sec_daily.groupby("date", as_index=False).agg(cum_sd=("cum_path_ew", lambda s: np.std(s, ddof=1))),
    on="date",
).sort_values("date").reset_index(drop=True)
disp["csd_20d"] = disp["csd_sd"].rolling(20).mean()

mid = len(disp) // 2
print("\n=== [2] 분산 변화 ===")
print(f"일별 SD 전반/후반: {disp['csd_sd'].iloc[:mid].mean()*100:.4f}% -> {disp['csd_sd'].iloc[mid:].mean()*100:.4f}%")
print(f"누적 SD 초기30/말기30: {disp['cum_sd'].head(30).mean()*100:.2f}% -> {disp['cum_sd'].tail(30).mean()*100:.2f}%")

# 5. 누적 수익률 분산 기여도 상위 10개 업종
mean_c = sec_cum["cum_ret_ew"].mean()
tot_sq = ((sec_cum["cum_ret_ew"] - mean_c) ** 2).sum()
contrib = sec_cum.assign(
    var_share=((sec_cum["cum_ret_ew"] - mean_c) ** 2) / tot_sq,
    dir=np.where(sec_cum["cum_ret_ew"] >= mean_c, "상방", "하방"),
).sort_values("var_share", ascending=False).reset_index(drop=True)
contrib["cum_share"] = contrib["var_share"].cumsum()

print("\n=== [3] 기여도 상위 10 ===")
print(contrib[["sec", "avg_stocks", "cum_ret_ew", "var_share", "cum_share", "dir"]].head(10).to_string(index=False))

# 6. 그래프 저장
kr_fonts = [
    f.name for f in font_manager.fontManager.ttflist
    if any(k in f.name for k in ["Nanum", "Malgun", "Noto Sans CJK", "AppleGothic"])
]
if kr_fonts:
    plt.rcParams["font.family"] = kr_fonts[0]
    t1, xl1 = "업종별 누적 수익률 상위/하위 10", "누적 수익률 (%)"
    t2, yl2 = "업종 간 일별 수익률 산포(CSD SD) 추이", "일별 표준편차 (%)"
    t3, yl3 = "업종 간 누적 경로 산포(CUM SD) 추이", "누적 수익률 표준편차 (%)"
else:
    t1, xl1 = "Top / Bottom 10 Sectors by Cumulative Return", "Cumulative Return (%)"
    t2, yl2 = "Cross-Sectional Daily Return Dispersion (CSD SD)", "Daily SD (%)"
    t3, yl3 = "Cross-Sectional Cumulative Path Dispersion (CUM SD)", "Cumulative SD (%)"

plt.rcParams["axes.unicode_minus"] = False

top_bot = pd.concat([sec_cum.head(10), sec_cum.tail(10)]).drop_duplicates("sec").sort_values("cum_ret_ew")
plt.figure(figsize=(9, 6))
plt.barh(top_bot["sec"], top_bot["cum_ret_ew"] * 100)
plt.xlabel(xl1)
plt.title(t1)
plt.tight_layout()
plt.savefig(os.path.expanduser("~/py_p1_cum_ret.png"), dpi=150)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(disp["date"], disp["csd_sd"] * 100, color="lightgray")
plt.plot(disp["date"], disp["csd_20d"] * 100, color="#1f77b4")
plt.ylabel(yl2)
plt.title(t2)
plt.tight_layout()
plt.savefig(os.path.expanduser("~/py_p2_daily_csd.png"), dpi=150)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(disp["date"], disp["cum_sd"] * 100, color="#2ca02c")
plt.ylabel(yl3)
plt.title(t3)
plt.tight_layout()
plt.savefig(os.path.expanduser("~/py_p3_cum_csd.png"), dpi=150)
plt.close()

print("\n완료: ~/py_p1_cum_ret.png, ~/py_p2_daily_csd.png, ~/py_p3_cum_csd.png 저장됨")
