import glob, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)

def spearman_no_scipy(a: pd.Series, b: pd.Series) -> float:
    df_ab = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(df_ab) < 3:
        return np.nan
    return float(df_ab["a"].rank().corr(df_ab["b"].rank(), method="pearson"))

# 한글 폰트 자동 설정
font_candidates = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",
]
for fp in font_candidates:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

def clean_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

price_files = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet")))
fin_files = sorted(glob.glob(os.path.expanduser("~/fin_parquet/*.parquet")))
if not price_files or not fin_files:
    raise FileNotFoundError("parquet 또는 fin_parquet 파일이 없습니다.")
log(f"파일 확인 완료: 주가 {len(price_files)}개, 재무 {len(fin_files)}개")

# 1. 주가 수익률 및 급락일 정의
p_list = []
for f in price_files:
    cols = [c for c in pd.read_parquet(f, columns=None).columns if c.lower().strip() in ("date", "code", "sector", "close")]
    t = pd.read_parquet(f, columns=cols)
    t.columns = [str(c).lower().strip() for c in t.columns]
    p_list.append(t)

p_df = pd.concat(p_list, ignore_index=True)
del p_list
p_df["date"] = pd.to_datetime(p_df["date"], errors="coerce")
p_df["code"] = p_df["code"].astype(str).str.strip().str.zfill(6)
p_df["close"] = clean_num(p_df["close"])
p_df["sector"] = p_df["sector"].astype(str).str.strip() if "sector" in p_df.columns else np.nan
p_df.loc[p_df["sector"].isin(["", "nan", "None", "미분류"]), "sector"] = np.nan

p_df = p_df.dropna(subset=["date", "code", "close", "sector"])
p_df = p_df[p_df["close"] > 0].sort_values(["code", "date"]).reset_index(drop=True)
p_df["ret_1d"] = p_df.groupby("code")["close"].pct_change()
p_df = p_df[p_df["ret_1d"].notna() & (p_df["ret_1d"].abs() < 0.35)].copy()

main_sec = (
    p_df.groupby(["code", "sector"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["sector"]
)

mkt_df = p_df.groupby("date", as_index=False)["ret_1d"].mean().rename(columns={"ret_1d": "mkt_ret"})
q10_thr = float(mkt_df["mkt_ret"].quantile(0.10))
crash_thr = min(q10_thr, -0.015)
crash_dates = set(mkt_df[mkt_df["mkt_ret"] <= crash_thr]["date"])
if len(crash_dates) < 5:
    crash_dates = set(mkt_df[mkt_df["mkt_ret"] <= q10_thr]["date"])
    crash_thr = q10_thr

p_df["is_crash"] = p_df["date"].isin(crash_dates)
log(f"주가/급락구간 정의 완료 (급락일 {len(crash_dates)}일, 기준 <= {crash_thr*100:.2f}%)")

# 2. 부채비율 추출
f_list = []
for f in fin_files:
    t = pd.read_parquet(f)
    t.columns = [str(c).lower().strip() for c in t.columns]
    if "metric" in t.columns:
        m = t["metric"].astype(str).str.strip()
        mask = m.str.contains("부채비율|debt_ratio|debt.to.equity|de_ratio", case=False, na=False)
        t = t[mask]
    if len(t) > 0:
        f_list.append(t)

if not f_list:
    raise ValueError("부채비율 metric을 찾지 못했습니다.")

f_df = pd.concat(f_list, ignore_index=True)
del f_list
f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce") if "date" in f_df.columns else pd.NaT
f_df["val_num"] = clean_num(f_df["value"])
f_sub = f_df.dropna(subset=["code", "val_num"]).sort_values(["code", "f_date"]).copy()
f_sub["debt_clip"] = f_sub["val_num"].clip(-200.0, 2000.0)
debt_series = f_sub.groupby("code")["debt_clip"].median()
del f_df, f_sub
log(f"부채비율 확보 완료 ({len(debt_series)}개 종목)")

# 3. 종목별 변동성/수익률 집계
vol_all = p_df.groupby("code", as_index=False).agg(
    n_days=("ret_1d", "count"),
    vol_all_pct=("ret_1d", lambda s: float(s.std(ddof=1) * 100.0)),
)
vol_all = vol_all[vol_all["n_days"] >= 30].copy()

vol_crash = p_df[p_df["is_crash"]].groupby("code", as_index=False).agg(
    vol_crash_pct=("ret_1d", lambda s: float(s.std(ddof=1) * 100.0) if len(s) >= 2 else np.nan),
    ret_crash_pct=("ret_1d", lambda s: float(s.mean() * 100.0)),
)
vol_norm = p_df[~p_df["is_crash"]].groupby("code", as_index=False).agg(
    vol_norm_pct=("ret_1d", lambda s: float(s.std(ddof=1) * 100.0) if len(s) >= 2 else np.nan),
    ret_norm_pct=("ret_1d", lambda s: float(s.mean() * 100.0)),
)
del p_df

df_m = vol_all.merge(vol_crash, on="code", how="left").merge(vol_norm, on="code", how="left")
df_m["debt_ratio"] = df_m["code"].map(debt_series)
df_m["sector"] = df_m["code"].map(main_sec)
df_m = df_m.dropna(subset=["debt_ratio", "sector", "vol_all_pct"]).reset_index(drop=True)

# ------------------------------------------------------------------------------
# [차트 1] 부채비율 4분위(Q1~Q4)별 보통일·전체·급락일 평균 변동성
# ------------------------------------------------------------------------------
df_m["debt_q"] = pd.qcut(df_m["debt_ratio"], 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"], duplicates="drop")
q_df = df_m.groupby("debt_q", observed=False, as_index=False).agg(
    med_debt=("debt_ratio", "median"),
    vol_norm=("vol_norm_pct", "mean"),
    vol_all=("vol_all_pct", "mean"),
    vol_crash=("vol_crash_pct", "mean"),
)

fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(q_df))
w = 0.25
ax.bar(x - w, q_df["vol_norm"], width=w, color="#63b3ed", label="보통일 평균 변동성 (%)")
ax.bar(x, q_df["vol_all"], width=w, color="#2b6cb0", label="전체 기간 평균 변동성 (%)")
ax.bar(x + w, q_df["vol_crash"], width=w, color="#c53030", label="급락일 평균 변동성 (%)")

for i, r in enumerate(q_df.itertuples()):
    ax.text(i + w, r.vol_crash + 0.06, f"{r.vol_crash:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#c53030")
    ax.text(i, r.vol_all + 0.06, f"{r.vol_all:.2f}%", ha="center", va="bottom", fontsize=8.5, color="#1a365d")

ax.set_xticks(x)
ax.set_xticklabels([f"{r.debt_q}\n(중앙값 {r.med_debt:.1f}%)" for r in q_df.itertuples()], fontsize=9.5)
ax.set_ylim(0, max(q_df["vol_crash"].max() + 0.7, 5.0))
ax.set_ylabel("일별 수익률 표준편차 (%)", fontsize=10)
ax.set_title("부채비율 4분위별 수익률 변동성 비교 (보통일 vs 전체 vs 급락일)", fontsize=11.5, fontweight="bold")
ax.grid(axis="y", linestyle=":", alpha=0.5)
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig("/home/s202423331/debt_1_quartile_vol.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 2] 업종 내 고부채 vs 저부채 평균 변동성 비교(상위 8개 업종)
# ------------------------------------------------------------------------------
sec_rows = []
for sec, g in df_m.groupby("sector"):
    if len(g) < 10:
        continue
    med_d = g["debt_ratio"].median()
    hi = g[g["debt_ratio"] >= med_d]["vol_all_pct"].mean()
    lo = g[g["debt_ratio"] < med_d]["vol_all_pct"].mean()
    rho = spearman_no_scipy(g["debt_ratio"], g["vol_all_pct"])
    sec_rows.append({"sector": sec, "n": len(g), "rho": rho, "hi_vol": hi, "lo_vol": lo, "diff": hi - lo})

sec_df = pd.DataFrame(sec_rows).sort_values("rho", ascending=False).head(8).sort_values("diff", ascending=True)

fig, ax = plt.subplots(figsize=(10, 5.8))
y = np.arange(len(sec_df))
h = 0.36
ax.barh(y - h / 2, sec_df["lo_vol"], height=h, color="#90cdf4", label="업종 내 저부채(<중앙값) 평균 변동성 (%)")
ax.barh(y + h / 2, sec_df["hi_vol"], height=h, color="#2b6cb0", label="업종 내 고부채(>=중앙값) 평균 변동성 (%)")
ax.set_yticks(y)
ax.set_yticklabels([f"{r.sector} (n={r.n}, rho={r.rho:.2f})" for r in sec_df.itertuples()], fontsize=9.2)
ax.set_xlabel("일별 수익률 변동성 (%)", fontsize=10)
ax.set_title("주요 업종 내 고부채 vs 저부채 평균 변동성 비교", fontsize=11.5, fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.5)
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("/home/s202423331/debt_2_sector_hilo_vol.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 3] 시장 급락 구간 vs 보통 구간 변동성 및 수익률 비교(고부채 vs 저부채)
# ------------------------------------------------------------------------------
valid_cn = df_m.dropna(subset=["vol_crash_pct", "vol_norm_pct", "ret_crash_pct", "ret_norm_pct"]).copy()
valid_cn["grp"] = np.where(valid_cn["debt_ratio"] >= valid_cn["debt_ratio"].median(), "고부채(>=중앙값)", "저부채(<중앙값)")
cn_sum = valid_cn.groupby("grp", as_index=False).agg(
    vol_norm=("vol_norm_pct", "mean"),
    vol_crash=("vol_crash_pct", "mean"),
    ret_norm=("ret_norm_pct", "mean"),
    ret_crash=("ret_crash_pct", "mean"),
).set_index("grp").loc[["저부채(<중앙값)", "고부채(>=중앙값)"]].reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.0))
x = np.arange(len(cn_sum))
w = 0.32

ax1.bar(x - w / 2, cn_sum["vol_norm"], width=w, color="#63b3ed", label="보통일 변동성 (%)")
ax1.bar(x + w / 2, cn_sum["vol_crash"], width=w, color="#c53030", label="급락일 변동성 (%)")
for i, r in enumerate(cn_sum.itertuples()):
    ax1.text(i - w / 2, r.vol_norm + 0.06, f"{r.vol_norm:.2f}%", ha="center", va="bottom", fontsize=8.8)
    ax1.text(i + w / 2, r.vol_crash + 0.06, f"{r.vol_crash:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#c53030")
ax1.set_xticks(x)
ax1.set_xticklabels(cn_sum["grp"], fontsize=9.5)
ax1.set_ylim(0, max(cn_sum["vol_crash"].max() + 0.7, 5.0))
ax1.set_ylabel("일별 변동성 (%)", fontsize=10)
ax1.set_title("구간별 일별 변동성 비교", fontsize=11, fontweight="bold")
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.legend(loc="upper left", fontsize=8.8)

ax2.bar(x - w / 2, cn_sum["ret_norm"], width=w, color="#48bb78", label="보통일 일평균 수익률 (%)")
ax2.bar(x + w / 2, cn_sum["ret_crash"], width=w, color="#e53e3e", label="급락일 일평균 수익률 (%)")
ax2.axhline(0, color="#718096", linewidth=0.9)
for i, r in enumerate(cn_sum.itertuples()):
    ax2.text(i - w / 2, r.ret_norm + 0.08, f"{r.ret_norm:+.2f}%", ha="center", va="bottom", fontsize=8.8)
    ax2.text(i + w / 2, r.ret_crash - 0.22, f"{r.ret_crash:+.2f}%", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#9b2c2c")
ax2.set_xticks(x)
ax2.set_xticklabels(cn_sum["grp"], fontsize=9.5)
ax2.set_ylim(min(cn_sum["ret_crash"].min() - 0.7, -3.8), max(cn_sum["ret_norm"].max() + 0.8, 1.0))
ax2.set_ylabel("일평균 수익률 (%)", fontsize=10)
ax2.set_title("구간별 일평균 수익률 비교", fontsize=11, fontweight="bold")
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.legend(loc="lower left", fontsize=8.8)

plt.tight_layout()
plt.savefig("/home/s202423331/debt_3_crash_vs_normal.png", dpi=150)
plt.close()

log("차트 3종 저장 완료: debt_1_quartile_vol.png, debt_2_sector_hilo_vol.png, debt_3_crash_vs_normal.png")
