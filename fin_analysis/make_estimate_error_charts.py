import glob, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)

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

# 1. 종목명 및 대표 업종 매핑
p_list = []
for f in price_files:
    cols = [c for c in pd.read_parquet(f, columns=None).columns if c.lower().strip() in ("code", "name", "sector")]
    t = pd.read_parquet(f, columns=cols)
    t.columns = [str(c).lower().strip() for c in t.columns]
    p_list.append(t)

p_df = pd.concat(p_list, ignore_index=True)
del p_list
p_df["code"] = p_df["code"].astype(str).str.strip().str.zfill(6)
p_df["sector"] = p_df["sector"].astype(str).str.strip() if "sector" in p_df.columns else np.nan
p_df.loc[p_df["sector"].isin(["", "nan", "None", "미분류"]), "sector"] = np.nan
p_df["name"] = p_df["name"].astype(str).str.strip() if "name" in p_df.columns else p_df["code"]

main_sec = (
    p_df.dropna(subset=["sector"])
    .groupby(["code", "sector"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["sector"]
)
name_map = (
    p_df.dropna(subset=["name"])
    .groupby(["code", "name"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["name"]
)
del p_df
log(f"종목/업종 매핑 완료 ({len(main_sec)}개 종목)")

# 2. 재무(영업이익) 데이터 로드 및 오차 계산
f_list = []
for f in fin_files:
    t = pd.read_parquet(f)
    t.columns = [str(c).lower().strip() for c in t.columns]
    if "metric" in t.columns:
        m = t["metric"].astype(str).str.strip()
        mask = (
            (m.str.contains("영업이익|op_profit|operating_income", case=False, na=False))
            & (~m.str.contains("률|증가|성장", na=False))
            & (~m.str.lower().str.contains("margin", na=False))
        )
        t = t[mask]
    if len(t) > 0:
        f_list.append(t)

if not f_list:
    raise ValueError("영업이익 항목을 찾지 못했습니다.")

f_df = pd.concat(f_list, ignore_index=True)
del f_list
f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce") if "date" in f_df.columns else pd.NaT
f_df["period_s"] = f_df["period"].astype(str).str.strip() if "period" in f_df.columns else "ALL"
f_df["val_num"] = clean_num(f_df["value"])
if "name" in f_df.columns:
    fn = (
        f_df.dropna(subset=["name"]).groupby(["code", "name"]).size().reset_index(name="n")
        .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["name"]
    )
    name_map = name_map.combine_first(fn)

if "is_est" in f_df.columns:
    f_df["is_est_bool"] = f_df["is_est"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "y", "yes", "est", "추정"])
else:
    f_df["is_est_bool"] = False

sub = f_df.dropna(subset=["code", "f_date", "val_num"]).sort_values(["code", "period_s", "is_est_bool", "f_date"])
sub = sub.drop_duplicates(subset=["code", "period_s", "is_est_bool", "f_date"], keep="last").copy()
del f_df

est_df = sub[sub["is_est_bool"]].copy()
act_df = sub[~sub["is_est_bool"]].copy()

if len(act_df) > 0 and len(est_df) > 0:
    act_final = act_df.sort_values("f_date").groupby(["code", "period_s"], as_index=False).agg(
        actual_date=("f_date", "max"), actual_val=("val_num", "last")
    )
    est_pre = pd.merge(est_df, act_final, on=["code", "period_s"], how="inner")
    est_pre = est_pre[est_pre["f_date"] <= est_pre["actual_date"]].copy()
    est_last = est_pre.sort_values("f_date").groupby(["code", "period_s"], as_index=False).agg(
        est_val=("val_num", "last"), actual_val=("actual_val", "first")
    )
else:
    s_grp = sub.sort_values(["code", "period_s", "f_date"]).copy()
    s_grp["prev_val"] = s_grp.groupby(["code", "period_s"])["val_num"].shift(1)
    est_last = s_grp.dropna(subset=["prev_val"]).sort_values("f_date").groupby(["code", "period_s"], as_index=False).agg(
        est_val=("prev_val", "last"), actual_val=("val_num", "last")
    )

est_last = est_last[est_last["est_val"].abs() >= 1e-3].copy()
est_last["err_pct"] = (((est_last["actual_val"] - est_last["est_val"]) / est_last["est_val"].abs()) * 100.0).clip(-500.0, 500.0)
est_last["abs_err"] = est_last["err_pct"].abs()
est_last["sector"] = est_last["code"].map(main_sec)
est_last["name"] = est_last["code"].map(name_map).fillna(est_last["code"])
est_last = est_last.dropna(subset=["sector"])
log(f"오차 집계 준비 완료 ({len(est_last)}건)")

# ------------------------------------------------------------------------------
# [차트 1] 가장 많이 빗나간 종목 Top 10 (평균 절대오차 기준, 부호 색상 표시)
# ------------------------------------------------------------------------------
stock_err = (
    est_last.groupby(["sector", "code", "name"], as_index=False)
    .agg(
        n_q=("period_s", "nunique"),
        mean_abs_err=("abs_err", "mean"),
        mean_err=("err_pct", "mean"),
    )
)
stock_err = stock_err[stock_err["n_q"] >= 2]
top10 = stock_err.sort_values("mean_abs_err", ascending=False).head(10).sort_values("mean_abs_err", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
y_pos = np.arange(len(top10))
colors = np.where(top10["mean_err"] >= 0, "#2f855a", "#c53030")
ax.barh(y_pos, top10["mean_abs_err"], color=colors, alpha=0.88)
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{r.name} ({r.code}) | {r.sector}" for r in top10.itertuples()], fontsize=9.2)
for idx, r in enumerate(top10.itertuples()):
    sign_txt = f"{r.mean_err:+.1f}%"
    ax.text(r.mean_abs_err + 4.0, idx, sign_txt, va="center", fontsize=8.8, fontweight="bold", color="#2d3748")

ax.set_xlabel("평균 절대오차 (%, 클리핑 -500~500%)", fontsize=10)
ax.set_title("영업이익 추정 오차 상위 10개 종목 (초록: 평균 양(+)의 오차, 빨강: 음(-)의 오차)", fontsize=11.5, fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("/home/s202423331/est_1_top_error_stocks.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 2] 종목별 평균 절대오차 구간별 분포 (극단적 쏠림 시각화)
# ------------------------------------------------------------------------------
bins = [-0.1, 0.01, 5.0, 20.0, 50.0, 500.0]
labels = ["0% (변동없음)", "0~5%", "5~20%", "20~50%", "50% 이상"]
cat_s = pd.cut(stock_err["mean_abs_err"], bins=bins, labels=labels)
dist_df = cat_s.value_counts().reindex(labels).fillna(0).reset_index()
dist_df.columns = ["bucket", "cnt"]
dist_df["pct"] = dist_df["cnt"] / len(stock_err) * 100.0

fig, ax = plt.subplots(figsize=(9.5, 5.2))
bars = ax.bar(dist_df["bucket"], dist_df["pct"], color="#2b6cb0", alpha=0.88, width=0.58)
for b, r in zip(bars, dist_df.itertuples()):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{r.pct:.1f}%\n({int(r.cnt):,})",
            ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_ylim(0, max(dist_df["pct"].max() + 14, 25))
ax.set_ylabel("종목 비중 (%)", fontsize=10)
ax.set_xlabel("종목별 평균 절대오차 구간", fontsize=10)
ax.set_title("종목별 영업이익 오차 크기 분포 (대다수 0% 밀집 vs 소수 극단 오차)", fontsize=11.5, fontweight="bold")
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("/home/s202423331/est_2_error_distribution.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 3] 주요 업종(30건 이상)별 상회(Beat) vs 하회(Miss) 비율 비교
# ------------------------------------------------------------------------------
sec_bias = (
    est_last.groupby("sector", as_index=False)
    .agg(
        n=("err_pct", "count"),
        beat_pct=("err_pct", lambda s: float((s > 0).mean() * 100.0)),
        miss_pct=("err_pct", lambda s: float((s < 0).mean() * 100.0)),
    )
)
sec_bias = sec_bias[sec_bias["n"] >= 30].copy()
sec_bias["net_bias"] = sec_bias["beat_pct"] - sec_bias["miss_pct"]
sec_bias = sec_bias.sort_values("net_bias", ascending=False)
sel_sec = pd.concat([sec_bias.head(5), sec_bias.tail(4)], ignore_index=True).drop_duplicates("sector")
sel_sec = sel_sec.sort_values("net_bias", ascending=True)

fig, ax = plt.subplots(figsize=(10, 5.5))
y_pos = np.arange(len(sel_sec))
ax.barh(y_pos - 0.18, sel_sec["beat_pct"], height=0.35, color="#2f855a", label="상회(Beat, >0) 비율 (%)")
ax.barh(y_pos + 0.18, sel_sec["miss_pct"], height=0.35, color="#c53030", label="하회(Miss, <0) 비율 (%)")
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{r.sector} (n={r.n})" for r in sel_sec.itertuples()], fontsize=9.2)
ax.set_xlabel("전체 표본 대비 비율 (%)", fontsize=10)
ax.set_title("주요 업종(30건+)별 영업이익 상회(Beat) vs 하회(Miss) 비율 비교", fontsize=11.5, fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.5)
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("/home/s202423331/est_3_sector_beat_miss.png", dpi=150)
plt.close()

log("차트 3종 저장 완료: est_1_top_error_stocks.png, est_2_error_distribution.png, est_3_sector_beat_miss.png")
