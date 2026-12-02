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
chosen_font = None
for fp in font_candidates:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        chosen_font = font_manager.FontProperties(fname=fp).get_name()
        break
if chosen_font:
    plt.rcParams["font.family"] = chosen_font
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

# 1. 대표 업종 매핑
p_list = []
for f in price_files:
    cols = [c for c in pd.read_parquet(f, columns=None).columns if c.lower().strip() in ("code", "sector")]
    df_p = pd.read_parquet(f, columns=cols)
    df_p.columns = [c.lower().strip() for c in df_p.columns]
    p_list.append(df_p)

p_df = pd.concat(p_list, ignore_index=True)
del p_list
p_df["code"] = p_df["code"].astype(str).str.strip().str.zfill(6)
p_df["sector"] = p_df["sector"].astype(str).str.strip() if "sector" in p_df.columns else np.nan
p_df.loc[p_df["sector"].isin(["", "nan", "None", "미분류"]), "sector"] = np.nan
main_sec = (
    p_df.dropna(subset=["sector"])
    .groupby(["code", "sector"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["sector"]
)
del p_df
log(f"대표 업종 매핑 완료 ({len(main_sec)}개 종목)")

# 2. OPM(영업이익률) 데이터 로드
f_list = []
for f in fin_files:
    t = pd.read_parquet(f)
    t.columns = [str(c).lower().strip() for c in t.columns]
    if "metric" in t.columns:
        m = t["metric"].astype(str).str.strip()
        mask = m.str.contains("영업이익률|opm|operating.?margin", case=False, na=False)
        t = t[mask]
    if len(t) > 0:
        f_list.append(t)

if not f_list:
    raise ValueError("영업이익률(OPM) 관련 metric을 찾지 못했습니다.")

f_df = pd.concat(f_list, ignore_index=True)
del f_list
f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce") if "date" in f_df.columns else pd.NaT
f_df["period_s"] = f_df["period"].astype(str).str.strip() if "period" in f_df.columns else "ALL"
f_df["val_num"] = clean_num(f_df["value"])
if "is_est" in f_df.columns:
    est_b = f_df["is_est"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "y", "yes", "est", "추정"])
    if (~est_b).sum() > 0:
        f_df = f_df[~est_b].copy()

# 극단적 이상치(-200% ~ +200%) 클리핑
opm_df = f_df.dropna(subset=["code", "val_num"]).copy()
opm_df["opm_pct"] = opm_df["val_num"].clip(-200.0, 200.0)
opm_df["sector"] = opm_df["code"].map(main_sec)
opm_df = opm_df.dropna(subset=["sector"])

# 종목별 대표 OPM(중앙값) 및 분기/시점별 집계용 데이터
stock_opm = (
    opm_df.groupby(["sector", "code"], as_index=False)
    .agg(n_obs=("opm_pct", "count"), med_opm=("opm_pct", "median"), mean_opm=("opm_pct", "mean"))
)
log(f"OPM 정리 완료 (원시 {len(opm_df)}행, 종목별 {len(stock_opm)}건)")

# ------------------------------------------------------------------------------
# [차트 1] 주요 업종별 OPM 중앙값(막대) vs 평균(마커) 비교
# ------------------------------------------------------------------------------
sec_stats = (
    stock_opm.groupby("sector", as_index=False)
    .agg(n=("code", "count"), med=("med_opm", "median"), mean=("med_opm", "mean"))
)
sec_stats = sec_stats[sec_stats["n"] >= 10].sort_values("med", ascending=False)
top_bot = pd.concat([sec_stats.head(8), sec_stats.tail(6)], ignore_index=True).drop_duplicates("sector")
top_bot = top_bot.sort_values("med", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6.5))
y_pos = np.arange(len(top_bot))
ax.barh(y_pos, top_bot["med"], color="#2b6cb0", alpha=0.85, label="종목 중앙값의 업종 중앙값(%)")
ax.scatter(top_bot["mean"], y_pos, color="#dd6b20", s=55, zorder=4, label="종목 중앙값의 업종 평균(%)")
ax.axvline(0, color="#4a5568", linestyle="--", linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{r.sector} (n={r.n})" for r in top_bot.itertuples()], fontsize=9.5)
ax.set_xlabel("영업이익률 OPM (%, 클리핑 -200~200%)", fontsize=10)
ax.set_title("주요 업종별 영업이익률(OPM) 상위·하위 비교 (중앙값 vs 평균)", fontsize=12, fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.5)
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("/home/s202423331/opm_1_sector_ranking.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 2] 업종 내 종목별 OPM 분포(상위 10개 주요 업종 박스플롯)
# ------------------------------------------------------------------------------
top10_secs = sec_stats.sort_values("n", ascending=False).head(10)["sector"].tolist()
box_groups = [stock_opm[stock_opm["sector"] == s]["med_opm"].values for s in top10_secs]

fig, ax = plt.subplots(figsize=(11, 6))
bp = ax.boxplot(box_groups, tick_labels=top10_secs, patch_artist=True, showfliers=False)
for patch in bp["boxes"]:
    patch.set_facecolor("#90cdf4")
    patch.set_alpha(0.75)
for median_line in bp["medians"]:
    median_line.set_color("#1a365d")
    median_line.set_linewidth(2)
ax.axhline(0, color="#718096", linestyle="--", linewidth=1)
ax.set_xticklabels(top10_secs, rotation=25, ha="right", fontsize=9.5)
ax.set_ylabel("종목별 중앙 OPM (%)", fontsize=10)
ax.set_title("주요 10개 업종 내 종목별 영업이익률(OPM) 분포 (이상치 제외 박스플롯)", fontsize=12, fontweight="bold")
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig("/home/s202423331/opm_2_sector_distribution.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 3] 시간(공시 분기/월) 흐름에 따른 OPM 추이
# ------------------------------------------------------------------------------
t_sub = opm_df.dropna(subset=["f_date"]).copy()
if len(t_sub) > 0:
    t_sub["ym"] = t_sub["f_date"].dt.to_period("M").astype(str)
    # 관측치가 충분한 월만 추출
    m_cnt = t_sub.groupby("ym")["code"].nunique()
    valid_ym = set(m_cnt[m_cnt >= 30].index)
    t_sub = t_sub[t_sub["ym"].isin(valid_ym)].sort_values("ym")

    all_trend = t_sub.groupby("ym", as_index=False).agg(med_opm=("opm_pct", "median"), mean_opm=("opm_pct", "mean"))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x_idx = np.arange(len(all_trend))
    ax.plot(x_idx, all_trend["med_opm"], marker="o", linewidth=2, color="#2b6cb0", label="전체 종목 중앙값 OPM(%)")
    ax.plot(x_idx, all_trend["mean_opm"], marker="s", linestyle="--", linewidth=1.6, color="#dd6b20", label="전체 종목 평균 OPM(%)")
    ax.axhline(0, color="#718096", linestyle=":", linewidth=1)

    step = max(1, len(x_idx) // 10)
    ax.set_xticks(x_idx[::step])
    ax.set_xticklabels(all_trend["ym"].iloc[::step], rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("영업이익률 OPM (%)", fontsize=10)
    ax.set_title("공시 시점(월별) 흐름에 따른 영업이익률(OPM) 추이", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig("/home/s202423331/opm_3_time_trend.png", dpi=150)
    plt.close()
    log("차트 3종 저장 완료: opm_1_sector_ranking.png, opm_2_sector_distribution.png, opm_3_time_trend.png")
else:
    log("날짜 정보가 없어 차트 3은 생략했고 차트 1, 2만 저장했습니다.")
