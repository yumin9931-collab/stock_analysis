import glob, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)

# 한글 폰트 자동 탐색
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

# 1. 주가 수익률 및 대표 업종 로드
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

p_df = p_df.dropna(subset=["date", "code", "close"]).sort_values(["code", "date"]).reset_index(drop=True)
p_df = p_df[p_df["close"] > 0]
p_df["ret"] = p_df.groupby("code")["close"].pct_change()
p_df = p_df[p_df["ret"].notna() & (p_df["ret"].abs() < 0.35)].copy()

main_sec = (
    p_df.dropna(subset=["sector"])
    .groupby(["code", "sector"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["sector"]
)
p_df["sector"] = p_df["code"].map(main_sec)

# 거래일 인덱스(t_idx) 부여
trading_dates = np.sort(p_df["date"].unique())
date_to_idx = {d: i for i, d in enumerate(trading_dates)}
p_df["t_idx"] = p_df["date"].map(date_to_idx)
p_df = p_df.dropna(subset=["t_idx"]).copy()
p_df["t_idx"] = p_df["t_idx"].astype(int)

# 룩업용 딕셔너리 생성: code -> (t_idx_array, ret_array)
ret_lookup = {}
for code, g in p_df.groupby("code", sort=False):
    g_s = g.sort_values("t_idx")
    ret_lookup[code] = (g_s["t_idx"].to_numpy(dtype=np.int64), g_s["ret"].to_numpy(dtype=np.float64))

del p_df
log(f"주가 룩업 구성 완료 ({len(ret_lookup)}개 종목, {len(trading_dates)}거래일)")

# 2. 재무 실적 표 변경 이벤트 및 Beat/Miss 추출
f_list = []
for f in fin_files:
    t = pd.read_parquet(f)
    t.columns = [str(c).lower().strip() for c in t.columns]
    if "metric" in t.columns:
        m = t["metric"].astype(str).str.strip()
        mask = m.str.contains("영업이익|op_profit|operating_income", case=False, na=False) & (
            ~m.str.contains("률|증가|성장", na=False)
        ) & (~m.str.lower().str.contains("margin", na=False))
        t = t[mask]
    if len(t) > 0:
        f_list.append(t)

f_df = pd.concat(f_list, ignore_index=True)
del f_list
f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce")
f_df["period_s"] = f_df["period"].astype(str).str.strip() if "period" in f_df.columns else "ALL"
f_df["val_num"] = clean_num(f_df["value"])
if "is_est" in f_df.columns:
    f_df["is_est_bool"] = f_df["is_est"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "y", "yes", "est", "추정"])
else:
    f_df["is_est_bool"] = False

sub = f_df.dropna(subset=["code", "f_date", "val_num"]).sort_values(["code", "period_s", "is_est_bool", "f_date"])
sub = sub.drop_duplicates(subset=["code", "period_s", "is_est_bool", "f_date"], keep="last").copy()
del f_df

# 같은 (code, period_s) 내 직전 추정치 대비 실적치/변동 여부 판정
sub["prev_val"] = sub.groupby(["code", "period_s"])["val_num"].shift(1)
sub["prev_est_flag"] = sub.groupby(["code", "period_s"])["is_est_bool"].shift(1)
ev = sub[sub["prev_val"].notna()].copy()

# 이벤트일 기준 가장 가까운 이후 거래일 인덱스 매핑
ev_dates = ev["f_date"].to_numpy(dtype="datetime64[ns]")
ev_t0 = np.searchsorted(trading_dates, ev_dates, side="left")
ev = ev[ev_t0 < len(trading_dates)].copy()
ev["t0_idx"] = ev_t0[ev_t0 < len(trading_dates)]
ev["sector"] = ev["code"].map(main_sec)

# Beat / Miss 판정 (이전 값이 추정치이거나 값이 달라진 경우)
diff_val = ev["val_num"] - ev["prev_val"]
ev["bm_label"] = np.where(
    diff_val > 0, "Beat(상회)",
    np.where(diff_val < 0, "Miss(하회)", "동일")
)
log(f"실적 표 변경 이벤트 준비 완료 ({len(ev)}건)")

# 3. [-10, +10] 윈도우 수익률 행렬 추출
taus = np.arange(-10, 11)
win_rows = []
meta_rows = []

for row in ev.itertuples(index=False):
    item = ret_lookup.get(row.code)
    if item is None:
        continue
    idx_arr, ret_arr = item
    target_idx = row.t0_idx + taus
    pos = np.searchsorted(idx_arr, target_idx)
    valid = (pos < len(idx_arr)) & (idx_arr[np.minimum(pos, len(idx_arr) - 1)] == target_idx)
    if not np.all(valid):
        continue
    r_win = ret_arr[pos] * 100.0
    # t=0 기준 누적 수익률: t<0은 음의 누적합, t=0은 0, t>0은 양의 누적합
    cum = np.zeros_like(r_win)
    zero_pos = 10
    if zero_pos > 0:
        cum[:zero_pos] = -np.cumsum(r_win[:zero_pos][::-1])[::-1]
    if zero_pos + 1 < len(cum):
        cum[zero_pos + 1:] = np.cumsum(r_win[zero_pos + 1:])
    win_rows.append(cum)
    meta_rows.append((row.sector, row.bm_label, cum[-1]))

if not win_rows:
    raise ValueError("유효 [-10, +10] 윈도우 이벤트가 없습니다.")

cum_mat = np.vstack(win_rows)  # (N_events, 21)
meta_df = pd.DataFrame(meta_rows, columns=["sector", "bm_label", "cum_t10"])
log(f"유효 [-10, +10] 이벤트 행렬 완성 ({cum_mat.shape[0]}건)")

# ------------------------------------------------------------------------------
# [차트 1] 발표 전후 10일 평균 누적 수익률 드리프트
# ------------------------------------------------------------------------------
mean_cum = cum_mat.mean(axis=0)
med_cum = np.median(cum_mat, axis=0)
final_move = mean_cum[-1]
reach_80 = np.where(mean_cum >= 0.80 * final_move)[0]
t_80 = int(taus[reach_80[0]]) if len(reach_80) > 0 else 10

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(taus, mean_cum, marker="o", linewidth=2.2, color="#1e4e8c", label="평균 누적 수익률 (t=0 기준, %)")
ax.plot(taus, med_cum, marker="s", linestyle="--", linewidth=1.4, color="#718096", label="중앙값 누적 수익률 (%)")
ax.axvline(0, color="#c53030", linestyle=":", linewidth=1.4, label="실적 이벤트 발생일 (t=0)")
ax.axhline(0, color="#a0aec0", linewidth=0.9)
ax.annotate(
    f"t=+10: {final_move:+.3f}%\n(80% 도달: t={t_80:+d}일)",
    xy=(10, final_move),
    xytext=(3.2, final_move + 0.18),
    arrowprops=dict(arrowstyle="->", color="#1e4e8c"),
    fontsize=9.5,
    fontweight="bold",
    color="#1e4e8c",
)
ax.set_xticks(taus)
ax.set_xlabel("발표일 기준 상대 거래일 (tau)", fontsize=10)
ax.set_ylabel("누적 수익률 (%)", fontsize=10)
ax.set_title("실적 이벤트 전후 [-10, +10] 거래일 누적 수익률 드리프트", fontsize=12, fontweight="bold")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig("/home/s202423331/earnings_1_drift_window.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 2] 업종별 t=+10일 누적 수익률 상위 업종 비교
# ------------------------------------------------------------------------------
sec_t10 = (
    meta_df.dropna(subset=["sector"])
    .groupby("sector", as_index=False)
    .agg(n_events=("cum_t10", "count"), mean_t10=("cum_t10", "mean"), med_t10=("cum_t10", "median"))
)
sec_t10 = sec_t10[sec_t10["n_events"] >= 100].sort_values("mean_t10", ascending=False).head(10)
sec_t10_plot = sec_t10.sort_values("mean_t10", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
y_pos = np.arange(len(sec_t10_plot))
ax.barh(y_pos, sec_t10_plot["mean_t10"], color="#2b6cb0", alpha=0.88, label="t=+10일 평균 누적 수익률 (%)")
ax.scatter(sec_t10_plot["med_t10"], y_pos, color="#dd6b20", s=55, zorder=4, label="t=+10일 중앙값 누적 수익률 (%)")
ax.axvline(0, color="#718096", linestyle="--", linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{r.sector} (n={r.n_events:,})" for r in sec_t10_plot.itertuples()], fontsize=9.5)
ax.set_xlabel("t=+10 거래일 누적 수익률 (%)", fontsize=10)
ax.set_title("주요 업종별 실적 이벤트 이후(t=+10) 누적 수익률 상위 10개", fontsize=12, fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.5)
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("/home/s202423331/earnings_2_sector_t10.png", dpi=150)
plt.close()

# ------------------------------------------------------------------------------
# [차트 3] Beat vs Miss 누적 수익률 곡선 비교
# ------------------------------------------------------------------------------
bm_arr = meta_df["bm_label"].to_numpy()
beat_mask = bm_arr == "Beat(상회)"
miss_mask = bm_arr == "Miss(하회)"

fig, ax = plt.subplots(figsize=(10, 5.5))
if beat_mask.sum() > 0:
    beat_curve = cum_mat[beat_mask].mean(axis=0)
    ax.plot(taus, beat_curve, marker="o", linewidth=2.2, color="#2f855a", label=f"Beat(상회, n={beat_mask.sum():,})")
if miss_mask.sum() > 0:
    miss_curve = cum_mat[miss_mask].mean(axis=0)
    ax.plot(taus, miss_curve, marker="s", linewidth=2.2, color="#c53030", label=f"Miss(하회, n={miss_mask.sum():,})")

ax.axvline(0, color="#4a5568", linestyle=":", linewidth=1.3, label="이벤트 발생일 (t=0)")
ax.axhline(0, color="#a0aec0", linewidth=0.9)
ax.set_xticks(taus)
ax.set_xlabel("발표일 기준 상대 거래일 (tau)", fontsize=10)
ax.set_ylabel("누적 수익률 (t=0 기준, %)", fontsize=10)
ax.set_title("실적 상회(Beat) vs 하회(Miss) 이벤트 누적 수익률 비교", fontsize=12, fontweight="bold")
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig("/home/s202423331/earnings_3_beat_vs_miss.png", dpi=150)
plt.close()

log("차트 3종 저장 완료: earnings_1_drift_window.png, earnings_2_sector_t10.png, earnings_3_beat_vs_miss.png")
