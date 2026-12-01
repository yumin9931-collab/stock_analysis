import glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

files = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet")))
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
df.columns = [c.lower() for c in df.columns]

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str)
df["sec"] = df["sector"].astype(str).str.strip()
df.loc[df["sec"].isin(["", "nan", "None", "미분류"]), "sec"] = np.nan
df["close"] = pd.to_numeric(df["close"], errors="coerce")

df = df.dropna(subset=["date", "code", "sec", "close"])
df = df[df["close"] > 0].sort_values(["code", "date"]).reset_index(drop=True)

df["ret"] = df.groupby("code")["close"].pct_change()
df_ret = df.dropna(subset=["ret"])
df_ret = df_ret[df_ret["ret"].abs() < 0.35]

sec_daily = (
    df_ret.groupby(["date", "sec"], as_index=False)
    .agg(n_stocks=("ret", "count"), ret_ew=("ret", "mean"))
)
sec_daily = sec_daily[sec_daily["n_stocks"] >= 3].sort_values(["date", "sec"]).reset_index(drop=True)

ret_mat = sec_daily.pivot(index="date", columns="sec", values="ret_ew").sort_index()
dates_idx = ret_mat.index
mat_num = ret_mat.to_numpy(dtype=float)

def upper_corrs(m, min_obs=20):
    valid_cols = np.sum(np.isfinite(m), axis=0) >= min_obs
    m = m[:, valid_cols]
    if m.shape[1] < 2:
        return np.array([], dtype=float)
    cm = pd.DataFrame(m).corr(method="pearson").to_numpy(copy=True)
    vals = cm[np.triu_indices(cm.shape[0], k=1)]
    return vals[np.isfinite(vals)]

all_pairs = upper_corrs(mat_num, min_obs=30)
print("\n=== [1] 전체 기간 업종 간 일별 수익률 상관 ===")
print(f"쌍의 수: {len(all_pairs)} | 평균: {np.mean(all_pairs):.4f} | 중앙값: {np.median(all_pairs):.4f}")

cm_full = pd.DataFrame(mat_num, columns=ret_mat.columns).corr(method="pearson")
cm_arr = cm_full.to_numpy(copy=True)
np.fill_diagonal(cm_arr, np.nan)
peer_corr = pd.Series(np.nanmean(cm_arr, axis=1), index=cm_full.index).dropna().sort_values(ascending=False)
print("\n[가장 같이 움직이는 상위 5개]")
print(peer_corr.head(5).to_string())
print("\n[가장 따로 노는 하위 5개]")
print(peer_corr.tail(5).to_string())

n_days = mat_num.shape[0]
mid_idx = n_days // 2
pairs_first = upper_corrs(mat_num[:mid_idx, :], min_obs=20)
pairs_second = upper_corrs(mat_num[mid_idx:, :], min_obs=20)

win = 60
roll_dates, roll_corrs = [], []
for i in range(win - 1, n_days):
    sub_m = mat_num[i - win + 1 : i + 1, :]
    keep = np.sum(np.isfinite(sub_m), axis=0) >= 20
    if np.sum(keep) >= 2:
        cm_w = pd.DataFrame(sub_m[:, keep]).corr(method="pearson").to_numpy(copy=True)
        vals = cm_w[np.triu_indices(cm_w.shape[0], k=1)]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            roll_dates.append(dates_idx[i])
            roll_corrs.append(float(np.mean(vals)))

roll_df = pd.DataFrame({"date": roll_dates, "roll_mean_corr": roll_corrs})
roll_df["t_idx"] = np.arange(1, len(roll_df) + 1)
slope_c, intercept_c = np.polyfit(roll_df["t_idx"], roll_df["roll_mean_corr"], 1)

print("\n=== [2] 상관의 시간 변화 ===")
print(f"전반부 평균: {np.mean(pairs_first):.4f} | 후반부 평균: {np.mean(pairs_second):.4f} | 기울기: {slope_c:.6e}")

mkt_ret = np.nanmean(mat_num, axis=1)
thresh_80 = np.nanpercentile(np.abs(mkt_ret), 80)
shock_mask = np.abs(mkt_ret) >= thresh_80
pairs_shock = upper_corrs(mat_num[shock_mask, :], min_obs=10)
pairs_normal = upper_corrs(mat_num[~shock_mask, :], min_obs=10)

print("\n=== [3] 흔들린 날 vs 보통 날 상관 비교 ===")
print(f"흔들린 날 평균: {np.mean(pairs_shock):.4f} | 보통 날 평균: {np.mean(pairs_normal):.4f} | 차이: {np.mean(pairs_shock) - np.mean(pairs_normal):+.4f}")

kr_fonts = [f.name for f in font_manager.fontManager.ttflist if any(k in f.name for k in ["Nanum", "Malgun", "Noto Sans CJK", "AppleGothic"])]
if kr_fonts:
    plt.rcParams["font.family"] = kr_fonts[0]
    title_txt = "업종 간 일별 수익률 상관계수 추이 (60일 롤링)"
    ylabel_txt = "평균 상관계수"
    lbl_corr = "60일 롤링 평균 상관"
    lbl_trend = "선형 추세"
else:
    title_txt = "Cross-Sector Daily Return Correlation (60-Day Rolling Mean)"
    ylabel_txt = "Mean Pairwise Correlation"
    lbl_corr = "60d Rolling Mean Corr"
    lbl_trend = "Linear Trend"

plt.rcParams["axes.unicode_minus"] = False
plt.figure(figsize=(9, 5))
plt.plot(roll_df["date"], roll_df["roll_mean_corr"], color="#1f77b4", linewidth=1.5, label=lbl_corr)
plt.plot(roll_df["date"], intercept_c + slope_c * roll_df["t_idx"], color="#d62728", linestyle="--", label=lbl_trend)
plt.title(title_txt)
plt.ylabel(ylabel_txt)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.expanduser("~/py_corr_60d.png"), dpi=150)
plt.close()
print("\n완료: ~/py_corr_60d.png 저장됨")
