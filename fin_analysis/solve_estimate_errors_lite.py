import glob, os, time
import numpy as np
import pandas as pd

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)

price_files = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet")))
fin_files = sorted(glob.glob(os.path.expanduser("~/fin_parquet/*.parquet")))
log(f"파일 확인 완료: 주가 {len(price_files)}개, 재무 {len(fin_files)}개")

def clean_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

p_list = []
for f in price_files:
    cols = [c for c in pd.read_parquet(f, columns=None).columns if c.lower().strip() in ("code", "name", "sector")]
    df_p = pd.read_parquet(f, columns=cols)
    df_p.columns = [c.lower().strip() for c in df_p.columns]
    p_list.append(df_p)
p_df = pd.concat(p_list, ignore_index=True)
p_df["code"] = p_df["code"].astype(str).str.strip().str.zfill(6)
p_df["sector"] = p_df["sector"].astype(str).str.strip() if "sector" in p_df.columns else np.nan
p_df.loc[p_df["sector"].isin(["", "nan", "None", "미분류"]), "sector"] = np.nan
p_df["name"] = p_df["name"].astype(str).str.strip() if "name" in p_df.columns else p_df["code"]

main_sec = (
    p_df.dropna(subset=["sector"]).groupby(["code", "sector"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["sector"]
)
name_map = (
    p_df.dropna(subset=["name"]).groupby(["code", "name"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["name"]
)
del p_list, p_df
log(f"종목/업종 매핑 완료 ({len(main_sec)}개 종목)")

f_list = []
for f in fin_files:
    t = pd.read_parquet(f)
    t.columns = [c.lower().strip() for c in t.columns]
    m_col = t["metric"].astype(str).str.strip()
    mask = m_col.str.contains("영업이익", na=False) | m_col.str.lower().str.contains("op_profit|operating_income", na=False)
    mask = mask & (~m_col.str.contains("률|증가|성장", na=False)) & (~m_col.str.lower().str.contains("margin", na=False))
    t = t[mask]
    if len(t) > 0:
        f_list.append(t)

if not f_list:
    raise ValueError("영업이익 항목을 찾지 못했습니다.")

f_df = pd.concat(f_list, ignore_index=True)
del f_list
f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce")
f_df["period_s"] = f_df["period"].astype(str).str.strip() if "period" in f_df.columns else "ALL"
f_df["metric_s"] = f_df["metric"].astype(str).str.strip()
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

sub = f_df.dropna(subset=["code", "f_date", "val_num"]).drop_duplicates(
    subset=["code", "period_s", "is_est_bool", "f_date"], keep="last"
).copy()
del f_df
log(f"영업이익 유효 행 정리 완료 ({len(sub)}행)")

est_df = sub[sub["is_est_bool"]].copy()
act_df = sub[~sub["is_est_bool"]].copy()
est_pre = pd.DataFrame()

if len(act_df) > 0 and len(est_df) > 0:
    act_final = act_df.sort_values("f_date").groupby(["code", "period_s"], as_index=False).agg(
        actual_date=("f_date", "max"), actual_val=("val_num", "last")
    )
    est_pre = pd.merge(est_df, act_final, on=["code", "period_s"], how="inner")
    est_pre = est_pre[est_pre["f_date"] <= est_pre["actual_date"]].copy()
    est_last = est_pre.sort_values("f_date").groupby(["code", "period_s"], as_index=False).agg(
        last_est_date=("f_date", "last"), est_val=("val_num", "last"),
        actual_val=("actual_val", "first"), actual_date=("actual_date", "first")
    )
else:
    s_grp = sub.sort_values(["code", "period_s", "f_date"]).copy()
    s_grp["prev_val"] = s_grp.groupby(["code", "period_s"])["val_num"].shift(1)
    s_grp["prev_date"] = s_grp.groupby(["code", "period_s"])["f_date"].shift(1)
    est_last = s_grp.dropna(subset=["prev_val"]).sort_values("f_date").groupby(["code", "period_s"], as_index=False).agg(
        last_est_date=("prev_date", "last"), est_val=("prev_val", "last"),
        actual_val=("val_num", "last"), actual_date=("f_date", "last")
    )

est_last = est_last[est_last["est_val"].abs() >= 1e-3].copy()
est_last["err_pct"] = (((est_last["actual_val"] - est_last["est_val"]) / est_last["est_val"].abs()) * 100.0).clip(-500.0, 500.0)
est_last["abs_err"] = est_last["err_pct"].abs()
est_last["sector"] = est_last["code"].map(main_sec)
est_last["name"] = est_last["code"].map(name_map).fillna(est_last["code"])
est_last = est_last.dropna(subset=["sector"])
log(f"오차 계산 완료 (종목×분기 {len(est_last)}건)")

print("\n==================== [1] 종목별 추정 오차 분포 및 가장 많이 빗나간 종목 ====================")
stock_err = est_last.groupby(["sector", "code", "name"], as_index=False).agg(
    n_q=("period_s", "nunique"),
    mean_abs_err_pct=("abs_err", "mean"),
    median_abs_err_pct=("abs_err", "median"),
    mean_err_pct=("err_pct", "mean"),
    beat_rate_pct=("err_pct", lambda s: float((s > 0).mean() * 100.0)),
)
stock_err = stock_err[stock_err["n_q"] >= 2]
print("분위수:", stock_err["mean_abs_err_pct"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).round(2).to_dict())
print("\n[전체 Top 10 빗나간 종목]")
print(stock_err.sort_values("mean_abs_err_pct", ascending=False).head(10).round(2).to_string(index=False))

big_secs = stock_err.groupby("sector")["code"].nunique()
big_secs = big_secs[big_secs >= 15].index
top_in_sec = (
    stock_err[stock_err["sector"].isin(big_secs)]
    .sort_values("mean_abs_err_pct", ascending=False)
    .groupby("sector", as_index=False).first()
    .sort_values("mean_abs_err_pct", ascending=False).head(10)
)
print("\n[주요 업종(15종목+)별 가장 빗나간 종목 1개씩]")
print(top_in_sec[["sector", "code", "name", "n_q", "mean_abs_err_pct", "mean_err_pct", "beat_rate_pct"]].round(2).to_string(index=False))

print("\n==================== [2] 발표 전 개월별 추정치 수정 추이 ====================")
if len(est_pre) > 0:
    rev_df = est_pre[est_pre["actual_val"].abs() >= 1e-3].copy()
    rev_df["days_before"] = (rev_df["actual_date"] - rev_df["f_date"]).dt.days
    rev_df = rev_df[(rev_df["days_before"] >= 0) & (rev_df["days_before"] <= 240)].copy()
    rev_df["m_before"] = np.minimum((rev_df["days_before"] // 30).astype(int), 6)
    rev_df = rev_df.sort_values(["code", "period_s", "f_date"])
    rev_df["prev_est"] = rev_df.groupby(["code", "period_s"])["val_num"].shift(1)
    rev_df["rev_pct"] = (np.where(rev_df["prev_est"].abs() >= 1e-3, ((rev_df["val_num"] - rev_df["prev_est"]) / rev_df["prev_est"].abs()) * 100.0, np.nan))
    rev_df["rev_pct_clip"] = pd.Series(rev_df["rev_pct"]).clip(-500.0, 500.0)
    m_sum = rev_df.groupby("m_before", as_index=False).agg(
        n_obs=("val_num", "count"),
        mean_rev_pct=("rev_pct_clip", "mean"),
        median_rev_pct=("rev_pct_clip", "median"),
        up_share_pct=("rev_pct_clip", lambda s: float((s.dropna() > 0).mean() * 100.0) if s.notna().sum() > 0 else np.nan),
    ).sort_values("m_before", ascending=False)
    print(m_sum.round(2).to_string(index=False))
else:
    print("발표 전 시계열 추정치(is_est=True) 이력이 없어 월별 수정 추이를 계산할 수 없습니다.")

print("\n==================== [3] 빗나간 방향 편향(상회 vs 하회) ====================")
tot_n = len(est_last)
beat_n = int((est_last["err_pct"] > 0).sum())
miss_n = int((est_last["err_pct"] < 0).sum())
print(f"총 {tot_n}건 -> 상회(Beat): {beat_n}건 ({beat_n/tot_n*100:.1f}%) | 하회(Miss): {miss_n}건 ({miss_n/tot_n*100:.1f}%) | 평균오차: {est_last['err_pct'].mean():.2f}% | 중앙값: {est_last['err_pct'].median():.2f}%")

sec_bias = est_last.groupby("sector", as_index=False).agg(
    n=("err_pct", "count"),
    beat_pct=("err_pct", lambda s: float((s > 0).mean() * 100.0)),
    miss_pct=("err_pct", lambda s: float((s < 0).mean() * 100.0)),
    mean_err=("err_pct", "mean"),
    median_err=("err_pct", "median"),
)
sec_bias = sec_bias[sec_bias["n"] >= 30]
print("\n[하회(Miss) 비율 상위 6개 업종 (30건+)]")
print(sec_bias.sort_values("miss_pct", ascending=False).head(6).round(2).to_string(index=False))
print("\n[상회(Beat) 비율 상위 6개 업종 (30건+)]")
print(sec_bias.sort_values("beat_pct", ascending=False).head(6).round(2).to_string(index=False))
