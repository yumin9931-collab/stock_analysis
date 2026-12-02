import glob, os, time
import numpy as np
import pandas as pd

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)

def spearman_no_scipy(a: pd.Series, b: pd.Series) -> float:
    df_ab = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(df_ab) < 3:
        return np.nan
    return float(df_ab["a"].rank().corr(df_ab["b"].rank(), method="pearson"))

price_files = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet")))
fin_files = sorted(glob.glob(os.path.expanduser("~/fin_parquet/*.parquet")))
if not price_files:
    raise FileNotFoundError("~/parquet/*.parquet 파일이 없습니다.")
log(f"파일 확인 완료: 주가 {len(price_files)}개, 재무 {len(fin_files)}개")

def clean_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

# 1. 주가/업종 로드 및 일별 수익률·변동성 계산
p_list = []
for f in price_files:
    all_cols = list(pd.read_parquet(f, columns=None).columns)
    keep_cols = [
        c for c in all_cols
        if c.lower().strip() in ("date", "code", "name", "sector", "close", "debt_ratio", "부채비율")
    ]
    t = pd.read_parquet(f, columns=keep_cols)
    t.columns = [str(c).lower().strip() for c in t.columns]
    p_list.append(t)

p_df = pd.concat(p_list, ignore_index=True)
del p_list
p_df["date"] = pd.to_datetime(p_df["date"], errors="coerce")
p_df["code"] = p_df["code"].astype(str).str.strip().str.zfill(6)
p_df["close"] = clean_num(p_df["close"])
p_df["sector"] = p_df["sector"].astype(str).str.strip() if "sector" in p_df.columns else np.nan
p_df.loc[p_df["sector"].isin(["", "nan", "None", "미분류"]), "sector"] = np.nan
p_df["name"] = p_df["name"].astype(str).str.strip() if "name" in p_df.columns else p_df["code"]

p_df = p_df.dropna(subset=["date", "code", "close", "sector"])
p_df = p_df[p_df["close"] > 0].sort_values(["code", "date"]).reset_index(drop=True)
p_df["ret_1d"] = p_df.groupby("code")["close"].pct_change()
p_df = p_df[(p_df["ret_1d"].isna()) | (p_df["ret_1d"].abs() < 0.35)].copy()
p_df = p_df.dropna(subset=["ret_1d"]).reset_index(drop=True)

main_sec = (
    p_df.groupby(["code", "sector"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["sector"]
)
name_map = (
    p_df.groupby(["code", "name"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["name"]
)

mkt_df = p_df.groupby("date", as_index=False)["ret_1d"].mean().rename(columns={"ret_1d": "mkt_ret"})
q10_thr = float(mkt_df["mkt_ret"].quantile(0.10))
crash_thr = min(q10_thr, -0.015)
crash_dates = set(mkt_df[mkt_df["mkt_ret"] <= crash_thr]["date"])
if len(crash_dates) < 5:
    crash_dates = set(mkt_df[mkt_df["mkt_ret"] <= q10_thr]["date"])
    crash_thr = q10_thr

p_df["is_crash"] = p_df["date"].isin(crash_dates)
log(f"주가/시장 구간 정의 완료 ({len(p_df)}행 | 급락일 수: {len(crash_dates)}일, 기준 <= {crash_thr*100:.2f}%)")

# 2. 재무(fin_parquet)에서 부채비율 추출
debt_series = pd.Series(dtype=float)
debt_source = "NONE"

if fin_files:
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
    if f_list:
        f_df = pd.concat(f_list, ignore_index=True)
        del f_list
        f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
        f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce") if "date" in f_df.columns else pd.NaT
        f_df["val_num"] = clean_num(f_df["value"])
        f_sub = f_df.dropna(subset=["code", "val_num"]).sort_values(["code", "f_date"]).copy()
        f_sub["debt_clip"] = f_sub["val_num"].clip(-200.0, 2000.0)
        debt_series = f_sub.groupby("code")["debt_clip"].median()
        debt_source = "fin_parquet (부채비율 metric)"

if len(debt_series) == 0:
    for col in ("debt_ratio", "부채비율"):
        if col in p_df.columns:
            s = clean_num(p_df.groupby("code")[col].median()).dropna()
            if len(s) > 0:
                debt_series = s.clip(-200.0, 2000.0)
                debt_source = f"parquet ({col})"
                break

if len(debt_series) == 0:
    raise ValueError("부채비율 데이터를 찾지 못했습니다.")

log(f"부채비율 확보 완료: {debt_source} ({len(debt_series)}개 종목)")

# 3. 종목별 전체 변동성 / 급락구간 변동성 / 보통구간 변동성 계산
vol_all = (
    p_df.groupby("code", as_index=False)
    .agg(
        n_days=("ret_1d", "count"),
        vol_all_pct=("ret_1d", lambda s: float(s.std(ddof=1) * 100.0)),
        abs_move_all_pct=("ret_1d", lambda s: float(s.abs().mean() * 100.0)),
    )
)
vol_all = vol_all[vol_all["n_days"] >= 30].copy()

vol_crash = (
    p_df[p_df["is_crash"]].groupby("code", as_index=False)
    .agg(
        n_crash=("ret_1d", "count"),
        vol_crash_pct=("ret_1d", lambda s: float(s.std(ddof=1) * 100.0) if len(s) >= 2 else np.nan),
        mean_ret_crash_pct=("ret_1d", lambda s: float(s.mean() * 100.0)),
    )
)

vol_normal = (
    p_df[~p_df["is_crash"]].groupby("code", as_index=False)
    .agg(
        n_norm=("ret_1d", "count"),
        vol_norm_pct=("ret_1d", lambda s: float(s.std(ddof=1) * 100.0) if len(s) >= 2 else np.nan),
        mean_ret_norm_pct=("ret_1d", lambda s: float(s.mean() * 100.0)),
    )
)

df_m = (
    vol_all
    .merge(vol_crash, on="code", how="left")
    .merge(vol_normal, on="code", how="left")
)
df_m["debt_ratio"] = df_m["code"].map(debt_series)
df_m["sector"] = df_m["code"].map(main_sec)
df_m["name"] = df_m["code"].map(name_map).fillna(df_m["code"])
df_m = df_m.dropna(subset=["debt_ratio", "sector", "vol_all_pct"]).reset_index(drop=True)

print("\n==================== [1] 부채비율과 수익률 변동성 관계 ====================")
pearson_all = float(df_m["debt_ratio"].corr(df_m["vol_all_pct"], method="pearson"))
spearman_all = spearman_no_scipy(df_m["debt_ratio"], df_m["vol_all_pct"])
print(f"분석 종목 수: {len(df_m)} | 전체 Pearson r: {pearson_all:.4f} | 전체 Spearman rho: {spearman_all:.4f}")

df_m["debt_q"] = pd.qcut(df_m["debt_ratio"], 4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"], duplicates="drop")
q_sum = df_m.groupby("debt_q", observed=False, as_index=False).agg(
    n=("code", "count"),
    med_debt=("debt_ratio", "median"),
    mean_vol_all=("vol_all_pct", "mean"),
    med_vol_all=("vol_all_pct", "median"),
    mean_vol_crash=("vol_crash_pct", "mean"),
    mean_vol_norm=("vol_norm_pct", "mean"),
)
print("\n[전체 종목 부채비율 4분위별 변동성(%)]")
print(q_sum.round(3).to_string(index=False))

sec_rows = []
for sec, g in df_m.groupby("sector"):
    if len(g) < 10:
        continue
    r_p = float(g["debt_ratio"].corr(g["vol_all_pct"], method="pearson"))
    r_s = spearman_no_scipy(g["debt_ratio"], g["vol_all_pct"])
    med_d = g["debt_ratio"].median()
    hi = g[g["debt_ratio"] >= med_d]["vol_all_pct"].mean()
    lo = g[g["debt_ratio"] < med_d]["vol_all_pct"].mean()
    sec_rows.append({
        "sector": sec,
        "n": len(g),
        "pearson_r": r_p,
        "spearman_rho": r_s,
        "hi_debt_vol": hi,
        "lo_debt_vol": lo,
        "diff_hi_minus_lo": hi - lo,
    })

sec_df = pd.DataFrame(sec_rows)
print(f"\n검정 가능 업종 수(10종목+): {len(sec_df)} | 업종 내 Pearson 평균: {sec_df['pearson_r'].mean():.4f} (중앙값 {sec_df['pearson_r'].median():.4f})")
print(f"업종 내 Spearman 평균: {sec_df['spearman_rho'].mean():.4f} (중앙값 {sec_df['spearman_rho'].median():.4f}) | 양(+)의 Spearman 업종 비율: {(sec_df['spearman_rho'] > 0).mean()*100:.1f}%")

print("\n[업종 내 부채비율-변동성 양(+)의 관계가 강한 상위 8개 업종 (Spearman 기준)]")
print(sec_df.sort_values("spearman_rho", ascending=False).head(8).round(3).to_string(index=False))

print("\n==================== [2] 시장 급락 구간 vs 보통 구간 비교 ====================")
valid_cn = df_m.dropna(subset=["vol_crash_pct", "vol_norm_pct"]).copy()
valid_cn["vol_jump_pct"] = valid_cn["vol_crash_pct"] - valid_cn["vol_norm_pct"]
valid_cn["high_debt"] = valid_cn["debt_ratio"] >= valid_cn["debt_ratio"].median()

cn_grp = valid_cn.groupby("high_debt", as_index=False).agg(
    n=("code", "count"),
    med_debt=("debt_ratio", "median"),
    mean_vol_norm=("vol_norm_pct", "mean"),
    mean_vol_crash=("vol_crash_pct", "mean"),
    mean_vol_jump=("vol_jump_pct", "mean"),
    med_vol_jump=("vol_jump_pct", "median"),
    mean_ret_norm=("mean_ret_norm_pct", "mean"),
    mean_ret_crash=("mean_ret_crash_pct", "mean"),
)
cn_grp["group"] = np.where(cn_grp["high_debt"], "고부채(중앙값 이상)", "저부채(중앙값 미만)")
print(cn_grp[["group", "n", "med_debt", "mean_vol_norm", "mean_vol_crash", "mean_vol_jump", "med_vol_jump", "mean_ret_norm", "mean_ret_crash"]].round(3).to_string(index=False))

r_jump_p = float(valid_cn["debt_ratio"].corr(valid_cn["vol_jump_pct"], method="pearson"))
r_jump_s = spearman_no_scipy(valid_cn["debt_ratio"], valid_cn["vol_jump_pct"])
print(f"\n급락 시 변동성 급증폭(급락일 변동성 - 보통일 변동성)과 부채비율 상관계수: Pearson r = {r_jump_p:.4f} | Spearman rho = {r_jump_s:.4f}")
