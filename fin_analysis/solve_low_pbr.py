import glob, os, time
import numpy as np
import pandas as pd

t0 = time.time()
def log(msg):
    print(f"[{time.time()-t0:5.1f}s] {msg}", flush=True)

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

# 1. 주가 데이터 로드 (시작가·종가·업종 및 보조 PBR/ROE 컬럼 확인)
p_list = []
for f in price_files:
    all_cols = list(pd.read_parquet(f, columns=None).columns)
    keep_cols = [
        c for c in all_cols
        if c.lower().strip() in ("date", "code", "name", "sector", "close", "pbr", "roe")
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

main_sec = (
    p_df.groupby(["code", "sector"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["sector"]
)
name_map = (
    p_df.groupby(["code", "name"]).size().reset_index(name="n")
    .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["name"]
)

# 종목별 시작(초기) 가격 및 종료(2년 반 뒤) 가격
start_p = p_df.groupby("code", as_index=False).first()[["code", "date", "close"]].rename(
    columns={"date": "start_date", "close": "start_close"}
)
end_p = p_df.groupby("code", as_index=False).last()[["code", "date", "close"]].rename(
    columns={"date": "end_date", "close": "end_close"}
)
ret_df = pd.merge(start_p, end_p, on="code", how="inner")
ret_df["hold_days"] = (ret_df["end_date"] - ret_df["start_date"]).dt.days
# 최소 1년(365일) 이상 관측된 종목만 2.5년 장기 추적 대상으로 유지
ret_df = ret_df[ret_df["hold_days"] >= 365].copy()
ret_df["cum_ret_pct"] = ((ret_df["end_close"] / ret_df["start_close"]) - 1.0) * 100.0
ret_df["sector"] = ret_df["code"].map(main_sec)
ret_df["name"] = ret_df["code"].map(name_map).fillna(ret_df["code"])
log(f"주가 2.5년 수익률 정리 완료 (추적 가능 {len(ret_df)}개 종목)")

# 2. 초기 및 말기 PBR, 초기 ROE 추출 (fin_parquet 우선, 없으면 parquet 컬럼 활용)
pbr_start_map, pbr_end_map, roe_start_map = pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)

if fin_files:
    f_list = []
    for f in fin_files:
        t = pd.read_parquet(f)
        t.columns = [str(c).lower().strip() for c in t.columns]
        if "metric" in t.columns:
            m = t["metric"].astype(str).str.strip().str.upper()
            mask = m.isin(["PBR", "ROE"]) | m.str.contains("PBR|주가순자산|ROE|자기자본이익률", na=False)
            t = t[mask]
        if len(t) > 0:
            f_list.append(t)
    if f_list:
        f_df = pd.concat(f_list, ignore_index=True)
        del f_list
        f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
        f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce") if "date" in f_df.columns else pd.NaT
        f_df["metric_u"] = f_df["metric"].astype(str).str.strip().str.upper()
        f_df["val_num"] = clean_num(f_df["value"])
        if "is_est" in f_df.columns:
            est_b = f_df["is_est"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "y", "yes", "est", "추정"])
            # 실제 확정/스냅샷 우선 사용
            if (~est_b).sum() > 0:
                f_df = f_df[~est_b].copy()

        pbr_sub = f_df[f_df["metric_u"].str.contains("PBR|주가순자산", na=False)].dropna(subset=["code", "f_date", "val_num"]).sort_values(["code", "f_date"])
        # 이상치 제거 (PBR > 0 and PBR <= 100)
        pbr_sub = pbr_sub[(pbr_sub["val_num"] > 0) & (pbr_sub["val_num"] <= 100)]
        if len(pbr_sub) > 0:
            # 초기 PBR: 종목별 첫 관측 구간(첫 3개 스냅샷 중앙값) / 말기 PBR: 마지막 관측 구간(마지막 3개 스냅샷 중앙값)
            pbr_start_map = pbr_sub.groupby("code")["val_num"].apply(lambda s: float(s.head(3).median()))
            pbr_end_map = pbr_sub.groupby("code")["val_num"].apply(lambda s: float(s.tail(3).median()))

        roe_sub = f_df[f_df["metric_u"].str.contains("ROE|자기자본이익률", na=False)].dropna(subset=["code", "f_date", "val_num"]).sort_values(["code", "f_date"])
        roe_sub = roe_sub[(roe_sub["val_num"] >= -500) & (roe_sub["val_num"] <= 500)]
        if len(roe_sub) > 0:
            roe_start_map = roe_sub.groupby("code")["val_num"].apply(lambda s: float(s.head(3).median()))

if len(pbr_start_map) == 0 and "pbr" in p_df.columns:
    p_pbr = p_df[["code", "date", "pbr"]].copy()
    p_pbr["pbr"] = clean_num(p_pbr["pbr"])
    p_pbr = p_pbr[(p_pbr["pbr"] > 0) & (p_pbr["pbr"] <= 100)].sort_values(["code", "date"])
    pbr_start_map = p_pbr.groupby("code")["pbr"].apply(lambda s: float(s.head(5).median()))
    pbr_end_map = p_pbr.groupby("code")["pbr"].apply(lambda s: float(s.tail(5).median()))

if len(roe_start_map) == 0 and "roe" in p_df.columns:
    p_roe = p_df[["code", "date", "roe"]].copy()
    p_roe["roe"] = clean_num(p_roe["roe"])
    p_roe = p_roe[(p_roe["roe"] >= -500) & (p_roe["roe"] <= 500)].sort_values(["code", "date"])
    roe_start_map = p_roe.groupby("code")["roe"].apply(lambda s: float(s.head(5).median()))

del p_df
log(f"PBR/ROE 추출 완료 (초기 PBR: {len(pbr_start_map)}종목, 초기 ROE: {len(roe_start_map)}종목)")

ret_df["pbr_start"] = ret_df["code"].map(pbr_start_map)
ret_df["pbr_end"] = ret_df["code"].map(pbr_end_map)
ret_df["roe_start"] = ret_df["code"].map(roe_start_map)

base = ret_df.dropna(subset=["sector", "pbr_start", "cum_ret_pct"]).copy()
base["is_low_pbr"] = (base["pbr_start"] > 0) & (base["pbr_start"] < 1.0)
low_df = base[base["is_low_pbr"]].copy()

# ------------------------------------------------------------------------------
# (1) 업종 안 저PBR(PBR < 1) 종목의 수와 비중
# ------------------------------------------------------------------------------
print("\n==================== [1] 저PBR(PBR < 1) 종목의 수와 비중 ====================")
tot_n = len(base)
low_n = len(low_df)
print(f"전체 유효 종목 수: {tot_n}개 | 초기 저PBR(PBR < 1) 종목 수: {low_n}개 ({low_n/tot_n*100:.1f}%)")
print(f"전체 종목 2.5년 수익률: 평균 {base['cum_ret_pct'].mean():.2f}% (중앙값 {base['cum_ret_pct'].median():.2f}%)")
print(f"저PBR 종목 2.5년 수익률: 평균 {low_df['cum_ret_pct'].mean():.2f}% (중앙값 {low_df['cum_ret_pct'].median():.2f}%)")
high_df = base[~base["is_low_pbr"]]
print(f"비저PBR(PBR>=1) 수익률: 평균 {high_df['cum_ret_pct'].mean():.2f}% (중앙값 {high_df['cum_ret_pct'].median():.2f}%)")

sec_pbr = (
    base.groupby("sector", as_index=False)
    .agg(
        total_n=("code", "count"),
        low_pbr_n=("is_low_pbr", "sum"),
        low_pbr_share_pct=("is_low_pbr", lambda s: float(s.mean() * 100.0)),
    )
)
low_sec_ret = low_df.groupby("sector", as_index=False).agg(
    low_mean_ret=("cum_ret_pct", "mean"),
    low_med_ret=("cum_ret_pct", "median"),
)
sec_pbr = sec_pbr.merge(low_sec_ret, on="sector", how="left")
sec_pbr = sec_pbr[sec_pbr["total_n"] >= 15].reset_index(drop=True)

print("\n[저PBR 비중이 높은 주요 업종 Top 8 (15종목 이상)]")
print(sec_pbr.sort_values("low_pbr_share_pct", ascending=False).head(8).round(2).to_string(index=False))

print("\n[저PBR 종목 2.5년 평균 수익률이 높은 주요 업종 Top 8 (15종목+ & 저PBR 5종목+)]")
sec_pbr_sub = sec_pbr[sec_pbr["low_pbr_n"] >= 5]
print(sec_pbr_sub.sort_values("low_mean_ret", ascending=False).head(8).round(2).to_string(index=False))

# ------------------------------------------------------------------------------
# (2) 저PBR 종목 중 ROE가 양수인 종목과 음수인 종목의 이후 수익률 차이
# ------------------------------------------------------------------------------
print("\n==================== [2] 저PBR 내 ROE 양수 vs 음수 이후 수익률 차이 ====================")
roe_valid = low_df.dropna(subset=["roe_start"]).copy()
if len(roe_valid) > 0:
    roe_valid["roe_group"] = np.where(roe_valid["roe_start"] > 0, "ROE 양수(>0)", "ROE 음수/0(<=0)")
    roe_sum = (
        roe_valid.groupby("roe_group", as_index=False)
        .agg(
            n=("code", "count"),
            share_pct=("code", lambda s: float(len(s) / len(roe_valid) * 100.0)),
            med_pbr_start=("pbr_start", "median"),
            med_roe_start=("roe_start", "median"),
            mean_ret_pct=("cum_ret_pct", "mean"),
            med_ret_pct=("cum_ret_pct", "median"),
            win_rate_pct=("cum_ret_pct", lambda s: float((s > 0).mean() * 100.0)),
        )
    )
    print(roe_sum.round(2).to_string(index=False))
else:
    print("저PBR 종목 중 유효한 초기 ROE 데이터를 찾지 못했습니다.")

# ------------------------------------------------------------------------------
# (3) 저PBR이 해소된 종목(PBR >= 1)과 그대로인 종목(PBR < 1) 비교
# ------------------------------------------------------------------------------
print("\n==================== [3] 2년 반 뒤 저PBR 해소(PBR >= 1) vs 유지(PBR < 1) ====================")
end_valid = low_df.dropna(subset=["pbr_end"]).copy()
if len(end_valid) > 0:
    end_valid["pbr_status"] = np.where(end_valid["pbr_end"] >= 1.0, "저PBR 해소(말기 PBR>=1)", "저PBR 유지(말기 PBR<1)")
    end_sum = (
        end_valid.groupby("pbr_status", as_index=False)
        .agg(
            n=("code", "count"),
            share_pct=("code", lambda s: float(len(s) / len(end_valid) * 100.0)),
            med_pbr_start=("pbr_start", "median"),
            med_pbr_end=("pbr_end", "median"),
            med_roe_start=("roe_start", "median"),
            mean_ret_pct=("cum_ret_pct", "mean"),
            med_ret_pct=("cum_ret_pct", "median"),
            win_rate_pct=("cum_ret_pct", lambda s: float((s > 0).mean() * 100.0)),
        )
    )
    print(end_sum.round(2).to_string(index=False))

    print("\n[저PBR 해소 비율이 높은 주요 업종 Top 8 (저PBR 10종목 이상)]")
    end_valid["is_escaped"] = end_valid["pbr_end"] >= 1.0
    esc_sec = (
        end_valid.groupby("sector", as_index=False)
        .agg(
            low_n=("code", "count"),
            escaped_n=("is_escaped", "sum"),
            escape_rate_pct=("is_escaped", lambda s: float(s.mean() * 100.0)),
            mean_ret_all=("cum_ret_pct", "mean"),
        )
    )
    esc_sec = esc_sec[esc_sec["low_n"] >= 10].sort_values("escape_rate_pct", ascending=False)
    print(esc_sec.head(8).round(2).to_string(index=False))
else:
    print("저PBR 종목의 말기 PBR 데이터를 찾지 못했습니다.")

