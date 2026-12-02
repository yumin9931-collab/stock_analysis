import glob, os
import numpy as np
import pandas as pd

price_files = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet")))
fin_files = sorted(glob.glob(os.path.expanduser("~/fin_parquet/*.parquet")))
if not price_files or not fin_files:
    raise FileNotFoundError("parquet 또는 fin_parquet 파일이 없습니다.")

def clean_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

# 1. 종목명 및 대표 업종 매핑 로드
p_cols = ["code", "name", "sector"]
p_list = []
for f in price_files:
    avail = [c for c in pd.read_parquet(f, columns=None).columns if c.lower().strip() in p_cols]
    t = pd.read_parquet(f, columns=avail)
    t.columns = [c.lower().strip() for c in t.columns]
    p_list.append(t)

p_df = pd.concat(p_list, ignore_index=True)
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

# 2. 재무(fin_parquet) 로드 및 추정치/실적치 매칭
f_list = []
for f in fin_files:
    t = pd.read_parquet(f)
    t.columns = [c.lower().strip() for c in t.columns]
    f_list.append(t)

f_df = pd.concat(f_list, ignore_index=True)
f_df["code"] = f_df["code"].astype(str).str.strip().str.zfill(6)
f_df["f_date"] = pd.to_datetime(f_df["date"], errors="coerce")
f_df["period_s"] = f_df["period"].astype(str).str.strip() if "period" in f_df.columns else "ALL"
f_df["metric_s"] = f_df["metric"].astype(str).str.strip()
f_df["val_num"] = clean_num(f_df["value"])
if "name" in f_df.columns:
    f_name_map = (
        f_df.dropna(subset=["name"]).groupby(["code", "name"]).size().reset_index(name="n")
        .sort_values("n", ascending=False).drop_duplicates("code").set_index("code")["name"]
    )
    name_map = name_map.combine_first(f_name_map)

if "is_est" in f_df.columns:
    est_str = f_df["is_est"].astype(str).str.strip().str.lower()
    f_df["is_est_bool"] = est_str.isin(["true", "1", "1.0", "y", "yes", "est", "추정"])
else:
    f_df["is_est_bool"] = False

op_metrics = [
    m for m in f_df["metric_s"].dropna().unique()
    if ("영업이익" in m or "op_profit" in m.lower() or "operating_income" in m.lower())
    and ("률" not in m and "margin" not in m.lower() and "증가" not in m and "성장" not in m)
]
