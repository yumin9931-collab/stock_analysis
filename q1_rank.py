import glob, os, re, pandas as pd, pyarrow.parquet as pq

NOISE = ("미분류", "출처", "에프앤가이드", "바로가기", "테마별", "동일업종", "재무정보", "업종명", "경쟁사", "주 업종")

def clean_sec(v):
    if v is None or pd.isna(v): return "미분류"
    s = re.sub(r"\s+", " ", str(v).strip().strip("()"))
    if not s or len(s) > 35 or s in ("미분류", "｜", "|", ":", "-") or any(k in s for k in NOISE):
        return "미분류"
    if re.fullmatch(r"\[?\d+\]?", s) or re.fullmatch(r"\d{1,2}/\d{1,2}(?:\s+\d{1,2}:\d{2})?", s):
        return "미분류"
    return s

def pick(cols, cands):
    lm = {c.lower(): c for c in cols}
    return next((lm[x.lower()] for x in cands if x.lower() in lm), None)
fps = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet"))) or sorted(glob.glob("parquet/*.parquet"))
dfs = []
for fp in fps:
    cols = pq.ParquetFile(fp).schema.names
    cd, cc, cn, cs, cm = [pick(cols, k) for k in [["date","dt","trd_dd"],["code","ticker","isu_cd"],["name","isu_nm"],["sector","raw_sector","업종"],["market_cap","mktcap_100mn","mcap"]]]
    if cd and cc and cm:
        sub = pq.read_table(fp, columns=list(dict.fromkeys([c for c in [cd,cc,cn,cs,cm] if c]))).to_pandas()
        sub = sub.rename(columns={cd:"date", cc:"code", cm:"mcap", **({cn:"name"} if cn else {}), **({cs:"sector"} if cs else {})})
        dfs.append(sub.assign(name=sub.get("name", sub["code"]), sector=sub.get("sector", "미분류")))

df = pd.concat(dfs, ignore_index=True)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["mcap"] = pd.to_numeric(df["mcap"], errors="coerce")
df["sec"] = df["sector"].apply(clean_sec)
df = df.dropna(subset=["date", "code", "mcap"])
vmap = df[df["sec"] != "미분류"].groupby("code")["sec"].agg(lambda s: s.value_counts().index[0])
df["sec"] = df["code"].map(vmap).fillna("미분류")

ds = sorted(df["date"].unique())
s_df = df[df["date"] == ds[0]].drop_duplicates("code").assign(r0=lambda x: x["mcap"].rank(ascending=False, method="min"))
e_df = df[df["date"] == ds[-1]].drop_duplicates("code").assign(r1=lambda x: x["mcap"].rank(ascending=False, method="min"))

t0 = set(s_df[s_df["r0"] <= 30]["code"])
t1_df = e_df[e_df["r1"] <= 30].sort_values("r1")
t1 = set(t1_df["code"])

print("1) 유지 종목 수:", len(t0 & t1), "/ 30")
print("2) 신규 진입 종목 & 업종:\n", t1_df[~t1_df["code"].isin(t0)][["r1","code","name","sec"]].to_string(index=False))
m = s_df[["code","sec","r0"]].merge(e_df[["code","r1"]], on="code")
m["shift"] = (m["r1"] - m["r0"]).abs()
print("3) 업종별 평균 순위 이동:\n", m[m["sec"]!="미분류"].groupby("sec")["shift"].agg(["count","mean"]).sort_values("mean", ascending=False).head(15).to_string())

