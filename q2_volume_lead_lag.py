import glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 1. 데이터 로드 및 표준화
files = sorted(glob.glob(os.path.expanduser("~/parquet/*.parquet")))
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
df.columns = [c.lower() for c in df.columns]

vol_col = next((c for c in ["volume", "vol", "trading_volume", "trd_vol"] if c in df.columns), None)
if vol_col is None:
    raise ValueError(f"거래량 컬럼을 찾을 수 없습니다. 현재 컬럼: {list(df.columns)}")

df["date"] = pd.to_datetime(df["date"])
df["code"] = df["code"].astype(str)
df["close"] = pd.to_numeric(df["close"], errors="coerce")
df["vol"] = pd.to_numeric(df[vol_col], errors="coerce")

df = df.dropna(subset=["date", "code", "close", "vol"])
df = df[(df["close"] > 0) & (df["vol"] >= 0)].sort_values(["code", "date"]).reset_index(drop=True)

# 2. 종목별 일별 수익률, 이동평균 거래량, 미래 5/10/20일 수익률 계산
g = df.groupby("code", group_keys=False)
df["ret_1d"] = g["close"].pct_change()
df["prev_vol"] = g["vol"].shift(1)
df["vol_ma20"] = g["vol"].transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1))
df["vol_ratio_ma20"] = np.where(df["vol_ma20"] > 0, df["vol"] / df["vol_ma20"], np.nan)
df["vol_ratio_1d"] = np.where(df["prev_vol"] > 0, df["vol"] / df["prev_vol"], np.nan)

for h in [5, 10, 20]:
    df[f"fwd_ret_{h}d"] = g["close"].transform(lambda s: s.shift(-h) / s - 1.0)

# 극단적 수익률 이상치 제거(분할/오류 데이터 방어)
df = df[(df["ret_1d"].isna()) | (df["ret_1d"].abs() < 0.35)].copy()
for h in [5, 10, 20]:
    df.loc[df[f"fwd_ret_{h}d"].abs() > 2.0, f"fwd_ret_{h}d"] = np.nan

# 3. 거래량 급증 정의(3가지 기준)
defs = {
    "D1_MA20_2.0x": df["vol_ratio_ma20"] >= 2.0,
    "D2_MA20_3.0x": df["vol_ratio_ma20"] >= 3.0,
    "D3_PrevDay_2.5x": df["vol_ratio_1d"] >= 2.5,
}

base_ret = df["ret_1d"].dropna()
print("=== [0] 기준선: 전체 일별 수익률(1일) 및 미래 5·10·20일 수익률 ===")
for h in [5, 10, 20]:
    s = df[f"fwd_ret_{h}d"].dropna()
    print(
        f"전체 {h:2d}일 미래수익률: 평균 {s.mean()*100:+.2f}% | "
        f"중앙값 {s.median()*100:+.2f}% | 양(+)비율 {(s > 0).mean()*100:.1f}%"
    )

print("\n=== [1] 거래량 급증 정의별 당일 수익률 & 급증 뒤 5·10·20일 수익률 ===")
summary_rows = []
for name, mask in defs.items():
    sub = df[mask.fillna(False)]
    day0 = sub["ret_1d"].dropna()
    row = {
        "정의": name,
        "급증_건수": len(sub),
        "당일_ret_평균(%)": round(day0.mean() * 100, 2),
    }
    line_parts = [
        f"[{name}] 건수={len(sub):,} | 급증당일 평균={day0.mean()*100:+.2f}%"
    ]
    for h in [5, 10, 20]:
        fh = sub[f"fwd_ret_{h}d"].dropna()
        all_h = df[f"fwd_ret_{h}d"].dropna()
        diff_mean = (fh.mean() - all_h.mean()) * 100
        row[f"fwd_{h}d_평균(%)"] = round(fh.mean() * 100, 2)
        row[f"fwd_{h}d_중앙값(%)"] = round(fh.median() * 100, 2)
        row[f"fwd_{h}d_대비전체차이(%p)"] = round(diff_mean, 2)
        line_parts.append(
            f"{h}일후 평균={fh.mean()*100:+.2f}%(전체대비 {diff_mean:+.2f}%p, 중앙값={fh.median()*100:+.2f}%)"
        )
    summary_rows.append(row)
    print(" | ".join(line_parts))

sum_df = pd.DataFrame(summary_rows)

# 4. 급증 뒤 수익률 vs 급증 전(후행성 확인용) 수익률 비교
print("\n=== [2] 앞서는가(선행) vs 뒤따르는가(후행) 단서: 급증 전 5일 수익률 vs 급증 뒤 5·10·20일 수익률 ===")
df["pre_ret_5d"] = g["close"].transform(lambda s: s.shift(1) / s.shift(6) - 1.0)
for name, mask in defs.items():
    sub = df[mask.fillna(False)]
    pre5 = sub["pre_ret_5d"].dropna()
    post5 = sub["fwd_ret_5d"].dropna()
    post20 = sub["fwd_ret_20d"].dropna()
    print(
        f"[{name}] 급증전 5일 평균={pre5.mean()*100:+.2f}% | "
        f"급증후 5일 평균={post5.mean()*100:+.2f}% | "
        f"급증후 20일 평균={post20.mean()*100:+.2f}%"
    )

# 5. 급증 정의 변경 민감도(정의 간 순위/부호/수익률 차이)
print("\n=== [3] 급증 정의를 바꿨을 때 결과가 바뀌는가(민감도 요약) ===")
for h in [5, 10, 20]:
    col = f"fwd_{h}d_평균(%)"
    vals = sum_df.set_index("정의")[col]
    spread = vals.max() - vals.min()
    signs = "".join(["+" if v > 0 else "-" for v in vals])
    print(f"{h:2d}일 평균 범위: {vals.min():+.2f}% ~ {vals.max():+.2f}% (정의 간 폭 {spread:.2f}%p, 부호패턴={signs})")

# 6. 시각화 저장
kr_fonts = [
    f.name for f in font_manager.fontManager.ttflist
    if any(k in f.name for k in ["Nanum", "Malgun", "Noto Sans CJK", "AppleGothic"])
]
if kr_fonts:
    plt.rcParams["font.family"] = kr_fonts[0]
    t_txt = "거래량 급증 정의별 이후 5·10·20일 평균 수익률"
    y_txt = "평균 수익률 (%)"
else:
    t_txt = "Forward 5/10/20-Day Mean Return by Volume Surge Definition"
    y_txt = "Mean Return (%)"

plt.rcParams["axes.unicode_minus"] = False
horizons = [5, 10, 20]
x = np.arange(len(horizons))
width = 0.25

plt.figure(figsize=(8.5, 5))
for idx, r in sum_df.iterrows():
    ys = [r[f"fwd_{h}d_평균(%)"] for h in horizons]
    plt.bar(x + (idx - 1) * width, ys, width=width, label=r["정의"])

plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(x, [f"{h}일 후" for h in horizons])
plt.ylabel(y_txt)
plt.title(t_txt)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.expanduser("~/py_q2_vol_fwd_ret.png"), dpi=150)
plt.close()
print("\n완료: ~/py_q2_vol_fwd_ret.png 저장됨")
