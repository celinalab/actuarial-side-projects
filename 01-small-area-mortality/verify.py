"""직접 구현한 부분이 맞는지 정답을 아는 상황에서 확인한다.

1) 자료 정리: KOSIS 모양의 작은 표를 읽었을 때 성별·연령 처리와 두 인구 파일 합치기가 맞는지,
   그리고 data/raw/ 의 실제 파일에서 연령군 합이 '계' 행과 같은지
2) Lee–Carter: 잡음 없는 Lee–Carter 식에서 a, b, k를 정확히 되찾는지 (가중최소제곱)
3) 기대여명: 사망률이 일정(m = 0.05)하면 65세 기대여명이 정확히 1/m = 20년인지
4) 베이지안 모델: 모델 식대로 만든 가상 자료(정답을 아는 자료)에서 진짜 사망률이
   90% 사후구간에 약 90% 들어가는지, 지역 차이의 크기(σ_a, σ_δ)를 되찾는지 (약 1분, --quick 이면 생략)

실행: python verify.py
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from kosis_data import to_long
from models import bayes_fitted, fit_bayes, fit_lee_carter, life_expectancy

HERE = Path(__file__).resolve().parent


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        sys.exit(1)


ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="베이지안 검증(약 1분) 생략")
args = ap.parse_args()

# ---------------------------------------------------------------- 1) 자료 정리
with tempfile.TemporaryDirectory() as tmp:
    # 성별이 항목('남자인구수 (명)')으로 나뉘고, '80세 이상'과 '80 - 84세'가 함께 있는 표
    p = Path(tmp) / "pop_items.csv"
    pd.DataFrame([["행정구역(시군구)별", "연령별", "2020", "2020", "2020", "2020"],
                  ["행정구역(시군구)별", "연령별", "총인구수 (명)", "남자인구수 (명)", "여자인구수 (명)", "성비"],
                  ["가군", "80 - 84세", "100", "40", "60", "66.7"],
                  ["가군", "80세 이상", "150", "55", "95", "57.9"],
                  ["가군", "85세 이상", "50", "15", "35", "42.9"]]).to_csv(p, index=False, header=False, encoding="cp949")
    raw = pd.read_csv(p, encoding="cp949", dtype=str)
    long = to_long(raw, "pop")
    check(set(long["sex"]) == {"total", "male", "female"} and len(long) == 9,
          "성별이 항목으로 나뉜 인구표를 읽고 성비 열은 버린다")
    from kosis_data import drop_overlapping_open_ages
    kept = set(drop_overlapping_open_ages(long)["age_label"])
    check(kept == {"80 - 84세", "85세 이상"}, "'80세 이상'처럼 겹치는 연령 행은 버린다")

    # 연앙인구 표가 두 기간(…~2023, 2023~)으로 나뉜 경우: 합치고, 겹치는 2023년은 한 번만, 노출량 = 연앙인구
    from kosis_data import load_population
    hdr = ["성별", "연령(5세)별", "시군구별", "항목", "단위"]
    f1, f2 = Path(tmp) / "pop_a.csv", Path(tmp) / "pop_b.csv"
    pd.DataFrame([["남자", "80 - 84세", "가군", "주민등록연앙인구[명]", "명", "10", "11"],
                  ["남자", "85세 이상", "가군", "주민등록연앙인구[명]", "명", "5", "6"]],
                 columns=hdr + ["2022 년", "2023 년"]).to_csv(f1, index=False, encoding="cp949")
    pd.DataFrame([["남자", "80 - 84세", "가군", "주민등록연앙인구[명]", "명", "11", "12"],
                  ["남자", "85세 이상", "가군", "주민등록연앙인구[명]", "명", "6", "7"]],
                 columns=hdr + ["2023 년", "2024 년"]).to_csv(f2, index=False, encoding="cp949")
    pp = load_population([f1, f2])
    check(len(pp) == 6 and pp.loc[pp["year"] == 2023, "pop"].tolist() == [11, 6],
          "기간이 나뉜 연앙인구 파일 두 개를 겹치는 해 없이 합친다")

# 실제 KOSIS 사망 파일이 있으면: 연령군을 모두 더한 값(+연령미상) = 파일의 '계' 행
real = HERE / "data" / "raw" / "deaths.csv"
if real.exists():
    from kosis_data import age_group, clean_regions, drop_overlapping_open_ages, read_csv_any
    d = clean_regions(to_long(read_csv_any(real), "deaths"), "경상북도")
    total_row = d[d["age_label"] == "계"].set_index(["region", "sex", "year"])["deaths"]
    d = drop_overlapping_open_ages(d)
    d = d[d["age_label"] != "계"]  # 연령군 + 연령미상
    sums = d.groupby(["region", "sex", "year"])["deaths"].sum(min_count=1)
    gap = (total_row - sums).dropna()
    check(len(gap) > 0 and (gap == 0).all(),
          f"실제 KOSIS 사망 파일: 연령군 합 = '계' 행 ({len(gap)}개 지역·성·연도, '80세 이상' 중복 제외 후)")

# 실제 연앙인구 파일이 있으면: 연령군 합 = '계' 행
for pf in sorted((HERE / "data" / "raw").glob("population*.csv")):
    from kosis_data import age_group, clean_regions, drop_overlapping_open_ages, read_csv_any
    p = clean_regions(to_long(read_csv_any(pf), "pop"), "경상북도")
    total_row = p[p["age_label"] == "계"].groupby(["region", "sex", "year"])["pop"].sum()
    p = drop_overlapping_open_ages(p)
    p = p[p["age_label"] != "계"]
    sums = p.groupby(["region", "sex", "year"])["pop"].sum(min_count=1)
    gap = (total_row - sums).dropna()
    check(len(gap) > 0 and (gap.abs() < 1e-6).all(),
          f"실제 KOSIS 인구 파일 {pf.name}: 연령군 합 = '계' 행 ({len(gap)}개 지역·성·연도)")

# ---------------------------------------------------------------- 2) Lee–Carter
X, T = 18, 20
a_true = np.linspace(-9, -1.5, X)
b_true = np.linspace(2, 1, X)
b_true /= b_true.sum()
k_true = np.linspace(8, -8, T) + np.sin(np.arange(T))
k_true -= k_true.mean()
m_exact = np.exp(a_true[:, None] + b_true[:, None] * k_true[None, :])
Ex = np.full((X, T), 1e6)
fit = fit_lee_carter(m_exact * Ex, Ex, zero_fix=0.0)
check(np.allclose(fit["a"], a_true) and np.allclose(fit["b"], b_true) and np.allclose(fit["k"], k_true),
      "가중최소제곱 Lee–Carter가 잡음 없는 자료에서 a, b, k를 정확히 되찾는다")

# ---------------------------------------------------------------- 3) 기대여명
e65 = life_expectancy(np.full(18, 0.05), np.arange(0, 90, 5))
check(abs(e65 - 20) < 1e-9, f"사망률 일정(0.05)일 때 65세 기대여명 = 20년 (계산값 {e65:.6f})")

# ---------------------------------------------------------------- 4) 베이지안
if args.quick:
    print("SKIP 베이지안 검증 (--quick)")
    sys.exit(0)
rng = np.random.default_rng(2026)
R, X, T = 15, 18, 20
alpha = np.array([-7.3, -9.0, -8.8, -8.0, -7.6, -7.4, -7.1, -6.7, -6.3,
                  -5.8, -5.3, -4.9, -4.5, -4.0, -3.4, -2.8, -2.2, -1.5])
beta = np.linspace(1.5, 0.5, X)
beta /= beta.sum()
kappa = np.cumsum(rng.normal(-0.36, 0.25, T))
kappa -= kappa.mean()
a_true = rng.normal(0, 0.12, R)
d_true = rng.normal(0, 0.12, R)
u_true = rng.normal(0, 0.08, (R, X))
tc = np.arange(T) - (T - 1) / 2
log_m = (alpha[None, :, None] + a_true[:, None, None] + u_true[:, :, None]
         + beta[None, :, None] * (kappa[None, None, :] + d_true[:, None, None] * tc[None, None, :]))
size = np.exp(rng.uniform(np.log(1e4), np.log(5e5), R))  # 인구 1만~50만 명
share = np.linspace(1.2, 0.3, X)
share /= share.sum()
E_syn = size[:, None, None] * share[None, :, None] * np.ones(T)
D_syn = rng.poisson(E_syn * np.exp(log_m)).astype(float)
idata = fit_bayes(D_syn, E_syn, draws=500, tune=1000, chains=4, seed=1)
lo, hi = np.percentile(np.log(bayes_fitted(idata, T)), [5, 95], axis=0)
cover = ((log_m >= lo) & (log_m <= hi)).mean()
check(0.85 <= cover <= 0.95, f"진짜 사망률의 90% 사후구간 포함률 {100 * cover:.1f}% (85~95%면 통과)")
for name, true_v in (("sigma_a", np.std(a_true, ddof=1)), ("sigma_d", np.std(d_true, ddof=1))):
    sv = idata.posterior[name].values.ravel()
    lo_s, hi_s = np.percentile(sv, [5, 95])
    check(lo_s <= true_v <= hi_s, f"{name}: 실제 지역 간 표준편차 {true_v:.3f} 가 90% 구간 [{lo_s:.3f}, {hi_s:.3f}] 안에 있다")
print("모든 검증 통과")
