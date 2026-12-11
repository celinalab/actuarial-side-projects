"""모의(synthetic) 자료 만들기 — 실제 KOSIS 자료가 없을 때 코드 전체를 돌려보고 검증하는 용도.

정답(진짜 사망률)을 아는 자료를 만들어서, 모델이 그 정답을 얼마나 잘 맞추는지 확인한다.
파일은 KOSIS에서 내려받는 CSV와 같은 모양(CP949, 연도가 열, 단위 설명 줄, 도 합계 행,
'○○시 남구' 같은 구 행, 사망과 인구의 연령 구분이 다름)으로 저장해서 kosis_data.py 도 함께 시험한다.

※ 지역 이름(가상시1, 가상군7 …)과 숫자는 모두 지어낸 것이다. 실제 경상북도 자료가 아니다.

실행: python simulate.py            # data/synthetic/ 에 저장
      python simulate.py --seed 7   # 다른 난수로 다시 만들기
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "synthetic"

AGES = np.arange(0, 90, 5)  # 0, 5, ..., 85(이상)
# 연령별 기본 로그사망률 (한국 생명표와 비슷한 크기로 대략 맞춘 값, 정확한 수치 아님)
ALPHA = np.array([-7.3, -9.0, -8.8, -8.0, -7.6, -7.4, -7.1, -6.7, -6.3,
                  -5.8, -5.3, -4.9, -4.5, -4.0, -3.4, -2.8, -2.2, -1.5])
# 연령별 개선 민감도 (합이 1). 중장년층 개선이 빠르고 초고령층은 느리게
BETA = np.array([1.6, 1.2, 1.1, 1.0, 1.0, 1.1, 1.2, 1.3, 1.3,
                 1.3, 1.3, 1.2, 1.1, 1.0, 0.9, 0.7, 0.5, 0.3])
BETA = BETA / BETA.sum()


def make_truth(rng, n_years=24, first_year=2000):
    cities = [f"가상시{i}" for i in range(1, 11)]
    counties = [f"가상군{i}" for i in range(1, 13)]
    regions = cities + counties
    R, X, T = len(regions), len(AGES), n_years
    years = np.arange(first_year, first_year + T)

    # 연말 인구: 시는 5만~50만, 군은 1만~7만. 군은 고령화되고 인구가 줄어든다
    size = np.r_[rng.uniform(5e4, 5e5, 10), rng.uniform(1e4, 7e4, 12)]
    size[cities.__len__() + 6] = 4.2e4  # 가상군7: 인구 약 4만의 작은 군 (그림에서 강조)
    rural = np.r_[np.zeros(10), np.ones(12)]
    young = np.exp(-0.02 * AGES)
    old = np.exp(-((AGES - 60) / 22.0) ** 2) + 0.35
    old[-2:] *= [0.8, 0.6]  # 80세 이상은 사망으로 인원이 줄어든다
    shape = (1 - rural)[:, None] * young[None, :] + rural[:, None] * old[None, :]
    shape = shape / shape.sum(1, keepdims=True)
    trend = np.where(rural == 1, -0.012, 0.002)  # 연간 인구 증감률
    pop = np.empty((R, X, T + 1))  # T+1: 첫해 전년도 말 인구 포함
    for s in range(T + 1):
        drift_age = 1 + rural[:, None] * 0.015 * s * (AGES[None, :] >= 60)  # 군 지역 고령층 비중 증가
        pop[:, :, s] = size[:, None] * shape * np.exp(trend[:, None] * s) * drift_age
    pop = np.round(pop * rng.uniform(0.97, 1.03, pop.shape))
    E = (pop[:, :, 1:] + pop[:, :, :-1]) / 2  # 위험노출량

    # 진짜 사망률: log m = α_x + a_r + u_rx + β_x (κ_t + δ_r (t - t̄)) + 작은 잡음
    a = rng.normal(0, 0.12, R) + 0.10 * rural
    a -= a.mean()
    u = rng.normal(0, 0.08, (R, X))
    u -= u.mean(0, keepdims=True)
    delta = rng.normal(0, 0.12, R)
    delta -= delta.mean()
    kappa = np.r_[0, np.cumsum(rng.normal(-0.36, 0.25, T - 1))]
    kappa -= kappa.mean()
    tc = np.arange(T) - (T - 1) / 2
    eta = (ALPHA[None, :, None] + a[:, None, None] + u[:, :, None]
           + BETA[None, :, None] * (kappa[None, None, :] + delta[:, None, None] * tc[None, None, :]))
    m_smooth = np.exp(eta)  # 모형 구조만 있는 사망률
    m = m_smooth * np.exp(rng.normal(0, 0.03, (R, X, T)))  # 모형에 없는 칸별 잡음까지 넣은 진짜 사망률
    D = rng.poisson(E * m)
    truth = dict(regions=np.array(regions), ages=AGES, years=years, m=m, m_smooth=m_smooth, a=a, u=u,
                 delta=delta, kappa=kappa, alpha=ALPHA, beta=BETA)
    return D, pop, E, truth


def _death_age_labels():
    return ["0세", "1 - 4세"] + [f"{x} - {x + 4}세" for x in range(5, 85, 5)] + ["85세 이상"]


def _pop_age_labels():
    return [f"{x} - {x + 4}세" for x in range(0, 100, 5)] + ["100세 이상"]


def write_kosis_like(D, pop, truth, rng, out=OUT):
    """KOSIS에서 받은 것과 같은 모양의 CSV 두 개를 저장한다."""
    regions, years = list(truth["regions"]), truth["years"]
    out.mkdir(parents=True, exist_ok=True)

    # 사망자수: 0~4세는 '0세'와 '1 - 4세'로 나뉨, 85세 이상은 하나
    rows = []
    for r, reg in enumerate(regions):
        d0 = rng.binomial(D[r, 0, :], 0.7)
        series = [d0, D[r, 0, :] - d0] + [D[r, x, :] for x in range(1, 18)]
        for lab, s in zip(_death_age_labels(), series):
            rows.append([reg, "계", lab] + [("-" if v == 0 else int(v)) for v in s])
    # 가상시1 은 남구/북구 행도 함께 넣는다 (KOSIS처럼). 시 행이 있으므로 로더가 구 행을 버려야 함
    sub = [r for r in rows if r[0] == "가상시1"]
    for gu, frac in (("남구", 0.45), ("북구", 0.55)):
        for r in sub:
            rows.append([f"가상시1 {gu}", r[1], r[2]] +
                        [("-" if v == "-" else int(round(v * frac))) for v in r[3:]])
    total = [["가상도", "계", "계"] + [int(D[:, :, t].sum()) for t in range(len(years))]]
    cols = ["행정구역(시군구)별", "성별", "연령(5세)별"] + [f"{y} 년" for y in years]
    df = pd.DataFrame(total + rows, columns=cols)
    unit = pd.DataFrame([["행정구역(시군구)별", "성별", "연령(5세)별"] + ["사망자수 (명)"] * len(years)], columns=cols)
    pd.concat([unit, df]).to_csv(out / "deaths.csv", index=False, encoding="cp949")

    # 주민등록인구(연말): 85세 이상을 85-89, 90-94, 95-99, 100+ 로 나눠서 저장, 연도는 첫해 전년 말부터
    pyears = np.r_[years[0] - 1, years]
    rows = []
    for r, reg in enumerate(regions):
        for x in range(17):
            rows.append([reg, "계", _pop_age_labels()[x]] + [int(v) for v in pop[r, x, :]])
        top = pop[r, 17, :]
        parts = np.vstack([np.floor(top * f) for f in (0.55, 0.30, 0.12)])
        parts = np.vstack([parts, top - parts.sum(0)])
        for lab, s in zip(_pop_age_labels()[17:], parts):
            rows.append([reg, "계", lab] + [int(v) for v in s])
    cols = ["행정구역(시군구)별", "성별", "연령별"] + [f"{y} 년" for y in pyears]
    pd.DataFrame(rows, columns=cols).to_csv(out / "population.csv", index=False, encoding="cp949")
    np.savez(out / "truth.npz", **truth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    D, pop, E, truth = make_truth(rng)
    write_kosis_like(D, pop, truth, rng)
    print(f"모의 자료 저장: {OUT} (지역 {D.shape[0]}개, 연령군 {D.shape[1]}개, {D.shape[2]}년, 총 사망 {D.sum():,}명)")


if __name__ == "__main__":
    main()
