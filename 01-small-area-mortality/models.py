"""세 가지 사망률 예측 모델.

D[r, x, t] = 지역 r, 연령군 x, 연도 t 의 사망자수
E[r, x, t] = 같은 칸의 위험노출량(평균 인구)
m = D / E  = 중앙사망률(central death rate)

1) LC-지역별 : 지역마다 Lee–Carter를 따로 적합 (작은 지역은 자료가 적어 흔들린다)
2) LC-통합×SMR : 전체를 합친 Lee–Carter 하나 + 지역별 표준화사망비(SMR, 실제/예상 사망)로 수준만 조정
                 (보험사가 표준 생명표에 자기 계약의 A/E 비율을 곱해 쓰는 방식과 같다)
3) 베이지안 계층모형 : 모든 지역을 한 모델로 적합하되, 지역 차이를 "공통 분포에서 나온 값"으로 두어
                 자료가 적은 지역은 전체 평균 쪽으로 당겨진다(부분 풀링, partial pooling)

모든 모델은 같은 출력 형식을 쓴다: 예측 사망률 표본 m_draws[s, r, x, h]
  (s = 시뮬레이션 표본, h = 예측 연도). 평균과 구간은 이 표본으로 계산한다.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Lee–Carter (1992): log m_{x,t} = a_x + b_x k_t
# ---------------------------------------------------------------------------
def fit_lee_carter(D: np.ndarray, E: np.ndarray, zero_fix: float = 0.5,
                   tol: float = 1e-12, max_iter: int = 5000) -> dict:
    """D, E: [x, t] 2차원. 가중최소제곱 Lee–Carter (Wilmoth, 1993).

    log m_{x,t} = a_x + b_x k_t 를 가중치 w = 사망자수로 둔 최소제곱으로 적합한다.
      - 원래 Lee–Carter(1992)의 특이값분해(SVD)는 모든 칸을 똑같이 믿는다. 작은 지역에서는
        사망자 1~2명짜리 칸의 log 값이 크게 흔들려서 b_x, k_t가 그 잡음을 따라간다.
      - 사망자수를 가중치로 쓰면 사망자가 적은(정보가 적은) 칸의 영향이 줄어든다.
      - 포아송 최대우도(Brouhns et al., 2002)는 0명인 칸이 많으면 k_t가 −∞로 가는 해로 빠질 수 있어서
        여기서는 쓰지 않았다 -> 생각해볼 질문 2.
    사망자가 0명인 칸은 log(0)을 피하려고 사망자수에 zero_fix(기본 0.5)를 더한다.
    알고리즘: SVD로 시작값을 잡고 a -> k -> b 순서로 가중 회귀를 반복한다.
    """
    D = np.asarray(D, float)
    y = np.log((D + zero_fix) / E)
    w = D + zero_fix
    U, S, Vt = np.linalg.svd(y - y.mean(1, keepdims=True), full_matrices=False)
    b, k = U[:, 0], S[0] * Vt[0]
    k, b = k * b.sum(), b / b.sum()
    rss_old = np.inf
    for _ in range(max_iter):
        a = (w * (y - b[:, None] * k[None, :])).sum(1) / w.sum(1)
        r = y - a[:, None]
        k = (w * b[:, None] * r).sum(0) / (w * b[:, None] ** 2).sum(0)
        a += b * k.mean()  # sum(k) = 0 이 되도록 평균을 a로 옮긴다
        k -= k.mean()
        r = y - a[:, None]
        b = (w * k[None, :] * r).sum(1) / (w * k[None, :] ** 2).sum(1)
        rss = (w * (y - a[:, None] - b[:, None] * k[None, :]) ** 2).sum()
        if abs(rss_old - rss) <= tol * max(rss, 1e-300):
            break
        rss_old = rss
    # 식별 조건: sum(b) = 1, sum(k) = 0
    k, b = k * b.sum(), b / b.sum()
    dk = np.diff(k)
    return dict(a=a, b=b, k=k, drift=dk.mean(), sigma=dk.std(ddof=1))


def forecast_lee_carter(fit: dict, horizon: int, n_sims: int, rng) -> np.ndarray:
    """k_t 를 드리프트 있는 랜덤워크로 예측한다. 반환: m_draws[s, x, h]

    표류항(drift) 추정 오차까지 넣는다: drift ~ N(drift_hat, sigma^2 / (T-1)).
    """
    T = len(fit["k"])
    drift = fit["drift"] + rng.normal(0, fit["sigma"] / np.sqrt(T - 1), (n_sims, 1))
    steps = drift + rng.normal(0, fit["sigma"], (n_sims, horizon))
    k_future = fit["k"][-1] + np.cumsum(steps, axis=1)  # [s, h]
    return np.exp(fit["a"][None, :, None] + fit["b"][None, :, None] * k_future[:, None, :])


def lc_separate(D, E, horizon, n_sims=1000, seed=0):
    """모델 1: 지역별 Lee–Carter. 반환 m_draws[s, r, x, h]"""
    rng = np.random.default_rng(seed)
    out = [forecast_lee_carter(fit_lee_carter(D[r], E[r]), horizon, n_sims, rng) for r in range(D.shape[0])]
    return np.stack(out, axis=1)


def lc_pooled_smr(D, E, horizon, n_sims=1000, seed=0, smr_years=5):
    """모델 2: 통합 Lee–Carter × 지역 SMR.

    SMR_r = (최근 smr_years년 실제 사망) / (통합 사망률로 계산한 예상 사망)
    """
    rng = np.random.default_rng(seed)
    fit = fit_lee_carter(D.sum(0), E.sum(0))
    m_pool = np.exp(fit["a"][:, None] + fit["b"][:, None] * fit["k"][None, :])  # 적합값 [x, t]
    recent = slice(-smr_years, None)
    expected = (E[:, :, recent] * m_pool[None, :, recent]).sum((1, 2))
    smr = D[:, :, recent].sum((1, 2)) / expected
    m = forecast_lee_carter(fit, horizon, n_sims, rng)  # [s, x, h]
    return m[:, None, :, :] * smr[None, :, None, None], smr


# ---------------------------------------------------------------------------
# 베이지안 계층모형 (PyMC)
#   D_{r,x,t} ~ Poisson(E_{r,x,t} · m_{r,x,t})
#   log m_{r,x,t} = α_x + a_r + u_{r,x} + β_x (κ_t + δ_r (t − t̄))
#     α_x : 공통 연령 패턴             β_x : 연령별 개선 민감도 (합 1)
#     κ_t : 공통 시간 지수 (드리프트 있는 랜덤워크)
#     a_r : 지역 수준 차이  ~ N(0, σ_a)  (합 0)
#     u_rx: 지역별 연령 패턴 차이 ~ N(0, σ_u) (연령 방향, 지역 방향 모두 합 0)
#     δ_r : 지역별 개선 속도 차이 ~ N(0, σ_δ) (합 0)
#   σ_a, σ_u, σ_δ 를 자료에서 함께 추정한다. 이게 "정보를 빌려 쓰는" 부분:
#   지역 차이가 작다고 판단되면 σ가 작아지고, 작은 지역의 추정치가 전체 쪽으로 당겨진다.
# ---------------------------------------------------------------------------
def build_bayes_model(D, E):
    import pymc as pm

    R, X, T = D.shape
    tc = np.arange(T) - (T - 1) / 2
    pooled_logm = np.log(D.sum((0, 2)) / E.sum((0, 2)))  # 연령별 전체 평균 로그사망률 (사전분포 중심)
    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=pooled_logm, sigma=1.0, shape=X)
        beta = pm.Dirichlet("beta", a=np.ones(X))
        mu_k = pm.Normal("mu_k", 0.0, 1.0)
        sigma_k = pm.HalfNormal("sigma_k", 1.0)
        steps = pm.Normal("k_steps", mu=mu_k, sigma=sigma_k, shape=T - 1)
        k_raw = pm.math.concatenate([np.zeros(1), pm.math.cumsum(steps)])
        kappa = pm.Deterministic("kappa", k_raw - k_raw.mean())

        sigma_a = pm.HalfNormal("sigma_a", 0.5)
        sigma_u = pm.HalfNormal("sigma_u", 0.3)
        sigma_d = pm.HalfNormal("sigma_d", 0.3)
        a = pm.ZeroSumNormal("a", sigma=sigma_a, shape=R)
        # u는 연령 방향, 지역 방향 모두 합 0. 그래야 지역 수준 a_r과 섞이지 않는다(식별 가능)
        u = pm.ZeroSumNormal("u", sigma=sigma_u, shape=(X, R), n_zerosum_axes=2)
        delta = pm.ZeroSumNormal("delta", sigma=sigma_d, shape=R)

        eta = (alpha[None, :, None] + a[:, None, None] + u.T[:, :, None]
               + beta[None, :, None] * (kappa[None, None, :] + delta[:, None, None] * tc[None, None, :]))
        pm.Poisson("deaths", mu=E * pm.math.exp(eta), observed=D)
    return model


def fit_bayes(D, E, draws=500, tune=1000, chains=4, seed=0, target_accept=0.9):
    import pymc as pm

    model = build_bayes_model(D, E)
    with model:
        idata = pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed,
                          target_accept=target_accept, progressbar=False)
    return idata


def _post(idata, name):
    v = idata.posterior[name].values  # [chain, draw, ...]
    return v.reshape((-1,) + v.shape[2:])


def bayes_fitted(idata, T):
    """적합 기간의 사망률 표본 m[s, r, x, t]"""
    alpha, beta, kappa = _post(idata, "alpha"), _post(idata, "beta"), _post(idata, "kappa")
    a, u, delta = _post(idata, "a"), _post(idata, "u"), _post(idata, "delta")
    tc = np.arange(T) - (T - 1) / 2
    eta = (alpha[:, None, :, None] + a[:, :, None, None] + np.swapaxes(u, 1, 2)[:, :, :, None]
           + beta[:, None, :, None] * (kappa[:, None, None, :] + delta[:, :, None, None] * tc[None, None, None, :]))
    return np.exp(eta)


def forecast_bayes(idata, T, horizon, seed=0):
    """사후분포 표본마다 κ를 랜덤워크로 이어 붙여 예측한다. 반환 m_draws[s, r, x, h]

    모수 불확실성(사후분포)과 미래 κ의 불확실성이 모두 들어간다.
    """
    rng = np.random.default_rng(seed)
    alpha, beta, kappa = _post(idata, "alpha"), _post(idata, "beta"), _post(idata, "kappa")
    a, u, delta = _post(idata, "a"), _post(idata, "u"), _post(idata, "delta")
    mu_k, sigma_k = _post(idata, "mu_k"), _post(idata, "sigma_k")
    S = alpha.shape[0]
    steps = mu_k[:, None] + sigma_k[:, None] * rng.standard_normal((S, horizon))
    k_future = kappa[:, -1:] + np.cumsum(steps, axis=1)  # [s, h]
    t_future = np.arange(T, T + horizon) - (T - 1) / 2
    eta = (alpha[:, None, :, None] + a[:, :, None, None] + np.swapaxes(u, 1, 2)[:, :, :, None]
           + beta[:, None, :, None] * (k_future[:, None, None, :] + delta[:, :, None, None] * t_future[None, None, None, :]))
    return np.exp(eta)


# ---------------------------------------------------------------------------
# 보험계리 지표: 65세 기대여명 (5세 간이생명표)
# ---------------------------------------------------------------------------
def life_expectancy(m: np.ndarray, ages: np.ndarray, at_age: int = 65) -> np.ndarray:
    """m[..., x]: 5세 연령군 중앙사망률, 마지막 연령군은 '이상'(open) 구간.

    q = n·m / (1 + (n − a)·m) 에서 a = n/2 (연령군 안에서 사망은 가운데에서 일어난다고 가정).
    마지막 구간의 생존연수 = l / m.
    """
    n = 5.0
    start = int(np.where(ages == at_age)[0][0])
    m = m[..., start:]
    q = np.clip(n * m / (1 + 0.5 * n * m), 0, 1)
    q[..., -1] = 1.0
    l = np.ones(m.shape[:-1] + (1,))
    lx = np.concatenate([l, np.cumprod(1 - q[..., :-1], axis=-1)], axis=-1)
    dx = lx * q
    Lx = n * (lx - dx) + 0.5 * n * dx
    Lx[..., -1] = lx[..., -1] / m[..., -1]
    return Lx.sum(-1)
