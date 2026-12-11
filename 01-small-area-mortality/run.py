"""소지역 사망률 예측: Lee–Carter vs 베이지안 계층모형 비교 (백테스트)

마지막 몇 해(--holdout)를 가려두고 그 전 자료로만 세 모델을 적합한 뒤,
가려둔 해의 실제 사망자수를 얼마나 잘 맞추는지 비교한다.
그다음 전체 자료로 다시 적합해 앞으로 --future 년을 예측한다.

실행:
    python simulate.py && python run.py --data synthetic     # 모의 자료 (정답을 아는 검증용)
    python run.py --data kosis                               # data/raw/ 의 실제 KOSIS 자료
    python run.py --data kosis --sex male --highlight 청도군
    python run.py --data kosis --holdout 3 --future 10
    python run.py --data kosis --last-year 2019 --future 0  # 코로나 이전 구간만으로 백테스트

결과: output/<data>_<sex>/ 에 metrics.csv, region_errors.csv, e65.csv, 그림 3개
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kosis_data import build_dataset, to_arrays
from models import (bayes_fitted, fit_bayes, forecast_bayes, lc_pooled_smr,
                    lc_separate, life_expectancy)

HERE = Path(__file__).resolve().parent
MODEL_NAMES = ["LC-지역별", "LC-통합×SMR", "베이지안"]
from matplotlib import font_manager

# 한글 글꼴: 설치된 것 중 첫 번째를 쓴다 (Windows=맑은 고딕, Mac=AppleGothic, 그 밖=나눔고딕)
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR")
                                    if f in _installed), "DejaVu Sans")
plt.rcParams["axes.unicode_minus"] = False


def load(args):
    if args.data == "synthetic":
        d, p, prov = HERE / "data/synthetic/deaths.csv", HERE / "data/synthetic/population.csv", "가상도"
    else:
        pops = args.pop or sorted(str(f) for f in (HERE / "data/raw").glob("population*.csv"))
        if not pops:
            raise SystemExit("data/raw/ 에 population*.csv 인구 파일이 없습니다. data/README.md 를 보세요.")
        d, p, prov = Path(args.deaths), pops, args.province
    kind = "yearend" if args.data == "synthetic" else "midyear"  # 모의 자료는 연말 인구로 만들었다
    df = build_dataset(d, p, province=prov, drop_regions=tuple(args.drop), pop_kind=kind)
    if args.first_year:
        df = df[df["year"] >= args.first_year]
    if args.last_year:
        df = df[df["year"] <= args.last_year]
    return to_arrays(df, sex=args.sex)


def death_draws(m, E, rng):
    """사망률 표본 m[s, r, x, h] -> 지역·연도별 총 사망자수 표본 [s, r, h] (포아송 잡음 포함)"""
    mu = (m * E[None]).sum(2)
    return rng.poisson(mu)


def poisson_deviance(D, mu):
    term = np.where(D > 0, D * np.log(np.where(D > 0, D, 1) / mu), 0.0)
    return 2 * (term - (D - mu)).sum() / D.size


def evaluate(models, D_test, E_test, sizes, rng, truth_m=None):
    rows, region_rows = [], []
    small = sizes <= np.quantile(sizes, 1 / 3)
    for name, m in models.items():
        mu_cell = (m * E_test[None]).mean(0)  # 칸별 예측 사망자수 평균
        tot_obs = D_test.sum(1)  # [r, h]
        tot_draws = death_draws(m, E_test, rng)
        tot_mean = tot_draws.mean(0)
        lo, hi = np.percentile(tot_draws, [5, 95], axis=0)
        ape = np.abs(tot_mean - tot_obs) / tot_obs
        row = {"모델": name,
               "포아송 이탈도(칸 평균)": poisson_deviance(D_test, mu_cell),
               "지역 사망자수 MAPE(%)": 100 * ape.mean(),
               "평균 편향(%)": 100 * ((tot_mean - tot_obs) / tot_obs).mean(),
               "작은 지역 MAPE(%)": 100 * ape[small].mean(),
               "90% 구간 포함률(%)": 100 * ((tot_obs >= lo) & (tot_obs <= hi)).mean(),
               "90% 구간 평균 폭(명)": (hi - lo).mean()}
        if truth_m is not None:  # 모의 자료: 진짜 사망률과의 거리 (관측 잡음이 없는 기준)
            row["진짜 log m RMSE"] = np.sqrt(((np.log(m.mean(0)) - np.log(truth_m)) ** 2).mean())
        rows.append(row)
        for r in range(D_test.shape[0]):
            region_rows.append({"모델": name, "지역": r, "MAPE(%)": 100 * ape[r].mean()})
    return pd.DataFrame(rows).round(3), pd.DataFrame(region_rows)


def asdr(m, E_std):
    """연령표준화 사망률(인구 10만 명당). E_std: 표준인구 연령분포 (합 1)"""
    return 1e5 * np.tensordot(m, E_std, axes=([-2], [0]))


def fit_all(D, E, horizon, args):
    t0 = time.time()
    m_sep = lc_separate(D, E, horizon, n_sims=args.sims, seed=args.seed)
    m_pool, smr = lc_pooled_smr(D, E, horizon, n_sims=args.sims, seed=args.seed)
    idata = fit_bayes(D, E, draws=args.draws, tune=args.tune, chains=args.chains, seed=args.seed)
    m_bayes = forecast_bayes(idata, D.shape[2], horizon, seed=args.seed)
    print(f"  적합 시간 {time.time() - t0:.0f}초")
    return {"LC-지역별": m_sep, "LC-통합×SMR": m_pool, "베이지안": m_bayes}, idata, smr


def diagnostics(idata):
    import arviz as az

    s = az.summary(idata, var_names=["alpha", "beta", "kappa", "a", "u", "delta",
                                     "mu_k", "sigma_k", "sigma_a", "sigma_u", "sigma_d"])
    div = int(np.asarray(idata.sample_stats["diverging"]).sum())
    return {"최대 R-hat": float(s["r_hat"].max()), "최소 ESS(bulk)": float(s["ess_bulk"].min()), "발산(divergence)": div}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["synthetic", "kosis"], default="synthetic")
    ap.add_argument("--deaths", default=str(HERE / "data/raw/deaths.csv"))
    ap.add_argument("--pop", nargs="*", default=None,
                    help="인구 CSV (여러 개 가능). 기본: data/raw/population*.csv 전부")
    ap.add_argument("--province", default="경상북도", help="빼야 할 도 합계 행 이름")
    ap.add_argument("--drop", nargs="*", default=[], help="분석에서 뺄 지역 (연도가 빠진 지역은 자동으로 빠짐)")
    ap.add_argument("--first-year", type=int, default=0)
    ap.add_argument("--last-year", type=int, default=0, help="이 해까지만 사용 (예: 2019 = 코로나 이전 백테스트)")
    ap.add_argument("--sex", choices=["total", "male", "female"], default="total")
    ap.add_argument("--holdout", type=int, default=5, help="백테스트로 가려둘 마지막 연도 수")
    ap.add_argument("--future", type=int, default=10, help="전체 자료로 앞으로 예측할 연도 수 (0이면 생략)")
    ap.add_argument("--highlight", default=None, help="그림에서 강조할 지역 (기본: 모의=가상군7, KOSIS=청도군)")
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--sims", type=int, default=2000, help="Lee–Carter 예측 시뮬레이션 횟수")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    hl = args.highlight or ("가상군7" if args.data == "synthetic" else "청도군")
    out = HERE / "output" / (f"{args.data}_{args.sex}" + (f"_to{args.last_year}" if args.last_year else ""))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    D, E, regions, ages, years = load(args)
    ages, years = np.array(ages), np.array(years)
    if hl not in regions:
        raise SystemExit(f"강조 지역 '{hl}'이 자료에 없습니다. 지역 목록: {regions}")
    h = args.holdout
    print(f"자료: 지역 {len(regions)}개, 연령군 {len(ages)}개, {years[0]}–{years[-1]}년, 성별={args.sex}")

    # ---------------- 1. 백테스트 ----------------
    print(f"[1] 백테스트: {years[0]}–{years[-h - 1]}년으로 적합, {years[-h]}–{years[-1]}년 예측")
    D_tr, E_tr, D_te, E_te = D[:, :, :-h], E[:, :, :-h], D[:, :, -h:], E[:, :, -h:]
    models, idata, smr = fit_all(D_tr, E_tr, h, args)
    diag = diagnostics(idata)
    print("  베이지안 진단:", diag)
    truth_m = None
    if args.data == "synthetic":
        t = np.load(HERE / "data/synthetic/truth.npz")
        order = [list(t["regions"]).index(r) for r in regions]
        truth_m = t["m"][order][:, :, -h:]
    sizes = E_tr[:, :, -1].sum(1)
    metrics, reg_err = evaluate(models, D_te, E_te, sizes, rng, truth_m)
    reg_err["지역"] = [regions[i] for i in reg_err["지역"]]
    reg_err["인구"] = [sizes[regions.index(r)] for r in reg_err["지역"]]
    print(metrics.to_string(index=False))
    metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    reg_err.to_csv(out / "region_errors.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([diag]).to_csv(out / "bayes_diagnostics.csv", index=False, encoding="utf-8-sig")

    # 그림 1: 지역 크기별 오차
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, mk in zip(MODEL_NAMES, ["o", "s", "^"]):
        sub = reg_err[reg_err["모델"] == name]
        ax.scatter(sub["인구"], sub["MAPE(%)"], marker=mk, label=name, alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("지역 인구 (로그 눈금)")
    ax.set_ylabel(f"예측 사망자수 오차 MAPE (%), {years[-h]}–{years[-1]}")
    ax.set_title("작은 지역일수록 모델 차이가 커진다")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig1_error_by_size.png", dpi=150)
    plt.close(fig)

    # ---------------- 2. 전체 자료로 미래 예측 ----------------
    r_hl = regions.index(hl)
    E_std = E.sum((0, 2)) / E.sum()  # 표준인구: 전체 지역·기간 노출량의 연령분포
    obs_asdr = asdr(D[r_hl] / E[r_hl], E_std)
    e65_rows = []
    if args.future:
        print(f"[2] 전체 {years[0]}–{years[-1]}년으로 다시 적합, {args.future}년 예측")
        fut, idata_all, _ = fit_all(D, E, args.future, args)
        diag_all = diagnostics(idata_all)
        print("  베이지안 진단:", diag_all)
        fut_years = np.arange(years[-1] + 1, years[-1] + 1 + args.future)

        # 그림 2: 강조 지역의 연령표준화 사망률 예측
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(years, obs_asdr, "k.-", label=f"{hl} 관측")
        m_fit = bayes_fitted(idata_all, len(years))[:, r_hl].mean(0)
        ax.plot(years, asdr(m_fit, E_std), color="C2", lw=1, alpha=0.7, label="베이지안 적합값")
        for i, name in enumerate(MODEL_NAMES):
            a = asdr(fut[name][:, r_hl], E_std)  # [s, h]
            lo, mid, hi = np.percentile(a, [5, 50, 95], axis=0)
            ax.plot(fut_years, mid, color=f"C{i}", label=f"{name} 예측 (중앙값, 90% 구간)")
            ax.fill_between(fut_years, lo, hi, color=f"C{i}", alpha=0.15)
        ax.set_ylabel("연령표준화 사망률 (10만 명당)")
        ax.set_title(f"{hl}: 연령표준화 사망률과 {args.future}년 예측 ({args.sex})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig2_highlight_forecast.png", dpi=150)
        plt.close(fig)

        # 65세 기대여명 (예측 마지막 해) — 연금 가격과 직결되는 지표
        for name in MODEL_NAMES:
            e65 = life_expectancy(fut[name][..., -1], ages)  # [s, r]
            lo, mid, hi = np.percentile(e65, [5, 50, 95], axis=0)
            for r, reg in enumerate(regions):
                e65_rows.append({"모델": name, "지역": reg, "연도": fut_years[-1],
                                 "e65 중앙값": mid[r], "5%": lo[r], "95%": hi[r]})
        e65 = pd.DataFrame(e65_rows).round(2)
        e65.to_csv(out / "e65.csv", index=False, encoding="utf-8-sig")
        print(e65[e65["지역"] == hl].to_string(index=False))

        # 그림 3: 축소(부분 풀링) 효과 — 지역별 예측 추세(연령표준화 사망률의 연평균 변화율)
        # LC-지역별은 지역 자료의 우연한 흔들림까지 추세로 이어 가고, 베이지안은 지역 추세를 공통 추세 쪽으로 당긴다.
        def trend(m):  # m[s, r, x, h] -> 지역별 연평균 변화율(%)
            a = asdr(m.mean(0), E_std)  # [r, h]
            return 100 * (np.exp((np.log(a[:, -1]) - np.log(a[:, 0])) / (a.shape[1] - 1)) - 1)
        tr = {name: trend(fut[name]) for name in MODEL_NAMES}
        size_all = E[:, :, -1].sum(1)
        pd.DataFrame({"지역": regions, "인구": size_all, **{f"{n} 추세(%/년)": tr[n] for n in MODEL_NAMES}}
                     ).round(3).to_csv(out / "forecast_trend.csv", index=False, encoding="utf-8-sig")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(size_all, tr["LC-지역별"], label="LC-지역별 (따로 추정)")
        ax.scatter(size_all, tr["베이지안"], marker="^", color="C2", label="베이지안 (정보 공유)")
        for r in range(len(regions)):
            ax.plot([size_all[r]] * 2, [tr["LC-지역별"][r], tr["베이지안"][r]], color="gray", lw=0.6)
        ax.axhline(tr["LC-통합×SMR"].mean(), color="C1", lw=1, ls="--", label="LC-통합 (모든 지역 같은 추세)")
        ax.annotate(hl, (size_all[r_hl], tr["베이지안"][r_hl]), fontsize=9, xytext=(4, -10), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("지역 인구 (로그 눈금)")
        ax.set_ylabel(f"예측 연령표준화 사망률 연평균 변화율 (%)")
        ax.set_title("작은 지역의 예측 추세는 공통 추세 쪽으로 당겨진다")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "fig3_shrinkage.png", dpi=150)
        plt.close(fig)
    print(f"결과 저장: {out}")


if __name__ == "__main__":
    main()
