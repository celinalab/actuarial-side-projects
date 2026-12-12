"""KOSIS(통계청)에서 내려받은 CSV를 분석용 긴 표(tidy)로 바꾼다.

입력 파일 (data/raw/ 에 넣기, 자세한 방법은 data/README.md):
  - 사망자수: 시군구 × 성별 × 연령(5세) × 연도
  - 주민등록 연앙인구: 시군구 × 성별 × 연령(5세) × 연도. 표가 기간별로 나뉘어 있으면 여러 파일

출력: region, sex, age, year, deaths, exposure 열을 가진 DataFrame
  - age: 5세 연령군의 시작 나이 (0, 5, ..., 85). 85는 "85세 이상"
  - exposure(위험노출량): 주민등록 연앙인구(한 해 가운데 시점 인구).
    연말 인구 표를 넣으면 (전년 말 인구 + 올해 말 인구) / 2 로 근사한다

KOSIS 파일은 내려받을 때 설정에 따라 모양이 조금씩 다르다.
  - 연도가 열로 펼쳐진 "넓은" 형식 (예: '2000 년', '2001 년', ...)
  - '시점' 열이 있는 "긴" 형식
둘 다 읽을 수 있게 열 이름을 키워드로 찾는다.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TOP_AGE = 85  # 85세 이상을 하나로 묶는다 (시군구 자료는 고령층 사망자가 적어서)
SEX_MAP = {"계": "total", "합계": "total", "전체": "total",
           "남자": "male", "남": "male", "여자": "female", "여": "female"}


# ---------------------------------------------------------------------------
# 1. CSV 읽기 (KOSIS는 보통 CP949 인코딩)
# ---------------------------------------------------------------------------
def read_csv_any(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path}: 인코딩을 알 수 없습니다 (utf-8 / cp949 시도)")


def _find_col(cols, keywords):
    for c in cols:
        if any(k in str(c) for k in keywords):
            return c
    return None


def _item_sex(label: str):
    """'남자인구수 (명)' -> '남자', '총인구수 (명)' -> '계'"""
    if "남" in label:
        return "남자"
    if "여" in label:
        return "여자"
    if "총" in label or "계" in label:
        return "계"
    return None


def to_long(raw: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """KOSIS 표를 region, sex, age_label, year, value 의 긴 표로 바꾼다."""
    cols = list(raw.columns)
    c_region = _find_col(cols, ["시군구", "행정구역", "지역"])
    c_sex = _find_col(cols, ["성별"])
    c_age = _find_col(cols, ["연령"])
    age_cols = [c for c in cols if re.search(r"\d+\s*세|^계$", str(c))]
    if c_age is None and c_region is not None and _find_col(cols, ["시점"]) is not None and age_cols:
        # 연령이 열로 펼쳐진 모양 (시점, 지역, 성별, 계, 0 - 4세, 5 - 9세, ...): 연령 열을 행으로 바꾼다
        ids = [c for c in cols if c not in age_cols]
        raw = raw.melt(id_vars=ids, value_vars=age_cols, var_name="연령별", value_name="데이터")
        cols, c_age = list(raw.columns), "연령별"
    if c_region is None or c_age is None:
        raise ValueError(f"지역/연령 열을 찾지 못했습니다. 열 이름: {cols}")

    c_item = _find_col(cols, ["항목"])
    if c_item is not None:  # '항목' 열이 있으면 비율 항목(사망률 등)은 버린다
        raw = raw[~raw[c_item].astype(str).str.contains("률|비|세대|평균")]
    c_time = _find_col(cols, ["시점"])
    if c_time is not None:  # 긴 형식
        c_val = _find_col(cols, ["데이터", "값", "DT"]) or cols[-1]
        df = raw.rename(columns={c_time: "year", c_val: "value"})
        df["year"] = df["year"].str.extract(r"(\d{4})", expand=False)
    else:  # 넓은 형식: 연도처럼 생긴 열을 모두 모은다
        year_cols = [c for c in cols if re.search(r"(19|20)\d{2}", str(c))]
        if not year_cols:
            raise ValueError(f"연도 열을 찾지 못했습니다. 열 이름: {cols}")
        id_cols = [c for c in (c_region, c_sex, c_age) if c is not None]
        df = raw[id_cols + year_cols]
        # KOSIS는 두 번째 줄에 항목 이름('사망 (명)', '사망률 (십만명당)', '남자인구수 (명)')이 있다
        first = df[year_cols].iloc[0].astype(str)
        item = None
        if not first.str.replace(",", "").str.match(r"^-?\d*\.?\d+$|^-$").any():
            item = dict(zip(year_cols, first))
            df = df.iloc[1:]
            # 비율 항목(사망률, 성비 등)과 세대수는 버린다
            keep = [c for c in year_cols if not any(k in item[c] for k in ("률", "비", "세대", "평균"))]
            if c_sex is None:  # 성별이 항목으로 나뉜 표 (총인구수 / 남자인구수 / 여자인구수)
                keep = [c for c in keep if _item_sex(item[c]) is not None]
            df = df[id_cols + keep]
        df = df.melt(id_vars=id_cols, var_name="col", value_name="value")
        if c_sex is None and item is not None:
            df[c_sex := "성별"] = df["col"].map(lambda c: _item_sex(item[c]))
        df["year"] = df["col"].astype(str).str.extract(r"((?:19|20)\d{2})", expand=False)

    df = df.rename(columns={c_region: "region", c_age: "age_label"})
    if c_sex is None:
        df["sex"] = "계"
    else:
        df = df.rename(columns={c_sex: "sex"})
    # '-' 는 KOSIS에서 0을 뜻한다
    v = df["value"].astype(str).str.replace(",", "").str.strip().replace({"-": "0", "": np.nan})
    df["value"] = pd.to_numeric(v, errors="coerce")
    df["region"] = df["region"].astype(str).str.strip()
    df["sex"] = df["sex"].astype(str).str.strip().map(SEX_MAP)
    df["year"] = df["year"].astype(int)
    return df[["region", "sex", "age_label", "year", "value"]].rename(columns={"value": value_name})


# ---------------------------------------------------------------------------
# 2. 연령 라벨 정리: '0세', '1 - 4세', '5 - 9세', '85세 이상', '100세 이상' -> 0,0,5,85,85
# ---------------------------------------------------------------------------
def age_group(label: str) -> float:
    s = str(label)
    if any(k in s for k in ("계", "미상", "전체")):
        return np.nan
    m = re.search(r"(\d+)", s)
    if m is None:
        return np.nan
    a = int(m.group(1))
    return float(min(5 * (a // 5), TOP_AGE))


def drop_overlapping_open_ages(df: pd.DataFrame) -> pd.DataFrame:
    """'80세 이상'과 '80 - 84세', '85 - 89세'가 함께 있으면 '80세 이상'은 중복이므로 버린다."""
    labels = df["age_label"].astype(str).unique()
    starts = {lab: int(re.search(r"(\d+)", lab).group(1)) for lab in labels if re.search(r"\d", lab)}
    drop = [lab for lab, a in starts.items()
            if "이상" in lab and any(b >= a and o != lab and "이상" not in o for o, b in starts.items())]
    return df[~df["age_label"].isin(drop)]


# ---------------------------------------------------------------------------
# 3. 지역 이름 정리: 도 합계 행 빼기, '포항시 남구' 같은 구는 시로 합치기
# ---------------------------------------------------------------------------
def clean_regions(df: pd.DataFrame, province: str | None) -> pd.DataFrame:
    # '군위군(변동전)' 같은 꼬리표 떼기
    df = df.assign(region=df["region"].str.replace(r"\(.*\)$", "", regex=True).str.strip())
    df = df[~df["region"].isin(["전국", "합계", "계"])]
    if province:
        df = df[df["region"] != province]
    # 도 자료에서 '남구', '북구'처럼 시·군 없이 '구'만 있는 행은 시(예: 포항시)의 일부이므로 버린다
    if province and province.endswith("도"):
        df = df[~df["region"].str.match(r"^[^\s시군]+구$")]
    # '포항시 남구' -> '포항시'. 시 행과 구 행이 둘 다 있으면 시 행만 남긴다(이중 집계 방지)
    base = df["region"].str.replace(r"^(\S+)\s+\S+구$", r"\1", regex=True)
    is_sub = base != df["region"]
    has_city_row = base.isin(set(df.loc[~is_sub, "region"]))
    df = df[~(is_sub & has_city_row)].copy()
    df["region"] = base[df.index]
    return df


def load_population(pop_csvs, province=None, drop_regions=()) -> pd.DataFrame:
    """인구 CSV 여러 개(예: 2000~2023 표 + 2023~ 표)를 하나로 합친다.

    같은 지역·성·연령·연도가 두 파일에 다 있으면(겹치는 해) 값이 같은지 확인하고 뒤 파일 값을 쓴다.
    반환: region, sex, age, year, pop
    """
    parts = []
    for i, path in enumerate(pop_csvs):
        raw = read_csv_any(Path(path))
        parts.append(to_long(raw, "pop").assign(file=i))
    p = pd.concat(parts, ignore_index=True)
    p = drop_overlapping_open_ages(p)
    p = p.assign(age=p["age_label"].map(age_group)).dropna(subset=["age", "sex"])
    p = clean_regions(p, province)
    p = p[~p["region"].isin(drop_regions)]
    p = p.groupby(["region", "sex", "age", "year", "file"], as_index=False)["pop"].sum(min_count=1)
    dup = p.duplicated(["region", "sex", "age", "year"], keep=False)
    if dup.any():
        w = p[dup].pivot_table(index=["region", "sex", "age", "year"], columns="file", values="pop")
        rel = (w.max(1) - w.min(1)) / w.max(1).clip(lower=1)
        yrs = sorted(set(w.index.get_level_values("year")))
        print(f"참고: 두 인구 파일이 겹치는 해 {yrs}: 칸 {len(w)}개, 최대 상대 차이 {rel.max():.4%} -> 뒤 파일 값 사용")
        p = p.sort_values("file").drop_duplicates(["region", "sex", "age", "year"], keep="last")
    return p.drop(columns="file")


def build_dataset(deaths_csv: Path, pop_csvs, province: str | None = None,
                  drop_regions: tuple[str, ...] = (), pop_kind: str = "midyear") -> pd.DataFrame:
    """사망자수 CSV + 인구 CSV(하나 또는 여러 개) -> region, sex, age, year, deaths, exposure

    pop_kind="midyear": 주민등록 연앙인구 -> 그대로 위험노출량으로 쓴다 (KOSIS 실제 자료)
    pop_kind="yearend": 연말(12월 31일) 인구 -> (전년 말 + 올해 말) / 2 로 연앙인구를 근사한다
    """
    if isinstance(pop_csvs, (str, Path)):
        pop_csvs = [pop_csvs]
    d = to_long(read_csv_any(Path(deaths_csv)), "deaths")
    unknown = d.loc[d["age_label"].astype(str).str.contains("미상"), "deaths"].sum()
    if unknown:
        print(f"참고: 사망자수 파일의 연령미상 {unknown:,.0f}명은 분석에서 제외")
    d = drop_overlapping_open_ages(d)
    d = d.assign(age=d["age_label"].map(age_group)).dropna(subset=["age", "sex"])
    d = clean_regions(d, province)
    d = d[~d["region"].isin(drop_regions)]
    d = d.groupby(["region", "sex", "age", "year"], as_index=False)["deaths"].sum(min_count=1)
    p = load_population(pop_csvs, province, drop_regions)

    if pop_kind == "midyear":
        p["exposure"] = p["pop"]
    elif pop_kind == "yearend":  # 연말 인구: (전년 말 + 올해 말) / 2. 첫 해는 연말 인구를 그대로 쓴다
        p = p.sort_values("year")
        p["pop_prev"] = p.groupby(["region", "sex", "age"])["pop"].shift(1)
        p["exposure"] = np.where(p["pop_prev"].isna(), p["pop"], (p["pop"] + p["pop_prev"]) / 2)
    else:
        raise ValueError("pop_kind 는 'midyear' 또는 'yearend'")

    df = d.merge(p[["region", "sex", "age", "year", "exposure"]], on=["region", "sex", "age", "year"])
    df = add_total_sex(df)
    df["age"] = df["age"].astype(int)
    missing = sorted(set(d["region"]) ^ set(p["region"]))
    if missing:
        print(f"경고: 한쪽 파일에만 있는 지역 {missing} 은 제외됨")
    df = complete_regions(df)
    return df.dropna(subset=["deaths", "exposure"]).sort_values(["region", "sex", "year", "age"]).reset_index(drop=True)


def add_total_sex(df: pd.DataFrame) -> pd.DataFrame:
    """남자·여자만 있고 '계'가 없으면 둘을 더해 total을 만든다."""
    if "total" in set(df["sex"]):
        return df
    tot = df.groupby(["region", "age", "year"], as_index=False)[["deaths", "exposure"]].sum(min_count=2)
    return pd.concat([df, tot.assign(sex="total")], ignore_index=True)


def complete_regions(df: pd.DataFrame) -> pd.DataFrame:
    """모든 연도·연령이 채워진 지역만 남긴다 (예: 2023년 대구로 편입된 군위군은 그 뒤가 비어 있음)."""
    years = df["year"].nunique()
    ok = df.dropna(subset=["deaths", "exposure"]).groupby(["region", "sex"])["year"].nunique()
    bad = sorted(set(ok[ok < years].index.get_level_values(0)))
    if bad:
        print(f"참고: 일부 연도가 비어 있는 지역 {bad} 은 제외")
    return df[~df["region"].isin(bad)]


def to_arrays(df: pd.DataFrame, sex: str = "total"):
    """긴 표 -> 3차원 배열 D[r, x, t] (사망자수), E[r, x, t] (노출량)"""
    sub = df[df["sex"] == sex]
    regions = sorted(sub["region"].unique())
    ages = sorted(sub["age"].unique())
    years = sorted(sub["year"].unique())
    idx = pd.MultiIndex.from_product([regions, ages, years], names=["region", "age", "year"])
    sub = sub.set_index(["region", "age", "year"]).reindex(idx)
    if sub[["deaths", "exposure"]].isna().any().any():
        n = sub["deaths"].isna().sum()
        raise ValueError(f"{n}개 칸(지역×연령×연도)이 비어 있습니다. 연도 범위나 지역 이름을 확인하세요.")
    shape = (len(regions), len(ages), len(years))
    D = sub["deaths"].to_numpy(float).reshape(shape)
    E = sub["exposure"].to_numpy(float).reshape(shape)
    return D, E, regions, ages, years
