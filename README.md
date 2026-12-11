# actuarial-side-projects

보험계리 공부를 하면서 실제 공개 자료로 해 보는 작은 프로젝트 모음입니다.
각 폴더는 따로 실행할 수 있고, 폴더 안 README에 배경, 방법, 결과, 생각해볼 질문을 정리했습니다.

| 폴더 | 주제 | 자료 | 방법 |
|---|---|---|---|
| [01-small-area-mortality](01-small-area-mortality/) | 경상북도 22개 시군의 사망률 예측: 작은 지역은 어떻게 다뤄야 할까 | 통계청·행정안전부 (KOSIS) 시군구별 사망자수, 연앙인구 2000~2025 | Lee–Carter, 경험비율(A/E), 베이지안 계층 모델 (PyMC) |

## 실행 환경

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.13에서 확인했습니다.
