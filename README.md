# exercise-calorie-calculator

운동 기록 데이터를 회귀 모델로 학습해 **소모 칼로리를 예측**하고, 그 예측값으로
**음식 칼로리를 태우는 데 필요한 운동 시간**과 **운동 효율**을 계산하는 Python CLI 프로그램입니다.

> 데이터과학과인공지능 개인 과제 「데이터 기반 예측 모델 및 서비스 개발하기」

## 세부 기능 3가지

| 기능 | 하는 일 |
|---|---|
| 1. 운동 소모 칼로리 계산 | 성별·나이·키·몸무게·운동 시간·평균 심박수를 입력하면 소모 칼로리(kcal)를 예측 |
| 2. 음식 칼로리 소모 시간 계산 | 먹은 음식의 칼로리를 입력하면, 같은 강도로 몇 분 운동해야 다 태우는지 계산 |
| 3. 운동 효율 비교 | 1분당 소모 칼로리를 같은 성별·나이대 평균과 비교해 우수 / 보통 / 노력 필요로 판정 |

## 실행 방법

```bash
pip install -r requirements.txt   # Anaconda에는 대부분 이미 설치되어 있음
python calorie_model.py           # 모델 생성 → models/calorie_model.joblib (1~3분)
python calorie_app.py             # 응용 SW 실행
python calorie_eda.py             # (선택) 데이터 탐색 그래프 → figures/eda.png
```

## 파일 구성

| 파일 | 역할 |
|---|---|
| `dataset/exercise.csv`, `dataset/calories.csv` | 원본 데이터 (운동 기록, 소모 칼로리) |
| `calorie_model.py` | 모델 생성 코드: 데이터 합치기·전처리 → 알고리즘 비교 → 튜닝 → 평가 → `joblib.dump` 저장 |
| `calorie_app.py` | 응용 SW: `joblib.load`로 모델을 불러와 기능 3가지 제공 |
| `calorie_eda.py` | 데이터 탐색 그래프 4개 저장 |
| `models/calorie_model.joblib` | 저장된 모델 |

## 데이터

- Kaggle에 공개된 운동 칼로리 데이터 15,000건 (`exercise.csv` 운동 기록, `calories.csv` 소모 칼로리)
- 두 파일을 `User_ID`로 합친 뒤, 성별(male/female)을 숫자(1/0)로 바꿔 사용
- 입력 특성: 성별, 나이, 키, 몸무게, 운동 시간, 평균 심박수 (사용자가 알기 어려운 체온은 제외)

## 모델 성능

학습 데이터(80%)로 5-겹 교차 검증을 해서 알고리즘 5가지를 비교했습니다.

| 알고리즘 | 교차 검증 R² |
|---|---|
| 선형 회귀 | 0.9587 |
| K-최근접 이웃 | 0.9939 |
| 결정 트리 | 0.9927 |
| 랜덤 포레스트 | 0.9977 |
| 그래디언트 부스팅 | 0.9963 |

그래디언트 부스팅을 GridSearchCV로 튜닝한 최종 모델(`learning_rate=0.1`, `max_depth=5`, `n_estimators=400`)의
평가 데이터(20%) 성능은 **R² 0.9995, RMSE 1.35 kcal, MAE 0.96 kcal**입니다.
(scikit-learn 1.5 기준이며, 버전에 따라 끝자리가 조금 다를 수 있습니다.)

## 참고 자료

- 강의 예제 코드: https://github.com/cgsong0730/ds_and_ai (`assignment` 폴더의 모델 생성 코드·응용 SW 분리 구조 참고)
- 데이터: Kaggle 공개 운동 칼로리 데이터 (`exercise.csv`, `calories.csv`), 파일은 공개 저장소 https://github.com/vibhore-sagar/calories_burnt_prediction_using_machine_learning 에서 받음
- AI 도구: GitHub Copilot, Claude (코드와 보고서 작성 보조)
