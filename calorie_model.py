"""
운동 칼로리 계산기 - 모델 생성 코드
운동 기록으로 소모 칼로리를 예측하는 회귀 모델을 만들고 joblib 파일로 저장한다.

실행: python calorie_model.py   (1~3분 걸림)
결과: models/calorie_model.joblib
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "calorie_model.joblib"

FEATURES = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate"]  # 입력 특성 6개
TARGET = "Calories"                                                        # 예측할 값

# 1. 데이터 불러오기: 운동 기록과 칼로리 기록을 같은 사람 번호(User_ID)로 합친다
exercise = pd.read_csv(DATA_DIR / "exercise.csv")
calories = pd.read_csv(DATA_DIR / "calories.csv")
df = pd.merge(exercise, calories, on="User_ID")
print(f"[데이터] 운동 {len(exercise):,}건 + 칼로리 {len(calories):,}건 -> 합친 데이터 {len(df):,}건")

# 2. 전처리
df = df.dropna().drop_duplicates()                         # 결측치와 중복 행 제거
df["Gender"] = df["Gender"].map({"male": 1, "female": 0})  # 성별 글자를 숫자로 (남=1, 여=0)
# 사람 번호(User_ID)와 체온(Body_Temp, 사용자가 알기 어려운 값)은 입력 특성에서 뺀다
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"[분할] 학습 {len(X_train):,}건 / 평가 {len(X_test):,}건")

# 3. 알고리즘 비교: 학습 데이터로 5-겹 교차 검증 R² (1에 가까울수록 정확)
candidates = {
    "선형 회귀": LinearRegression(),
    "K-최근접 이웃": make_pipeline(StandardScaler(), KNeighborsRegressor()),
    "결정 트리": DecisionTreeRegressor(random_state=42),
    "랜덤 포레스트": RandomForestRegressor(random_state=42, n_jobs=-1),
    "그래디언트 부스팅": GradientBoostingRegressor(random_state=42),
}
print("[비교] 5-겹 교차 검증 R²")
for name, candidate in candidates.items():
    score = cross_val_score(candidate, X_train, y_train, cv=5, scoring="r2").mean()
    print(f"  {score:.4f}  {name}")

# 4. 하이퍼파라미터 튜닝: 그래디언트 부스팅 (성능이 높고 모델 파일이 작아서 선택)
param_grid = {
    "n_estimators": [200, 400],     # 트리 개수
    "max_depth": [3, 5],            # 트리 하나의 깊이
    "learning_rate": [0.05, 0.1],   # 트리 하나가 오차를 고치는 폭
}
grid = GridSearchCV(GradientBoostingRegressor(random_state=42), param_grid, cv=5, scoring="r2")
grid.fit(X_train, y_train)
model = grid.best_estimator_
print(f"[튜닝] 최적 조합 {grid.best_params_}, 교차 검증 R² {grid.best_score_:.4f}")

# 5. 평가: 학습에 쓰지 않은 평가 데이터로 확인
pred = model.predict(X_test)
r2 = r2_score(y_test, pred)
print(f"[평가] R² {r2:.4f} (목표 0.8 이상 {'달성' if r2 >= 0.8 else '미달'})")
print(f"       RMSE {mean_squared_error(y_test, pred) ** 0.5:.2f} kcal, MAE {mean_absolute_error(y_test, pred):.2f} kcal")

# 6. 저장: 응용 SW(calorie_app.py)에서 그대로 불러와 쓴다
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"[저장] {MODEL_PATH.relative_to(BASE_DIR)}")
