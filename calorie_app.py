"""
운동 칼로리 계산기 - 응용 SW
calorie_model.py가 저장한 모델을 joblib으로 불러와 다음 기능을 제공한다.
  1. 운동 소모 칼로리 계산
  2. 음식 칼로리를 태우는 데 필요한 운동 시간 계산
  3. 같은 성별·나이대와 운동 효율 비교

실행: python calorie_app.py   (먼저 python calorie_model.py 로 모델을 만들어 둔다)
"""
import math
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "calorie_model.joblib"
DATA_DIR = BASE_DIR / "dataset"
FEATURES = ["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate"]


def read_number(prompt, minimum, maximum):
    """minimum~maximum 사이의 숫자를 입력받는다. 잘못 입력하면 다시 묻는다."""
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if math.isfinite(value) and minimum <= value <= maximum:
            return value
        print(f"  {minimum}~{maximum} 사이의 숫자를 입력해 주세요.")


def read_gender():
    """'남' 또는 '여'를 입력받아 모델이 쓰는 숫자(남=1, 여=0)로 바꾼다."""
    while True:
        text = input("성별 (남/여): ").strip()
        if text in ("남", "여"):
            return 1 if text == "남" else 0
        print("  '남' 또는 '여'로 입력해 주세요.")


def predict_calories(model, user):
    """사용자 정보를 표 한 줄로 만들어 모델에 넣고 소모 칼로리(kcal)를 돌려준다.
    아주 짧고 약한 운동에서 0 이하가 나오면 데이터의 최솟값인 1 kcal로 본다."""
    row = pd.DataFrame([user], columns=FEATURES)
    return max(float(model.predict(row)[0]), 1.0)


# 기능 1: 운동 소모 칼로리 계산
def show_burned_calories(kcal, user):
    print(f"\n[기능 1] {user['Duration']:.0f}분 운동으로 약 {kcal:.0f} kcal를 소모했어요.")


# 기능 2: 먹은 음식의 칼로리를 태우는 데 필요한 운동 시간 계산
def show_food_burn_time(kcal, user):
    food_kcal = read_number("\n먹은 음식의 칼로리 (kcal, 1~5000): ", 1, 5000)
    kcal_per_min = kcal / user["Duration"]   # 이번 운동 강도에서 1분에 태우는 칼로리
    minutes = food_kcal / kcal_per_min
    print(f"[기능 2] {food_kcal:.0f} kcal를 태우려면 지금과 같은 강도로 약 {minutes:.0f}분 운동해야 해요.")
    print(f"         (1분에 {kcal_per_min:.1f} kcal 소모, 이번 운동으로 음식 칼로리의 "
          f"{min(kcal / food_kcal, 1) * 100:.0f}%를 태웠어요)")


# 기능 3: 같은 성별·나이대의 평균과 운동 효율(1분당 소모 칼로리) 비교
def show_efficiency(kcal, user):
    data = pd.merge(pd.read_csv(DATA_DIR / "exercise.csv"),
                    pd.read_csv(DATA_DIR / "calories.csv"), on="User_ID")
    gender = "male" if user["Gender"] == 1 else "female"
    decade = int(user["Age"] // 10 * 10)                       # 25세 -> 20대
    group = data[(data["Gender"] == gender) & (data["Age"] // 10 * 10 == decade)]
    average = (group["Calories"] / group["Duration"]).mean()   # 그룹의 1분당 평균 소모 칼로리
    mine = kcal / user["Duration"]
    ratio = (mine / average - 1) * 100
    grade = "우수" if ratio >= 10 else ("노력 필요" if ratio <= -10 else "보통")
    label = f"{'남성' if gender == 'male' else '여성'} {decade}대"
    print(f"\n[기능 3] 운동 효율: 1분에 {mine:.1f} kcal -> {label} 평균 {average:.1f} kcal보다 "
          f"{abs(ratio):.0f}% {'높아요' if ratio >= 0 else '낮아요'} ({grade})")


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit("모델 파일이 없습니다. 먼저 python calorie_model.py 를 실행해 주세요.")
    try:
        model = joblib.load(MODEL_PATH)   # 저장해 둔 모델 불러오기
    except Exception:
        raise SystemExit("모델 파일을 열 수 없습니다. python calorie_model.py 로 모델을 다시 만들어 주세요.")

    print("<운동 칼로리 계산기>")
    print("학습 데이터 범위 안의 값을 입력해 주세요.")
    user = {
        "Gender": read_gender(),
        "Age": read_number("나이 (세, 20~79): ", 20, 79),
        "Height": read_number("키 (cm, 123~222): ", 123, 222),
        "Weight": read_number("몸무게 (kg, 36~132): ", 36, 132),
        "Duration": read_number("운동 시간 (분, 1~30): ", 1, 30),
        "Heart_Rate": read_number("운동 중 평균 심박수 (회/분, 67~128): ", 67, 128),
    }
    kcal = predict_calories(model, user)

    show_burned_calories(kcal, user)
    show_food_burn_time(kcal, user)
    show_efficiency(kcal, user)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
