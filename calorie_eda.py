"""
운동 칼로리 계산기 - 데이터 탐색(EDA) 그래프
합친 데이터로 그래프 4개를 그려 figures/eda.png 로 저장한다.

실행: python calorie_eda.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
FIGURE_PATH = BASE_DIR / "figures" / "eda.png"

# 한글 글꼴: 윈도우는 맑은 고딕, 맥은 애플고딕을 사용
fonts = {font.name for font in font_manager.fontManager.ttflist}
for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
    if name in fonts:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

df = pd.merge(pd.read_csv(DATA_DIR / "exercise.csv"),
              pd.read_csv(DATA_DIR / "calories.csv"), on="User_ID")
sample = df.sample(1500, random_state=42)   # 점이 너무 많아 1,500건만 그림

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes[0, 0].hist(df["Calories"], bins=40, color="#4C72B0")
axes[0, 0].set(title="소모 칼로리 분포", xlabel="칼로리(kcal)", ylabel="기록 수")
axes[0, 1].scatter(sample["Duration"], sample["Calories"], s=6, alpha=0.4, color="#DD8452")
axes[0, 1].set(title="운동 시간과 소모 칼로리", xlabel="운동 시간(분)", ylabel="칼로리(kcal)")
axes[1, 0].scatter(sample["Heart_Rate"], sample["Calories"], s=6, alpha=0.4, color="#55A868")
axes[1, 0].set(title="평균 심박수와 소모 칼로리", xlabel="심박수(회/분)", ylabel="칼로리(kcal)")
names = {"Age": "나이", "Height": "키", "Weight": "몸무게", "Duration": "운동 시간",
         "Heart_Rate": "심박수", "Body_Temp": "체온", "Calories": "칼로리"}
corr = df[list(names)].rename(columns=names).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1, 1])
axes[1, 1].set_title("상관계수")

plt.tight_layout()
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURE_PATH, dpi=120)
print(f"[저장] {FIGURE_PATH.relative_to(BASE_DIR)}")
plt.show()
