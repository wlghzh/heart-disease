# 데이터 분석 14주차 프로젝트
# 주제 : 건강검진 수치로 심장병(관상동맥질환) 유무 예측
# 학번 : 202312033   이름 : 박지호
# 데이터 : UCI Heart Disease (Cleveland) 303행 × 14열
#          https://archive.ics.uci.edu/dataset/45/heart+disease
#
# 실행 방법
#   1) pip install pandas scikit-learn matplotlib
#   2) data_analysis_project.csv 와 이 파일을 같은 폴더에 두고
#   3) python data_analysis_project.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 한글 폰트 (윈도우는 맑은 고딕, 코랩은 나눔고딕)
import matplotlib.font_manager as fm
fonts = [f.name for f in fm.fontManager.ttflist]
for f in ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
    if f in fonts:
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------
# 1. 데이터 불러오기
# ---------------------------------------------------------------------
df = pd.read_csv("data_analysis_project.csv", na_values="?")   # 빈 칸은 ? 로 되어 있음

print("[1] 데이터 확인")
print("크기 :", df.shape)                  # (303, 14)
print(df.head())
print("결측치 :", df.isnull().sum().sum(), "개")

# ---------------------------------------------------------------------
# 2. 전처리
# ---------------------------------------------------------------------
df = df.dropna()                               # 결측치가 있는 6행은 지운다
df["target"] = (df["num"] > 0).astype(int)     # 정답 0~4 → 0(정상) / 1(심장병)
df = df.drop(columns=["num"])

print("\n[2] 전처리 후")
print("크기 :", df.shape)                  # (297, 14)
print(df["target"].value_counts())

# 정답 분포 그래프
count = df["target"].value_counts().sort_index()
plt.figure(figsize=(5, 3.6))
plt.bar(["정상", "심장병"], count.values, color=["#5B8DB8", "#C0504D"], width=0.55)
for i, v in enumerate(count.values):
    plt.text(i, v + 4, f"{v}명", ha="center")
plt.ylim(0, 185)
plt.ylabel("사람 수")
plt.title("심장병 유무 (297명)")
plt.savefig("fig1_target.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------------
# 3. 학습 / 평가 데이터 나누기 (8 : 2)
# ---------------------------------------------------------------------
X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n[3] 데이터 나누기")
print("학습", len(X_train), "명 / 평가", len(X_test), "명")

# 변수마다 단위가 달라서 표준화한다 (평균 0, 표준편차 1)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------------------------------------------------
# 4. 모델 두 개를 학습해서 비교
# ---------------------------------------------------------------------
models = {
    "로지스틱 회귀": LogisticRegression(max_iter=1000),
    "랜덤포레스트": RandomForestClassifier(n_estimators=100, random_state=42),
}

print("\n[4] 모델 평가")
preds = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    preds[name] = pred
    print("\n" + name)
    print("  정확도 :", round(accuracy_score(y_test, pred), 3))
    print("  정밀도 :", round(precision_score(y_test, pred), 3))
    print("  재현율 :", round(recall_score(y_test, pred), 3))
    print("  F1     :", round(f1_score(y_test, pred), 3))
    print("  혼동행렬 :", confusion_matrix(y_test, pred).tolist())

# 혼동행렬 그래프
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, (name, pred) in zip(axes, preds.items()):
    cm = confusion_matrix(y_test, pred)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=15,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["정상", "심장병"]); ax.set_yticklabels(["정상", "심장병"])
    ax.set_xlabel("모델 예측"); ax.set_ylabel("실제")
    ax.set_title(name)
plt.savefig("fig2_confusion.png", dpi=150, bbox_inches="tight")

# ---------------------------------------------------------------------
# 5. 심장병 여부별 평균 비교 (중요한 변수가 실제로 차이가 나는지)
# ---------------------------------------------------------------------
print("\n[5] 심장병 여부별 평균")
print(df.groupby("target")[["thalach", "ca", "oldpeak"]].mean().round(1))

# ---------------------------------------------------------------------
# 6. 어떤 변수가 중요한지 (랜덤포레스트)
# ---------------------------------------------------------------------
rf = models["랜덤포레스트"]
importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)

print("\n[6] 중요한 변수")
print(importance.round(3))

plt.figure(figsize=(5.4, 3.8))
plt.barh(importance.index[::-1], importance.values[::-1], color="#4F81BD")
plt.xlabel("중요도")
plt.title("랜덤포레스트 변수 중요도 (상위 10개)")
plt.savefig("fig3_importance.png", dpi=150, bbox_inches="tight")

print("\n그래프 저장 완료 : fig1_target.png, fig2_confusion.png, fig3_importance.png")
