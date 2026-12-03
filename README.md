# 데이터 분석 14주차 프로젝트 — 심장병 유무 예측

컴퓨터소프트웨어과 202312033 박지호

## 데이터 출처

- UCI Machine Learning Repository — Heart Disease (Cleveland)
- https://archive.ics.uci.edu/dataset/45/heart+disease
- 실제 환자 303명 × 14열 (1988년 미국 클리블랜드 클리닉 기록, AI로 만든 데이터 아님)
- 원본 `processed.cleveland.data` 는 열 이름이 없어서, UCI가 공개한 변수 설명대로 열 이름 14개만 붙여 `data_analysis_project.csv` 로 저장했습니다. 값은 바꾸지 않았습니다.

## 파일

| 파일 | 설명 |
| --- | --- |
| `data_analysis_project.py` | 분석 코드 (pandas · scikit-learn · matplotlib) |
| `data_analysis_project.csv` | 데이터 (303행 × 14열) |
| `데이터분석_14주차_프로젝트_박지호_심플.pptx` | 프로젝트 설명 PPT |
| `fig1_target.png` | 심장병 유무 인원 막대그래프 |
| `fig2_confusion.png` | 두 모델 혼동행렬 |
| `fig3_importance.png` | 랜덤포레스트 변수 중요도 |

## 실행 방법

```
pip install pandas scikit-learn matplotlib
python data_analysis_project.py
```

## 결과 (평가용 60명)

| 모델 | 정확도 | 정밀도 | 재현율 | F1 |
| --- | --- | --- | --- | --- |
| 로지스틱 회귀 | 0.867 | 0.833 | 0.833 | 0.833 |
| 랜덤포레스트 | 0.883 | 0.840 | 0.875 | 0.857 |
