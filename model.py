from pathlib import Path  # 현재 파이썬 파일의 위치를 찾기 위해 경로 도구를 불러옵니다.
import pandas as pd  # 엑셀 데이터를 표 형태로 처리하기 위해 판다스를 불러옵니다.
import joblib  # 학습된 최종 모델을 파일로 저장하기 위해 불러옵니다.
from sklearn.base import clone  # 최종 학습용으로 모델 파이프라인을 복제하기 위해 불러옵니다.
from sklearn.compose import ColumnTransformer  # 열별 전처리 구성을 위해 불러옵니다.
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor  # 앙상블 회귀 모델을 불러옵니다.
from sklearn.linear_model import LinearRegression  # 선형 회귀 모델을 불러옵니다.
from sklearn.model_selection import GridSearchCV, KFold, cross_validate  # 교차검증과 하이퍼파라미터 탐색 도구를 불러옵니다.
from sklearn.pipeline import Pipeline  # 전처리 단계를 연결하기 위해 불러옵니다.
from sklearn.preprocessing import OneHotEncoder  # 시군명을 원-핫 인코딩하기 위해 불러옵니다.

DATA_PATH = Path(__file__).resolve().with_name("장애인전용주차구역위반과태료집계.xls")  # 입력 엑셀 파일 경로를 지정합니다.
MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")  # 최종 모델을 저장할 경로를 지정합니다.
FEATURE_COLUMNS = ["시군명", "기준년도", "위반건수"]  # 예측 입력 변수 열을 지정합니다.
CATEGORICAL_COLUMNS = ["시군명"]  # 원-핫 인코딩할 범주형 열을 지정합니다.
NUMERIC_COLUMNS = ["기준년도", "위반건수"]  # 그대로 전달할 수치형 열을 지정합니다.


def load_and_preprocess_data():  # 엑셀 데이터를 읽고 요청한 행을 제거한 뒤 입력과 타깃을 나눕니다.
    data = pd.read_excel(DATA_PATH)  # 같은 폴더의 엑셀 파일을 데이터프레임으로 읽습니다.
    data = data.dropna(subset=["위반건수"])  # 위반건수가 비어 있는 행을 제거합니다.
    data = data.loc[data["기준년도"] != 2026].copy()  # 기준년도가 2026인 행을 제거합니다.
    X = data[FEATURE_COLUMNS]  # 요청한 세 개의 입력 변수만 선택합니다.
    y = data["과태료부과금액"]  # 예측 대상인 과태료 부과 금액을 분리합니다.
    return X, y  # 교차검증 과정에서 각 폴드별로 변환할 원본 입력과 타깃을 반환합니다.


def create_preprocessor():  # 모델 파이프라인에 넣을 열별 전처리기를 새로 만듭니다.
    return ColumnTransformer(  # 열 종류에 따라 각기 다른 전처리를 설정합니다.
        transformers=[  # 열 이름과 적용할 변환기를 지정합니다.
            ("city", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),  # 시군명을 원-핫 인코딩합니다.
            ("numeric", "passthrough", NUMERIC_COLUMNS),  # 기준년도와 위반건수는 그대로 전달합니다.
        ],  # 열별 전처리 설정을 마칩니다.
        remainder="drop",  # 지정하지 않은 나머지 열은 사용하지 않습니다.
    )  # 열 전처리기 구성을 마칩니다.


def create_pipeline(regressor):  # 지정한 회귀 모델 앞에 전처리 단계를 연결합니다.
    return Pipeline(steps=[("preprocessor", create_preprocessor()), ("regressor", regressor)])  # 인코더와 회귀 모델을 하나의 파이프라인으로 반환합니다.


if __name__ == "__main__":  # 이 파일을 직접 실행했을 때만 전처리를 수행합니다.
    X, y = load_and_preprocess_data()  # 학습용 입력 변수와 타깃을 불러옵니다.
    cv = KFold(n_splits=5, shuffle=True, random_state=0)  # 데이터를 섞은 뒤 재현 가능한 5-폴드 교차검증을 설정합니다.
    estimators = {  # 비교할 세 가지 회귀 모델을 정의합니다.
        "LinearRegression": LinearRegression(),  # 선형 회귀 모델을 생성합니다.
        "RandomForestRegressor": RandomForestRegressor(random_state=0),  # 랜덤 포레스트 회귀 모델을 생성합니다.
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=0),  # 그래디언트 부스팅 회귀 모델을 생성합니다.
    }  # 모델 정의를 마칩니다.
    parameter_grids = {  # 각 모델에 적용할 하이퍼파라미터 후보를 정의합니다.
        "LinearRegression": {"regressor__fit_intercept": [True, False]},  # 절편 사용 여부를 탐색합니다.
        "RandomForestRegressor": {  # 랜덤 포레스트의 하이퍼파라미터 후보를 정의합니다.
            "regressor__n_estimators": [100, 300],  # 트리 개수를 탐색합니다.
            "regressor__max_depth": [None, 5, 10],  # 트리 최대 깊이를 탐색합니다.
            "regressor__min_samples_split": [2, 5],  # 분할에 필요한 최소 샘플 수를 탐색합니다.
            "regressor__min_samples_leaf": [1, 2],  # 리프 노드의 최소 샘플 수를 탐색합니다.
        },  # 랜덤 포레스트 후보 정의를 마칩니다.
        "GradientBoostingRegressor": {  # 그래디언트 부스팅의 하이퍼파라미터 후보를 정의합니다.
            "regressor__n_estimators": [100, 200],  # 부스팅 단계 수를 탐색합니다.
            "regressor__learning_rate": [0.03, 0.1],  # 학습률을 탐색합니다.
            "regressor__max_depth": [2, 3],  # 개별 회귀 트리의 최대 깊이를 탐색합니다.
            "regressor__min_samples_leaf": [1, 2],  # 리프 노드의 최소 샘플 수를 탐색합니다.
        },  # 그래디언트 부스팅 후보 정의를 마칩니다.
    }  # 하이퍼파라미터 후보 정의를 마칩니다.
    scoring = {  # 교차검증에서 계산할 세 가지 평가지표를 지정합니다.
        "r2": "r2",  # 결정계수를 계산합니다.
        "rmse": "neg_root_mean_squared_error",  # 음수 RMSE 점수를 사용해 RMSE를 계산합니다.
        "mae": "neg_mean_absolute_error",  # 음수 MAE 점수를 사용해 MAE를 계산합니다.
    }  # 평가지표 정의를 마칩니다.
    results = []  # 모델별 교차검증 평균을 저장할 목록을 준비합니다.
    pipelines = {}  # 모델별 전처리 및 회귀 파이프라인을 저장할 딕셔너리를 준비합니다.
    for model_name, estimator in estimators.items():  # 세 모델을 차례대로 교차검증합니다.
        pipeline = create_pipeline(estimator)  # 해당 모델과 원-핫 인코더를 파이프라인으로 묶습니다.
        pipelines[model_name] = pipeline  # 이후 튜닝에 사용할 파이프라인을 저장합니다.
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)  # 각 폴드 학습 자료 안에서 인코더를 학습하며 성능을 평가합니다.
        results.append({  # 현재 모델의 교차검증 평균 지표를 결과 목록에 추가합니다.
            "모델": model_name,  # 결과 표에 모델 이름을 기록합니다.
            "R² 평균": scores["test_r2"].mean(),  # 5개 폴드 결정계수의 평균을 기록합니다.
            "RMSE 평균": -scores["test_rmse"].mean(),  # 음수 점수를 양수 RMSE로 바꿔 평균을 기록합니다.
            "MAE 평균": -scores["test_mae"].mean(),  # 음수 점수를 양수 MAE로 바꿔 평균을 기록합니다.
        })  # 현재 모델의 결과 기록을 마칩니다.
    results_table = pd.DataFrame(results)  # 모델별 평가 결과를 표로 변환합니다.
    print("5-fold 교차검증 결과")  # 교차검증 결과 표의 제목을 출력합니다.
    print(results_table.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))  # 지표 평균을 보기 좋게 표로 출력합니다.
    best_model_name = results_table.loc[results_table["R² 평균"].idxmax(), "모델"]  # R² 평균이 가장 높은 모델을 선택합니다.
    best_pipeline = pipelines[best_model_name]  # 선택된 모델의 전처리 파이프라인을 가져옵니다.
    grid_search = GridSearchCV(  # 선택된 모델의 하이퍼파라미터를 5-폴드로 탐색합니다.
        estimator=best_pipeline,  # 최고 성능 모델의 전체 파이프라인을 탐색 대상으로 사용합니다.
        param_grid=parameter_grids[best_model_name],  # 해당 모델에 정의한 하이퍼파라미터 후보를 적용합니다.
        scoring="r2",  # 결정계수를 기준으로 최적 파라미터를 선택합니다.
        cv=cv,  # 모델 비교와 동일한 5-폴드 분할을 사용합니다.
        n_jobs=-1,  # 사용 가능한 CPU 코어를 활용합니다.
        refit=False,  # 전체 데이터 재학습은 최종 저장 단계에서 명시적으로 수행합니다.
    )  # 그리드 탐색기 구성을 마칩니다.
    grid_search.fit(X, y)  # 선택된 모델의 하이퍼파라미터 조합을 교차검증합니다.
    before_tuning_r2 = results_table.loc[results_table["모델"] == best_model_name, "R² 평균"].iloc[0]  # 튜닝 전 최고 모델의 평균 R²를 가져옵니다.
    after_tuning_r2 = grid_search.best_score_  # 그리드 탐색에서 얻은 최고 평균 R²를 가져옵니다.
    print(f"\n선택된 모델: {best_model_name}")  # 튜닝 대상 모델 이름을 출력합니다.
    print(f"튜닝 전 5-fold 평균 R²: {before_tuning_r2:.4f}")  # 튜닝 전 교차검증 평균 R²를 출력합니다.
    print(f"최적 파라미터: {grid_search.best_params_}")  # 교차검증에서 선택된 최적 하이퍼파라미터를 출력합니다.
    print(f"튜닝 후 5-fold 평균 R²: {after_tuning_r2:.4f}")  # 튜닝 후 교차검증 평균 R²를 출력합니다.
    final_model = clone(best_pipeline).set_params(**grid_search.best_params_)  # 최적 파라미터를 적용한 새 파이프라인을 만듭니다.
    final_model.fit(X, y)  # 선택된 파이프라인을 전체 데이터로 학습합니다.
    joblib.dump(final_model, MODEL_PATH)  # 학습된 최종 파이프라인을 model.joblib 파일로 저장합니다.
    print(f"최종 모델 저장 위치: {MODEL_PATH}")  # 저장된 모델의 경로를 출력합니다.
