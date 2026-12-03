from pathlib import Path  # 현재 파이썬 파일의 위치를 찾기 위해 경로 도구를 불러옵니다.
import math  # 입력한 숫자가 유효한 실수인지 확인하기 위해 수학 도구를 불러옵니다.
import joblib  # 저장된 예측 모델을 불러오기 위해 잡립을 불러옵니다.
import pandas as pd  # 모델 입력을 데이터프레임으로 만들기 위해 판다스를 불러옵니다.

MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")  # 같은 폴더의 저장된 모델 경로를 지정합니다.
DATA_PATH = Path(__file__).resolve().with_name("장애인전용주차구역위반과태료집계.xls")  # 징수율 계산에 사용할 엑셀 파일 경로를 지정합니다.
FEATURE_COLUMNS = ["시군명", "기준년도", "위반건수"]  # 모델 입력에 필요한 열과 순서를 지정합니다.


def load_collection_rates():  # 엑셀 자료에서 시군별 과태료 징수율을 계산합니다.
    data = pd.read_excel(DATA_PATH)  # 같은 폴더의 엑셀 파일을 데이터프레임으로 읽습니다.
    city_totals = data.groupby("시군명")[["과태료부과금액", "과태료징수금액"]].sum()  # 시군별 부과금액과 징수금액을 합산합니다.
    denominators = city_totals["과태료부과금액"].replace(0, float("nan"))  # 0으로 나누는 경우를 결측값으로 바꿉니다.
    collection_rates = city_totals["과태료징수금액"].div(denominators)  # 징수금액 합계를 부과금액 합계로 나눕니다.
    return collection_rates.to_dict()  # 시군명을 키로 하는 징수율 딕셔너리를 반환합니다.


def load_city_unit_prices():  # 엑셀 자료에서 시군별 과거 과태료 1건당 평균 단가를 계산합니다.
    data = pd.read_excel(DATA_PATH)  # 같은 폴더의 엑셀 파일을 데이터프레임으로 읽습니다.
    city_totals = data.groupby("시군명")[["과태료부과금액", "위반건수"]].sum()  # 시군별 부과금액과 위반건수를 합산합니다.
    denominators = city_totals["위반건수"].replace(0, float("nan"))  # 위반건수가 0인 경우의 나눗셈을 결측값으로 처리합니다.
    unit_prices = city_totals["과태료부과금액"].div(denominators)  # 시군별 부과금액 합계를 위반건수 합계로 나눕니다.
    return unit_prices.dropna().sort_values(ascending=False).to_dict()  # 단가 높은 순으로 정렬해 시군별 평균 단가를 반환합니다.


def predict_fine(model):  # 사용자 입력을 받아 예상 과태료 부과 금액을 계산합니다.
    city_name = input("시군명을 입력하세요: ").strip()  # 시군명을 입력받고 앞뒤 공백을 제거합니다.
    if not city_name:  # 시군명이 비어 있는지 확인합니다.
        print("시군명을 입력해 주세요.")  # 빈 시군명 입력에 대한 안내를 출력합니다.
        return  # 현재 예측을 마치고 메뉴로 돌아갑니다.
    try:  # 기준년도와 위반건수를 숫자로 변환합니다.
        base_year = float(input("기준년도를 입력하세요: "))  # 기준년도를 숫자로 입력받습니다.
        violation_count = float(input("위반건수를 입력하세요: "))  # 위반건수를 숫자로 입력받습니다.
    except ValueError:  # 숫자로 변환할 수 없는 입력을 처리합니다.
        print("기준년도와 위반건수는 숫자로 입력해 주세요.")  # 잘못된 숫자 입력에 대한 안내를 출력합니다.
        return  # 현재 예측을 마치고 메뉴로 돌아갑니다.
    if not math.isfinite(base_year) or not math.isfinite(violation_count):  # 무한대나 NaN 입력인지 확인합니다.
        print("기준년도와 위반건수에는 유효한 숫자를 입력해 주세요.")  # 유효하지 않은 숫자 입력을 안내합니다.
        return  # 현재 예측을 마치고 메뉴로 돌아갑니다.
    input_data = pd.DataFrame(  # 입력값을 모델이 요구하는 데이터프레임으로 구성합니다.
        [[city_name, base_year, violation_count]],  # 입력값을 한 행으로 만듭니다.
        columns=FEATURE_COLUMNS,  # 모델 학습 때 사용한 열 이름과 순서를 적용합니다.
    )  # 예측 입력 데이터프레임 구성을 마칩니다.
    predicted_amount = float(model.predict(input_data)[0])  # 모델로 금액을 예측하고 첫 번째 결과를 가져옵니다.
    print(f"예상 과태료 부과금액: 약 {predicted_amount / 10_000:,.1f}만 원")  # 원 단위를 만 원 단위로 바꿔 출력합니다.


def predict_collection_amounts(model, collection_rates):  # 예상 부과액에 징수율을 적용해 징수액과 미징수액을 계산합니다.
    city_name = input("시군명을 입력하세요: ").strip()  # 시군명을 입력받고 앞뒤 공백을 제거합니다.
    if not city_name:  # 시군명이 비어 있는지 확인합니다.
        print("시군명을 입력해 주세요.")  # 빈 시군명 입력에 대한 안내를 출력합니다.
        return  # 현재 계산을 마치고 메뉴로 돌아갑니다.
    if city_name not in collection_rates:  # 엑셀 데이터에 해당 시군이 있는지 확인합니다.
        print("엑셀 데이터에 없는 시군명입니다. 엑셀에 등록된 시군명을 입력해 주세요.")  # 등록되지 않은 시군명을 안내합니다.
        return  # 현재 계산을 마치고 메뉴로 돌아갑니다.
    try:  # 기준년도와 위반건수를 숫자로 변환합니다.
        base_year = float(input("기준년도를 입력하세요: "))  # 기준년도를 숫자로 입력받습니다.
        violation_count = float(input("위반건수를 입력하세요: "))  # 위반건수를 숫자로 입력받습니다.
    except ValueError:  # 숫자로 변환할 수 없는 입력을 처리합니다.
        print("기준년도와 위반건수는 숫자로 입력해 주세요.")  # 잘못된 숫자 입력에 대한 안내를 출력합니다.
        return  # 현재 계산을 마치고 메뉴로 돌아갑니다.
    if not math.isfinite(base_year) or not math.isfinite(violation_count):  # 무한대나 NaN 입력인지 확인합니다.
        print("기준년도와 위반건수에는 유효한 숫자를 입력해 주세요.")  # 유효하지 않은 숫자 입력을 안내합니다.
        return  # 현재 계산을 마치고 메뉴로 돌아갑니다.
    collection_rate = float(collection_rates[city_name])  # 해당 시군의 징수율을 가져옵니다.
    if not math.isfinite(collection_rate):  # 부과금액 합계가 0이라 징수율을 구할 수 없는지 확인합니다.
        print("해당 시군은 과태료 부과금액 합계가 0이어서 징수율을 계산할 수 없습니다.")  # 징수율 계산 불가 사유를 안내합니다.
        return  # 현재 계산을 마치고 메뉴로 돌아갑니다.
    input_data = pd.DataFrame(  # 입력값을 모델이 요구하는 데이터프레임으로 구성합니다.
        [[city_name, base_year, violation_count]],  # 입력값을 한 행으로 만듭니다.
        columns=FEATURE_COLUMNS,  # 모델 학습 때 사용한 열 이름과 순서를 적용합니다.
    )  # 예측 입력 데이터프레임 구성을 마칩니다.
    assessed_amount = float(model.predict(input_data)[0])  # 모델로 예상 과태료 부과금액을 계산합니다.
    collected_amount = assessed_amount * collection_rate  # 예상 부과금액에 해당 시군의 징수율을 곱합니다.
    uncollected_amount = assessed_amount - collected_amount  # 부과금액에서 예상 징수액을 빼 미징수액을 계산합니다.
    print(f"예상 과태료 부과금액: 약 {assessed_amount / 10_000:,.1f}만 원")  # 예상 부과금액을 만 원 단위로 출력합니다.
    print(f"징수율: {collection_rate:.1%}")  # 시군별 징수율을 백분율로 출력합니다.
    print(f"예상 징수액: 약 {collected_amount / 10_000:,.1f}만 원")  # 예상 징수액을 만 원 단위로 출력합니다.
    print(f"예상 미징수액: 약 {uncollected_amount / 10_000:,.1f}만 원")  # 예상 미징수액을 만 원 단위로 출력합니다.


def compare_city_unit_prices(model, city_unit_prices):  # 예상 단가를 시군별 과거 평균 단가와 비교합니다.
    city_name = input("시군명을 입력하세요: ").strip()  # 시군명을 입력받고 앞뒤 공백을 제거합니다.
    if not city_name:  # 시군명이 비어 있는지 확인합니다.
        print("시군명을 입력해 주세요.")  # 빈 시군명 입력에 대한 안내를 출력합니다.
        return  # 현재 비교를 마치고 메뉴로 돌아갑니다.
    if city_name not in city_unit_prices:  # 엑셀에 해당 시군의 과거 평균 단가가 있는지 확인합니다.
        print("엑셀 데이터에 없는 시군명이거나 과거 평균 단가를 계산할 수 없습니다.")  # 비교할 수 없는 시군명을 안내합니다.
        return  # 현재 비교를 마치고 메뉴로 돌아갑니다.
    try:  # 기준년도와 위반건수를 숫자로 변환합니다.
        base_year = float(input("기준년도를 입력하세요: "))  # 기준년도를 숫자로 입력받습니다.
        violation_count = float(input("위반건수를 입력하세요: "))  # 위반건수를 숫자로 입력받습니다.
    except ValueError:  # 숫자로 변환할 수 없는 입력을 처리합니다.
        print("기준년도와 위반건수는 숫자로 입력해 주세요.")  # 잘못된 숫자 입력에 대한 안내를 출력합니다.
        return  # 현재 비교를 마치고 메뉴로 돌아갑니다.
    if not math.isfinite(base_year) or not math.isfinite(violation_count):  # 무한대나 NaN 입력인지 확인합니다.
        print("기준년도와 위반건수에는 유효한 숫자를 입력해 주세요.")  # 유효하지 않은 숫자 입력을 안내합니다.
        return  # 현재 비교를 마치고 메뉴로 돌아갑니다.
    if violation_count <= 0:  # 단가를 계산할 수 없는 0 이하의 위반건수인지 확인합니다.
        print("단가 계산을 위해 위반건수는 0보다 큰 숫자로 입력해 주세요.")  # 위반건수 입력 기준을 안내합니다.
        return  # 현재 비교를 마치고 메뉴로 돌아갑니다.
    input_data = pd.DataFrame(  # 입력값을 모델이 요구하는 데이터프레임으로 구성합니다.
        [[city_name, base_year, violation_count]],  # 입력값을 한 행으로 만듭니다.
        columns=FEATURE_COLUMNS,  # 모델 학습 때 사용한 열 이름과 순서를 적용합니다.
    )  # 예측 입력 데이터프레임 구성을 마칩니다.
    predicted_amount = float(model.predict(input_data)[0])  # 모델로 예상 과태료 부과금액을 예측합니다.
    predicted_unit_price = predicted_amount / violation_count  # 예상 부과금액을 위반건수로 나눠 예상 단가를 계산합니다.
    historical_unit_price = float(city_unit_prices[city_name])  # 해당 시군의 과거 평균 단가를 가져옵니다.
    city_ranks = {name: rank for rank, name in enumerate(city_unit_prices, start=1)}  # 정렬된 시군 목록을 1위부터 순위로 변환합니다.
    rank = city_ranks[city_name]  # 입력한 시군의 과거 평균 단가 순위를 가져옵니다.
    city_count = len(city_ranks)  # 순위를 비교할 전체 시군 수를 계산합니다.
    if rank <= city_count / 3:  # 전체 시군 중 상위 3분의 1에 해당하는지 확인합니다.
        rating = "상"  # 상위 3분의 1 판정을 지정합니다.
    elif rank <= city_count * 2 / 3:  # 전체 시군 중 중간 3분의 1에 해당하는지 확인합니다.
        rating = "중"  # 중간 3분의 1 판정을 지정합니다.
    else:  # 나머지 시군을 하위 3분의 1로 처리합니다.
        rating = "하"  # 하위 3분의 1 판정을 지정합니다.
    print(f"예상 단가: {predicted_unit_price:,.1f}원/건")  # 예상 과태료 단가를 원 단위로 출력합니다.
    print(f"과거 평균 단가: {historical_unit_price:,.1f}원/건")  # 과거 평균 단가를 원 단위로 출력합니다.
    print(f"과거 평균 단가 순위: {rank}위 / {city_count}개 시군")  # 해당 시군의 전체 순위를 출력합니다.
    print(f"판정: {rating}")  # 단가 순위에 따른 판정을 출력합니다.


def main():  # 반복 메뉴를 실행하는 CLI의 시작점입니다.
    model = joblib.load(MODEL_PATH)  # 같은 폴더의 model.joblib 파일에서 모델을 불러옵니다.
    collection_rates = load_collection_rates()  # 엑셀에서 시군별 징수율을 한 번 계산합니다.
    city_unit_prices = load_city_unit_prices()  # 엑셀에서 시군별 과거 평균 단가를 한 번 계산합니다.
    while True:  # 사용자가 종료를 선택할 때까지 메뉴를 반복합니다.
        print("\n메뉴")  # 메뉴 제목을 출력합니다.
        print("1. 예상 과태료 부과금액 예측")  # 첫 번째 기능을 출력합니다.
        print("2. 예상 징수액·미징수액 계산")  # 두 번째 기능을 출력합니다.
        print("3. 위반 1건당 과태료 단가 비교")  # 세 번째 기능을 출력합니다.
        print("0. 종료")  # 종료 메뉴를 출력합니다.
        try:  # 메뉴 입력을 정수로 변환합니다.
            menu_choice = int(input("메뉴 번호를 입력하세요: "))  # 메뉴 번호를 입력받습니다.
        except ValueError:  # 숫자가 아닌 메뉴 입력을 처리합니다.
            print("메뉴 번호는 0, 1, 2 또는 3의 숫자로 입력해 주세요.")  # 잘못된 메뉴 입력을 안내합니다.
            continue  # 메뉴를 다시 출력합니다.
        if menu_choice == 0:  # 종료 메뉴를 선택했는지 확인합니다.
            print("프로그램을 종료합니다.")  # 종료 안내를 출력합니다.
            break  # 메뉴 반복을 끝냅니다.
        if menu_choice == 1:  # 과태료 예측 메뉴를 선택했는지 확인합니다.
            predict_fine(model)  # 입력을 받아 예측 결과를 출력합니다.
        elif menu_choice == 2:  # 징수액과 미징수액 계산 메뉴를 선택했는지 확인합니다.
            predict_collection_amounts(model, collection_rates)  # 입력을 받아 예상 징수액과 미징수액을 출력합니다.
        elif menu_choice == 3:  # 위반 1건당 과태료 단가 비교 메뉴를 선택했는지 확인합니다.
            compare_city_unit_prices(model, city_unit_prices)  # 입력을 받아 예상 단가와 과거 평균 단가를 비교합니다.
        else:  # 메뉴에 없는 숫자를 입력했는지 확인합니다.
            print("0, 1, 2 또는 3을 선택해 주세요.")  # 올바른 메뉴 번호를 안내합니다.


if __name__ == "__main__":  # 이 파일을 직접 실행했을 때 CLI를 시작합니다.
    main()  # 프로그램의 반복 메뉴를 실행합니다.