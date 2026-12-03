from pathlib import Path

import joblib

from train import predict


INCHES_PER_CM = 1 / 2.54
FEET_PER_METER = 1 / 0.3048
CUBIC_METERS_PER_CUBIC_FOOT = 0.028316846592


def predict_volume_m3(model, diameter_cm, height_m):
    diameter_inches = diameter_cm * INCHES_PER_CM
    height_feet = height_m * FEET_PER_METER
    volume_cubic_feet = predict(model, (diameter_inches, height_feet))
    return volume_cubic_feet * CUBIC_METERS_PER_CUBIC_FOOT


def read_tree_measurements():
    try:
        diameter_cm = float(input("나무 지름(cm): "))
        height_m = float(input("나무 높이(m): "))
    except ValueError:
        print("지름과 높이는 숫자로 입력하세요.")
        return None

    if diameter_cm <= 0 or height_m <= 0:
        print("지름과 높이는 0보다 커야 합니다.")
        return None

    return diameter_cm, height_m


def main():
    model_path = Path(__file__).with_name("model.joblib")
    model = joblib.load(model_path)

    while True:
        print("\n1. 나무 부피 예측")
        print("2. 여러 그루의 재적 합계")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "0":
            print("종료합니다.")
            break
        if choice not in ("1", "2"):
            print("잘못된 선택입니다. 1, 2 또는 0을 입력하세요.")
            continue

        if choice == "1":
            measurements = read_tree_measurements()
            if measurements is None:
                continue
            volume_m3 = predict_volume_m3(model, *measurements)
            print(f"예측 부피: {volume_m3:.3f} m³")
            continue

        try:
            tree_count = int(input("나무는 몇 그루인가요? "))
        except ValueError:
            print("나무 그루 수는 정수로 입력하세요.")
            continue

        if tree_count <= 0:
            print("나무 그루 수는 0보다 커야 합니다.")
            continue

        total_volume_m3 = 0.0
        for tree_number in range(1, tree_count + 1):
            print(f"{tree_number}번째 나무")
            measurements = read_tree_measurements()
            if measurements is None:
                break
            total_volume_m3 += predict_volume_m3(model, *measurements)
        else:
            print(f"재적 합계: {total_volume_m3:.3f} m³")


if __name__ == "__main__":
    main()
