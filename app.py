from pathlib import Path

import joblib

from train import predict


INCHES_PER_CM = 1 / 2.54
FEET_PER_METER = 1 / 0.3048
CUBIC_METERS_PER_CUBIC_FOOT = 0.028316846592


def main():
    model_path = Path(__file__).with_name("model.joblib")
    model = joblib.load(model_path)

    while True:
        print("\n1. 나무 부피 예측")
        print("0. 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "0":
            print("종료합니다.")
            break
        if choice != "1":
            print("잘못된 선택입니다. 1 또는 0을 입력하세요.")
            continue

        try:
            diameter_cm = float(input("나무 지름(cm): "))
            height_m = float(input("나무 높이(m): "))
        except ValueError:
            print("지름과 높이는 숫자로 입력하세요.")
            continue

        if diameter_cm <= 0 or height_m <= 0:
            print("지름과 높이는 0보다 커야 합니다.")
            continue

        diameter_inches = diameter_cm * INCHES_PER_CM
        height_feet = height_m * FEET_PER_METER
        volume_cubic_feet = predict(model, (diameter_inches, height_feet))
        volume_cubic_meters = volume_cubic_feet * CUBIC_METERS_PER_CUBIC_FOOT
        print(f"예측 부피: {volume_cubic_meters:.3f} m³")


if __name__ == "__main__":
    main()
