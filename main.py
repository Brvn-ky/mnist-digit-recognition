import os
import joblib

from src.data_loader import load_data
from src.visualize import show_samples
from src.utils import preprocess_data
from src.train import train_logistic_regression
from src.draw_predict import DigitDrawer

MODEL_PATH = "models/logistic_regression.pkl"

def main():
    print("Program başladı")

    x_train, y_train, x_test, y_test = load_data()

    print("Orijinal shape:", x_train.shape)

    show_samples(x_train, y_train)

    x_train, x_test = preprocess_data(x_train, x_test)

    print("Yeni shape:", x_train.shape)

    if os.path.exists(MODEL_PATH):
        print("Kayıtlı model bulundu, yükleniyor...")
        model = joblib.load(MODEL_PATH)
    else:
        print("Kayıtlı model bulunamadı, yeni model eğitiliyor...")
        model, accuracy = train_logistic_regression(x_train, y_train, x_test, y_test)
        print(f"Model başarı oranı: %{accuracy * 100:.2f}")

    app = DigitDrawer(model)
    app.run()

if __name__ == "__main__":
    main()