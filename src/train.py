from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

def train_logistic_regression(x_train, y_train, x_test, y_test):
    print("Logistic Regression modeli eğitiliyor...")

    model = LogisticRegression(max_iter=1000)

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/logistic_regression.pkl")

    print("Logistic Regression Accuracy:", accuracy)

    return model, accuracy