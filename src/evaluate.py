from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os

def evaluate_model(y_test, y_pred, model_name):
    os.makedirs("results", exist_ok=True)

    print(f"\n{model_name} Classification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")

    filename = f"results/{model_name}_confusion_matrix.png"
    plt.savefig(filename)
    plt.close()

    print(f"Confusion matrix kaydedildi: {filename}")