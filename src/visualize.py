import matplotlib.pyplot as plt
import os

def show_samples(x_train, y_train, count=10):
    os.makedirs("results", exist_ok=True)

    plt.figure(figsize=(10, 4))

    for i in range(count):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title(f"Label: {y_train[i]}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("results/mnist_samples.png")
    plt.close()

    print("Görsel kaydedildi: results/mnist_samples.png")