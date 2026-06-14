# MNIST Digit Recognition

Bu proje, MNIST el yazısı rakam veri seti üzerinde rakam sınıflandırması yapmak amacıyla geliştirilmiştir. Projede K-Nearest Neighbors (KNN) ve Logistic Regression algoritmaları kullanılmış, modellerin başarı oranları karşılaştırılmış ve sonuçlar görselleştirilmiştir.

## Projenin Amacı

El yazısı ile yazılmış rakam görüntülerini sınıflandırmak ve farklı makine öğrenmesi algoritmalarının MNIST veri seti üzerindeki performanslarını karşılaştırmaktır.

Bu proje kapsamında:

- MNIST veri seti yüklenmiştir.
- Görüntü verileri makine öğrenmesi algoritmalarına uygun hale getirilmiştir.
- KNN ve Logistic Regression modelleri eğitilmiştir.
- Modellerin doğruluk oranları karşılaştırılmıştır.
- Confusion matrix ve tahmin görselleri oluşturulmuştur.
- Kullanıcının kendi çizdiği rakam görüntüsü üzerinden tahmin yapılmıştır.

## Kullanılan Teknolojiler

- Python
- Scikit-learn
- NumPy
- Matplotlib
- Joblib

## Kullanılan Algoritmalar

### K-Nearest Neighbors (KNN)

KNN algoritması, yeni bir veriyi sınıflandırırken eğitim verisindeki en yakın komşularını dikkate alır. Bu projede el yazısı rakam görüntülerinin benzerliklerine göre sınıflandırma yapılmıştır.

### Logistic Regression

Logistic Regression, sınıflandırma problemlerinde kullanılan temel makine öğrenmesi algoritmalarından biridir. Bu projede çok sınıflı rakam tahmini için kullanılmıştır.

## Proje Yapısı

```text
mnist-digit-recognition/
│
├── src/
│   ├── data_loader.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize.py
│   ├── draw_predict.py
│   └── utils.py
│
├── results/
│   ├── accuracy_comparison.png
│   ├── confusion_matrix.png
│   ├── knn_confusion_matrix.png
│   ├── logistic_regression_confusion_matrix.png
│   ├── mnist_samples.png
│   ├── predictions.png
│   ├── knn_predictions.png
│   ├── logistic_regression_predictions.png
│   ├── prediction_time_comparison.png
│   └── training_time_comparison.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
