import os
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import matplotlib.pyplot as plt


class DigitDrawer:
    def __init__(self, model):
        self.model = model

        self.width = 280
        self.height = 280
        self.bg_color = "black"
        self.draw_color = "white"
        self.brush_size = 10

        self.root = tk.Tk()
        self.root.title("El Yazısı Rakam Tahmini")

        self.canvas = tk.Canvas(
            self.root,
            width=self.width,
            height=self.height,
            bg=self.bg_color
        )
        self.canvas.grid(row=0, column=0, columnspan=3, padx=10, pady=10)

        self.prediction_label = Label(self.root, text="Tahmin: -", font=("Arial", 16))
        self.prediction_label.grid(row=1, column=0, columnspan=3, pady=5)

        self.probability_label = Label(
            self.root,
            text="Olasılıklar: -",
            font=("Arial", 10),
            justify="left"
        )
        self.probability_label.grid(row=2, column=0, columnspan=3, pady=5)

        self.predict_button = Button(
            self.root,
            text="Tahmin Et",
            command=self.predict_digit,
            width=15
        )
        self.predict_button.grid(row=3, column=0, pady=10)

        self.clear_button = Button(
            self.root,
            text="Temizle",
            command=self.clear_canvas,
            width=15
        )
        self.clear_button.grid(row=3, column=1, pady=10)

        self.exit_button = Button(
            self.root,
            text="Çıkış",
            command=self.root.destroy,
            width=15
        )
        self.exit_button.grid(row=3, column=2, pady=10)

        self.image = Image.new("L", (self.width, self.height), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)

    def paint(self, event):
        x1 = event.x - self.brush_size
        y1 = event.y - self.brush_size
        x2 = event.x + self.brush_size
        y2 = event.y + self.brush_size

        self.canvas.create_oval(
            x1, y1, x2, y2,
            fill=self.draw_color,
            outline=self.draw_color
        )
        self.draw.ellipse([x1, y1, x2, y2], fill=255)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.width, self.height), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.prediction_label.config(text="Tahmin: -")
        self.probability_label.config(text="Olasılıklar: -")

    def preprocess_image(self):
        img = self.image.copy()

        # Boş çizim kontrolü
        bbox = img.getbbox()
        if bbox is None:
            return None

        # Sadece çizilen kısmı al
        img = img.crop(bbox)

        # Oranı bozmadan küçült
        img.thumbnail((20, 20))

        # 28x28 siyah arkaplan oluştur
        new_img = Image.new("L", (28, 28), 0)

        # Ortaya yerleştir
        paste_x = (28 - img.width) // 2
        paste_y = (28 - img.height) // 2
        new_img.paste(img, (paste_x, paste_y))

        # Hafif blur
        new_img = new_img.filter(ImageFilter.GaussianBlur(radius=0.5))

        img_array = np.array(new_img).astype("float32") / 255.0

        # Kütle merkezine göre ortalama
        coords = np.argwhere(img_array > 0.1)
        if len(coords) > 0:
            center_y, center_x = coords.mean(axis=0)
            shift_x = int(round(14 - center_x))
            shift_y = int(round(14 - center_y))

            shifted = np.zeros_like(img_array)

            for y in range(28):
                for x in range(28):
                    new_y = y + shift_y
                    new_x = x + shift_x
                    if 0 <= new_y < 28 and 0 <= new_x < 28:
                        shifted[new_y, new_x] = img_array[y, x]

            img_array = shifted

        img_vector = img_array.reshape(1, -1)

        os.makedirs("results", exist_ok=True)
        plt.figure(figsize=(3, 3))
        plt.imshow(img_array, cmap="gray")
        plt.title("İşlenmiş Görsel (28x28)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("results/drawn_digit_processed.png")
        plt.close()

        return img_vector

    def predict_digit(self):
        img_vector = self.preprocess_image()

        if img_vector is None:
            self.prediction_label.config(text="Tahmin: Boş çizim")
            self.probability_label.config(text="Olasılıklar: -")
            return

        prediction = self.model.predict(img_vector)[0]
        probabilities = self.model.predict_proba(img_vector)[0]

        self.prediction_label.config(text=f"Tahmin: {prediction}")

        prob_text = "\n".join(
            [f"{i}: %{p * 100:.2f}" for i, p in enumerate(probabilities)]
        )
        self.probability_label.config(text=prob_text)

        print("\nTahmin sonucu:", prediction)
        print("Sınıf olasılıkları:")
        for i, p in enumerate(probabilities):
            print(f"{i}: %{p * 100:.2f}")

    def run(self):
        self.root.mainloop()