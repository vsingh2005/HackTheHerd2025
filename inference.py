import time
import csv
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from luma.core.interface.serial import i2c
from luma.oled.device import ssd1306
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt


serial = i2c(port=1, address=0x3C)
oled = ssd1306(serial)
font = ImageFont.load_default()
def oled_text(lines):
    img = Image.new("1", (oled.width, oled.height), 0)
    draw = ImageDraw.Draw(img)
    y = 0
    for line in lines:
        draw.text((0, y), line, font=font, fill=255)
        y += 12
    oled.display(img)

cap = None
for i in range(0, 20):
    temp = cv2.VideoCapture(i)
    if temp.isOpened():
        cap = temp
        print(f"Using camera /dev/video{i}")
        break
if cap is None:
    raise RuntimeError("No camera detected!")

model = tf.keras.models.load_model("fruit_model.h5")
labels = ["apple", "banana", "orange", "none"]

CSV_FILE = "waste_log.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "class", "confidence"])


plt.ion()  # interactive mode
fig, ax = plt.subplots()

ignore_classes = ["none"]

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # inferencing
    img = cv2.resize(frame, (224, 224)).astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)[0]
    idx = np.argmax(preds)
    class_name = labels[idx]
    conf = float(preds[idx])
    timestamp = int(time.time())

    with open(CSV_FILE, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([timestamp, class_name, conf])
    df = pd.read_csv(CSV_FILE, header=0)
    if 'class' in df.columns:
        df_filtered = df[~df['class'].isin(ignore_classes)]
        counts = df_filtered['class'].value_counts()
    else:
        counts = pd.Series(dtype=int)

    # plotting
    ax.clear()
    counts.plot(kind='bar', ax=ax, color='orange', title="Fruit Frequency (ignoring none)")
    ax.set_ylabel("Count")
    ax.set_xlabel("Fruit")
    plt.pause(0.001)  # update the plot

    lines = [
        f"Now: {class_name} ({conf:.2f})"
    ]

    # Add top 3 counts from CSV
    top_counts = counts.head(3)
    for k, v in zip(top_counts.index, top_counts.values):
        lines.append(f"{k}: {v}")

    oled_text(lines)


