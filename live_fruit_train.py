import cv2
import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout


SAVE_DIR = "live_fruit_dataset" 
CLASSES = ["Apple", "Banana", "Clementine", "None"] 
IMG_SIZE = (224, 224)
CAPTURE_INTERVAL = 1
TRAIN_INTERVAL = 20 
BATCH_SIZE = 8
EPOCHS = 1                           

for c in CLASSES:
    os.makedirs(os.path.join(SAVE_DIR, c), exist_ok=True)


cap = cv2.VideoCapture(0)  # Change to 1 if using another camera
base = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights='imagenet'
)
base.trainable = False

model = Sequential([
    base,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(len(CLASSES), activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Model ready.")

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

last_train_time = time.time()
current_class_index = 0

print("Press q to quit. Press n to switch to the next class.\n")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        cv2.imshow("Live Capture", frame)

        timestamp = int(time.time())
        class_name = CLASSES[current_class_index]
        save_path = os.path.join(SAVE_DIR, class_name, f"{timestamp}.jpg")
        cv2.imwrite(save_path, frame)
        print(f"[{time.strftime('%H:%M:%S')}] Captured image for class '{class_name}': {save_path}")
        print(f"Rotate the fruit for the next image...\n")

        # Online training
        if time.time() - last_train_time > TRAIN_INTERVAL:
            train_gen = datagen.flow_from_directory(
                SAVE_DIR,
                target_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                class_mode='categorical',
                subset='training'
            )
            val_gen = datagen.flow_from_directory(
                SAVE_DIR,
                target_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                class_mode='categorical',
                subset='validation'
            )

            if train_gen.samples > 0 and val_gen.samples > 0:
                model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)
                last_train_time = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] Model updated with new images!\n")
            else:
                print(f"[{time.strftime('%H:%M:%S')}] Not enough images to train yet.\n")

        key = cv2.waitKey(CAPTURE_INTERVAL * 1000) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('n'):
            current_class_index = (current_class_index + 1) % len(CLASSES)
            print(f"Switched to class: {CLASSES[current_class_index]}\n")

finally:
    cap.release()
    cv2.destroyAllWindows()

    model.save("fruit_model.h5")
    print("Final model saved as 'fruit_model.h5'.")
    with open("labels.txt", "w") as f:
        f.write("\n".join(CLASSES))
    print("Labels saved in 'labels.txt'.")

