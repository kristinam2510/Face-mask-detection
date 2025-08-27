# model.py
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

class FaceMaskDetector:
    def __init__(self, model_path: str | None = None, input_shape=(224, 224, 3)):
        self.model: tf.keras.Model | None = None
        self.input_shape = input_shape
        self.labels = {0: "Mask", 1: "No Mask"}
        self.colors = {0: (0, 255, 0), 1: (0, 0, 255)}  # green = Mask, red = No Mask

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if model_path and os.path.exists(model_path):
            self.load(model_path)

    # ---------------- Model ---------------- #
    def build(self, lr=1e-4):
        model = Sequential([
            Conv2D(32, (3, 3), activation="relu", input_shape=self.input_shape),
            MaxPooling2D(2, 2),

            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),

            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),

            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),

            Flatten(),
            Dropout(0.5),
            Dense(512, activation="relu"),
            Dropout(0.3),
            Dense(2, activation="softmax")
        ])
        model.compile(optimizer=Adam(learning_rate=lr),
                      loss="categorical_crossentropy",
                      metrics=["accuracy"])
        self.model = model
        return model

    def save(self, path="mask_detection_model.h5"):
        if self.model is None:
            raise RuntimeError("Model not built.")
        self.model.save(path)

    def load(self, path="mask_detection_model.h5"):
        self.model = load_model(path)

    # ------------- Data utils ------------- #
    def make_generators(self, dataset_dir: str, img_size=(224, 224), batch_size=32, val_split=0.2):
        datagen = ImageDataGenerator(
            rescale=1/255.0,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            validation_split=val_split,
        )
        train_gen = datagen.flow_from_directory(
            dataset_dir, target_size=img_size, batch_size=batch_size,
            class_mode="categorical", subset="training"
        )
        val_gen = datagen.flow_from_directory(
            dataset_dir, target_size=img_size, batch_size=batch_size,
            class_mode="categorical", subset="validation"
        )
        return train_gen, val_gen

    # ------------- Inference -------------- #
    def _preprocess(self, bgr_face, size=(224, 224)):
        img = cv2.resize(bgr_face, size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32")/255.0
        return np.expand_dims(img, axis=0)

    def predict_face(self, bgr_face):
        if self.model is None:
            raise RuntimeError("Load or build a model before prediction.")
        x = self._preprocess(bgr_face)
        probs = self.model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        return idx, float(probs[idx])  # class index, confidence

    def detect_on_frame(self, frame, threshold=0.7):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        results = []
        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            cls, conf = self.predict_face(face)

            if conf < threshold:
                label = f"Uncertain: {conf:.2f}"
                color = (0, 255, 255)  # Yellow for uncertain
            else:
                label = f"{self.labels[cls]}: {conf:.2f}"
                color = self.colors[cls]

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            results.append({"bbox": (x, y, w, h), "class": cls, "conf": conf})
        return frame, results
