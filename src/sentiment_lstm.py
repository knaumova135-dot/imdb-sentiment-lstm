# -*- coding: utf-8 -*-
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc
)

np.random.seed(42)
tf.random.set_seed(42)

MAX_FEATURES = 10000
MAXLEN = 150
IMAGES_DIR = "images"

def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=MAX_FEATURES)
    x_train = sequence.pad_sequences(x_train, maxlen=MAXLEN)
    x_test = sequence.pad_sequences(x_test, maxlen=MAXLEN)

    model = Sequential([
        Embedding(input_dim=MAX_FEATURES, output_dim=128, input_length=MAXLEN),
        LSTM(units=64, dropout=0.2, recurrent_dropout=0.2),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(x_train, y_train, batch_size=128, epochs=7, validation_split=0.2)

    print("\nВычисление метрик на тестовом наборе")
    y_pred_probs = model.predict(x_test, verbose=0).ravel()
    y_pred_classes = (y_pred_probs > 0.5).astype(int)

    accuracy = accuracy_score(y_test, y_pred_classes)
    precision = precision_score(y_test, y_pred_classes)
    recall = recall_score(y_test, y_pred_classes)
    f1 = f1_score(y_test, y_pred_classes)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_classes).ravel()
    specificity = tn / (tn + fp)

    fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
    roc_auc = auc(fpr, tpr)

    print(f"Accuracy:      {accuracy:.4f}")
    print(f"Precision:     {precision:.4f}")
    print(f"Recall:        {recall:.4f}")
    print(f"F1-score:      {f1:.4f}")
    print(f"Специфичность: {specificity:.4f}")
    print(f"ROC-AUC:       {roc_auc:.4f}")

    fig1 = plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "roc_curve.png"), dpi=200)
    plt.close(fig1)

    print("\nЗапуск 10 экспериментов с изменением количества нейронов")
    lstm_units_experiments = [8, 16, 24, 32, 40, 48, 56, 64, 96, 128]
    accuracy_results = []

    for units in lstm_units_experiments:
        exp_model = Sequential([
            Embedding(input_dim=MAX_FEATURES, output_dim=32, input_length=MAXLEN),
            LSTM(units=units, dropout=0.2, recurrent_dropout=0.2),
            Dense(1, activation="sigmoid"),
        ])
        exp_model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
        exp_model.fit(x_train, y_train, batch_size=256, epochs=7, verbose=0)

        _, acc = exp_model.evaluate(x_test, y_test, verbose=0)
        accuracy_results.append(acc)
        print(f"Эксперимент: LSTM units = {units:3d} | Accuracy = {acc:.4f}")

    fig2 = plt.figure(figsize=(8, 5))
    plt.plot(lstm_units_experiments, accuracy_results, marker="o", color="b", linestyle="-")
    plt.title("Зависимость Accuracy от количества нейронов в слое LSTM")
    plt.xlabel("Количество нейронов")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "units_tuning_7epochs.png"), dpi=200)
    plt.close(fig2)

if __name__ == "__main__":
    main()
