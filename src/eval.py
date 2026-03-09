import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# paths
PROCESSED_CSV = "data/processed_news.csv"

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "news_rnn_model.h5")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "encoder.pkl")

MAX_LEN = 120


def load_artifacts():

    print("Loading model artifacts...")

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(ENCODER_PATH, "rb") as f:
        encoder = pickle.load(f)

    return model, tokenizer, encoder


def evaluate_model(model, tokenizer, encoder):

    print("Loading dataset...")

    df = pd.read_csv(PROCESSED_CSV)

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()

    y_int = encoder.transform(labels)

    # recreate test split (same as training)
    _, X_test_texts, _, y_test = train_test_split(
        texts,
        y_int,
        test_size=0.2,
        random_state=42,
        stratify=y_int
    )

    print("Test samples:", len(X_test_texts))

    # tokenize
    seq = tokenizer.texts_to_sequences(X_test_texts)

    X_test = pad_sequences(seq, maxlen=MAX_LEN)

    print("Running predictions...")

    preds = model.predict(X_test)

    y_pred = np.argmax(preds, axis=1)

    print("\nClassification Report:\n")

    print(classification_report(
        y_test,
        y_pred,
        target_names=list(encoder.classes_)
    ))

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8,6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    plt.tight_layout()

    save_path = os.path.join(MODEL_DIR, "confusion_matrix.png")

    plt.savefig(save_path)

    print("\nConfusion matrix saved to:", save_path)

    plt.show()


if __name__ == "__main__":

    model, tokenizer, encoder = load_artifacts()

    evaluate_model(model, tokenizer, encoder)