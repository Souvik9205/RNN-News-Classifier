import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout
from tensorflow.keras.layers import Bidirectional
from tensorflow.keras.utils import to_categorical


DATA_PATH = "data/processed_news.csv"
MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "news_rnn_model.h5")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "encoder.pkl")


NUM_WORDS = 20000
MAX_LEN = 120
EMBED_DIM = 128
RNN_UNITS = 128
BATCH_SIZE = 128
EPOCHS = 10


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(str).tolist()

    print("Samples:", len(texts))


    encoder = LabelEncoder()
    y_int = encoder.fit_transform(labels)
    y = to_categorical(y_int)

    num_classes = y.shape[1]

    print("Classes:", list(encoder.classes_))


    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y_int
    )


    tokenizer = Tokenizer(num_words=NUM_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_texts)

    X_train_seq = tokenizer.texts_to_sequences(X_train_texts)
    X_test_seq = tokenizer.texts_to_sequences(X_test_texts)


    X_train = pad_sequences(X_train_seq, maxlen=MAX_LEN)
    X_test = pad_sequences(X_test_seq, maxlen=MAX_LEN)

    model = Sequential([
        Embedding(NUM_WORDS, EMBED_DIM),
        Bidirectional(SimpleRNN(RNN_UNITS)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])


    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )


    model.summary()


    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1
    )


    loss, acc = model.evaluate(X_test, y_test)

    print("Test Accuracy:", acc)


    model.save(MODEL_PATH)

    pickle.dump(tokenizer, open(TOKENIZER_PATH, "wb"))
    pickle.dump(encoder, open(ENCODER_PATH, "wb"))


    plt.plot(history.history["accuracy"])
    plt.plot(history.history["val_accuracy"])
    plt.legend(["train", "validation"])
    plt.title("Model Accuracy")

    plt.savefig(os.path.join(MODEL_DIR, "training_plot.png"))


if __name__ == "__main__":
    main()