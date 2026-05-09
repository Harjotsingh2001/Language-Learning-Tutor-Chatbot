import csv
import os
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
GRAMMAR_DATA = DATA_DIR / "grammar_data.csv"

MODELS_DIR.mkdir(exist_ok=True)


def build_skill_samples(num_samples=300):
    rows = []
    for label in range(3):
        for _ in range(num_samples // 3):
            if label == 0:
                beginner = random.randint(3, 6)
                intermediate = random.randint(0, 2)
                advanced = random.randint(0, 1)
                wrong = random.randint(3, 6)
                response_time = random.uniform(12, 22)
            elif label == 1:
                beginner = random.randint(4, 7)
                intermediate = random.randint(2, 5)
                advanced = random.randint(0, 3)
                wrong = random.randint(2, 5)
                response_time = random.uniform(8, 16)
            else:
                beginner = random.randint(5, 8)
                intermediate = random.randint(3, 6)
                advanced = random.randint(2, 6)
                wrong = random.randint(0, 3)
                response_time = random.uniform(4, 12)
            rows.append([
                beginner + intermediate + advanced,
                wrong,
                beginner,
                intermediate,
                advanced,
                response_time,
                label,
            ])
    random.shuffle(rows)
    return rows


def extract_features(sentence: str):
    words = [w for w in sentence.split() if w]
    word_count = len(words)
    has_capital_start = 1 if sentence[:1].isupper() else 0
    ends_with_period = 1 if sentence.endswith(".") else 0
    avg_word_length = float(sum(len(w.strip('.,!?"\'')) for w in words) / word_count) if word_count else 0.0
    normalized = [w.lower().strip('.,!?"\'' ) for w in words]
    unique_word_ratio = float(len(set(normalized)) / word_count) if word_count else 0.0
    comma_count = sentence.count(",")
    return [word_count, has_capital_start, ends_with_period, avg_word_length, unique_word_ratio, comma_count]


def train_skill_classifier():
    print("Training k-NN skill level classifier...")
    samples = build_skill_samples(300)
    X = [row[:6] for row in samples]
    y = [row[6] for row in samples]
    model = KNeighborsClassifier(n_neighbors=5)
    scores = cross_val_score(model, X, y, cv=5)
    print(f"k-NN cross-validation accuracy: {np.mean(scores):.3f}")
    model.fit(X, y)
    joblib.dump(model, MODELS_DIR / "skill_knn.pkl")
    print(f"Saved skill model to {MODELS_DIR / 'skill_knn.pkl'}")


def train_grammar_checker():
    print("Training Logistic Regression grammar checker...")
    df = pd.read_csv(GRAMMAR_DATA)
    X = [extract_features(str(sentence)) for sentence in df["sentence"]]
    y = df["label"].astype(int).tolist()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print("Grammar classifier report:")
    print(classification_report(y_test, predictions, digits=3))
    joblib.dump(model, MODELS_DIR / "grammar_lr.pkl")
    print(f"Saved grammar model to {MODELS_DIR / 'grammar_lr.pkl'}")


if __name__ == "__main__":
    train_skill_classifier()
    train_grammar_checker()
    print("Both models trained and saved.")
