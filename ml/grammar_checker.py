import joblib
import re
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "grammar_lr.pkl"


def extract_features(sentence: str) -> list:
    if sentence is None:
        sentence = ""
    sentence = sentence.strip()
    words = re.findall(r"\b[\wäöüÄÖÜß]+\b", sentence)
    word_count = len(words)
    has_capital_start = 1 if sentence[:1].isupper() else 0
    ends_with_period = 1 if sentence.endswith(".") else 0
    avg_word_length = float(sum(len(w) for w in words) / word_count) if word_count else 0.0
    unique_word_ratio = float(len(set(w.lower() for w in words)) / word_count) if word_count else 0.0
    comma_count = sentence.count(",")
    return [word_count, has_capital_start, ends_with_period, avg_word_length, unique_word_ratio, comma_count]


def check_grammar(sentence: str) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Grammar model not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    features = extract_features(sentence)
    proba = model.predict_proba([features])[0]
    confidence = float(proba[1])
    is_correct = confidence >= 0.5
    label = "Correct" if is_correct else "Possible error detected"
    return {
        "is_correct": is_correct,
        "confidence": confidence,
        "label": label,
    }
