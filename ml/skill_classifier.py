import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "skill_knn.pkl"

_label_map = {0: "beginner", 1: "intermediate", 2: "advanced"}


def get_skill_label(code: int) -> str:
    return _label_map.get(code, "beginner")


def predict_skill_level(session_stats: dict) -> str:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Skill model not found at {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    features = [
        float(session_stats.get("num_correct", 0)),
        float(session_stats.get("num_wrong", 0)),
        float(session_stats.get("num_beginner_correct", 0)),
        float(session_stats.get("num_intermediate_correct", 0)),
        float(session_stats.get("num_advanced_correct", 0)),
        float(session_stats.get("avg_response_time_seconds", 10.0)),
    ]
    prediction = model.predict([features])[0]
    return get_skill_label(int(prediction))
