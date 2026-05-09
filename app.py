import json
import os
import re
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from ml.grammar_checker import check_grammar
from ml.skill_classifier import get_skill_label, predict_skill_level
from ml.llama_tutor import (teach, check_grammar_with_llama,
                             explain_quiz_answer, teach_vocabulary,
                             get_adaptive_exercise)
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
QUIZ_FILE = BASE_DIR / "data" / "quiz_data.json"

app = Flask(__name__)

DEFAULT_SESSION = {
    "skill_level": "beginner",
    "num_correct": 0,
    "num_wrong": 0,
    "num_beginner_correct": 0,
    "num_intermediate_correct": 0,
    "num_advanced_correct": 0,
    "avg_response_time_seconds": 10.0,
    "question_count": 0,
    "last_question_time": None,
    "mode": None,
    "pending_question": None,
    "history": [],
}

QUIZ_KEYWORDS = ["quiz", "test me", "question", "ask me"]
GRAMMAR_KEYWORDS = ["check:", "is this correct", "grammar"]
VOCAB_KEYWORDS = ["teach me", "what does", "vocabulary"]
EXERCISE_KEYWORDS = ["exercise", "practice"]


def load_quiz_questions():
    with open(QUIZ_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("questions", [])


def merge_session(session_data):
    session = DEFAULT_SESSION.copy()
    if isinstance(session_data, dict):
        session.update({k: session_data.get(k, session[k]) for k in session})
    return session


def normalize_answer(text):
    return re.sub(r"[^a-zA-Z0-9äöüÄÖÜß ]", "", text or "").strip().lower()


def find_matching_question(questions, language, level):
    candidates = [q for q in questions if q["language"].lower() == language.lower() and q["level"] == level]
    if not candidates:
        candidates = [q for q in questions if q["language"].lower() == language.lower()]
    return candidates[int(time.time() * 1000) % len(candidates)] if candidates else None


def extract_sentence_for_grammar(message):
    lowered = message.lower()
    if "check:" in lowered:
        return message.split("check:", 1)[1].strip()
    if "is this correct" in lowered:
        parts = re.split(r"is this correct[:\?]?", message, flags=re.IGNORECASE)
        return parts[1].strip() if len(parts) > 1 else message
    return message.strip()


def build_anthropic_prompt(language, skill_level, user_message):
    system = (
        f"You are a friendly language tutor teaching {language}. "
        f"The student is at {skill_level} level. Keep explanations simple and give examples. "
        f"Always respond in English but show {language} examples."
    )
    return system, user_message


def update_skill_from_quiz(session):
    stats = {
        "num_correct": session["num_correct"],
        "num_wrong": session["num_wrong"],
        "num_beginner_correct": session["num_beginner_correct"],
        "num_intermediate_correct": session["num_intermediate_correct"],
        "num_advanced_correct": session["num_advanced_correct"],
        "avg_response_time_seconds": session["avg_response_time_seconds"],
    }
    predicted_label = predict_skill_level(stats)
    session["skill_level"] = predicted_label
    return predicted_label


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(force=True)
    message = payload.get("message", "").strip()
    language = payload.get("language", "English")
    session_data = payload.get("session", {})
    session = merge_session(session_data)

    user_message = message
    mode = None
    if any(keyword in message.lower() for keyword in GRAMMAR_KEYWORDS):
        mode = "grammar"
    elif any(keyword in message.lower() for keyword in QUIZ_KEYWORDS):
        mode = "quiz"
    elif any(keyword in message.lower() for keyword in VOCAB_KEYWORDS):
        mode = "vocab"
    elif any(keyword in message.lower() for keyword in EXERCISE_KEYWORDS):
        mode = "exercise"
    elif session.get("mode") == "quiz" and session.get("pending_question"):
        mode = "quiz_answer"
    else:
        mode = "teach"

    reply = ""
    ml_info = ""

    if mode == "quiz_answer" and session.get("pending_question"):
        q = session["pending_question"]
        answer = normalize_answer(message)
        correct_text = normalize_answer(q["answer"])
        is_correct = answer == correct_text
        if is_correct:
            reply = f"Correct! {q['explanation']}"
            session["num_correct"] += 1
            session[f"num_{q['level']}_correct"] += 1
        else:
            reply = f"Not quite. The correct answer is '{q['answer']}'. {q['explanation']}"
            session["num_wrong"] += 1
        session["question_count"] += 1
        session["mode"] = None
        session["pending_question"] = None
        now = time.time()
        if session.get("last_question_time"):
            elapsed = max(2.0, now - session["last_question_time"])
            total_time = session["avg_response_time_seconds"] * (session["question_count"] - 1) + elapsed
            session["avg_response_time_seconds"] = total_time / max(1, session["question_count"])
        session["last_question_time"] = None

        # Add LLaMA explanation
        explanation = explain_quiz_answer(
            language, session["skill_level"],
            q['question'], q['answer'],
            message, q['explanation']
        )
        reply += f"\n\n{explanation}"

        if session["question_count"] > 0 and session["question_count"] % 5 == 0:
            new_level = update_skill_from_quiz(session)
            ml_info = f"k-NN predicted: {new_level}"
            reply += f"\n\nI updated your skill level to {new_level}."
        else:
            ml_info = "Quiz answer recorded."

    elif mode == "quiz":
        questions = load_quiz_questions()
        q = find_matching_question(questions, language, session["skill_level"])
        if q:
            session["mode"] = "quiz"
            session["pending_question"] = q
            session["last_question_time"] = time.time()
            options_html = "\n".join([f"- {opt}" for opt in q["options"]])
            reply = f"Quiz time! {q['question']}\nOptions:\n{options_html}"
            ml_info = f"Starting quiz at {session['skill_level']} level"
        else:
            reply = "I couldn't find a matching quiz question. Try a different language or level."
            ml_info = "No quiz question available"

    elif mode == "grammar":
        sentence = extract_sentence_for_grammar(message)
        result = check_grammar(sentence)
        correctness = "correct" if result["is_correct"] else "possibly incorrect"
        # LLaMA gives detailed explanation
        llama_reply = check_grammar_with_llama(language, session["skill_level"], sentence)
        reply = f"ML check: {correctness} ({result['confidence']:.0%} confident)\n\n{llama_reply}"
        ml_info = f"LR grammar: {result['confidence'] * 100:.1f}% confident {'correct' if result['is_correct'] else 'error'}"

    elif mode == "vocab":
        # Extract word
        lowered = message.lower()
        if "teach me" in lowered:
            word = message.split("teach me", 1)[1].strip()
        elif "what does" in lowered:
            word = message.split("what does", 1)[1].strip().split()[0]  # first word
        else:
            word = message.strip()
        reply = teach_vocabulary(language, session["skill_level"], word)
        ml_info = "Vocabulary teaching"

    elif mode == "exercise":
        reply = get_adaptive_exercise(language, session["skill_level"],
                                      session.get('weak_area'))
        ml_info = "Adaptive exercise"

    else:
        # TEACHING MODE
        reply = teach(language, session["skill_level"], message, session.get('history', []))
        ml_info = "Teaching mode"

    # Update conversation history
    session.setdefault('history', [])
    session['history'].append({"role": "user", "content": message})
    session['history'].append({"role": "assistant", "content": reply})
    session['history'] = session['history'][-12:]  # keep last 6 turns

    session_response = {
        "skill_level": session["skill_level"],
        "num_correct": session["num_correct"],
        "num_wrong": session["num_wrong"],
        "num_beginner_correct": session["num_beginner_correct"],
        "num_intermediate_correct": session["num_intermediate_correct"],
        "num_advanced_correct": session["num_advanced_correct"],
        "avg_response_time_seconds": session["avg_response_time_seconds"],
        "question_count": session["question_count"],
        "mode": session["mode"],
        "pending_question": session["pending_question"],
        "last_question_time": session["last_question_time"],
        "history": session["history"],
    }

    return jsonify(
        reply=reply,
        skill_level=session["skill_level"],
        ml_info=ml_info,
        session=session_response,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
