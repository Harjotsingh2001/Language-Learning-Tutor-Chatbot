from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("LLAMA_MODEL", "llama-3.3-70b-versatile")

# ── System prompts per mode ──────────────────────────────

SYSTEM_TEACHING = """
You are an expert, friendly language tutor powered by LLaMA 3.
You are teaching {language} to a {skill_level} level student.

Rules:
- Always respond in English but show {language} examples clearly
- For beginners: use simple words, short sentences, lots of examples
- For intermediate: introduce grammar rules with example sentences
- For advanced: explain nuance, idioms, and cultural context
- Always end your response with one short practice tip
- Keep responses concise — max 150 words
"""

SYSTEM_GRAMMAR = """
You are a precise language grammar checker for {language} learners.
The student is at {skill_level} level.

When given a sentence:
1. State clearly: CORRECT or INCORRECT
2. If incorrect: explain the specific error in one sentence
3. Show the corrected version
4. Give a simple rule to remember
5. Give one more example of correct usage

Be encouraging. Keep it under 120 words.
"""

SYSTEM_QUIZ_EXPLAIN = """
You are a language tutor explaining a quiz answer for {language}.
The student is at {skill_level} level.
Be brief (under 80 words), encouraging, and clear.
"""

SYSTEM_VOCAB = """
You are a vocabulary teacher for {language} learners at {skill_level} level.
When teaching a word or phrase:
1. Show the word in {language}
2. Pronunciation tip (if helpful)
3. English meaning
4. Two example sentences
5. A memory trick if possible
Keep it under 130 words.
"""

# ── Core function ────────────────────────────────────────

def ask_llama(system_prompt: str, user_message: str,
              conversation_history: list = None) -> str:
    """
    Send a message to LLaMA 3 via Groq and return the response text.

    Args:
        system_prompt: The system instruction string
        user_message: The user's message
        conversation_history: Optional list of previous messages
            [{"role": "user", "content": "..."}, 
             {"role": "assistant", "content": "..."}]

    Returns:
        The assistant's response as a string.
        On error, returns a friendly fallback message.
    """
    messages = []
    if conversation_history:
        messages.extend(conversation_history[-6:])  # keep last 3 turns
    messages.append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            temperature=0.7,
            max_tokens=400,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Sorry, I couldn't connect to LLaMA right now. Error: {str(e)}"


# ── Mode-specific helpers ────────────────────────────────

def teach(language: str, skill_level: str,
          user_message: str, history: list = None) -> str:
    """General teaching mode — vocab, phrases, explanations."""
    prompt = SYSTEM_TEACHING.format(
        language=language, skill_level=skill_level)
    return ask_llama(prompt, user_message, history)


def check_grammar_with_llama(language: str, skill_level: str,
                              sentence: str) -> str:
    """Detailed grammar feedback from LLaMA."""
    prompt = SYSTEM_GRAMMAR.format(
        language=language, skill_level=skill_level)
    return ask_llama(prompt, f'Please check this sentence: "{sentence}"')


def explain_quiz_answer(language: str, skill_level: str,
                        question: str, correct_answer: str,
                        user_answer: str, explanation: str) -> str:
    """LLaMA explains why a quiz answer is right or wrong."""
    prompt = SYSTEM_QUIZ_EXPLAIN.format(
        language=language, skill_level=skill_level)
    msg = (f'Question: {question}\n'
           f'Correct answer: {correct_answer}\n'
           f'Student answered: {user_answer}\n'
           f'Hint: {explanation}\n'
           f'Please explain this clearly and encouragingly.')
    return ask_llama(prompt, msg)


def teach_vocabulary(language: str, skill_level: str, word: str) -> str:
    """Teach a specific word or phrase."""
    prompt = SYSTEM_VOCAB.format(
        language=language, skill_level=skill_level)
    return ask_llama(prompt, f'Teach me the word or phrase: "{word}"')


def get_adaptive_exercise(language: str, skill_level: str,
                           weak_area: str = None) -> str:
    """Generate a practice exercise tailored to skill level."""
    prompt = SYSTEM_TEACHING.format(
        language=language, skill_level=skill_level)
    if weak_area:
        msg = (f'Give me a short {skill_level}-level practice exercise '
               f'focused on: {weak_area}. Include the answer at the end.')
    else:
        msg = (f'Give me a short {skill_level}-level practice exercise '
               f'in {language}. Include the answer at the end.')
    return ask_llama(prompt, msg)