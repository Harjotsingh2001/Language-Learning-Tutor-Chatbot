# Language Learning Tutor Chatbot

## LLaMA 3 via Groq setup
1. Go to https://console.groq.com and create a free account
2. Generate an API key
3. Copy .env.example to .env
4. Paste your key: GROQ_API_KEY=your_key_here
5. pip install -r requirements.txt
6. python ml/generate_data.py
7. python ml/train_models.py
8. Open two terminals:
   Terminal 1: python ml/auto_retrain.py
   Terminal 2: python app.py
9. Open http://localhost:5000

## Setup
1. pip install -r requirements.txt
2. python ml/train_models.py       ← run this first, trains the ML models
3. python app.py                   ← starts the Flask server
4. Open http://localhost:5000 in your browser

## ML Models Used
- k-NN (K-Nearest Neighbours): classifies student skill level based on quiz performance. Updates every 5 quiz answers.
- Logistic Regression: detects grammar errors in student sentences using 6 handcrafted linguistic features.

## How to use the chatbot
- Select your target language from the dropdown
- Type anything to get a lesson
- Click "Quiz me" to start a quiz
- Type a sentence and click "Check my sentence" for grammar feedback

## Project structure
- `app.py`: Flask entry point and chat endpoint
- `ml/train_models.py`: trains and saves the k-NN skill classifier and the Logistic Regression grammar checker
- `ml/skill_classifier.py`: loads the k-NN model and predicts skill level from quiz stats
- `ml/grammar_checker.py`: extracts grammar features and checks sentences with the Logistic Regression model
- `data/quiz_data.json`: quiz questions across German and English at three difficulty levels
- `data/grammar_data.csv`: labelled sentences for grammar model training
- `templates/index.html`: chat UI for the tutor
- `static/style.css`: responsive chat styling
- `models/skill_knn.pkl`: saved k-NN model after training
- `models/grammar_lr.pkl`: saved Logistic Regression model after training
