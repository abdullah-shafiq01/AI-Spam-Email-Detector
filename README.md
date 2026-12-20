# AI Spam Email Detector

A beginner-friendly Python machine learning mini project. It classifies email text as spam or ham (normal) using TF-IDF and Multinomial Naive Bayes. The included 80 examples are synthetic, written for classroom demonstration, not collected from real emails.

## Run on Windows
Install Python 3.10 or newer, then open a terminal in this folder. Use `py` instead of `python` if needed.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

Open the local address printed in the terminal (usually http://localhost:8501). Paste a message and click Detect Spam. Stop with Ctrl+C. If PowerShell blocks activation, use Command Prompt or run `.venv\Scripts\python.exe` in place of `python` for each command after creating the environment.

For a terminal-only demo: `python predict.py`.

## Files
- `emails.csv`: text and label (spam or ham)
- `create_data.py`: regenerate the synthetic dataset (overwrites emails.csv)
- `train.py`: split data, train, evaluate and save model
- `app.py`: Streamlit interface
- `predict.py`: command-line prediction
- `results.txt`: evaluation from the included training run
- `spam_model.joblib`: trained pipeline; retrain locally if versions differ
- `PROJECT_REPORT.md`: report and viva questions

## Workflow
Email text -> TF-IDF vectorization -> Multinomial Naive Bayes -> spam/ham prediction.

The split is stratified 75% training / 25% testing with random_state=42. The vectorizer is fitted only on training data inside a pipeline. The included run obtained 90% accuracy on 20 synthetic test examples; this is not a reliable estimate of real-world performance. Avoid entering private emails. This is a learning demo, not a production security filter. Only load model files you trust.

## Example inputs
- Congratulations you won a cash prize claim now
- Please send me the project report by Friday

Predictions can be wrong, especially for unfamiliar messages.
