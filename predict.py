from pathlib import Path
import joblib

BASE = Path(__file__).resolve().parent
if not (BASE / 'spam_model.joblib').exists():
    print('Run python train.py first.')
else:
    model = joblib.load(BASE / 'spam_model.joblib')
    message = input('Enter an email message: ').strip()
    if message:
        print('Prediction:', model.predict([message])[0])
    else:
        print('Please enter a message.')
