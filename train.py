from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE = Path(__file__).resolve().parent

def main():
    data = pd.read_csv(BASE / 'emails.csv')
    data = data.dropna(subset=['text', 'label']).drop_duplicates(subset=['text'])
    X_train, X_test, y_train, y_test = train_test_split(
        data['text'], data['label'], test_size=0.25, random_state=42,
        stratify=data['label'])
    model = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
        ('classifier', MultinomialNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    report = (f'Training examples: {len(X_train)}\nTest examples: {len(X_test)}\n'
              f'Accuracy: {accuracy_score(y_test, predictions):.2%}\n\n'
              + classification_report(y_test, predictions, zero_division=0)
              + '\nConfusion matrix (rows=true, columns=predicted; ham, spam):\n'
              + str(confusion_matrix(y_test, predictions, labels=['ham', 'spam'])))
    print(report)
    (BASE / 'results.txt').write_text(report, encoding='utf-8')
    joblib.dump(model, BASE / 'spam_model.joblib')
    print('Saved spam_model.joblib')

if __name__ == '__main__':
    main()
