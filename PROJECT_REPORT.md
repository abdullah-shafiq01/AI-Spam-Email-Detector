# AI Spam Email Detector — Mini Project Report

## 1. Introduction
Spam emails are unwanted messages that may contain advertisements, scams or phishing attempts. This project uses supervised machine learning to classify a message as spam or normal (ham).

## 2. Objectives
- Build a binary text classifier.
- Convert email text into numerical features.
- Evaluate the classifier and provide a simple interface.

## 3. Tools
Python, pandas, scikit-learn, joblib and Streamlit.

## 4. Dataset
The CSV contains 80 original synthetic messages: 40 spam and 40 ham. Each row has a text field and a label. These examples are for learning only and are not representative of all real emails.

## 5. Methodology
1. Load the CSV and remove missing text/labels and duplicate text.
2. Split into 60 training and 20 testing examples using stratification.
3. Convert text into TF-IDF features using unigrams and bigrams with English stop words removed.
4. Train Multinomial Naive Bayes in a pipeline.
5. Predict test labels and calculate accuracy, precision, recall and F1-score.
6. Save the pipeline with joblib and load it in the Streamlit interface.

## 6. Results
The included run achieved 90% accuracy (18 of 20 test messages correct). Confusion matrix, with rows actual and columns predicted, ordered ham then spam:

| Actual / predicted | Ham | Spam |
|---|---:|---:|
| Ham | 9 | 1 |
| Spam | 1 | 9 |

Precision, recall and F1-score were each 0.90 for both classes. The small synthetic test set limits the significance of these results.

## 7. Limitations and future work
The model does not inspect links, attachments or sender information. It may misclassify unfamiliar messages. Future work includes larger real-world datasets, additional features and evaluation on independently collected emails.

## 8. Conclusion
The project demonstrates a complete basic machine learning workflow from text data to an interactive classifier.

## Viva questions and answers
1. What is spam? Unwanted or unsolicited email.
2. What is ham? A normal, non-spam message.
3. What type of learning is used? Supervised learning, because examples have labels.
4. What is classification? Assigning an input to a category.
5. Which algorithm is used? Multinomial Naive Bayes.
6. Why Naive Bayes? It is fast and works well as a baseline for text classification.
7. What is TF-IDF? A way to weight words by their frequency in a document and rarity across documents.
8. Why split the data? To test performance on examples not used for training.
9. What is accuracy? Correct predictions divided by total predictions.
10. What is a false positive? A normal email incorrectly marked spam.
11. What is a false negative? A spam email incorrectly marked normal.
12. What is Streamlit? A Python framework for simple interactive web apps.
13. What is a pipeline? A sequence of preprocessing and model steps.
14. Why is the dataset limited? It is small and synthetic, so results may not generalize.
