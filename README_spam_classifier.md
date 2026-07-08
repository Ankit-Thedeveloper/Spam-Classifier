# Spam Email Classifier

Classifies emails/messages as **spam** or **ham** (not spam) using TF-IDF
text vectorization combined with machine learning classifiers.

## Files
- `spam_classifier.py` — main script (data, training, evaluation, saving)

## What it does
1. Uses a **hand-labeled sample dataset** of 50 messages (25 spam, 25 ham)
   built directly into the script, so it runs with zero setup.
2. Cleans the text (lowercasing, removing punctuation/numbers).
3. Vectorizes text using **TF-IDF**.
4. Trains and compares two classifiers:
   - **Multinomial Naive Bayes**
   - **Logistic Regression**
5. Evaluates both with **accuracy, precision, recall, and F1 score**, and
   automatically picks the better-performing model.
6. Saves the trained model, vectorizer, and a confusion matrix chart
   (`spam_confusion_matrix.png`).
7. Includes a `predict_message()` function to classify any new message,
   with example predictions printed at the end.

## How to run
```bash
pip install scikit-learn pandas numpy matplotlib joblib
python spam_classifier.py
```

## Sample output
```
Multinomial Naive Bayes
----------------------------------------
Accuracy : 0.769
Precision: 0.667
Recall   : 1.000
F1 Score : 0.800

Best model: Multinomial Naive Bayes (F1 = 0.800)

--- Example Predictions ---
'Congratulations, you have won a free vacation, click to claim now!'
  -> Prediction: SPAM | Confidence: 82.01%

'Hey, are you free for dinner tonight?'
  -> Prediction: HAM | Confidence: 51.96%
```

## A note on accuracy
With only 50 sample messages, results are decent for a demo but not
production-grade — this is expected with such a small dataset. For a
stronger, more reliable model:
- Swap in a real dataset such as the classic **SMS Spam Collection**
  dataset or the **Enron Spam** dataset.
- Just load it into a DataFrame with `text` and `label` columns
  (replacing `build_sample_dataset()`) — everything else works unchanged.

## Ideas to extend this for your report
- Try `TfidfVectorizer(ngram_range=(1,2))` to capture phrases like "click here"
  or "act now," not just single words.
- Compare against an SVM or a simple neural network (e.g. Keras/TensorFlow).
- Add a larger, more diverse dataset and re-evaluate with k-fold cross-validation.
- Build a simple web/CLI interface around `predict_message()` for live testing.
