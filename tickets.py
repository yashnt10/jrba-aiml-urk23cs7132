import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    """Lowercase, keep only a-z, 0-9 and single spaces."""
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r" +", " ", text).strip()


# AI-assisted (Claude), checked by me
def build_text_model():
    """TF-IDF on words and word pairs, then Naive Bayes."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
            ("nb", MultinomialNB(alpha=0.1)),
        ]
    )


# AI-assisted (Claude), checked by me
def train_and_evaluate(df):
    """Fit on 75% of the tickets and score on the other 25%."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25, stratify=df["category"], random_state=42
    )
    model = build_text_model().fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predicted)), 3),
        "macro_f1": round(float(f1_score(y_test, predicted, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Claude), checked by me
def top_words(model, category, n=5):
    """The n words or word pairs that weigh most for one category (ties A-Z)."""
    words = model.named_steps["tfidf"].get_feature_names_out()
    nb = model.named_steps["nb"]
    row = list(nb.classes_).index(category)
    ranked = sorted(zip(words, nb.feature_log_prob_[row]), key=lambda pair: (-pair[1], pair[0]))
    return [str(word) for word, _ in ranked[:n]]


# AI-assisted (Claude), checked by me
def predict_ticket(model, text, min_confidence=0.5):
    """Return (category, probability), or needs_human when the model is unsure."""
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argmax()
    category = str(model.classes_[best])
    probability = float(probabilities[best])
    if probability < min_confidence:
        category = "needs_human"
    return category, round(probability, 2)


# AI-assisted (Claude), checked by me
def main(argv=None):
    """Train on all tickets and classify the text given on the command line."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or not argv[0].strip():
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, probability = predict_ticket(model, argv[0])
    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
