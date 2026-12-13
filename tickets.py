import re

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
