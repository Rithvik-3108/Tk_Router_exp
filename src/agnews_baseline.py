
import json
from pathlib import Path

import pandas as pd
import mlflow

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

DATA_DIR = Path("/content/ticketrouter/data/ag_news_prepared")
METRICS_DIR = Path("/content/ticketrouter/metrics")

CATEGORY_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}


def run_baseline():

    print("Loading AG News dataset...")

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train["text"].fillna("")
    y_train = train["label"]

    X_test = test["text"].fillna("")
    y_test = test["label"]

    print("Training records:", len(train))
    print("Testing records:", len(test))

    print("\nCreating TF-IDF features...")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=200000
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Feature matrix:", X_train_tfidf.shape)

    print("\nTraining Logistic Regression...")

    model = LogisticRegression(max_iter=1000, solver="lbfgs")
    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    results = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_precision": float(
            precision_score(y_test, predictions, average="macro")
        ),
        "macro_recall": float(
            recall_score(y_test, predictions, average="macro")
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro")
        )
    }

    cm = confusion_matrix(y_test, predictions, labels=[0, 1, 2, 3])

    confusion_data = {
        "labels": [CATEGORY_NAMES[i] for i in range(4)],
        "matrix": cm.tolist()
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_DIR / "agnews_baseline.json", "w") as f:
        json.dump(results, f, indent=4)

    with open(
        METRICS_DIR / "agnews_baseline_confusion_matrix.json", "w"
    ) as f:
        json.dump(confusion_data, f, indent=4)

    with mlflow.start_run(run_name="agnews-baseline-tfidf-logreg"):
        mlflow.log_param("model", "Logistic Regression")
        mlflow.log_param("feature_extraction", "TF-IDF")
        mlflow.log_param("ngram_range", "(1,2)")
        mlflow.log_param("max_features", 200000)
        mlflow.log_metrics(results)

    print("\n========== AG NEWS BASELINE RESULTS ==========")

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=[CATEGORY_NAMES[i] for i in range(4)]
    ))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nBaseline training completed successfully!")


if __name__ == "__main__":
    run_baseline()
