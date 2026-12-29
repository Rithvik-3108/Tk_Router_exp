
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.features import Featurizer
from src.model import FastText, collate


DATA_DIR = Path("data/ag_news_prepared")
MODEL_DIR = Path("models_agnews")
METRICS_DIR = Path("metrics")

CATEGORY_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}


def batches(xs, ys, size, rng):

    indices = list(range(len(xs)))
    rng.shuffle(indices)

    for start in range(0, len(indices), size):

        batch_indices = indices[start:start + size]

        yield (
            [xs[i] for i in batch_indices],
            [ys[i] for i in batch_indices]
        )


def predict(model, xs, batch_size=512):

    model.eval()
    predictions = []

    with torch.no_grad():

        for start in range(0, len(xs), batch_size):

            batch_x = xs[start:start + batch_size]

            ids, offsets = collate(batch_x)

            logits = model(ids, offsets)

            predictions.extend(
                logits.argmax(dim=1).tolist()
            )

    return predictions


def main():

    start_time = time.time()

    SEED = 42
    DIM = 50
    NGRAMS = 2
    MIN_COUNT = 2
    BUCKETS = 200000
    EPOCHS = 10
    LEARNING_RATE = 0.5
    BATCH_SIZE = 32

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("Loading AG News dataset...")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train_text = train_df["text"].fillna("").tolist()
    y_train = train_df["label"].astype(int).tolist()

    X_test_text = test_df["text"].fillna("").tolist()
    y_test = test_df["label"].astype(int).tolist()

    print("Training records:", len(X_train_text))
    print("Testing records:", len(X_test_text))

    print("\nBuilding vocabulary...")

    featurizer = Featurizer.fit(
        X_train_text,
        ngrams=NGRAMS,
        min_count=MIN_COUNT,
        buckets=BUCKETS
    )

    X_train = [
        featurizer.transform_one(text)
        for text in X_train_text
    ]

    X_test = [
        featurizer.transform_one(text)
        for text in X_test_text
    ]

    print("Vocabulary size:", len(featurizer.vocab))
    print("Embedding rows:", featurizer.num_embeddings)

    print("\nCreating FastText model...")

    model = FastText(
        num_embeddings=featurizer.num_embeddings,
        dim=DIM,
        num_classes=4
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_steps = EPOCHS * int(
        np.ceil(len(X_train) / BATCH_SIZE)
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: max(
            0.0,
            1.0 - step / total_steps
        )
    )

    print("\nInitializing MLflow...")

    mlflow.set_experiment("ag-news")

    with mlflow.start_run(
        run_name="agnews-fasttext-dim50-ng2"
    ):

        mlflow.log_params({
            "model": "FastText",
            "dimension": DIM,
            "ngrams": NGRAMS,
            "min_count": MIN_COUNT,
            "buckets": BUCKETS,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "seed": SEED
        })

        rng = random.Random(SEED)

        print("\nStarting training...")

        for epoch in range(EPOCHS):

            model.train()
            total_loss = 0.0

            for batch_x, batch_y in batches(
                X_train,
                y_train,
                BATCH_SIZE,
                rng
            ):

                ids, offsets = collate(batch_x)

                targets = torch.tensor(
                    batch_y,
                    dtype=torch.long
                )

                optimizer.zero_grad()

                logits = model(ids, offsets)

                loss = criterion(logits, targets)

                loss.backward()

                optimizer.step()
                scheduler.step()

                total_loss += loss.item()

            train_loss = total_loss / len(X_train)

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Loss: {train_loss:.4f}"
            )

            mlflow.log_metrics({
                "train_loss": train_loss,
                "learning_rate": optimizer.param_groups[0]["lr"]
            }, step=epoch + 1)

        print("\nEvaluating model...")

        predictions = predict(model, X_test)

        results = {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "macro_precision": float(
                precision_score(
                    y_test, predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "macro_recall": float(
                recall_score(
                    y_test, predictions,
                    average="macro",
                    zero_division=0
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_test, predictions,
                    average="macro",
                    zero_division=0
                )
            )
        }

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1, 2, 3]
        )

        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        with open(METRICS_DIR / "agnews_fasttext.json", "w") as f:
            json.dump(results, f, indent=4)

        with open(
            METRICS_DIR / "agnews_fasttext_confusion_matrix.json", "w"
        ) as f:
            json.dump({
                "labels": [
                    CATEGORY_NAMES[i] for i in range(4)
                ],
                "matrix": cm.tolist()
            }, f, indent=4)

        torch.save(
            model.state_dict(),
            MODEL_DIR / "model.pt"
        )

        featurizer.save(
            MODEL_DIR / "featurizer.json"
        )

        config = {
            "labels": [
                CATEGORY_NAMES[i] for i in range(4)
            ],
            "dim": DIM,
            "num_embeddings": featurizer.num_embeddings,
            "ngrams": NGRAMS,
            "buckets": BUCKETS
        }

        with open(MODEL_DIR / "config.json", "w") as f:
            json.dump(config, f, indent=4)

        train_seconds = time.time() - start_time

        results["train_seconds"] = train_seconds

        with open(METRICS_DIR / "agnews_fasttext.json", "w") as f:
            json.dump(results, f, indent=4)

        mlflow.log_metrics(results)

        mlflow.log_artifact(
            str(METRICS_DIR / "agnews_fasttext_confusion_matrix.json")
        )

        print("\n========== FASTTEXT RESULTS ==========")

        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")

        print("\nClassification Report:")

        print(classification_report(
            y_test,
            predictions,
            target_names=[
                CATEGORY_NAMES[i] for i in range(4)
            ]
        ))

        print("\nConfusion Matrix:")
        print(cm)

        print("\nModel saved in:", MODEL_DIR)

        print("\nAG News FastText training completed!")


if __name__ == "__main__":
    main()
