
import pandas as pd
from pathlib import Path

INPUT_DIR = Path("data/ag_news")
OUTPUT_DIR = Path("data/ag_news_prepared")

CATEGORY_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}


def prepare_data():

    print("Loading AG News dataset...")

    train = pd.read_csv(INPUT_DIR / "train.csv")
    test = pd.read_csv(INPUT_DIR / "test.csv")

    for name, df in [("Train", train), ("Test", test)]:

        if not {"text", "label"}.issubset(df.columns):
            raise ValueError(f"{name} dataset is missing required columns")

        df["text"] = df["text"].fillna("").astype(str).str.strip()
        df["label"] = pd.to_numeric(df["label"]).astype(int)

        df.drop(df[df["text"] == ""].index, inplace=True)

        if not df["label"].isin(CATEGORY_NAMES).all():
            raise ValueError("Unexpected category labels")

        df["category"] = df["label"].map(CATEGORY_NAMES)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\nAG News preparation completed!")
    print("Training records:", len(train))
    print("Testing records:", len(test))

    print("\nCategory distribution:")
    print(train["category"].value_counts())


if __name__ == "__main__":
    prepare_data()
