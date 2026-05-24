import os
import re

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "iris.csv")
MODEL_PATH = os.path.join(BASE_DIR, "iris_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "species_encoder.pkl")

FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COLUMN = "species"


def normalize_species(value):
    text = str(value).strip().lower()
    text = re.sub(r"^iris[-_\s]*", "", text)
    return text


def normalize_columns(df):
    renamed = {col: col.strip().lower().replace(" ", "_") for col in df.columns}
    df = df.rename(columns=renamed)

    aliases = {
        "sepal_len": "sepal_length",
        "sepalwidth": "sepal_width",
        "sepal_wid": "sepal_width",
        "petal_len": "petal_length",
        "petalwidth": "petal_width",
        "petal_wid": "petal_width",
        "class": "species",
        "label": "species",
    }
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})
    return df


def load_dataset():
    df = pd.read_csv(CSV_PATH)
    df = normalize_columns(df)

    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(missing)}. "
            f"Expected: {', '.join(FEATURE_COLUMNS + [TARGET_COLUMN])}"
        )

    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(normalize_species)
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    return df


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {CSV_PATH}. "
            "Add your CSV file to the backend folder, then run this script again."
        )

    print("Loading dataset...")
    df = load_dataset()

    if len(df) < 10:
        raise ValueError("Not enough rows after cleaning. Check your CSV.")

    print(f"Training on {len(df)} rows...")
    print(df[TARGET_COLUMN].value_counts().to_string())

    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TARGET_COLUMN])
    X = df[FEATURE_COLUMNS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    print(f"\nTest accuracy: {accuracy:.1%}")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    print(f"Saved: {MODEL_PATH}")
    print(f"Saved: {ENCODER_PATH}")
    print(f"Species ({len(encoder.classes_)}): {', '.join(encoder.classes_)}")


if __name__ == "__main__":
    main()
