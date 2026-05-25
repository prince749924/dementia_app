import os
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

DATA_PATH = "data/dementia_data.csv"
OUTPUT_PATH = "models/deep_learning_results.csv"


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Group"] = df["Group"].astype(str).str.strip()
    df["Group"] = df["Group"].replace({
        "Nondemented": "No Dementia",
        "Demented": "Dementia",
        "Converted": "Dementia"
    })
    df = df[df["Group"].isin(["No Dementia", "Dementia"])].copy()
    return df


def split_features_target(df: pd.DataFrame):
    drop_cols = ["Group", "Visit", "MR Delay"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df["Group"]
    return X, y


def build_preprocessor(X: pd.DataFrame):
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_features = X.select_dtypes(exclude=["object"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )


def evaluate_model(name, y_true, y_pred):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def build_ann(input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_dnn(input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    df = load_data(DATA_PATH)
    df = prepare_target(df)
    X, y = split_features_target(df)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    preprocessor = build_preprocessor(X)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    input_dim = X_train_processed.shape[1]

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    ann = build_ann(input_dim)
    ann.fit(
        X_train_processed, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=0
    )
    ann_probs = ann.predict(X_test_processed, verbose=0).flatten()
    ann_preds = (ann_probs >= 0.5).astype(int)

    dnn = build_dnn(input_dim)
    dnn.fit(
        X_train_processed, y_train,
        validation_split=0.2,
        epochs=120,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=0
    )
    dnn_probs = dnn.predict(X_test_processed, verbose=0).flatten()
    dnn_preds = (dnn_probs >= 0.5).astype(int)

    results = [
        evaluate_model("ANN", y_test, ann_preds),
        evaluate_model("Deep Neural Network", y_test, dnn_preds),
    ]

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("Deep learning results file recreated successfully.")
    print(results_df)


if __name__ == "__main__":
    main()