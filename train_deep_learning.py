import os
import json
import random
import warnings
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.base import clone

warnings.filterwarnings("ignore")

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = "data/dementia_data.csv"
MODEL_DIR = "models"

PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "deep_preprocessor.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "deep_label_encoder.pkl")
DL_RESULTS_PATH = os.path.join(MODEL_DIR, "deep_learning_results.csv")
ANN_MODEL_PATH = os.path.join(MODEL_DIR, "ann_model.keras")
DNN_MODEL_PATH = os.path.join(MODEL_DIR, "dnn_model.keras")
FEATURE_INFO_PATH = os.path.join(MODEL_DIR, "deep_feature_info.json")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    return df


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
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])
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

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def evaluate_predictions(model_name, y_true, y_pred):
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def build_ann(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_dnn(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    df = prepare_target(df)

    X, y = split_features_target(df)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=SEED,
        stratify=y_encoded
    )

    preprocessor = build_preprocessor(X)
    fitted_preprocessor = clone(preprocessor)
    X_train_processed = fitted_preprocessor.fit_transform(X_train)
    X_test_processed = fitted_preprocessor.transform(X_test)

    # Make sure arrays are dense for Keras
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    input_dim = X_train_processed.shape[1]
    print("Processed feature count:", input_dim)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # ANN
    ann_model = build_ann(input_dim)
    ann_model.fit(
        X_train_processed,
        y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=0
    )

    ann_probs = ann_model.predict(X_test_processed, verbose=0).flatten()
    ann_preds = (ann_probs >= 0.5).astype(int)
    ann_metrics = evaluate_predictions("ANN", y_test, ann_preds)

    # DNN
    dnn_model = build_dnn(input_dim)
    dnn_model.fit(
        X_train_processed,
        y_train,
        validation_split=0.2,
        epochs=120,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=0
    )

    dnn_probs = dnn_model.predict(X_test_processed, verbose=0).flatten()
    dnn_preds = (dnn_probs >= 0.5).astype(int)
    dnn_metrics = evaluate_predictions("Deep Neural Network", y_test, dnn_preds)

    results_df = pd.DataFrame([ann_metrics, dnn_metrics]).sort_values(
        by="Accuracy", ascending=False
    )

    print("\nDeep Learning Model Comparison")
    print(results_df)

    fitted_preprocessor_info = {
        "input_dim": int(input_dim),
        "feature_names_note": "Transformed features created by ColumnTransformer"
    }

    ann_model.save(ANN_MODEL_PATH)
    dnn_model.save(DNN_MODEL_PATH)
    joblib.dump(fitted_preprocessor, PREPROCESSOR_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    results_df.to_csv(DL_RESULTS_PATH, index=False)

    with open(FEATURE_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(fitted_preprocessor_info, f, indent=2)

    print(f"\nSaved ANN model to: {ANN_MODEL_PATH}")
    print(f"Saved DNN model to: {DNN_MODEL_PATH}")
    print(f"Saved preprocessor to: {PREPROCESSOR_PATH}")
    print(f"Saved label encoder to: {LABEL_ENCODER_PATH}")
    print(f"Saved results to: {DL_RESULTS_PATH}")


if __name__ == "__main__":
    main()