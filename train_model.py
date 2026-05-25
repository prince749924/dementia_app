import os
import joblib
import warnings
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

DATA_PATH = "data/dementia_data.csv"
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "model_results.csv")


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


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    df = prepare_target(df)

    X, y = split_features_target(df)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    preprocessor = build_preprocessor(X)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": SVC(probability=True, kernel="rbf", random_state=42)
    }

    results = []
    best_model_name = None
    best_model_pipeline = None
    best_accuracy = -1

    for name, clf in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf)
        ])

        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(name, pipeline, X_test, y_test)
        results.append(metrics)

        print(f"\n{name}")
        print("-" * 40)
        print(f"Accuracy : {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall   : {metrics['Recall']:.4f}")
        print(f"F1 Score : {metrics['F1 Score']:.4f}")

        if metrics["Accuracy"] > best_accuracy:
            best_accuracy = metrics["Accuracy"]
            best_model_name = name
            best_model_pipeline = pipeline

    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)

    print("\nFinal Model Comparison")
    print(results_df)

    joblib.dump(best_model_pipeline, BEST_MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    results_df.to_csv(RESULTS_PATH, index=False)

    print(f"\nBest model saved: {best_model_name}")
    print(f"Best accuracy: {best_accuracy:.4f}")
    print(f"Saved to: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()