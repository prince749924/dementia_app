import pandas as pd
from pathlib import Path

classic_path = Path("models/model_results.csv")
deep_path = Path("models/deep_learning_results.csv")
final_path = Path("models/final_model_comparison.csv")

classic_df = pd.read_csv(classic_path)
deep_df = pd.read_csv(deep_path)

classic_df["Model Type"] = "Classical ML"
deep_df["Model Type"] = "Deep Learning"

final_df = pd.concat([classic_df, deep_df], ignore_index=True)
final_df = final_df.sort_values(by="Accuracy", ascending=False)

for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
    final_df[col] = final_df[col].round(4)

cols = ["Model", "Model Type", "Accuracy", "Precision", "Recall", "F1 Score"]
final_df = final_df[cols]

final_df.to_csv(final_path, index=False)

print("Final comparison file created successfully:")
print(final_df)