"""Train an Iris classifier and save it in MLflow model format."""
import argparse

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--model-output", required=True)
parser.add_argument("--n-estimators", type=int, default=100)
args = parser.parse_args()

df = pd.read_csv(args.data)
X, y = df.drop(columns="species"), df["species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

model = RandomForestClassifier(n_estimators=args.n_estimators, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, average="macro")

mlflow.log_param("n_estimators", args.n_estimators)
mlflow.log_metric("accuracy", accuracy)
mlflow.log_metric("f1_macro", f1)

mlflow.sklearn.save_model(
    model,
    path=args.model_output,
    signature=infer_signature(X_train, model.predict(X_train)),
    input_example=X_train.head(3),
    # The last three packages are what Azure ML needs to serve an MLflow model
    pip_requirements=[
        "mlflow==2.17.2", "scikit-learn==1.5.2", "pandas==2.2.3", "numpy==1.26.4",
        "azureml-inference-server-http", "azureml-ai-monitoring", "azureml-core",
    ],
)
print(f"n_estimators={args.n_estimators} accuracy={accuracy:.4f} f1_macro={f1:.4f}")
