"""Smoke test run by CI: the saved model must load and predict sensibly."""
import mlflow.pyfunc
import pandas as pd
from sklearn.metrics import accuracy_score

model = mlflow.pyfunc.load_model("model")
df = pd.read_csv("data/iris.csv")
pred = model.predict(df.drop(columns="species"))
accuracy = accuracy_score(df["species"], pred)
assert set(pred) <= {"setosa", "versicolor", "virginica"}, "unknown label"
assert accuracy >= 0.95, f"accuracy too low: {accuracy:.3f}"
print(f"model test passed, accuracy on full data = {accuracy:.4f}")
