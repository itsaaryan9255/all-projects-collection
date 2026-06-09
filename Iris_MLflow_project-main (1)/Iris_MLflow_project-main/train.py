import mlflow
import mlflow.sklearn
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Start MLflow
mlflow.set_experiment("Iris Classification")

with mlflow.start_run():

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")

    # Log metrics
    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("test_size", 0.2)

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", prec)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig("cm.png")

    mlflow.log_artifact("cm.png")

    # Save model
    joblib.dump(model, "model.pkl")
    mlflow.log_artifact("model.pkl")

print("Training Complete")