"""
model_benchmark.py
Trains, predicts, and evaluates multiple scikit-learn classification paradigms
in a unified OOP workflow.
"""

import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


class ModelBenchmark:
    """Manages model definitions, training, evaluation, and comparative metric reporting."""

    def __init__(self, random_state: int = 42, average_type: str = "weighted"):
        """
        Initialize ModelBenchmark.

        Args:
            random_state (int): Reproducibility seed.
            average_type (str): Averaging method for Precision, Recall, F1 ('binary' or 'weighted').
        """
        self.random_state = random_state
        self.average_type = average_type
        self.models = self._build_model_suite()
        self.results = {}

    def _build_model_suite(self) -> dict:
        """
        Constructs the required model configurations spanning 4 distinct paradigms:
        1. Logistic Regression (Unscaled vs. Scaled)
        2. K-Nearest Neighbors (k=3 vs. k=7)
        3. Decision Tree (Unconstrained vs. Depth-Limited max_depth=8)
        4. Random Forest (Ensemble Bagging)
        """
        return {
            "Logistic Regression (Unscaled)": {
                "estimator": LogisticRegression(max_iter=1000, random_state=self.random_state),
                "use_scaled": False,
            },
            "Logistic Regression (Scaled)": {
                "estimator": LogisticRegression(max_iter=1000, random_state=self.random_state),
                "use_scaled": True,
            },
            "KNN (k=3, Scaled)": {
                "estimator": KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
                "use_scaled": True,
            },
            "KNN (k=7, Scaled)": {
                "estimator": KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
                "use_scaled": True,
            },
            "Decision Tree (Unconstrained)": {
                "estimator": DecisionTreeClassifier(random_state=self.random_state),
                "use_scaled": False,
            },
            "Decision Tree (max_depth=8)": {
                "estimator": DecisionTreeClassifier(max_depth=8, random_state=self.random_state),
                "use_scaled": False,
            },
            "Random Forest (100 Trees)": {
                "estimator": RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1),
                "use_scaled": False,
            },
        }

    def run_benchmark(self, dataset_manager) -> pd.DataFrame:
        """Trains and evaluates every configured model on the exact same train/test split."""
        y_train = dataset_manager.y_train
        y_test = dataset_manager.y_test
        class_names = dataset_manager.class_names

        # Automatically switch to 'weighted' if multi-class
        avg = "binary" if (len(class_names) == 2 and self.average_type == "binary") else "weighted"

        summary_rows = []

        for name, config in self.models.items():
            clf = config["estimator"]
            use_scaled = config["use_scaled"]

            X_tr = dataset_manager.X_train_scaled if use_scaled else dataset_manager.X_train_unscaled
            X_te = dataset_manager.X_test_scaled if use_scaled else dataset_manager.X_test_unscaled

            print(f"[ModelBenchmark] Training {name}...")
            start_time = time.time()
            clf.fit(X_tr, y_train)
            train_time = time.time() - start_time

            y_train_pred = clf.predict(X_tr)
            y_test_pred = clf.predict(X_te)

            train_acc = accuracy_score(y_train, y_train_pred)
            test_acc = accuracy_score(y_test, y_test_pred)
            prec = precision_score(y_test, y_test_pred, average=avg, zero_division=0)
            rec = recall_score(y_test, y_test_pred, average=avg, zero_division=0)
            f1 = f1_score(y_test, y_test_pred, average=avg, zero_division=0)
            cm = confusion_matrix(y_test, y_test_pred)
            report = classification_report(y_test, y_test_pred, target_names=class_names, zero_division=0)

            self.results[name] = {
                "model": clf,
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "train_time_sec": train_time,
                "confusion_matrix": cm,
                "classification_report": report,
            }

            summary_rows.append({
                "Model": name,
                "Scaled Features": "Yes" if use_scaled else "No",
                "Train Accuracy": round(train_acc, 4),
                "Test Accuracy": round(test_acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "Fit Time (s)": round(train_time, 3),
            })

        comparison_df = pd.DataFrame(summary_rows)
        return comparison_df
