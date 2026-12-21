"""
visualizer.py
Generates exploratory data analysis (EDA) and model diagnostic charts using strictly
Matplotlib (plus NumPy, Pandas, and scikit-learn) and saves them to outputs/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


class Visualizer:
    """Handles EDA plotting, confusion matrix visualization, and comparative model charts."""

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    def plot_class_distribution(self, y_series: pd.Series, filename: str = "1_class_distribution.png"):
        """Plots target class counts to highlight class imbalance."""
        counts = y_series.value_counts()
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#2b5c8f", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"][: max(1, len(counts))]

        bars = ax.bar(counts.index.astype(str), counts.values, color=colors[: len(counts)], edgecolor="black", alpha=0.88)
        ax.set_title("CSE-CIC-IDS2018 Target Class Distribution", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Traffic Class", fontsize=11)
        ax.set_ylabel("Number of Network Flows", fontsize=11)
        plt.xticks(rotation=20, ha="right")

        total = max(1, int(counts.sum()))
        for bar in bars:
            height = bar.get_height()
            pct = (height / total) * 100
            ax.annotate(
                f"{int(height):,}\n({pct:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[Visualizer] Saved class distribution chart -> {save_path}")

    def plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        feature_names: list,
        top_n: int = 15,
        filename: str = "2_correlation_heatmap.png",
    ):
        """Plots a correlation matrix heatmap for top N highest-variance numeric features using Matplotlib."""
        numeric_df = df[feature_names].select_dtypes(include=[np.number])
        if numeric_df.shape[1] == 0:
            print("[Visualizer] No numeric features available for correlation heatmap.")
            return

        variances = numeric_df.var(numeric_only=True).dropna()
        non_zero_var = variances[variances > 0].sort_values(ascending=False)
        top_features = (non_zero_var if len(non_zero_var) > 0 else variances).head(top_n).index.tolist()
        corr_matrix = numeric_df[top_features].corr().fillna(0.0)

        fig, ax = plt.subplots(figsize=(11, 9))
        cax = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation")

        ax.set_xticks(np.arange(len(top_features)))
        ax.set_yticks(np.arange(len(top_features)))
        ax.set_xticklabels(top_features, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticklabels(top_features, fontsize=8.5)
        ax.set_title(
            f"Feature Correlation Heatmap (Top {len(top_features)} Numeric Flow Features)",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

        for i in range(len(top_features)):
            for j in range(len(top_features)):
                val = corr_matrix.values[i, j]
                text_color = "white" if abs(val) > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=7)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[Visualizer] Saved correlation heatmap -> {save_path}")

    def plot_feature_distribution_by_class(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_col: str = None,
        filename: str = "3_feature_distribution_by_class.png",
    ):
        """Plots log-scaled boxplot distributions of a network flow feature across target classes."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if feature_col is None or feature_col not in numeric_cols:
            candidates = ["Flow Duration", "Tot Fwd Pkts", "Fwd Pkt Len Max", "Flow Byts/s"]
            feature_col = next((c for c in candidates if c in numeric_cols), numeric_cols[0] if numeric_cols else None)

        if feature_col is None:
            print("[Visualizer] No numeric column available for class distribution boxplot.")
            return

        classes = sorted(df[target_col].astype(str).unique())
        data_by_class = []
        valid_classes = []
        for cls in classes:
            vals = pd.to_numeric(df.loc[df[target_col].astype(str) == cls, feature_col], errors="coerce").dropna()
            vals = vals[vals >= 0]
            if len(vals) > 0:
                data_by_class.append(np.log1p(vals.values))
                valid_classes.append(cls)

        if not data_by_class:
            print(f"[Visualizer] No non-negative numeric values to plot for '{feature_col}'.")
            return

        fig, ax = plt.subplots(figsize=(8, 5))
        box = ax.boxplot(data_by_class, patch_artist=True, showfliers=False)
        ax.set_xticks(np.arange(1, len(valid_classes) + 1))
        ax.set_xticklabels(valid_classes)

        palette = ["#2b5c8f", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]
        for patch, color in zip(box["boxes"], palette * ((len(data_by_class) // len(palette)) + 1)):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        ax.set_title(f"Log-Scaled '{feature_col}' Distribution by Traffic Class", fontsize=12, fontweight="bold")
        ax.set_xlabel("Traffic Class", fontsize=11)
        ax.set_ylabel(f"log(1 + {feature_col})", fontsize=11)
        plt.xticks(rotation=20, ha="right")

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[Visualizer] Saved feature distribution chart -> {save_path}")

    def plot_confusion_matrices(
        self,
        results_dict: dict,
        class_names: list,
        filename: str = "4_confusion_matrices.png",
    ):
        """Plots confusion matrices for all evaluated models in a grid layout."""
        n_models = len(results_dict)
        if n_models == 0:
            return

        cols = 3
        rows = int(np.ceil(n_models / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.3 * rows))
        axes = np.array(axes).reshape(-1)

        for idx, (model_name, metrics) in enumerate(results_dict.items()):
            ax = axes[idx]
            disp = ConfusionMatrixDisplay(confusion_matrix=metrics["confusion_matrix"], display_labels=class_names)
            disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
            ax.set_title(model_name, fontsize=10, fontweight="bold")
            ax.grid(False)

        for idx in range(n_models, len(axes)):
            axes[idx].axis("off")

        plt.suptitle("Confusion Matrices Across All Evaluated Classifiers", fontsize=14, fontweight="bold", y=1.01)
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved confusion matrices grid -> {save_path}")

    def plot_model_comparison(self, comparison_df: pd.DataFrame, filename: str = "5_model_comparison.png"):
        """Plots grouped bar chart comparing Test Accuracy, Precision, Recall, and F1-Score across models."""
        metrics_to_plot = ["Test Accuracy", "Precision", "Recall", "F1-Score"]
        models = comparison_df["Model"].tolist()
        x = np.arange(len(models))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

        for i, metric in enumerate(metrics_to_plot):
            offset = (i - 1.5) * width
            bars = ax.bar(x + offset, comparison_df[metric], width, label=metric, color=colors[i], edgecolor="black")
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )

        ax.set_title("Multi-Model Classification Performance Comparison (Test Set)", fontsize=13, fontweight="bold", pad=14)
        ax.set_ylabel("Score", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=9.5)
        ax.set_ylim(0, 1.16)
        ax.legend(loc="lower right", frameon=True)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[Visualizer] Saved model comparison chart -> {save_path}")

    def plot_overfitting_check(self, comparison_df: pd.DataFrame, filename: str = "6_train_vs_test_accuracy.png"):
        """Plots Train vs. Test Accuracy to diagnose underfitting and overfitting."""
        models = comparison_df["Model"].tolist()
        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar(x - width / 2, comparison_df["Train Accuracy"], width, label="Train Accuracy", color="#4c72b0", edgecolor="black")
        ax.bar(x + width / 2, comparison_df["Test Accuracy"], width, label="Test Accuracy", color="#dd8452", edgecolor="black")

        ax.set_title("Train vs. Test Accuracy (Overfitting & Generalization Diagnostic)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Accuracy", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=9.5)
        ax.set_ylim(0, 1.12)
        ax.legend()

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, filename)
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[Visualizer] Saved train vs. test overfitting diagnostic -> {save_path}")
