"""
main.py
Entry point executing the end-to-end Network Intrusion Detection (CSE-CIC-IDS2018)
classification and comparative benchmarking pipeline using strictly NumPy, Pandas,
Matplotlib, and scikit-learn.
"""

import os
import numpy as np
import pandas as pd
from dataset_manager import DataSetManager
from visualizer import Visualizer
from model_benchmark import ModelBenchmark


def generate_synthetic_ids_sample(filepath: str, n_rows: int = 4000, random_state: int = 42):
    """
    Fallback helper: creates a realistic CSE-CIC-IDS2018-structured sample CSV
    ONLY if the user has not yet downloaded the Kaggle CSV into data/.
    """
    rng = np.random.default_rng(random_state)
    n_benign = int(n_rows * 0.78)
    n_attack = n_rows - n_benign

    benign_data = {
        "Dst Port": rng.choice([80, 443, 53, 22], size=n_benign, p=[0.4, 0.45, 0.1, 0.05]),
        "Protocol": rng.choice([6, 17], size=n_benign, p=[0.85, 0.15]),
        "Flow Duration": rng.exponential(scale=500000, size=n_benign),
        "Tot Fwd Pkts": rng.integers(1, 25, size=n_benign),
        "Tot Bwd Pkts": rng.integers(1, 30, size=n_benign),
        "Fwd Pkt Len Max": rng.normal(loc=520, scale=180, size=n_benign).clip(40, 1500),
        "Bwd Pkt Len Max": rng.normal(loc=850, scale=300, size=n_benign).clip(40, 1500),
        "Flow Byts/s": rng.exponential(scale=12000, size=n_benign),
        "Flow Pkts/s": rng.exponential(scale=45, size=n_benign),
        "Label": ["Benign"] * n_benign,
    }

    attack_types = rng.choice(["DoS attacks-Hulk", "DDoS attacks-LOIC-HTTP", "FTP-BruteForce"], size=n_attack)
    attack_data = {
        "Dst Port": rng.choice([80, 21, 8080], size=n_attack, p=[0.65, 0.25, 0.10]),
        "Protocol": np.full(n_attack, 6),
        "Flow Duration": rng.exponential(scale=45000, size=n_attack),
        "Tot Fwd Pkts": rng.integers(5, 120, size=n_attack),
        "Tot Bwd Pkts": rng.integers(0, 15, size=n_attack),
        "Fwd Pkt Len Max": rng.normal(loc=980, scale=220, size=n_attack).clip(60, 1500),
        "Bwd Pkt Len Max": rng.normal(loc=210, scale=140, size=n_attack).clip(0, 1500),
        "Flow Byts/s": rng.exponential(scale=95000, size=n_attack),
        "Flow Pkts/s": rng.exponential(scale=420, size=n_attack),
        "Label": attack_types,
    }

    df = pd.concat([pd.DataFrame(benign_data), pd.DataFrame(attack_data)], ignore_index=True)
    df.loc[rng.choice(df.index, 25, replace=False), "Flow Byts/s"] = np.inf
    df.loc[rng.choice(df.index, 20, replace=False), "Flow Pkts/s"] = np.nan
    df.to_csv(filepath, index=False)
    print(f"[Setup] Created fallback sample dataset at '{filepath}' (replace with Kaggle CSV for full run).")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "data", "CSE-CIC-IDS2018.csv")
    output_dir = os.path.join(base_dir, "outputs")
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset CSV not found at '{dataset_path}'. "
            "Please download a CSE-CIC-IDS2018 CSV from Kaggle and place it in the 'data/' folder."
        )

    # Set binary_mode=False for Multi-Class attack classification
    manager = DataSetManager(
        filepath=dataset_path,
        target_col="Label",
        binary_mode=True,
        sample_size=100000,
        random_state=42,
    )

    df = manager.load_data()
    manager.inspect_data()

    # EDA Visualizations
    viz = Visualizer(output_dir=output_dir)
    viz.plot_class_distribution(df["Label"])
    viz.plot_correlation_heatmap(df, manager.feature_names, top_n=15)
    viz.plot_feature_distribution_by_class(df, target_col="Label", feature_col="Flow Duration")

    # Leak-Free Preprocessing & Train/Test Split
    manager.prepare_splits(test_size=0.2, drop_duplicates=True)

    # Multi-Model Training & Evaluation
    benchmark = ModelBenchmark(random_state=42, average_type="weighted")
    comparison_df = benchmark.run_benchmark(manager)

    print("\n================ MODEL COMPARISON SUMMARY ================")
    print(comparison_df.to_string(index=False))
    print("==========================================================\n")

    comparison_csv_path = os.path.join(output_dir, "model_comparison_results.csv")
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"[Main] Saved summary table -> {comparison_csv_path}")

    # Diagnostic & Comparison Visualizations
    viz.plot_confusion_matrices(benchmark.results, manager.class_names)
    viz.plot_model_comparison(comparison_df)
    viz.plot_overfitting_check(comparison_df)

    best_row = comparison_df.sort_values(by="F1-Score", ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    print(f"\nDetailed Classification Report for Top Model ({best_model_name}):")
    print(benchmark.results[best_model_name]["classification_report"])


if __name__ == "__main__":
    main()
