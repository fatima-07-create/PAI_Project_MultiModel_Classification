"""
dataset_manager.py
Handles loading, inspecting, cleaning, splitting, and preprocessing the CSE-CIC-IDS2018 dataset
without data leakage using strictly NumPy, Pandas, and scikit-learn.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder


class DataSetManager:
    """Manages dataset ingestion, EDA statistics, train/test splitting, and leak-free preprocessing."""

    def __init__(
        self,
        filepath: str,
        target_col: str = "Label",
        binary_mode: bool = True,
        sample_size: int = None,
        random_state: int = 42,
    ):
        self.filepath = filepath
        self.target_col = target_col
        self.binary_mode = binary_mode
        self.sample_size = sample_size
        self.random_state = random_state

        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

        self.X_train_scaled = None
        self.X_test_scaled = None
        self.X_train_unscaled = None
        self.X_test_unscaled = None

        self.numeric_cols = []
        self.categorical_cols = []
        self.feature_names = []
        self.class_names = []

        self.label_encoder = LabelEncoder()
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.scaler = StandardScaler()

    def load_data(self) -> pd.DataFrame:
        """Loads CSV dataset, cleans headers/infinities, and prepares target labels."""
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"Dataset not found at '{self.filepath}'. "
                "Please place a CSE-CIC-IDS2018 CSV file inside the 'data/' directory."
            )

        print(f"[DataSetManager] Loading CSV via NumPy from {self.filepath}...")
        raw_arr = np.genfromtxt(
            self.filepath,
            delimiter=",",
            dtype=str,
            encoding="utf-8",
            autostrip=True,
        )
        if raw_arr.size == 0:
            raise ValueError(f"Dataset file '{self.filepath}' is empty.")
        if raw_arr.ndim == 1:
            raw_arr = raw_arr.reshape(1, -1)

        headers = [str(h).strip() for h in raw_arr[0]]
        data_rows = raw_arr[1:]
        df = pd.DataFrame(data_rows, columns=headers)
        df.columns = df.columns.astype(str).str.strip()

        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in dataset columns.")

        # Remove repeated header rows often embedded inside CSE-CIC-IDS2018 CSV files
        df = df[df[self.target_col].astype(str).str.strip() != self.target_col].copy()

        # Drop high-cardinality identifier/timestamp columns if present
        drop_cols = [
            c for c in ["Timestamp", "Flow ID", "Src IP", "Dst IP", "Source IP", "Destination IP", "Src Port", "Source Port"]
            if c in df.columns
        ]
        if drop_cols:
            df.drop(columns=drop_cols, inplace=True)

        # Clean target column
        df.dropna(subset=[self.target_col], inplace=True)
        df[self.target_col] = df[self.target_col].astype(str).str.strip()
        df = df[df[self.target_col] != ""].copy()

        if self.binary_mode:
            df[self.target_col] = np.where(
                df[self.target_col].str.lower() == "benign", "Benign", "Malicious"
            )

        # Convert numeric columns cleanly and replace +/- infinity with NaN
        raw_feature_cols = [c for c in df.columns if c != self.target_col]
        for col in raw_feature_cols:
            converted = pd.to_numeric(df[col], errors="coerce")
            non_null_orig = df[col].dropna()
            if len(non_null_orig) == 0 or (converted.dropna().shape[0] / len(non_null_orig)) >= 0.5:
                df[col] = converted

        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Optional stratified subsampling for faster local runs on large daily CSVs
        if self.sample_size is not None and len(df) > self.sample_size:
            vc = df[self.target_col].value_counts()
            valid = vc[vc >= 2].index
            df_sub = df[df[self.target_col].isin(valid)].copy()
            if len(df_sub) > self.sample_size:
                df_sub, _ = train_test_split(
                    df_sub,
                    train_size=self.sample_size,
                    stratify=df_sub[self.target_col],
                    random_state=self.random_state,
                )
            df = df_sub.reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)

        self.df = df
        self.feature_names = [c for c in self.df.columns if c != self.target_col]
        self.numeric_cols = self.df[self.feature_names].select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = [c for c in self.feature_names if c not in self.numeric_cols]

        print(f"[DataSetManager] Loaded shape: {self.df.shape} ({len(self.numeric_cols)} numeric, {len(self.categorical_cols)} categorical)")
        return self.df

    def inspect_data(self) -> dict:
        """Inspects shapes, missing values, duplicates, and target class distribution."""
        if self.df is None:
            raise ValueError("Dataset not loaded. Call load_data() first.")

        missing_counts = self.df.isnull().sum()
        missing_cols = missing_counts[missing_counts > 0].to_dict()
        duplicate_count = int(self.df.duplicated().sum())
        class_dist = self.df[self.target_col].value_counts().to_dict()

        summary = {
            "shape": self.df.shape,
            "num_features": len(self.feature_names),
            "missing_value_columns": missing_cols,
            "total_missing_cells": int(missing_counts.sum()),
            "duplicate_rows": duplicate_count,
            "class_distribution": class_dist,
        }

        print("\n--- Dataset Inspection Summary ---")
        print(f"Shape: {summary['shape'][0]} rows x {summary['shape'][1]} columns")
        print(f"Total Missing Cells (including converted infinities): {summary['total_missing_cells']}")
        print(f"Duplicate Rows: {summary['duplicate_rows']}")
        print("Class Distribution:")
        for cls, count in class_dist.items():
            pct = (count / len(self.df)) * 100
            print(f"  - {cls}: {count} ({pct:.2f}%)")
        print("----------------------------------\n")

        return summary

    def prepare_splits(self, test_size: float = 0.2, drop_duplicates: bool = True):
        """
        Splits data using stratified train_test_split and fits imputation,
        encoding, and scaling strictly on the training set (zero data leakage).
        """
        if self.df is None:
            raise ValueError("Dataset not loaded. Call load_data() first.")

        df_clean = self.df.copy()
        if drop_duplicates:
            before = len(df_clean)
            df_clean.drop_duplicates(inplace=True)
            print(f"[DataSetManager] Removed {before - len(df_clean)} duplicate rows.")

        vc = df_clean[self.target_col].value_counts()
        valid_classes = vc[vc >= 2].index
        df_clean = df_clean[df_clean[self.target_col].isin(valid_classes)].copy()

        X = df_clean[self.feature_names]
        y_raw = df_clean[self.target_col]

        y_encoded = self.label_encoder.fit_transform(y_raw)
        self.class_names = list(self.label_encoder.classes_)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y_encoded,
            test_size=test_size,
            stratify=y_encoded,
            random_state=self.random_state,
        )

        train_parts = []
        test_parts = []

        if len(self.numeric_cols) > 0:
            X_tr_num = self.num_imputer.fit_transform(self.X_train[self.numeric_cols])
            X_te_num = self.num_imputer.transform(self.X_test[self.numeric_cols])
            train_parts.append(X_tr_num)
            test_parts.append(X_te_num)

        if len(self.categorical_cols) > 0:
            X_tr_cat_raw = self.cat_imputer.fit_transform(self.X_train[self.categorical_cols].astype(str))
            X_te_cat_raw = self.cat_imputer.transform(self.X_test[self.categorical_cols].astype(str))
            X_tr_cat = self.encoder.fit_transform(X_tr_cat_raw)
            X_te_cat = self.encoder.transform(X_te_cat_raw)
            train_parts.append(X_tr_cat)
            test_parts.append(X_te_cat)

        self.X_train_unscaled = np.hstack(train_parts)
        self.X_test_unscaled = np.hstack(test_parts)

        self.X_train_scaled = self.scaler.fit_transform(self.X_train_unscaled)
        self.X_test_scaled = self.scaler.transform(self.X_test_unscaled)

        print(f"[DataSetManager] Train shape: {self.X_train_scaled.shape}, Test shape: {self.X_test_scaled.shape}")
        print(f"[DataSetManager] Encoded Classes: {dict(enumerate(self.class_names))}")
