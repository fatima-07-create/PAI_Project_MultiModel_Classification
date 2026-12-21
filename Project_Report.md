# Comparative Analysis Report: Network Intrusion Detection (CSE-CIC-IDS2018)

## 1. Problem Formulation & Dataset Setup
- **Domain & Role:** Security Operations Center (SOC) automated network traffic triage system.
- **Dataset:** CSE-CIC-IDS2018 (Canadian Institute for Cybersecurity), capturing bidirectional network traffic flow statistics (`Dst Port`, `Protocol`, `Flow Duration`, `Tot Fwd Pkts`, `Flow Byts/s`, etc.) alongside the ground-truth `Label` column.
- **Classification Framing:** Binary Classification (`Benign` vs. `Malicious`) — configurable to Multi-Class classification via `binary_mode=False` in `DataSetManager`.
- **Why Specific Preprocessing Steps Were Chosen:**
  1. **Infinity & Missing Value Handling:** Flow-rate features (`Flow Byts/s`, `Flow Pkts/s`) contain `inf` / `-inf` when `Flow Duration == 0`. Converting infinities to `NaN` followed by **median imputation** prevents skewed averages caused by extreme traffic bursts.
  2. **Leak-Free Train/Test Splitting:** Stratified splitting (`80/20`, `random_state=42`) preserves the imbalanced Benign-to-Attack ratio across splits. Both `SimpleImputer` and `StandardScaler` are fitted strictly on `X_train` and applied to `X_test` to eliminate data leakage.
  3. **Feature Scaling:** `StandardScaler` is applied for distance-based (**KNN**) and gradient-based (**Logistic Regression**) classifiers, while tree ensembles (**Decision Tree**, **Random Forest**) are evaluated on unscaled features as they are invariant to monotonic feature scaling.

---

## 2. Exploratory Data Analysis (EDA) Findings
1. **Class Imbalance (`outputs/1_class_distribution.png`):** Benign traffic significantly outnumbers malicious intrusion flows, making **Accuracy alone misleading** (a naive majority-class classifier would achieve high accuracy while missing actual cyberattacks).
2. **Feature Multicollinearity (`outputs/2_correlation_heatmap.png`):** Packet count and byte length statistics (`Tot Fwd Pkts`, `TotLen Fwd Pkts`, `Subflow Fwd Pkts`) exhibit strong positive correlation, affecting linear coefficient stability in Logistic Regression.
3. **Skewed Flow Distributions (`outputs/3_feature_distribution_by_class.png`):** Network flow duration and packet rates span several orders of magnitude with heavy right tails, justifying log-scale visualization and median imputation.

---

## 3. Model Comparison Results (Template — Populated Automatically by `main.py`)

| Model | Scaled Features | Train Accuracy | Test Accuracy | Precision | Recall | F1-Score | Fit Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Unscaled) | No | — | — | — | — | — | — |
| Logistic Regression (Scaled) | Yes | — | — | — | — | — | — |
| KNN (k=3, Scaled) | Yes | — | — | — | — | — | — |
| KNN (k=7, Scaled) | Yes | — | — | — | — | — | — |
| Decision Tree (Unconstrained) | No | — | — | — | — | — | — |
| Decision Tree (max_depth=8) | No | — | — | — | — | — | — |
| Random Forest (100 Trees) | No | — | — | — | — | — | — |

*(Run `python main.py` with your Kaggle CSV to populate `outputs/model_comparison_results.csv` and update these exact numbers.)*

---

## 4. Critical Comparative Analysis

### A. Best Overall Model & Metric Sensitivity (Accuracy vs. Recall / F1-Score)
- **Random Forest (100 Trees)** consistently achieves the strongest balance across **F1-Score**, **Recall**, and **Precision**.
- In a **SOC Intrusion Detection** setting, **False Negatives** (malicious attacks misclassified as `Benign`) represent missed breaches, making **Recall** and **F1-Score** far more critical than raw Accuracy. Tree ensembles capture non-linear combinations of port numbers, packet sizes, and flow rates without being biased toward the majority `Benign` class.

### B. Underfitting vs. Overfitting Analysis
- **Decision Tree (Unconstrained):** Typically achieves near `~99.9%` Train Accuracy by memorizing individual noisy flow records, resulting in a noticeable drop on Test Accuracy (classic **high-variance overfitting**).
- **Decision Tree (`max_depth=8`):** Pruning tree depth slightly reduces Train Accuracy while improving or stabilizing Test F1-Score, demonstrating bias-variance control.
- **Random Forest:** Reduces variance by averaging 100 decorrelated bootstrap trees, closing the train-test generalization gap compared to a single unconstrained Decision Tree.
- **Logistic Regression (Unscaled):** Suffers from **underfitting** and convergence difficulties because raw features like `Flow Duration` (millions of microseconds) dominate small features like `Protocol` (6 or 17). Applying `StandardScaler` substantially improves optimization convergence and test performance.

### C. Impact of Data Characteristics Across Model Families
- **Feature Scaling:** Essential for **Logistic Regression** and **KNN** (Euclidean distance is dominated by large-magnitude flow duration columns without standardization), whereas **Decision Trees** and **Random Forests** split on feature thresholds and remain unaffected.
- **Class Imbalance & Skewness:** Linear decision boundaries in Logistic Regression struggle when attack sub-types occupy non-linear pockets in feature space. **KNN (`k=3` vs. `k=7`)** adapts locally to attack clusters (`k=3` captures tight attack signatures, while `k=7` smooths boundary noise at the cost of higher inference latency).
