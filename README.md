# 🍷 Wine Quality Prediction — Multi-Class Classification

> **Oasis Infobyte (OIBSIP)** · Data Analytics Internship · Level 2, Task 2

### 🎯 Objective
Train and compare multiple classification models to predict wine quality tiers from physicochemical properties (acidity, sulphates, alcohol, etc.) using `WineQT.csv`.

---

### 🛠️ Tools Used
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook

---

### ⚙️ Steps Performed
1. **EDA & Inspection:** Loaded `WineQT.csv` (1,143 rows × 13 columns; 0 nulls, 0 duplicates; dropped `Id`), plotted feature distributions and a correlation heatmap.
2. **Imbalance & Binning:** Addressed heavy concentration in scores 5–6 (82.7%) by grouping `quality` into 3 tiers—**Low (3–4: 39)**, **Medium (5–6: 945)**, **High (7–8: 159)**—and applying `class_weight="balanced"`.
3. **Preprocessing:** Stratified 80/20 split (`random_state=42`) with `StandardScaler` inside a `Pipeline`.
4. **Modeling & Evaluation:** Trained **Random Forest**, **SGD Classifier**, and **SVC (RBF)**; evaluated accuracy, classification reports, confusion matrices, and Random Forest feature importances.

---

### 📊 Outcome

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8821** | **0.5586** | 0.5120 | **0.5287** | **0.8604** |
| SVC (RBF) | 0.6507 | 0.4949 | **0.7272** | 0.5151 | 0.6954 |
| SGD Classifier | 0.6157 | 0.4791 | 0.7044 | 0.4839 | 0.6690 |

- **Random Forest** is the strongest baseline for general quality screening (**88.21% accuracy**, **0.8604 weighted F1**, **0.5287 macro F1**), led by `volatile acidity` (0.1527), `alcohol` (0.1493), and `sulphates` (0.1171).
- **SVC (RBF)** achieved higher macro recall (**0.7272**) on minority tiers at the cost of more false positives.

---

### 📁 Files
- `wine_quality_prediction.ipynb` — Complete notebook with EDA, modeling, diagnostics, and comparison.
