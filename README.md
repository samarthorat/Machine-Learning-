# 🚗 Accident Severity Prediction — Machine Learning Project
## 📋 Project Overview

The goal is to help a car rental company assess the probable severity of an accident a driver could be involved in, using data on the driver, vehicle, and driving conditions.

The target variable **Accident Severity** is classified into three categories:
- 🔴 **Fatal** (Class 1) — 1.4% of records
- 🟠 **Serious** (Class 2) — 17.9% of records
- 🟢 **Slight** (Class 3) — 80.7% of records

---

## 📂 Dataset

| File | Description |
|---|---|
| `58_accidents.csv` | Circumstances of past UK road accidents |
| `58_vehicles.csv` | Vehicle and driver details per accident |

Both files are linked via the `Accident_Index` column.

---

## 🔧 Project Pipeline
```
📥 Load Data
    ↓
🔍 Exploratory Data Analysis (EDA)
    ↓
🏷️ Label Missing Values as NaN
    ↓
📊 5 EDA Graphs with Insights
    ↓
🧹 Treat Missing Values
    ↓
🔢 Encode Categorical Features
    ↓
📦 Outlier Detection & Capping (IQR)
    ↓
🎯 Feature Selection (Random Forest Importance)
    ↓
🔗 Merge Datasets
    ↓
⚖️ Train/Test Split + SMOTE + Scaling
    ↓
📏 Baseline Model (Dummy Classifier)
    ↓
🤖 Model 1: Logistic Regression
    ↓
🌲 Model 2: Random Forest
    ↓
📈 Comparison & Business Insights
```

---

## 🤖 Models Used

### 1️⃣ Baseline — Dummy Classifier
- Strategy: always predicts most frequent class
- F1 Macro: **0.009** — sets the performance floor

### 2️⃣ Logistic Regression
- Hyperparameter tuning via `RandomizedSearchCV`
- Best C: 0.01, Solver: lbfgs
- F1 Macro: **0.398** | Balanced Accuracy: **0.554**

### 3️⃣ Random Forest ✅ Best Model
- Hyperparameter tuning via `RandomizedSearchCV`
- Best: 50 trees, max_depth=20
- F1 Macro: **0.614** | Balanced Accuracy: **0.615**

---

## 📊 Results Summary

| Model | Accuracy | Balanced Accuracy | F1 Macro | CV F1 Macro |
|---|---|---|---|---|
| Baseline | 0.014 | 0.333 | 0.009 | — |
| Logistic Regression | 0.646 | 0.554 | 0.398 | 0.637 |
| **Random Forest** ✅ | **0.891** | **0.615** | **0.614** | **0.938** |

---

## 🔑 Key Findings

- 🚀 **Speed limit** is the strongest predictor of accident severity
- 👴 **Driver age** is the second most important feature — older drivers face more severe outcomes
- 🌙 **Time of day** matters — fatal accidents peak at midday and afternoon
- 🛣️ **B-roads** have the highest fatal rate (2.53%) despite lower speeds
- 🧊 **Icy and snowy surfaces** significantly increase serious and fatal outcomes

---

## 💡 Business Recommendations

1. **Flag high-speed route rentals** as elevated risk
2. **Consider driver age** in risk scoring — older drivers face higher severity
3. **Incorporate weather data** — wet and icy conditions increase severity
4. **B and C road trips** carry proportionally higher fatal risk than motorways
5. **Night and early morning rentals** warrant additional safety guidance

---

## 🚀 Future Improvements

- 📊 **More data** — only 70 fatal cases limits minority class detection
- ⚡ **XGBoost / Gradient Boosting** for better imbalanced classification
- 🔍 **SHAP values** for individual prediction explainability
- 🌦️ **Real-time weather API** integration for dynamic risk scoring
- 💰 **Cost-sensitive learning** to penalise Fatal misclassification

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualisation |
| `scikit-learn` | ML models, preprocessing, evaluation |
| `imbalanced-learn` | SMOTE oversampling |
