# 🏠 California House Price Predictor

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn&logoColor=white)
![Level](https://img.shields.io/badge/Level-Beginner-brightgreen)

A beginner machine learning project that predicts California median house prices using **Linear**, **Ridge**, and **Lasso** regression. Includes feature engineering, correlation analysis, and an on-demand prediction function.

---

## Overview

Uses the California Housing dataset (20,640 samples) from `scikit-learn`. The project compares three regression models, selects the best by R² score, and saves it for inference.

---

## Features

- Loads California Housing dataset directly from `scikit-learn` (no download required)
- Engineers 3 new features from existing ones:
  - `RoomsPerHousehold` — average rooms per occupant
  - `BedroomsToRooms` — bedroom-to-room ratio
  - `PopulationPerRoom` — population density per room
- Trains and compares **Linear Regression**, **Ridge (α=1.0)**, **Lasso (α=0.01)**
- Reports RMSE, MAE, R² and 5-fold CV R² for each model
- Generates and saves:
  - `exploration.png` — price distribution histogram + feature correlation heatmap
  - `actual_vs_predicted.png` — scatter plot of predictions vs ground truth
- Saves best model + scaler + feature list using `joblib`
- `predict_price(**kwargs)` for predicting house values on new data

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Core language |
| scikit-learn | Regression models, StandardScaler, metrics |
| Pandas | Data manipulation and feature engineering |
| Matplotlib | Visualizations |
| Seaborn | Correlation heatmap |
| NumPy | Numerical operations |
| joblib | Model serialization |

---

## Project Structure

```
02_house_price_predictor/
├── house_price_predictor.py   # Main script
├── requirements.txt           # Dependencies
├── model/                     # Saved artifacts (generated on run)
│   ├── house_model.pkl
│   ├── scaler.pkl
│   └── features.pkl
└── *.png                      # Generated visualizations
```

---

## Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/Sherwin951/house-price-predictor.git
cd house-price-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python house_price_predictor.py
```

---

## Sample Output

```
Shape: (20640, 12)

Linear Regression  →  RMSE=0.7258  MAE=0.5279  R²=0.5940
Ridge (α=1.0)      →  RMSE=0.7254  MAE=0.5276  R²=0.5944
Lasso (α=0.01)     →  RMSE=0.7259  MAE=0.5282  R²=0.5939

── Summary ──
             Model    RMSE     MAE      R²          CV R²
Linear Regression  0.7258  0.5279  0.5940  0.5923±0.0081
    Ridge (α=1.0)  0.7254  0.5276  0.5944  0.5927±0.0080

Estimated Median House Value: $452,300
```

---

## How It Works

1. **Load** — California Housing dataset from `sklearn.datasets`
2. **Explore** — Distribution plots and correlation heatmap
3. **Engineer** — Create 3 derived features
4. **Split** — 80/20 train-test split
5. **Scale** — StandardScaler fit on training data only
6. **Train** — Compare Linear, Ridge, Lasso regression
7. **Save** — Best model saved to `model/`
8. **Predict** — `predict_price()` for on-demand inference

---

## Results

| Model | RMSE | R² Score |
|-------|------|---------|
| Linear Regression | ~0.726 | ~0.594 |
| Ridge (α=1.0) | ~0.725 | ~0.594 |
| Lasso (α=0.01) | ~0.726 | ~0.594 |

> Prices are in units of $100,000 (e.g. R²=0.594 means the model explains ~59% of price variance)

---

## Author

**Sherwin Alle**  
M.S. Computer Science — California State University, Fresno  
[GitHub](https://github.com/Sherwin951) · [Email](mailto:alle.sherwin9999@gmail.com)
