import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

matplotlib.use("Agg")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RoomsPerHousehold"] = df["AveRooms"] / df["HouseAge"].replace(0, 1)
    df["BedroomsToRooms"] = df["AveBedrms"] / df["AveRooms"].replace(0, 1)
    df["PopulationPerRoom"] = df["Population"] / df["AveRooms"].replace(0, 1)
    return df


def plot_exploration(df: pd.DataFrame, target: pd.Series) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(target, bins=50, color="#1976D2", edgecolor="white", alpha=0.85)
    axes[0].set_title("House Price Distribution", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Median House Value ($100k)")
    axes[0].set_ylabel("Frequency")
    axes[0].grid(axis="y", alpha=0.3)

    corr_cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                 "Population", "AveOccup", "RoomsPerHousehold",
                 "BedroomsToRooms", "PopulationPerRoom"]
    corr_data = df[corr_cols].copy()
    corr_data["Price"] = target.values
    corr = corr_data.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.4, ax=axes[1], annot_kws={"size": 7})
    axes[1].set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "exploration.png"), dpi=150)
    plt.close()
    print("Saved: exploration.png")


def plot_actual_vs_predicted(y_test, y_pred, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_test, y_pred, alpha=0.35, s=18, color="#1565C0", edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Price ($100k)", fontsize=12)
    ax.set_ylabel("Predicted Price ($100k)", fontsize=12)
    ax.set_title(f"Actual vs Predicted — {model_name}", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.25)
    r2 = r2_score(y_test, y_pred)
    ax.text(0.05, 0.93, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=12, color="#B71C1C", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "actual_vs_predicted.png"), dpi=150)
    plt.close()
    print("Saved: actual_vs_predicted.png")


def evaluate_model(name: str, model, X_tr, X_te, y_tr, y_te) -> dict:
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    mae = mean_absolute_error(y_te, y_pred)
    r2 = r2_score(y_te, y_pred)
    cv_r2 = cross_val_score(model, X_tr, y_tr, cv=5, scoring="r2")

    print(f"\n{'=' * 55}")
    print(f"{name}")
    print(f"{'=' * 55}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAE  : {mae:.4f}")
    print(f"R²   : {r2:.4f}")
    print(f"5-CV R² : {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

    return {"name": name, "model": model, "r2": r2, "rmse": rmse, "y_pred": y_pred}


def predict_price(**kwargs) -> float:
    """Load saved model and predict house price for given feature values."""
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))

    row = pd.DataFrame([kwargs])
    for col in feature_cols:
        if col not in row.columns:
            row[col] = 0.0
    row = row[feature_cols]
    X_scaled = scaler.transform(row)
    price = model.predict(X_scaled)[0]
    print(f"\nPredicted median house value: ${price * 100_000:,.0f}")
    return price


if __name__ == "__main__":
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    target = df.pop("MedHouseVal")

    df = load_and_engineer(df)
    plot_exploration(df, target)

    feature_cols = df.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        df, target, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    models = [
        ("Linear Regression", LinearRegression()),
        ("Ridge (alpha=1.0)", Ridge(alpha=1.0)),
        ("Lasso (alpha=0.01)", Lasso(alpha=0.01, max_iter=5000)),
    ]

    results = []
    for name, mdl in models:
        res = evaluate_model(name, mdl, X_tr_sc, X_te_sc, y_train, y_test)
        results.append(res)

    best = max(results, key=lambda r: r["r2"])
    print(f"\nBest model: {best['name']} (R²={best['r2']:.4f})")

    plot_actual_vs_predicted(y_test, best["y_pred"], best["name"])

    joblib.dump(best["model"], os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.pkl"))
    print(f"Saved model artifacts to {MODEL_DIR}/")

    print("\n--- Example Prediction ---")
    predict_price(
        MedInc=5.0, HouseAge=20.0, AveRooms=6.0, AveBedrms=1.1,
        Population=1500.0, AveOccup=3.0, Latitude=34.0, Longitude=-118.0,
        RoomsPerHousehold=0.3, BedroomsToRooms=0.18, PopulationPerRoom=250.0
    )
