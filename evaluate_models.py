"""Model evaluation & plotting script matching Chapter 1, Section 11."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    X_test_t, y_test, _, _ = joblib.load("test_split.joblib")
    models = {
        "Linear Regression": joblib.load("linear_regression.joblib"),
        "Tuned Decision Tree": joblib.load("tuned_decision_tree.joblib"),
        "Tuned Random Forest": joblib.load("tuned_random_forest.joblib"),
    }

    rows = []
    preds_map = {}
    for name, model in models.items():
        preds = model.predict(X_test_t)
        preds_map[name] = preds
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = r2_score(y_test, preds)
        rows.append({"Model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2), "R-squared": round(r2, 4)})
        print(f"{name:22s} | MAE=₹{mae:,.0f} | RMSE=₹{rmse:,.0f} | R²={r2:.4f}")

    comp = pd.DataFrame(rows)
    comp.to_csv("used_cars_model_comparison.csv", index=False)
    print("\nSaved used_cars_model_comparison.csv")

    best_preds = preds_map["Tuned Random Forest"]
    # Plot 1: Actual vs Predicted
    plt.figure(figsize=(8, 5))
    plt.scatter(y_test / 1e5, best_preds / 1e5, alpha=0.4, s=16)
    lim = max(y_test.max(), best_preds.max()) / 1e5
    plt.plot([0, lim], [0, lim], "r--", label="Ideal (y = x)")
    plt.xlabel("Actual Asking Price (₹ Lakhs)")
    plt.ylabel("Predicted Asking Price (₹ Lakhs)")
    plt.title("Actual vs. Predicted Asking Prices (Tuned Random Forest)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)

    # Plot 2: Residual plot
    residuals = (y_test - best_preds) / 1e5
    plt.figure(figsize=(8, 4.5))
    plt.scatter(best_preds / 1e5, residuals, alpha=0.4, s=16)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Asking Price (₹ Lakhs)")
    plt.ylabel("Residual (₹ Lakhs)")
    plt.title("Residual Plot (Tuned Random Forest)")
    plt.tight_layout()
    plt.savefig("residual_plot.png", dpi=150)

    # Plot 3: Model comparison
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].bar(comp["Model"], comp["MAE"] / 1e5)
    axes[0].set_title("MAE (₹ Lakhs) - Lower is Better")
    axes[1].bar(comp["Model"], comp["RMSE"] / 1e5)
    axes[1].set_title("RMSE (₹ Lakhs) - Lower is Better")
    axes[2].bar(comp["Model"], comp["R-squared"])
    axes[2].set_title("R-squared - Higher is Better")
    for ax in axes:
        ax.tick_params(axis="x", rotation=18)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
