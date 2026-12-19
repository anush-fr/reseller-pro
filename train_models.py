"""Training and hyperparameter tuning script matching Chapter 1, Sections 9–10."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

CLEANED_CSV = "used_cars_cleaned.csv"


def main():
    df = pd.read_csv(CLEANED_CSV)
    X = df.drop(columns=["AskPrice"])
    y = df["AskPrice"].astype(float)

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    joblib.dump(preprocessor, "preprocessor.joblib")
    joblib.dump((X_test_t, y_test, num_cols, cat_cols), "test_split.joblib")

    # 1. Baseline Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_t, y_train)
    joblib.dump(lr, "linear_regression.joblib")
    print("Trained Linear Regression")

    cv = KFold(n_splits=3, shuffle=True, random_state=42)

    # 2. Tuned Decision Tree Regressor
    dt_search = RandomizedSearchCV(
        DecisionTreeRegressor(random_state=42),
        param_distributions={
            "max_depth": [8, 12, 16, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        n_iter=8,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    dt_search.fit(X_train_t, y_train)
    joblib.dump(dt_search.best_estimator_, "tuned_decision_tree.joblib")
    print(f"Trained Tuned Decision Tree | best={dt_search.best_params_}")

    # 3. Tuned Random Forest Regressor (200 estimators)
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        param_distributions={
            "max_depth": [12, 18, 24, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", 0.6, 1.0],
        },
        n_iter=6,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    rf_search.fit(X_train_t, y_train)
    joblib.dump(rf_search.best_estimator_, "tuned_random_forest.joblib")
    print(f"Trained Tuned Random Forest | best={rf_search.best_params_}")


if __name__ == "__main__":
    main()
