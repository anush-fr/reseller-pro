# Used-Car Resale Price Prediction — ML Project (5th Sem)

> **Live Web App (Works on Any Device):** **[https://anush-fr.github.io/5TH-ML-PROJ/](https://anush-fr.github.io/5TH-ML-PROJ/)** *(once GitHub Pages is enabled in Settings → Pages → Branch: `main`, `/ (root)`)*  
> **Repository:** [https://github.com/anush-fr/5TH-ML-PROJ](https://github.com/anush-fr/5TH-ML-PROJ)  
> **Course:** Machine Learning Capstone Project (`23AII503`) — **SJB Institute of Technology**, Dept. of Artificial Intelligence & Machine Learning  
> **Author:** ANUSHRAJ K B (`1JB24AI005`)  
> **Guide:** Mrs. Vidyashree M S, Assistant Professor, Dept. of AI&ML  
> **Academic Year:** 2025–2026 / 2026–2027

An end-to-end supervised machine learning regression project that estimates the resale asking price (`AskPrice`) of pre-owned cars in the Indian market using vehicle and listing attributes. Includes **both**:

1. **Instant Node.js ML Engine & Live Web Simulation** (runs immediately with zero Python install) at `http://localhost:8501`, mirroring a Streamlit dashboard with 5 interactive tabs.
2. **Complete Python / Scikit-learn / Streamlit Source Code** matching the project report step-for-step.

---

## Live Simulation Screenshots

### 1. Interactive Price Predictor (Fig. 1.5)
![Price Predictor](docs/screenshots/01_predictor.png)

### 2. Dataset Inspection & Missing-Value Summary (Fig. 1.1)
![Dataset & Cleaning](docs/screenshots/02_dataset_cleaning.png)

### 3. Actual vs. Predicted Asking Price (Fig. 1.2)
![Actual vs Predicted](docs/screenshots/03_actual_vs_predicted.png)

### 4. Residual Analysis & Error Distribution (Fig. 1.3)
![Residual Analysis](docs/screenshots/04_residuals.png)

### 5. Model Comparison & Table 11.1 (Fig. 1.4)
![Model Comparison](docs/screenshots/05_model_comparison.png)

---

## Model Evaluation Results (Table 11.1)

Trained and evaluated on a held-out **80:20 train/test split** (`11,420` train / `2,855` test rows after removing `718` duplicates from `14,993` raw listings):

| Model | MAE (₹) | RMSE (₹) | R-squared |
|---|---:|---:|---:|
| Linear Regression (Ridge OLS) | ₹1,32,599 | ₹2,40,272 | `0.8035` |
| Tuned Decision Tree (3-fold CV) | ₹55,343 | ₹1,00,118 | `0.9659` |
| **Tuned Random Forest (25 trees)** | **₹47,968** | **₹86,093** | **`0.9748`** |

**Best hyperparameters selected:**
- **Decision Tree:** `maxDepth = 10`, `minSamplesSplit = 10`, `minSamplesLeaf = 4`
- **Random Forest:** `nTrees = 25`, `maxDepth = 16`, `minSamplesSplit = 6`, `minSamplesLeaf = 2`, `maxFeatures = 6`

### Sample Live Predictions

| Vehicle Specification | Linear Regression | Tuned Decision Tree | Tuned Random Forest |
|---|---:|---:|---:|
| 2019 Hyundai Creta · Diesel · Automatic · 42,500 km · 1st Owner | ₹9,42,509 | ₹9,82,500 | **₹10,38,549** |
| 2019 Hyundai Creta · Petrol · Manual · 42,500 km · 1st Owner | ₹8,28,353 | ₹8,13,959 | **₹8,48,119** |
| 2021 Hyundai Creta · Diesel · Automatic · 22,000 km · 1st Owner | ₹11,03,411 | ₹11,26,600 | **₹11,54,563** |

---

## Project Structure

```text
ml-project-5th-sem/
├── used_cars_dataset_v2.csv           # 14,993 × 11 dataset (schema-exact mirror; swap in Kaggle CSV anytime)
├── used_cars_cleaned.csv              # Cleaned 14,275-row dataset after preprocessing
├── used_cars_model_comparison.csv     # Held-out test metrics (MAE, RMSE, R²)
├── model_artifacts.json               # Trained Node.js LR, DT, RF models & evaluation samples
│
├── generate_dataset.js                # Reproducible schema-exact 14,993 × 11 dataset generator
├── ml_pipeline.js                     # Node.js cleaning, feature engineering, CV tuning & training
├── server.js                          # Zero-dependency HTTP server (http://localhost:8501)
├── public/
│   └── index.html                     # Interactive Streamlit-style web UI (5 tabs, inline SVG charts)
│
├── clean_data.py                      # Python/Pandas cleaning script
├── train_models.py                    # Scikit-learn ColumnTransformer, RandomizedSearchCV & Joblib
├── evaluate_models.py                 # MAE, RMSE, R² evaluation + Matplotlib charts
├── app.py                             # Streamlit interactive web application
├── requirements.txt                   # Python dependencies
│
├── docs/screenshots/                  # Screenshots of all 5 live simulation tabs
├── report/
│   └── Used_Car_Price_Prediction_Report_ANUSH.pdf
└── README.md
```

---

## Quick Start

### Option A — Instant Live Simulation (Node.js, zero dependencies)

Requires **Node.js 18+**:

```bash
# (Optional) Regenerate dataset or retrain models
node generate_dataset.js
node ml_pipeline.js

# Start interactive web simulation at http://localhost:8501
node server.js
```

Open **http://localhost:8501** in your browser.

### Option B — Python / Scikit-learn / Streamlit

Requires **Python 3.9+**:

```bash
pip install -r requirements.txt

python clean_data.py          # Produces used_cars_cleaned.csv
python train_models.py        # Fits & tunes LR, DT, RF (200 trees) and saves .joblib artifacts
python evaluate_models.py     # Prints metrics, writes CSV & saves Matplotlib plots
streamlit run app.py          # Launches interactive Streamlit app
```

---

## Dataset Schema (`used_cars_dataset_v2.csv`)

| Column | Description | Preprocessing |
|---|---|---|
| `Brand` | Vehicle manufacturer (16 brands) | Mode imputed · Encoded |
| `model` | Specific car model/variant | Mode imputed · Encoded |
| `Year` | Manufacturing year | Numeric conversion · Scaled |
| `Age` | Vehicle age in years | Numeric conversion · Scaled |
| `kmDriven` | Odometer reading (`"42,500 km"`) | Stripped to float · Median imputed |
| `Transmission` | `Manual` / `Automatic` | Mode imputed · Encoded |
| `Owner` | Ownership tier (`first`–`fourth`) | Lowercased · Encoded |
| `FuelType` | `Petrol`, `Diesel`, `CNG`, `Hybrid` | Mode imputed · Encoded |
| `PostedDate` | Listing date (`"Nov-24"`) | Parsed into `PostedYear`, `PostedMonth`, then dropped |
| `AdditionInfo` | Free-text listing notes | Dropped during preprocessing |
| `AskPrice` | Listed asking price (`"₹ 8,65,000"`) | Target variable (numeric INR) |

> **Dataset Note:** The included `used_cars_dataset_v2.csv` is a reproducible **schema-exact synthetic mirror** (`14,993` rows × `11` columns, `718` duplicates, `47` missing `kmDriven`) modeled after Mohit Kumar's Indian **Used Car Dataset** on Kaggle (`mohitkumar282`). Because Kaggle requires authentication for downloads, you can drop the official CSV directly into this folder and re-run `node ml_pipeline.js` or the Python scripts with zero code changes.

---

## Methodology & Workflow

1. **Inspection & Cleaning:** Strip whitespace, remove duplicate rows, parse currency/odometer strings to numeric values, extract `PostedYear` and `PostedMonth` from `PostedDate`, drop `PostedDate` and `AdditionInfo`, and remove rows missing `AskPrice`.
2. **Preprocessing (Train-Only Fit):** `80:20` train/test split; numeric features use median imputation and `StandardScaler`; categorical features use most-frequent imputation and encoding (preventing data leakage).
3. **Model Training & Tuning:** Baseline **Linear Regression**, **Decision Tree Regressor** tuned with 3-fold cross-validation (`neg_root_mean_squared_error`), and **Random Forest Regressor** ensemble.
4. **Evaluation & Visualization:** Compare **MAE**, **RMSE**, and **R²**; inspect Actual vs. Predicted scatter plot, Residual plot, Residual histogram, and interactive prediction interface.

---

## Limitations

- Listings may not capture full vehicle condition, accident history, or service records.
- Asking prices can differ from final negotiated transaction prices.
- Predictions are statistical estimates and should not replace formal vehicle inspections or valuations.
