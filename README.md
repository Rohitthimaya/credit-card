# Credit Card Fraud Detection

End-to-end machine learning project that reproduces a fraud-detection workflow on Kaggle's [Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) dataset. The project demonstrates data profiling, imbalance-aware preprocessing, model training across ensemble and neural baselines, and explainability tooling.

## Dataset overview
- **Records**: 284,807 card transactions gathered in Sept 2013
- **Features**: 30 numerical predictors (`V1`-`V28`, `Time`, `Amount`) plus `Class` label (0 = legitimate, 1 = fraud)
- **Format**: CSV (~150 MB). Features `V1`-`V28` already PCA-transformed for confidentiality.
- **Imbalance**: Only 0.17% of transactions are fraudulent (492 samples)
- **Quality**: Clean, no missing values, ready for modeling

> Download `creditcard.csv` manually from Kaggle and place it under `data/raw/creditcard.csv` before running the pipeline.

## Project structure
```
Credit Card project/
├── data/
│   ├── raw/
│   │   └── creditcard.csv        # <-- download here
│   └── processed/                # cached processed splits
├── notebooks/
│   ├── 01_eda.ipynb              # exploratory data analysis & visuals
│   └── 02_model_insights.ipynb   # confusion matrices, SHAP, PR curves
├── src/
│   ├── config.py                 # paths & training hyperparameters
│   ├── data_loader.py            # ingestion helpers
│   ├── preprocessing.py          # scaling, SMOTE, split logic
│   ├── models.py                 # model definitions (RF, ExtraTrees, XGB, MLP)
│   ├── train.py                  # orchestration for training + evaluation
│   ├── explain.py                # SHAP + metric visualization utilities
│   └── utils.py                  # shared helpers (logging, timing, persistence)
├── run_pipeline.py               # CLI entry point for full workflow
├── requirements.txt
└── README.md
```

## Workflow summary
1. **Data ingestion** – load CSV, basic sanity checks, cache parquet copy.
2. **Preprocessing** – train/test split (stratified), robust scaling, optional log transform on `Amount`, SMOTE+Tomek oversampling on training set, and outlier filtering.
3. **Modeling** – train the following baselines with cross-validated hyperparameters:
   - RandomForestClassifier
   - ExtraTreesClassifier
   - XGBoost (gradient boosting)
   - MLPClassifier (scikit-learn) or Keras dense network
4. **Evaluation** – compute ROC-AUC, PR-AUC, F1, recall, confusion matrix; log classification reports.
5. **Explainability** – SHAP summary plots for top models, feature importance comparison, threshold trade-off visualizations.
6. **Reporting** – store metrics under `artifacts/metrics.json` and plots under `artifacts/plots/`.

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py --config configs/default.yaml
```

### What the pipeline does
- Ingests CSV → caches Parquet copy for faster reuse
- Stratified split into train/val/test + scaling/log transforms
- Oversamples the minority class with SMOTE(+Tomek) and filters outliers
- Trains Random Forest, Extra Trees, XGBoost, and MLP baselines
- Logs metrics (ROC-AUC, PR-AUC, F1, precision/recall) to `artifacts/metrics.json`
- Persists trained models under `artifacts/models/`
- Generates ROC/PR/confusion plots + SHAP summaries under `artifacts/plots/`

### Reproducing the notebooks
1. Run the pipeline once to populate the processed cache and artifacts.
2. Open `notebooks/01_eda.ipynb` for basic dataset exploration.
3. Use `notebooks/02_model_insights.ipynb` to inspect saved metrics, reload the best model, and regenerate explainability visuals.

### Next steps
- Extend `configs/default.yaml` or add new configs under `configs/` for hyperparameter sweeps.
- Plug in additional models (e.g., LightGBM, CatBoost, custom neural nets) via `src/models.py`.
- Deploy the trained model by serializing the scaler + estimator and wrapping them in a FastAPI or Flask service.
