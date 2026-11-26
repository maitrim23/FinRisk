# FinRisk

**Predicting whether a US public company will go bankrupt within about two years, and explaining why.**

FinRisk takes one year of a company's financial statements and returns three things:

- a **calibrated probability** of failure (a predicted 10% means about 1 in 10 such companies really fail)
- a **risk band**: low, medium or high
- the **reasons**: which numbers pushed the risk up or down, using SHAP

It is trained on 20 years of US company data (1999–2018). It is compared against the classic Altman Z-score and
beats it clearly on companies it has never seen.

![FinRisk web app scoring a company](docs/app_screenshot.png)

---

## Who it's for

**Credit analysts and lenders.** Teams at banks, bond funds and trade-credit or supplier-risk departments decide
whether to lend to a company, buy its debt, or keep extending it credit. They monitor hundreds of companies but can
examine only a few in depth. FinRisk helps them:

- **Prioritise.** Score a whole portfolio in seconds. At its threshold, FinRisk flags about 4.4% of companies, and
  1 in 8 of those really fails, so review time goes where the risk is.
- **Use the number directly.** The probabilities are calibrated, so a 12% risk can be compared with lending limits,
  loan pricing or a risk policy.
- **Defend the decision.** SHAP names the numbers behind each score. Analysts can check them against the statements,
  raise them with the company, and explain the decision to a credit committee or regulator.
- **Act early.** The two-year horizon leaves time to reduce exposure. Editing the statements and re-scoring shows how
  much a recovery plan, such as paying down debt, would lower the risk.

It is also useful for **investors** screening their holdings, **auditors** checking whether a client can keep
operating as a going concern, and **procurement teams** checking customers and suppliers.

FinRisk is a **screening tool, not an automatic decision-maker**: a flag means "look closer", and a person makes
the final call.

---

## Results

Scored once on a held-out test set: 1,342 companies (11,470 company-years) that the model never saw during training
or tuning. Only 1.5% of company-years fail within two years, so the main metric is **PR-AUC**. A random guess scores
about 0.015 on it.

| Model | PR-AUC | ROC-AUC | Recall | Precision | Share of companies flagged |
|---|---|---|---|---|---|
| **FinRisk (random forest, calibrated)** | **0.104** | **0.845** | 35% | 12% | 4.4% |
| Logistic regression | 0.087 | 0.812 | | | |
| Altman Z-score (Z < 1.81) | 0.032 | 0.746 | 77% | 3% | 36% |

- PR-AUC is about **7× random guessing and 3× the Altman Z-score**.
- At its decision threshold, FinRisk flags 4.4% of companies, and **1 in 8 flagged companies really fails**.
  Altman's rule catches more failures only by flagging over a third of all companies, where just 1 in 31 fails.
- Five model families and five ways of handling class imbalance were compared with grouped cross-validation.
  The full table is in [`models/model_comparison.csv`](models/model_comparison.csv), and every number about the
  final model is in [`models/model_card.json`](models/model_card.json).

---

## How it works

```
raw statements (18 values) ──► 36 features ──► random forest ──► isotonic calibration ──► probability + band
                                                     │
                                                     └──► SHAP TreeExplainer ──► per-feature reasons
```

1. **Data.** [US Companies Bankruptcy Prediction](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset)
   (Kaggle): 78,682 company-years, 8,971 NYSE/NASDAQ companies, 18 raw accounting values each.
2. **Demo holdout.** Before any analysis, 30 companies are set aside. The app's demo can then truthfully say
   "the model has never seen this company" and show what really happened to it.
3. **Target.** The raw label marks every year of a failed company as failed, even 15 years before it failed.
   FinRisk treats only a failed company's **last two observed years** as positive. It drops that company's earlier,
   ambiguous years and keeps every year of surviving companies as negative.
4. **Features** ([`src/features.py`](src/features.py)): 36 ratios that don't depend on company size. They cover
   liquidity, leverage, profitability, efficiency, market valuation, size, the Altman Z-score, and year-over-year
   trends. The same file is used for training and by the web app, so both always compute features identically.
5. **Splits.** 70 / 15 / 15 split **by company**, so no company appears in two splits, stratified by outcome.
   Outliers are clipped at the 1st and 99th percentiles, learned from training data only.
6. **Modelling.** The notebooks compare five model families: logistic regression, random forest, XGBoost, LightGBM
   and HistGradientBoosting. They also compare five imbalance strategies: none, class weights, SMOTE, SMOTE-Tomek
   and undersampling. Comparisons use grouped cross-validation, with Optuna tuning for the top models. A random
   forest trained on the data as it is won.
7. **Calibration and threshold.** Isotonic calibration on the validation set. The threshold is chosen to maximise
   F2, because missing a failing company costs more than a false alarm.
8. **Explanation.** SHAP values show how much each feature moved a company's score away from the average company.

---

## Project structure

```
finRisk/
├── data/
│   ├── american_bankruptcy.csv     raw Kaggle file (download it, see below)
│   ├── demo/                       demo companies, their scores, and ready-made upload CSVs
│   ├── processed/                  model pool and feature table (made by notebooks 00 and 02)
│   └── splits/                     train / val / test (made by notebook 03)
├── notebooks/
│   ├── 00_demo_holdout.ipynb       set aside 30 demo companies
│   ├── 01_eda.ipynb                explore the data
│   ├── 02_cleaning_features.ipynb  clean, fix the target, build features
│   ├── 03_splits_feature_selection.ipynb
│   ├── 04_modeling.ipynb           imbalance, model comparison, tuning, calibration, test
│   └── 05_shap_explainability.ipynb
├── src/features.py                 feature formulas shared by notebooks and app
├── models/                         final model, SHAP model, model card, comparison table
├── backend/main.py                 FastAPI app: scoring, explanations, demo data
├── frontend/                       web page (HTML, CSS, JavaScript; no build step)
├── docs/                           screenshot and report figures
└── requirements.txt
```

---

## Getting started

**Requirements:** Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

### Run the web app

The trained model is already in `models/`, so you can start the app straight away:

```bash
python -m uvicorn backend.main:app --reload
```

Then open **http://127.0.0.1:8000**. Interactive API docs are at **http://127.0.0.1:8000/docs**.

In the app you can:
- **Demo companies:** pick one of eight real companies the model never saw. You'll see its risk, the reasons behind
  it, and what actually happened to it.
- **Your statements:** type in 18 values (in $ millions) for this year and, optionally, the previous year.
  You can also **upload a CSV**. Ready-made examples are in [`data/demo/upload/`](data/demo/upload/), and
  *Download template* gives an empty one.
- Change any number and score again to see how the risk responds.

### Retrain from scratch

1. Download `american_bankruptcy.csv` from the Kaggle link above into `data/`.
2. Run the notebooks in order, `00` to `05`. Each one reads only files written by the ones before it.
3. Restart the app so it loads the new model files.

The notebooks also run on Google Colab (CPU only): upload the project folder to Google Drive, open each notebook
with Colab and run it. The first cell detects Colab, mounts Drive and installs the requirements.

---

## API

| Method | Path | Returns |
|---|---|---|
| `GET` | `/api/meta` | model name, threshold, risk bands, test metrics, form fields |
| `GET` | `/api/demo` | the demo companies with their risk |
| `GET` | `/api/demo/{company}` | full score and explanation for one demo company, plus its real outcome |
| `POST` | `/api/score` | full score and explanation for the statements you send |

```json
POST /api/score
{
  "current":  { "total_assets": 169.8, "total_liabilities": 142.6, "net_income": 0.001, "...": "all 18 values" },
  "previous": { "total_assets": 160.3, "...": "optional, enables trend features" }
}
```

---

## Limitations

- **Moderate precision.** Bankruptcy is rare and hard to predict from accounting numbers alone. The model ranks
  companies well, but most flagged companies still survive.
- **Accounting data only.** The model knows nothing about news, management, industry conditions or the wider
  economy.
- **US public companies, 1999–2018.** It may not transfer to private companies, other countries, or later years.
- **Coarse probabilities.** Isotonic calibration maps scores to about 20 distinct levels, so different companies can
  show the same percentage.
- **SHAP explains the model, not the world.** "Low market value raised the risk" describes the model's reasoning.
  It is not a statement about cause and effect.

This is an academic project and not financial advice.

---

## Tech stack

**Language and notebooks**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)

**Data and visualisation**

![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge)

**Machine learning and explainability**

![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-2C5D8F?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge)
![Optuna](https://img.shields.io/badge/Optuna-2F5C9A?style=for-the-badge&logo=optuna&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-FF0D57?style=for-the-badge)

**Web app**

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-4051B5?style=for-the-badge)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS](https://img.shields.io/badge/CSS-1572B6?style=for-the-badge&logo=css&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
