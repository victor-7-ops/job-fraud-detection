# Job Fraud Detection

Exploratory data analysis and binary classification notebook on the EMSCAD (Employment Scam Aegean
Dataset) real-vs-fake job postings dataset — cleans and explores ~17,880 job postings, engineers
structured, categorical, and text (TF-IDF) features, and trains/evaluates Logistic Regression and
Random Forest classifiers to flag fraudulent postings.

## Dataset

`fake_job_postings.csv` — 17,880 job postings, 18 features (text + structured), with a binary
`fraudulent` target. Originally the Employment Scam Aegean Dataset (University of the Aegean),
distributed on Kaggle as [Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).

## What the notebook covers

`job_fraud_detection.ipynb` walks through a full pipeline:

1. **Data loading & overview** — shape, dtypes, summary stats
2. **Data cleaning** — missing-value handling, location parsing (country/state/city), presence
   flags for sparse-but-informative fields (`salary_range`, `department`, `benefits`,
   `company_profile`), text-length features
3. **Exploratory data analysis** — class balance (~4.8% fraud), missingness vs. fraud rate,
   text length vs. fraud, fraud rate by employment type/experience/education, fraud rate by
   country, word-frequency comparison between real and fraudulent postings, feature correlation
4. **Feature engineering** — structured/binary features, one-hot encoded categoricals, TF-IDF on
   the combined text fields
5. **Modeling** — Logistic Regression and Random Forest, both with `class_weight='balanced'` to
   account for the class imbalance
6. **Evaluation** — precision/recall/F1, confusion matrices, ROC and precision-recall curves,
   Random Forest feature importances
7. **Findings & recommendations** — write-up section (template, fill in after running)

The notebook is written as a guided assessment: several markdown cells contain `>> Write here`
prompts asking for a short interpretation of the preceding chart/output before moving on.

## Stack

- Python, pandas, numpy
- matplotlib, seaborn (visualization)
- scikit-learn (`ColumnTransformer`, `TfidfVectorizer`, `OneHotEncoder`, `LogisticRegression`,
  `RandomForestClassifier`, evaluation metrics)

## Running it

The notebook has a "Open in Colab" badge and can be run there directly (it reads
`fake_job_postings.csv` from the repo root). To run locally:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook job_fraud_detection.ipynb
```

Make sure `fake_job_postings.csv` is in the same directory as the notebook (or update the
`pd.read_csv(...)` path in the first code cell).

## Status

The pipeline (cleaning → EDA → feature engineering → modeling → evaluation) is complete and
runnable end-to-end. The `>> Write here` interpretation prompts and the final "Findings &
Recommendations" section are templates meant to be filled in with the actual outputs after running
the notebook — they are not placeholders left in error.
