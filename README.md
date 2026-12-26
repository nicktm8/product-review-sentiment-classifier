# 💬 Product Review Sentiment Classifier

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Joblib](https://img.shields.io/badge/Joblib-1.3+-4B8BBE?style=flat&logo=python&logoColor=white)](https://joblib.readthedocs.io/)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat)](https://github.com/nicktm8/product-review-sentiment-classifier)

An end-to-end machine learning project that classifies product reviews as `positive`, `negative` or `neutral`. It covers the full workflow on 170,000+ reviews: exploratory data analysis, cleaning, feature engineering, comparison of five classification algorithms, training of the final model, and a command-line tool for predicting the sentiment of new reviews.

---

## ⚙️ Features

- Explores and cleans a large real-world review dataset (missing values, inconsistent labels, mixed-type price column)
- Engineers a new numeric feature (`review_length`) and tests whether `product_price` carries any signal
- Converts text to numeric features with TF-IDF and scales numeric features with `MinMaxScaler`
- Combines all preprocessing and the classifier into a single scikit-learn `Pipeline`
- Compares five algorithms with a stratified 80/20 split and `classification_report`
- Trains the final Random Forest model on the full dataset and saves the whole pipeline with `joblib`
- Provides an interactive CLI for predicting the sentiment of any review

---

## 🏗️ Project Structure

```
product-review-sentiment-classifier/
│
├── data/
│   └── product_reviews_full.csv        # Source dataset (170,000+ reviews)
│
├── notebooks/
│   └── product_reviews_analysis.ipynb  # EDA, cleaning, feature engineering, model comparison
│
├── src/
│   ├── train_model.py                  # Full pipeline training and model export
│   └── predict_cli.py                  # Interactive sentiment prediction
│
├── model/
│   └── .gitkeep                        # Trained model is generated locally (gitignored)
│
├── requirements.txt
├── .gitignore                          # Excludes model/*.pkl
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher

### Installation

1. Clone the repository:

```
git clone https://github.com/nicktm8/product-review-sentiment-classifier.git
cd product-review-sentiment-classifier
```

2. Install dependencies:

```
pip install -r requirements.txt
```

3. Train the model (takes several minutes; creates `model/sentiment_model.pkl`):

```
python src/train_model.py
```

4. Predict the sentiment of your own reviews:

```
python src/predict_cli.py
```

Run all commands from the repository root, since file paths are relative. The trained model is not stored in the repository because of its size, so step 3 is required before step 4.

---

## 📊 Analysis Overview

### 1. Dataset

The dataset comes from the ITAcademy *Introduction to Machine Learning* course.

| Column | Description |
| --- | --- |
| `review_uuid` | Unique review ID (dropped, no predictive value) |
| `product_name` | Product name (not used as a model feature) |
| `product_price` | Price as text, e.g. `$48.18`, `13190`, `Not Available` (dropped after analysis) |
| `review_title` | Short review headline |
| `review_text` | Full review text |
| `sentiment` | Target label: `positive`, `negative`, `neutral` |

### 2. Exploratory Data Analysis and Cleaning

- Missing values are located with `isna()` and a seaborn heatmap, then dropped with `dropna()`
- `sentiment` contained mixed-case duplicates (`Positive` / `positive`); values are lowercased, stripped, converted to `category` and validated with an `assert`
- `product_price` was parsed from text into numbers to test its relationship with sentiment; the boxplots were nearly identical across all three classes, so the column was excluded from the model
- Classes are imbalanced: `positive` dominates and `neutral` is the smallest class

### 3. Feature Engineering

- Dropped non-informative columns (`review_uuid`, `product_name`, `product_price`)
- Added `review_length` (number of characters); negative reviews tend to be slightly longer, so it is kept as a supporting feature

### 4. Model Comparison

All models share the same preprocessing and are evaluated on the same stratified 20% test set (33,192 reviews: 8,932 negative, 2,736 neutral, 21,524 positive).

| Algorithm | Accuracy | Macro F1 | Weighted F1 | F1 negative | F1 neutral | F1 positive | Recall neutral |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.92 | 0.83 | 0.92 | 0.90 | 0.62 | 0.97 | 0.54 |
| Naive Bayes (`MultinomialNB`) | 0.90 | 0.75 | 0.88 | 0.87 | 0.42 | 0.95 | 0.28 |
| Decision Tree | 0.91 | 0.81 | 0.91 | 0.89 | 0.60 | 0.96 | 0.58 |
| Random Forest | 0.93 | 0.83 | 0.92 | 0.92 | 0.62 | 0.97 | 0.51 |
| Linear SVM (`LinearSVC`) | 0.93 | 0.83 | 0.92 | 0.91 | 0.62 | 0.97 | 0.54 |

Key observations:

- Logistic Regression, Random Forest and Linear SVM are practically tied (macro F1 0.83); Random Forest has the best accuracy (0.93, shared with SVM) and the best negative-class results (F1 0.92, recall 0.94)
- Every model is weakest on `neutral`, the smallest class: F1 is at most 0.62, and recall stays between 0.28 and 0.58
- Naive Bayes is the weakest overall, recalling only 28% of neutral reviews
- Decision Tree has the highest neutral recall (0.58) but the lowest precision on that class (0.61)
- Because the `positive` class dominates, accuracy and weighted F1 look high; macro F1 shows the real picture

Random Forest was selected for the final model; Logistic Regression remains the faster, much smaller alternative with nearly identical scores.

---

## 📟 Output

### Interactive CLI

```
Model loaded successfully!
Type 'exit' at any point to stop.

Enter review title: Terrible
Enter review text: Broke after one day
Predicted sentiment: negative
----------------------------------------
```

The CLI builds a one-row `DataFrame` (`review_title`, `review_text`, `review_length`) and passes it to the saved pipeline, which handles vectorization and scaling internally.

---

## 🧱 Architecture

| Layer | Component | Responsibility |
| --- | --- | --- |
| Exploration | `notebooks/product_reviews_analysis.ipynb` | EDA, cleaning decisions, feature tests, model comparison |
| Training | `src/train_model.py` | Cleaning, feature engineering, pipeline fit, model export |
| Inference | `src/predict_cli.py` | Load saved pipeline, predict sentiment for new reviews |
| Preprocessing | `ColumnTransformer` | TF-IDF for `review_title` and `review_text`, `MinMaxScaler` for `review_length` |
| Model | `RandomForestClassifier` | Final classifier, trained on the full dataset |

**Data flow:**

```
product_reviews_full.csv → cleaning → feature engineering → ColumnTransformer → RandomForest
                                                                                     ↓
                                    predict_cli.py ← model/sentiment_model.pkl ← joblib.dump
```

---

## 🛡️ Error Handling

- Rows with missing values are removed and the number of lost rows is reported
- Inconsistent `sentiment` labels are standardized, and an `assert` stops the notebook if any value outside `positive` / `negative` / `neutral` remains
- Non-numeric price values (`Free`, `Not Available`, ...) are converted with `pd.to_numeric(..., errors='coerce')` during price analysis
- The `exit` command ends the CLI cleanly at any prompt

---

## 🛠️ Planned Improvements

- Keep `product_name` in the full table for per-product sentiment analysis (which products receive the most negative reviews), while the model is fed only the selected columns (`review_title`, `review_text`, `review_length`)
- Handle class imbalance with `class_weight="balanced"` and compare macro F1 scores
- Replace the single train/test split with cross-validation and tune hyperparameters with `GridSearchCV`
- Reduce the model size (`n_estimators`, `max_depth`, `max_features`) or compare with Logistic Regression
- Add `pytest` unit tests for the cleaning and feature functions
- Try transformer-based models (Hugging Face) to capture context such as negation

---

## 🧠 Technical Highlights

- **Single pipeline** — preprocessing and classifier are one `Pipeline`, so the same transformations are applied at training and prediction time
- **No data leakage** — TF-IDF vocabulary and scaler limits are learned only from training data
- **Stratified split** — `stratify=y` keeps class proportions identical in the train and test sets
- **Evidence-based feature selection** — `product_price` was removed only after its distribution was compared across sentiment classes
- **Compact model export** — the full pipeline is saved with `joblib.dump(..., compress=3)`; the `.pkl` file is generated locally and kept out of version control

---

## 👤 Author

Nick Tem
GitHub: https://github.com/nicktm8
