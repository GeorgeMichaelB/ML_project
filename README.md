# Machine Learning Course Project

End-to-end machine learning project covering numerical regression, image classification and clustering, English SMS spam classification, a standalone Arabic SMS classification bonus notebook, and a Streamlit inference GUI.

---

## Project Structure

```text
ML_project/
├── part_a_numerical/
│   ├── data/
│   │   ├── student-mat.csv            # UCI Student Performance (Math, 395 rows)
│   │   ├── student-por.csv            # UCI Student Performance (Portuguese, 649 rows)
│   │   ├── student-merge.R            # Official UCI merge script (382 overlapping pairs)
│   │   └── student.txt                # Attribute descriptions
│   └── notebook.ipynb                 # Part A: Student Performance regression
│
├── part_b_images/
│   ├── data/
│   │   ├── Training/                  # 5 Fruits-360 classes (2,419 RGB 100x100 .jpg images)
│   │   └── Test/                      # 5 Fruits-360 classes (810 RGB 100x100 .jpg images)
│   └── notebook.ipynb                 # Part B: Fruits-360 classification & K-Means clustering
│
├── part_c_text/
│   ├── data/
│   │   ├── SMSSpamCollection          # UCI SMS Spam Collection (5,574 raw messages)
│   │   └── readme                     # Dataset description
│   └── notebook.ipynb                 # Part C: English SMS spam classification
│
├── bonus/
│   ├── data/
│   │   └── arabic_sms_translated.csv  # Translated Arabic SMS subset (184 rows)
│   └── arabic_text.ipynb              # Bonus: Arabic SMS classification
│
├── gui/
│   └── app.py                         # Streamlit GUI (Part A, Part B, Part C English)
│
├── models/                            # Saved models and preprocessing artifacts
│   ├── linear_regression.pkl          # Part A Linear Regression (42 features)
│   ├── knn_regressor.pkl              # Part A KNN Regressor (k=10, weights='distance')
│   ├── scaler_part_a.pkl              # Part A StandardScaler (fitted on train split)
│   ├── feature_names_part_a.pkl       # Part A ordered 42-feature list
│   ├── preprocessing_part_a.pkl       # Part A categorical/inference metadata
│   ├── part_b_images.joblib           # Part B bundle (LR, KNN, K-Means, mapping, scaler, PCA)
│   ├── part_c_text.joblib             # Part C English SMS bundle (TF-IDF + LR, SVM, Ensemble)
│   └── part_c_arabic.joblib           # Bonus Arabic SMS bundle (standalone; not used by GUI)
│
├── screenshots/                       # Captures of the 3 Streamlit GUI tabs
│   ├── tab1_part_a.png
│   ├── tab2_part_b.png
│   └── tab3_part_c.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Notebooks & Verified Results

1. **Part A — Numerical Regression (`part_a_numerical/notebook.ipynb`):**
   - Combines `student-mat.csv` (`395` rows) and `student-por.csv` (`649` rows) into `1,044` enrollments across `662` 13-key demographic-profile groups (`4` Math and `12` Portuguese 13-key profile collisions, `382` inner-merge pairs).
   - Uses a group-aware split (`732` train / `151` validation / `161` test, `0` shared profile groups across splits) and retains `G1` and `G2`, producing `42` encoded features standardized on the training split only.
   - **Test set (`161` samples):** Linear Regression (`MAE = 1.0685`, `RMSE = 1.5468`, `R² = 0.8235`) vs. KNN Regressor (`k = 10`, `weights = 'distance'`, `MAE = 1.9271`, `RMSE = 2.6825`, `R² = 0.4693`).

2. **Part B — Image Classification & Clustering (`part_b_images/notebook.ipynb`):**
   - Uses 5 balanced Fruits-360 classes (`Apple Red 1`, `Banana 1`, `Kiwi 1`, `Orange 1`, `Strawberry 1`): stratified 80/20 split of `Training/` (`1,935` train / `484` validation) while keeping `Test/` (`810` images) untouched.
   - Converts images to RGB, resizes to `32×32`, normalizes pixel values to `[0, 1]`, flattens to `3,072` features, and applies `StandardScaler` followed by `PCA(100)` (`94.88%` variance explained, fitted on the training split only).
   - **Test set (`810` samples):** Logistic Regression (`C = 0.001`) = `99.38%` accuracy; KNN (`k = 1`, `weights = 'uniform'`) = `94.69%` accuracy; K-Means (`5` clusters mapped by training-set majority labels) = `59.01%` accuracy (Silhouette score: `0.2732` train / `0.3279` test).

3. **Part C — Text Classification (`part_c_text/notebook.ipynb`):**
   - Loads `part_c_text/data/SMSSpamCollection` (`5,574` raw messages with `quoting=csv.QUOTE_NONE`) and removes `403` exact duplicates, leaving `5,171` samples (`4,518` ham / `653` spam) split via stratified sampling into `3,619` train / `776` validation / `776` test.
   - Extracts TF-IDF features (`ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`) with a `4,662`-term vocabulary.
   - **Test set (`776` samples):** Logistic Regression (`C = 100.0`, `class_weight='balanced'`) = `98.32%` accuracy; Linear SVM (`C = 10.0`) = `98.32%` accuracy; Hard-Vote Ensemble (LR + SVM + MultinomialNB) = `98.45%` accuracy.

4. **Bonus — Arabic SMS Classification (`bonus/arabic_text.ipynb`):**
   - Loads `bonus/data/arabic_sms_translated.csv` (`184` rows; `183` after removing `1` duplicate: `92` `عادية`, `91` `سبام`), splits `128 / 27 / 28`, applies Arabic normalization/cleaning, and builds a `320`-term TF-IDF representation.
   - **Test set (`28` samples):** Logistic Regression (`C = 1.0`), Linear SVM (`C = 0.1`), and Hard-Vote Ensemble (LR + SVM + MultinomialNB) each reach `96.43%` accuracy (`1` misclassified sample). Saved to `models/part_c_arabic.joblib` (not wired into `gui/app.py`).

---

## Setup & Usage

Verified with **Python 3.13.1** and **`scikit-learn==1.7.0`** (see [requirements.txt](requirements.txt)).

### Install Dependencies

```bash
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### Run the Notebooks

Run each notebook from inside its own directory so relative `data/` and `../models/` paths resolve correctly:

```bash
cd part_a_numerical && jupyter notebook notebook.ipynb
cd part_b_images && jupyter notebook notebook.ipynb
cd part_c_text && jupyter notebook notebook.ipynb
cd bonus && jupyter notebook arabic_text.ipynb
```

### Launch the GUI

Run Streamlit from the repository root:

```bash
streamlit run gui/app.py
```

`gui/app.py` loads pre-trained artifacts from `models/` and runs inference only (no training or `.fit()` calls).

---

## Repository State & Academic Integrity Disclosure

- **Git History:** The `main` branch consists of a single squashed `Initial commit` (authored by `Fady Ramy <fadyramy2006@gmail.com>`) representing the current snapshot of the repository; prior iterative development history is not retained on `main`.
- **AI Tooling Disclosure:** AI coding-assistant tools were used during development, notebook refinement, GUI integration, documentation edits, and repository cleanup.
- **Methodology & Responsibility:** Splits, scalers, vectorizers, PCA, and cluster-to-label mappings are fitted on training data only, with hyperparameters selected on validation sets before test evaluation. Team member names and individual task breakdowns are not listed here and are maintained outside this file.
