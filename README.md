# Machine Learning Course Project

Three machine learning problems solved end to end (numerical regression, image classification, text classification), with a Streamlit GUI that predicts using the saved models.

| Part | Task | Dataset | Models |
| --- | --- | --- | --- |
| A | Predict a student's final grade (G3) | UCI Student Performance | Linear Regression, KNN Regressor |
| B | Classify fruit images into 5 classes | Fruits-360 (subset) | Logistic Regression, KNN, K-Means |
| C | Detect SMS spam | UCI SMS Spam Collection | Logistic Regression, Linear SVM, voting ensemble |
| D | GUI | | Streamlit |
| Bonus | Linear Regression from scratch (in the Part A notebook) | UCI Student Performance | NumPy gradient descent |
| Bonus | Arabic spam tweet classification | Arabic Spam and Ham Tweets | Logistic Regression, Linear SVM, voting ensemble |

## Setup

Python 3.10 or newer is required (`scikit-learn==1.7.0`); tested with Python 3.12. Run all commands from the project folder.

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate it (macOS / Linux):

```bash
source venv/bin/activate
```

On Windows PowerShell use `venv\Scripts\Activate.ps1` instead.

Install the requirements:

```bash
pip install -r requirements.txt
```

## Run the notebooks

Open a notebook and choose **Run All**. Each one reads its own `data/` folder and saves its models to `models/`.

```bash
jupyter notebook part_a_numerical/notebook.ipynb
```

```bash
jupyter notebook part_b_images/notebook.ipynb
```

```bash
jupyter notebook part_c_text/notebook.ipynb
```

```bash
jupyter notebook bonus/arabic_text.ipynb
```

## Launch the GUI

```bash
streamlit run gui/app.py
```

The app has one tab per part: enter student details, upload a fruit image, or type a message. It only loads the files in `models/` and never trains. If a model file is missing, the tab says which notebook to run.

## Datasets

All datasets are included in the repository.

| Part | Location | Size | Source |
| --- | --- | --- | --- |
| A | `part_a_numerical/data/` | 395 Mathematics + 649 Portuguese = 1,044 rows | [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) |
| B | `part_b_images/data/` | 2,419 training + 810 test images, 100×100 | [Fruits-360](https://www.kaggle.com/datasets/moltean/fruits) |
| C | `part_c_text/data/SMSSpamCollection` | 5,574 messages | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) |
| Bonus | `bonus/data/Dataset of Arabic Spam and Ham Tweets.xlsx` | 13,240 tweets | [Kaddoura and Henno, Mendeley Data](https://data.mendeley.com/datasets/86x733xkb8), CC BY 4.0 |

The Part B classes are Apple Red 1, Banana 1, Kiwi 1, Orange 1 and Strawberry 1.

## Method and results

All splits and models use `random_state=42`. Scalers, PCA, vectorizers and the K-Means cluster-to-label mapping are fitted on training data only. Hyperparameters are chosen on the validation set.

### Part A: regression

- **Split:** 732 train / 151 validation / 161 test. Rows that share the same 13 profile attributes stay in the same split.
- **Features:** 42 after one-hot encoding, then standardized. G1 and G2 (earlier period grades) are included.
- **Chosen KNN settings:** `k=10`, `weights='distance'`.

| Model (test set) | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 1.0685 | 1.5468 | 0.8235 |
| KNN Regressor | 1.9271 | 2.6825 | 0.4693 |

**Bonus, from scratch:** Linear Regression is also implemented with NumPy only, using batch gradient descent (learning rate 0.05, 20,000 iterations). It matches scikit-learn: test MAE 1.0685, RMSE 1.5468, R² 0.8235.

### Part B: image classification

- **Split:** `Training/` is split 80/20 (stratified) into 1,935 train and 484 validation; the 810 images in `Test/` are used for testing.
- **Features:** resized to 32×32 RGB, scaled to [0, 1], flattened (3,072 values), standardized, then PCA to 100 components (94.88% of variance).
- **Chosen settings:** Logistic Regression `C=0.001`; KNN `k=1`, `weights='uniform'`; K-Means with 5 clusters.

| Model (test set) | Accuracy |
| --- | ---: |
| Logistic Regression | 99.38% |
| KNN | 94.69% |
| K-Means (mapped to labels) | 59.01% |

K-Means Silhouette score: 0.2732 (train), 0.3279 (test).

Every tried setting of Logistic Regression reaches 100% validation accuracy, so validation does not separate the values of `C`. The images are rotation frames of the same fruit, which makes validation images very similar to training images.

### Part C: spam detection

- **Split:** 403 duplicate messages removed, leaving 5,171; stratified split into 3,619 train / 776 validation / 776 test.
- **Features:** TF-IDF with unigrams and bigrams, vocabulary of 4,620 terms.
- **Chosen settings:** Logistic Regression `C=100`, `class_weight=None`; Linear SVM `C=1`, `class_weight='balanced'`; Naive Bayes `alpha=0.1` (ensemble only).

| Model (test set) | Accuracy | Spam F1 |
| --- | ---: | ---: |
| Logistic Regression | 98.45% | 0.9355 |
| Linear SVM | 98.20% | 0.9271 |
| Hard-voting ensemble (LR + SVM + Naive Bayes) | 98.58% | 0.9412 |

### Bonus: Arabic spam tweets

12,977 tweets after removing 260 duplicates and 3 that are empty after cleaning (the classes are imbalanced, about 85% ham to 15% spam). Stratified split: 9,083 train / 1,947 validation / 1,947 test. TF-IDF vocabulary of 22,035 terms.

| Model (test set) | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Logistic Regression (`C=1`, `class_weight='balanced'`) | 98.87% | 0.9772 |
| Linear SVM (`C=10`) | 98.87% | 0.9771 |
| Hard-voting ensemble (LR + SVM + Naive Bayes) | 98.77% | 0.9750 |

All ham tweets come from four news accounts, so the models can partly separate the classes by writing style. Expect lower scores on tweets from ordinary users. The dataset contains explicit spam text.

## Project structure

```text
ML_project/
├── part_a_numerical/   data/ and notebook.ipynb
├── part_b_images/      data/ and notebook.ipynb
├── part_c_text/        data/ and notebook.ipynb
├── bonus/              data/ and arabic_text.ipynb
├── gui/app.py          Streamlit app
├── models/             saved models
├── requirements.txt
└── README.md
```
