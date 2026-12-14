import html
import re
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Files each tab needs, as saved by the notebooks
PART_A_FILES = ["linear_regression.pkl", "knn_regressor.pkl",
                "scaler_part_a.pkl", "feature_names_part_a.pkl"]
PART_B_FILES = ["part_b_images.joblib"]
PART_C_FILES = ["part_c_text.joblib"]


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS_DIR / name)


def models_available(files, notebook):
    """Show which saved files are missing, instead of crashing."""
    missing = [f for f in files if not (MODELS_DIR / f).exists()]
    if missing:
        st.warning(f"Saved model files are missing from models/: {', '.join(missing)}. "
                   f"Run {notebook} to create them, then reload this page.")
    return not missing


# Must be identical to clean_text in part_c_text/notebook.ipynb,
# because the TF-IDF vectorizer was fitted on text cleaned this way.
def clean_text(t):
    t = html.unescape(str(t)).lower()
    t = re.sub(r"<[^>]+>", " ", t)   # HTML tags
    t = re.sub(r"[^a-z\s]", " ", t)  # punctuation and numbers
    return " ".join(w for w in t.split() if w not in ENGLISH_STOP_WORDS)


# ---------------------------------------------------------------- Part A
def choose(column, label, options, default, names=None):
    """A select box that shows readable names but returns the dataset's value."""
    return column.selectbox(label, options, index=options.index(default),
                            format_func=(lambda v: names[v]) if names else str)


def student_form():
    """Collect the 33 raw columns of the Student Performance dataset."""
    yes_no = ["no", "yes"]
    scale = [1, 2, 3, 4, 5]
    edu = {0: "None", 1: "Primary (4th grade)", 2: "5th to 9th grade",
           3: "Secondary", 4: "Higher"}
    jobs = ["at_home", "health", "other", "services", "teacher"]
    row = {}

    st.subheader("Course and previous grades")
    c1, c2, c3 = st.columns(3)
    row["subject"] = choose(c1, "Subject", ["mat", "por"], "mat",
                            {"mat": "Mathematics", "por": "Portuguese"})
    row["G1"] = c2.number_input("First period grade (G1)", 0, 20, 12)
    row["G2"] = c3.number_input("Second period grade (G2)", 0, 20, 13)
    row["studytime"] = choose(c1, "Weekly study time", [1, 2, 3, 4], 2,
                              {1: "Under 2 h", 2: "2 to 5 h", 3: "5 to 10 h", 4: "Over 10 h"})
    row["failures"] = c2.number_input("Past class failures", 0, 3, 0)
    row["absences"] = c3.number_input("School absences", 0, 93, 2)

    with st.expander("Student and school"):
        c1, c2, c3 = st.columns(3)
        row["school"] = choose(c1, "School", ["GP", "MS"], "GP",
                               {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"})
        row["sex"] = choose(c2, "Sex", ["F", "M"], "F", {"F": "Female", "M": "Male"})
        row["age"] = c3.number_input("Age", 15, 22, 17)
        row["address"] = choose(c1, "Home address", ["U", "R"], "U", {"U": "Urban", "R": "Rural"})
        row["reason"] = choose(c2, "Reason for choosing the school",
                               ["course", "home", "reputation", "other"], "course")
        row["traveltime"] = choose(c3, "Travel time to school", [1, 2, 3, 4], 1,
                                   {1: "Under 15 min", 2: "15 to 30 min",
                                    3: "30 to 60 min", 4: "Over 1 h"})
        row["schoolsup"] = choose(c1, "Extra school support", yes_no, "no")
        row["paid"] = choose(c2, "Extra paid classes", yes_no, "no")
        row["activities"] = choose(c3, "Extra-curricular activities", yes_no, "no")
        row["nursery"] = choose(c1, "Attended nursery school", yes_no, "yes")
        row["higher"] = choose(c2, "Wants higher education", yes_no, "yes")
        row["internet"] = choose(c3, "Internet at home", yes_no, "yes")

    with st.expander("Family"):
        c1, c2, c3 = st.columns(3)
        row["famsize"] = choose(c1, "Family size", ["GT3", "LE3"], "GT3",
                                {"GT3": "More than 3", "LE3": "3 or fewer"})
        row["Pstatus"] = choose(c2, "Parents live", ["T", "A"], "T", {"T": "Together", "A": "Apart"})
        row["guardian"] = choose(c3, "Guardian", ["mother", "father", "other"], "mother")
        row["Medu"] = choose(c1, "Mother's education", [0, 1, 2, 3, 4], 3, edu)
        row["Fedu"] = choose(c2, "Father's education", [0, 1, 2, 3, 4], 2, edu)
        row["famsup"] = choose(c3, "Family study support", yes_no, "yes")
        row["Mjob"] = choose(c1, "Mother's job", jobs, "other")
        row["Fjob"] = choose(c2, "Father's job", jobs, "other")
        row["famrel"] = choose(c3, "Family relationships (1 bad, 5 excellent)", scale, 4)

    with st.expander("Lifestyle and health (1 very low, 5 very high)"):
        c1, c2, c3 = st.columns(3)
        row["freetime"] = choose(c1, "Free time after school", scale, 3)
        row["goout"] = choose(c2, "Going out with friends", scale, 3)
        row["romantic"] = choose(c3, "In a relationship", yes_no, "no")
        row["Dalc"] = choose(c1, "Workday alcohol use", scale, 1)
        row["Walc"] = choose(c2, "Weekend alcohol use", scale, 2)
        row["health"] = choose(c3, "Health status", scale, 4)

    return row


def predict_grade(row):
    raw = pd.DataFrame([row])
    # Same encoding as the notebook: one-hot, then the training columns in the
    # training order. drop_first stays False because a single row has only one
    # category per column; reindex removes the ones dropped during training.
    text_cols = [c for c, v in row.items() if isinstance(v, str)]
    encoded = pd.get_dummies(raw, columns=text_cols, dtype=float)
    encoded = encoded.reindex(columns=load_model("feature_names_part_a.pkl"), fill_value=0.0)
    scaled = load_model("scaler_part_a.pkl").transform(encoded)
    return pd.DataFrame([
        {"Model": name, "Predicted final grade (0 to 20)": f"{load_model(file).predict(scaled)[0]:.2f}"}
        for name, file in [("Linear Regression", "linear_regression.pkl"),
                           ("KNN Regressor", "knn_regressor.pkl")]
    ])


# ---------------------------------------------------------------- Part B
def predict_image(image, bundle):
    # Same steps as training: RGB, resize, normalize, flatten, scaler, PCA
    pixels = cv2.resize(np.array(image), bundle["img_size"])
    pixels = pixels.astype("float32") / bundle["preprocessing"]["normalize_scale"]
    features = bundle["pca"].transform(bundle["scaler"].transform(pixels.reshape(1, -1)))

    names = bundle["class_names"]
    rows = []
    for title, key in [("Logistic Regression", "logistic_regression"),
                       ("KNN Classifier", "knn_classifier")]:
        probs = bundle[key].predict_proba(features)[0]
        best = int(np.argmax(probs))
        rows.append({"Model": title,
                     "Prediction": names[int(bundle[key].classes_[best])],
                     "Confidence": f"{probs[best]:.1%}"})
    cluster = int(bundle["kmeans"].predict(features)[0])
    rows.append({"Model": f"K-Means (cluster {cluster})",
                 "Prediction": names[bundle["cluster_to_label"][cluster]],
                 "Confidence": "-"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Part C
def predict_message(message, bundle):
    features = bundle["vectorizer"].transform([clean_text(message)])
    rows = []
    for name, model in bundle["models"].items():
        label = bundle["class_names"][int(model.predict(features)[0])]
        confidence = (f"{model.predict_proba(features).max():.1%}"
                      if hasattr(model, "predict_proba") else "-")
        rows.append({"Model": name, "Prediction": label.upper(), "Confidence": confidence})
    return pd.DataFrame(rows), features.nnz


# ---------------------------------------------------------------- Page
st.set_page_config(page_title="Machine Learning Project", layout="wide")
st.title("Machine Learning Project")
tab_a, tab_b, tab_c = st.tabs(["Part A: Student grade", "Part B: Fruit image", "Part C: SMS spam"])

with tab_a:
    st.header("Predict a student's final grade")
    if models_available(PART_A_FILES, "part_a_numerical/notebook.ipynb"):
        student = student_form()
        if st.button("Predict final grade", type="primary"):
            st.table(predict_grade(student))

with tab_b:
    st.header("Classify a fruit image")
    if models_available(PART_B_FILES, "the Part B notebook"):
        bundle_b = load_model(PART_B_FILES[0])
        st.caption("The models know only these classes: " + ", ".join(bundle_b["class_names"]))
        uploaded = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"])
        if uploaded:
            picture = ImageOps.exif_transpose(Image.open(uploaded))
            # Put transparent areas on white, like the training photos
            picture = picture.convert("RGBA")
            picture = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
            st.image(picture, width=200)
            st.table(predict_image(picture, bundle_b))
            st.caption("Training photos show one fruit on a white background, "
                       "so other kinds of photo may be classified wrongly.")

with tab_c:
    st.header("Detect SMS spam")
    if models_available(PART_C_FILES, "part_c_text/notebook.ipynb"):
        message = st.text_area("Type or paste an English message", height=120)
        if st.button("Classify message", type="primary"):
            if not message.strip():
                st.info("Enter a message first.")
            else:
                results, known_terms = predict_message(message, load_model(PART_C_FILES[0]))
                if known_terms == 0:
                    st.info("None of the words are in the training vocabulary, "
                            "so this result is not meaningful.")
                st.table(results)
