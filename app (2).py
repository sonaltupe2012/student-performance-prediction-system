
import streamlit as st
import pandas as pd
import numpy as np
import requests
import zipfile
import io

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, r2_score

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Prediction System")
st.write(
    "A Data Warehouse and Data Mining project "
    "for analyzing and predicting student performance."
)

# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------

@st.cache_data
def load_data():

    url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    outer_zip = zipfile.ZipFile(io.BytesIO(response.content))

    if "student.zip" in outer_zip.namelist():
        inner_zip = zipfile.ZipFile(
            io.BytesIO(outer_zip.read("student.zip"))
        )
    else:
        inner_zip = outer_zip

    csv_file = next(
        name for name in inner_zip.namelist()
        if name.endswith("student-mat.csv")
    )

    with inner_zip.open(csv_file) as file:
        data = pd.read_csv(file, sep=";")

    data = data.drop_duplicates()

    for col in data.select_dtypes(include=np.number).columns:
        data[col] = data[col].fillna(data[col].median())

    for col in data.select_dtypes(include="object").columns:
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].mode()[0])

    def performance(grade):
        if grade >= 15:
            return "High"
        elif grade >= 10:
            return "Average"
        return "Low"

    data["Performance"] = data["G3"].apply(performance)

    return data


# -------------------------------------------------
# TRAIN MACHINE LEARNING MODELS
# -------------------------------------------------

@st.cache_resource
def train_models(data):

    features = [
        "age",
        "studytime",
        "failures",
        "absences",
        "G1",
        "G2"
    ]

    X = data[features]
    y = data["Performance"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=5
        ),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(kernel="linear")
    }

    results = []

    for name, model in models.items():

        if name == "SVM":
            model.fit(X_train_scaled, y_train)
            predictions = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions) * 100

        results.append({
            "Algorithm": name,
            "Accuracy (%)": round(accuracy, 2)
        })

    # Linear Regression for numerical final-grade prediction
    regression = LinearRegression()

    regression.fit(X_train, data.loc[X_train.index, "G3"])

    reg_predictions = regression.predict(X_test)

    regression_r2 = r2_score(
        data.loc[X_test.index, "G3"],
        reg_predictions
    )

    return models, scaler, features, pd.DataFrame(results), regression_r2


# -------------------------------------------------
# LOAD AND PREPARE APPLICATION
# -------------------------------------------------

try:

    df = load_data()

    models, scaler, features, results, regression_r2 = train_models(df)

    st.success("Dataset loaded and machine learning models trained!")

except Exception as error:

    st.error(f"Unable to load or train the models: {error}")
    st.stop()


# -------------------------------------------------
# PROJECT SUMMARY
# -------------------------------------------------

st.header("📊 Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Number of Features", len(features))
col3.metric("ML Classification Models", len(models))

st.divider()


# -------------------------------------------------
# STUDENT PERFORMANCE PREDICTION
# -------------------------------------------------

st.header("🔮 Predict Student Performance")

st.write("Enter the student's academic details below.")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        age = st.slider("Student Age", 15, 22, 17)

        studytime = st.selectbox(
            "Weekly Study Time",
            [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Very Low",
                2: "Low",
                3: "Medium",
                4: "High"
            }[x]
        )

        failures = st.selectbox(
            "Previous Failures",
            [0, 1, 2, 3]
        )

    with col2:

        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=100,
            value=5
        )

        g1 = st.slider("First Period Grade (G1)", 0, 20, 12)

        g2 = st.slider("Second Period Grade (G2)", 0, 20, 13)

    selected_model = st.selectbox(
        "Select Prediction Algorithm",
        ["Decision Tree", "Naive Bayes", "SVM"]
    )

    predict_button = st.form_submit_button(
        "Predict Student Performance"
    )


if predict_button:

    student = pd.DataFrame([[
        age,
        studytime,
        failures,
        absences,
        g1,
        g2
    ]], columns=features)

    model = models[selected_model]

    if selected_model == "SVM":
        prediction = model.predict(
            scaler.transform(student)
        )[0]
    else:
        prediction = model.predict(student)[0]

    st.subheader("Prediction Result")

    if prediction == "High":
        st.success("🌟 Predicted Performance: HIGH")
    elif prediction == "Average":
        st.info("📘 Predicted Performance: AVERAGE")
    else:
        st.warning("⚠️ Predicted Performance: LOW")

    st.write("Selected Algorithm:", selected_model)

    st.caption(
        "This is a machine learning estimate, not a guaranteed result."
    )


# -------------------------------------------------
# MODEL COMPARISON
# -------------------------------------------------

st.divider()

st.header("🤖 Machine Learning Model Comparison")

st.dataframe(results, use_container_width=True)

st.bar_chart(
    results.set_index("Algorithm")
)

st.write(
    "Linear Regression R² Score:",
    round(regression_r2, 3)
)

st.caption(
    "Classification accuracy and regression R² measure different things."
)


# -------------------------------------------------
# DATA VISUALIZATION
# -------------------------------------------------

st.divider()

st.header("📈 Student Data Analysis")

tab1, tab2, tab3, tab4 = st.tabs([
    "Performance Distribution",
    "Average Grades",
    "Study Time",
    "Attendance"
])

with tab1:

    performance_count = (
        df["Performance"]
        .value_counts()
        .reindex(["Low", "Average", "High"])
    )

    st.bar_chart(performance_count)

with tab2:

    average_marks = df[["G1", "G2", "G3"]].mean()

    st.bar_chart(average_marks)

with tab3:

    study_chart = df.groupby("studytime")["G3"].mean()

    st.bar_chart(study_chart)

with tab4:

    absence_chart = df.groupby("absences")["G3"].mean()

    st.line_chart(absence_chart)


# -------------------------------------------------
# DATASET PREVIEW
# -------------------------------------------------

st.divider()

st.header("📋 Student Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)

st.caption(
    "Dataset: UCI Student Performance Dataset - Mathematics records"
)

st.success("Student Performance Prediction System is ready!")
