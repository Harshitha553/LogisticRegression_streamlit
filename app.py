import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# -----------------------
# PAGE CONFIG
# -----------------------

st.set_page_config(
    page_title="Iris Flower Prediction",
    layout="wide"
)

st.title("🌸 Iris Flower Classification")
st.write("Logistic Regression with Data Preprocessing and Visualization")

# -----------------------
# LOAD DATASET
# -----------------------

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["Target"] = iris.target


# -----------------------
# SIDEBAR
# -----------------------

st.sidebar.header("Options")

show_data = st.sidebar.checkbox("Show Dataset")
show_missing = st.sidebar.checkbox("Show Missing Values")
show_stats = st.sidebar.checkbox("Show Statistics")
show_visual = st.sidebar.checkbox("Show Visualization")


# -----------------------
# SHOW DATA
# -----------------------

if show_data:

    st.subheader("Dataset")

    st.dataframe(df.head())


# -----------------------
# DATA PREPROCESSING
# -----------------------

st.subheader("Data Preprocessing")

# Create missing values for demo

df.iloc[5:10,0]=np.nan

missing=df.isnull().sum()

if show_missing:

    st.write("Missing Values")

    st.write(missing)


# Fill missing values

df.fillna(df.mean(),inplace=True)

st.success(
    "Missing values handled using Mean Imputation"
)


# -----------------------
# STATISTICS
# -----------------------

if show_stats:

    st.subheader("Statistical Summary")

    st.write(
        df.describe()
    )


# -----------------------
# VISUALIZATION
# -----------------------

if show_visual:

    col1,col2=st.columns(2)

    with col1:

        st.write("Flower Species Distribution")

        fig,ax=plt.subplots()

        ax.hist(
            df["Target"]
        )

        st.pyplot(fig)

    with col2:

        st.write(
            "Sepal Length vs Petal Length"
        )

        fig,ax=plt.subplots()

        ax.scatter(
            df["sepal length (cm)"],
            df["petal length (cm)"]
        )

        st.pyplot(fig)


# -----------------------
# MODEL BUILDING
# -----------------------

X=df.drop(
    "Target",
    axis=1
)

y=df["Target"]


X_train,X_test,y_train,y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling

scaler=StandardScaler()

X_train=scaler.fit_transform(
    X_train
)

X_test=scaler.transform(
    X_test
)

# Logistic Regression

model=LogisticRegression()

model.fit(
    X_train,
    y_train
)

y_pred=model.predict(
    X_test
)

# -----------------------
# METRICS
# -----------------------

st.subheader(
    "Model Performance"
)

accuracy=accuracy_score(
    y_test,
    y_pred
)

precision=precision_score(
    y_test,
    y_pred,
    average='weighted'
)

recall=recall_score(
    y_test,
    y_pred,
    average='weighted'
)

f1=f1_score(
    y_test,
    y_pred,
    average='weighted'
)

c1,c2,c3,c4=st.columns(4)

c1.metric(
    "Accuracy",
    round(accuracy,3)
)

c2.metric(
    "Precision",
    round(precision,3)
)

c3.metric(
    "Recall",
    round(recall,3)
)

c4.metric(
    "F1 Score",
    round(f1,3))


# -----------------------
# USER INPUT
# -----------------------

st.subheader(
    "Predict Flower Type"
)

sepal_length=st.slider(
    "Sepal Length",
    4.0,
    8.0,
    5.0
)

sepal_width=st.slider(
    "Sepal Width",
    2.0,
    5.0,
    3.0
)

petal_length=st.slider(
    "Petal Length",
    1.0,
    7.0,
    3.0
)

petal_width=st.slider(
    "Petal Width",
    0.1,
    3.0,
    1.0
)

input_data=pd.DataFrame({

"sepal length (cm)":[sepal_length],
"sepal width (cm)":[sepal_width],
"petal length (cm)":[petal_length],
"petal width (cm)":[petal_width]

})

input_scaled=scaler.transform(
    input_data
)

if st.button("Predict"):

    prediction=model.predict(
        input_scaled
    )

    flower=iris.target_names[
        prediction[0]
    ]

    st.success(
        f"Predicted Flower: {flower}"
    )