import streamlit as st

from train_test_split_feature_scaling import train_test_split_n_feature_scaling
from decision_tree import decision_tree
from logistic_regression import logistic_regression
from svm import svm
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np


st.set_page_config(
    page_title="Classification",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "btn1" not in st.session_state:
    st.session_state.btn1 = None
if "btn2" not in st.session_state:
    st.session_state.btn2 = None
if "btn3" not in st.session_state:
    st.session_state.btn3 = None

if "values_btn1" not in st.session_state:
    st.session_state.values_btn1 = None
if "values_btn2" not in st.session_state:
    st.session_state.values_btn2 = None
if "values_btn3" not in st.session_state:
    st.session_state.values_btn3 = None


st.logo(image="public/IDEAS-TIH, ISI, Kolkata.png", size="large")

st.title("Prediction Models")

st.header("Select a Classification Model")
st.space("small")
col1, col2, col3 = st.columns(3, width="stretch", gap="medium")


@st.cache_data
def cached_train_test_split_n_feature_scaling(iris_dataset):
    cv, X_train, y_train, X_test, y_test = train_test_split_n_feature_scaling(
        iris_dataset
    )
    return cv, X_train, y_train, X_test, y_test


@st.cache_data
def cached_logistic_regression(_cv, X_train, y_train, X_test, y_test):
    return logistic_regression(_cv, X_train, y_train, X_test, y_test)


@st.cache_data
def cached_decision_tree(_cv, X_train, y_train, X_test, y_test):
    return decision_tree(_cv, X_train, y_train, X_test, y_test)


@st.cache_data
def cached_svm(X_train, y_train, X_test, y_test):
    return svm(X_train, y_train, X_test, y_test)


labels = ["Setosa", "Versicolor", "Virginica"]

if "iris_dataset" not in st.session_state:
    st.warning("Go to Home, To load the Dataset from kaggle.")
else:
    iris_dataset = st.session_state.iris_dataset
    st.space("large")

    def clicked_btn1():
        cv, X_train, y_train, X_test, y_test = (
            cached_train_test_split_n_feature_scaling(iris_dataset)
        )

        cm, train_acc, train_f1, precision, recall = cached_logistic_regression(
            cv, X_train, y_train, X_test, y_test
        )
        st.session_state.values_btn1 = [cm, train_acc, train_f1, precision, recall]
        st.session_state.btn1 = "clicked"

    def clicked_btn2():
        cv, X_train, y_train, X_test, y_test = (
            cached_train_test_split_n_feature_scaling(iris_dataset)
        )
        cm, train_acc, train_f1, precision, recall = cached_decision_tree(
            cv, X_train, y_train, X_test, y_test
        )
        st.session_state.values_btn2 = [cm, train_acc, train_f1, precision, recall]
        st.session_state.btn2 = "clicked"

    def clicked_btn3():
        cv, X_train, y_train, X_test, y_test = (
            cached_train_test_split_n_feature_scaling(iris_dataset)
        )
        cm, train_acc, train_f1, precision, recall = cached_svm(
            X_train, y_train, X_test, y_test
        )
        st.session_state.values_btn3 = [cm, train_acc, train_f1, precision, recall]
        st.session_state.btn3 = "clicked"

    with col1:
        st.button(
            "Logistic Regression",
            use_container_width=True,
            type="primary" if st.session_state.btn1 is None else "secondary",
            on_click=clicked_btn1,
        )

        if st.session_state.values_btn1 is not None:
            fig, ax = plt.subplots(figsize=(8, 8))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=st.session_state.values_btn1[0], display_labels=labels
            )
            ax.tick_params(axis="both", labelsize=7)
            disp.plot(ax=ax, cmap="YlOrRd")

            ax.set_title("Confusion Matrix")
            ax.grid(False)
            plt.tight_layout()

            st.pyplot(fig)
            st.metric("Accuracy", f"{st.session_state.values_btn1[1]:.4f}")
            st.metric("F1-Score", f"{st.session_state.values_btn1[2]:.4f}")
            st.metric("Precision", f"{st.session_state.values_btn1[3]:.4f}")
            st.metric("Recall", f"{st.session_state.values_btn1[4]:.4f}")

    with col2:
        st.button(
            "Decision Tree",
            use_container_width=True,
            type="primary" if st.session_state.btn2 is None else "secondary",
            on_click=clicked_btn2,
        )
        if st.session_state.values_btn2 is not None:
            fig, ax = plt.subplots(figsize=(8, 8))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=st.session_state.values_btn2[0], display_labels=labels
            )
            ax.tick_params(axis="both", labelsize=7)
            disp.plot(ax=ax, cmap="YlOrRd")

            ax.set_title("Confusion Matrix")
            ax.grid(False)
            plt.tight_layout()

            st.pyplot(fig)
            st.metric("Accuracy", f"{st.session_state.values_btn2[1]:.4f}")
            st.metric("F1-Score", f"{st.session_state.values_btn2[2]:.4f}")
            st.metric("Precision", f"{st.session_state.values_btn2[3]:.4f}")
            st.metric("Recall", f"{st.session_state.values_btn2[4]:.4f}")

    with col3:
        st.button(
            "Support Vector Machine",
            use_container_width=True,
            type="primary" if st.session_state.btn3 is None else "secondary",
            on_click=clicked_btn3,
        )
        if st.session_state.values_btn3 is not None:
            fig, ax = plt.subplots(figsize=(8, 8))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=st.session_state.values_btn3[0], display_labels=labels
            )
            ax.tick_params(axis="both", labelsize=7)
            disp.plot(ax=ax, cmap="YlOrRd")

            ax.set_title("Confusion Matrix")
            ax.grid(False)
            plt.tight_layout()

            st.pyplot(fig)
            st.metric("Accuracy", f"{st.session_state.values_btn3[1]:.4f}")
            st.metric("F1-Score", f"{st.session_state.values_btn3[2]:.4f}")
            st.metric("Precision", f"{st.session_state.values_btn3[3]:.4f}")
            st.metric("Recall", f"{st.session_state.values_btn3[4]:.4f}")

    # if st.session_state.btn1 == "clicked":
    #     fig, ax = plt.subplots(figsize=(2.8, 2.4))

    #     disp = ConfusionMatrixDisplay(
    #         confusion_matrix=st.session_state.values_btn1[0], display_labels=labels
    #     )
    #     ax.tick_params(axis="both", labelsize=5)
    #     disp.plot(ax=ax, cmap="YlOrRd")

    #     ax.set_title("Confusion Matrix")
    #     ax.grid(False)
    #     plt.tight_layout()

    #     st.pyplot(fig)
    # if st.session_state.btn2 == "clicked":
    #     fig, ax = plt.subplots(figsize=(8, 8))
    #     disp = ConfusionMatrixDisplay(
    #         confusion_matrix=st.session_state.values_btn2[0], display_labels=labels
    #     )
    #     ax.tick_params(axis="both", labelsize=7)
    #     disp.plot(ax=ax, cmap="YlOrRd")

    #     ax.set_title("Confusion Matrix")
    #     ax.grid(False)
    #     plt.tight_layout()

    #     st.pyplot(fig)
    # if st.session_state.btn3 == "clicked":
