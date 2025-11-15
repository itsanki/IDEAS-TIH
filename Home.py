import streamlit as st
import kagglehub
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
 
 
st.set_page_config(
    page_title="Ideas TIH",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.logo(image="public/IDEAS-TIH, ISI, Kolkata.png", size="large")
 
 
st.title("Iris Dataset")
st.markdown(
    "Iris is a very popular dataset which is used to classity Iris plants into 3 species. It Includes three iris species with 50 samples each as well as some properties about each flower, Dataset has been downioaded from Kaggle: [Link](https://www.kaggle.com/datasets/uciml/iris)"
)
st.header("Dataset")
st.subheader("Columns")
st.markdown(
    "It has 6 columns: ID, sepal length, sepal width, petal length, petal width, and species. All the measurements are given in centimetres (cm). There are no null values in any column. There are no ouffiers for petal length, petal width, and sepel length. There seems to exist 4 outliers for sepal width."
)
st.subheader("Data Preview")
 
if "iris_dataset" not in st.session_state:
    st.session_state.iris_dataset = None
 
 
@st.cache_resource
def load_iris_dataset():
    dataset_path = kagglehub.dataset_download("uciml/iris")
    csv_path = os.path.join(dataset_path, "Iris.csv")
    df_raw = pd.read_csv(csv_path)
 
    return df_raw
 
 
iris_dataset = load_iris_dataset()
st.session_state.iris_dataset = iris_dataset
 
if "iris_dataset" in st.session_state:
    st.dataframe(iris_dataset.head(), width="stretch", hide_index=True)
 
    st.subheader("Data Description")
 
    st.dataframe(iris_dataset.drop(["Id"], axis=1).describe(), width="stretch")
 
    st.subheader("Details of Species")
 
    species_options = iris_dataset["Species"].unique().tolist()
    details_select = st.selectbox("Select Species", species_options)
    st.dataframe(
        iris_dataset[iris_dataset["Species"] == details_select].drop(
            ["Species"], axis=1
        ),
        width="stretch",
        hide_index=True,
    )
 

    filtered_df = iris_dataset.drop(["Id"], axis=1)
    
    # fig, axes = plt.subplots(2, 2, figsize=(15, 10))
 
    # sns.violinplot(x="Species", y="PetalLengthCm", data=filtered_df, ax=axes[0, 0])
    # axes[0, 0].set_title("Petal Length")
 
    # sns.violinplot(x="Species", y="PetalWidthCm", data=filtered_df, ax=axes[0, 1])
    # axes[0, 1].set_title("Petal Width")
 
    # sns.violinplot(x="Species", y="SepalLengthCm", data=filtered_df, ax=axes[1, 0])
    # axes[1, 0].set_title("Sepal Length")
 
    # sns.violinplot(x="Species", y="SepalWidthCm", data=filtered_df, ax=axes[1, 1])
    # axes[1, 1].set_title("Sepal Width")
 
    # plt.tight_layout()
    # st.pyplot(fig)

    filtered_df.hist(figsize=(10,8), edgecolor='black')
    plt.suptitle("Distribution of Features by Histograms", fontsize=14)
    plt.show()
    st.pyplot(plt)

     
    st.subheader("Pearson Correlation Matrix")
    # filtered_df = iris_dataset.drop(["Id"], axis=1)
    plt.figure(figsize=(10, 10))
    corr = filtered_df.iloc[:, :4].corr()
    sns.heatmap(corr, annot=True, cmap="viridis", fmt=".2f")
    plt.title("Correlation Matrix of Features")
 
    st.pyplot(plt)