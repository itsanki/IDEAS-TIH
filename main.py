import streamlit as st
import os, time
import pandas as pd




#the title
st.title("**Iris** *Classification* :tulip:")


#rerun function
with st.spinner("Loading..."):
    time.sleep(2)
st.success("Done!")


#adding sidebar and multipage options
with st.sidebar:
    st.header("Contents")

with st.sidebar:

    def EDA():
        st.write(st.session_state)

    def MODEL():
        st.write(st.session_state)

    pg = st.navigation([EDA, MODEL])
    


#adding image
st.image(os.path.join(os.getcwd(), "static", "Image.jpg"))


#data preview
st.write("**Data Preview** :")
df = pd.read_csv("Iris.csv")
st.dataframe(df)



st.title(":point_down: Select Species")
#select any one
#option = st.selectbox(
#    "Select Species",
#    ["Iris-setosa", "Iris-virginica", "Iris-versicolor"],
#)
#st.write(option)

# Widgets shared by all the pages
#st.sidebar.selectbox("Foo", ["A", "B", "C"], key="foo")
#st.sidebar.checkbox("Bar", key="bar")


with st.form(":point_down: Select Species"):
    st.selectbox(
        "Select Species",
        ["Iris-setosa", "Iris-virginica", "Iris-versicolor"],
    )
    st.form_submit_button("Submit", type="primary")


@st.cache_data
def run_model(inputs):
    return model(inputs)

@st.cache_resource
def load_model():
    model = torchvision.models.resnet50(weights=ResNet50_Weights.DEFAULT)
    model.eval()
    return model

model = load_model()