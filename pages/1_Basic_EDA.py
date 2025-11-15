import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
 
st.set_page_config(
    page_title="Basic EDA",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
sns.set_style("whitegrid")
sns.set_palette("deep6")
 
st.logo(image="public/IDEAS-TIH, ISI, Kolkata.png", size="large")
 
st.title("Iris Dataset: Visulization")
st.header("Plot data as per Species")
 
if "iris_dataset" not in st.session_state:
    st.warning("Go to Home, To load the Dataset from kaggle.")
else:
    iris_dataset = st.session_state.iris_dataset
    with st.form("EDA Form"):
        species_options = iris_dataset["Species"].unique().tolist()
        species_select = st.selectbox("Select Species", species_options, index=0)
 
        columns = iris_dataset.columns.drop(["Id", "Species"]).tolist()
        x_axis_select = st.selectbox("Select X-axis column", columns)
        y_axis_select = st.selectbox("Select Y-axis column", columns)
 
        generate_plot = st.form_submit_button("Generate Plot")
        if generate_plot:
            filtered_df = iris_dataset[
                iris_dataset["Species"] == species_select
            ].sort_values(by=[x_axis_select, y_axis_select])
 
            st.subheader("Pairplot")
 
            # pairplot_fig = sns.pairplot(filtered_df.drop(["Id"], axis=1))
            # st.pyplot(pairplot_fig.figure)
 
            pairplot_fig = sns.pairplot(
                iris_dataset.drop(["Id"], axis=1), hue="Species"
            )
            plt.suptitle("Pairwise Relationships Between All Features", y=1.02)
 
            st.pyplot(pairplot_fig.figure)
 
            st.subheader("Heatmap")
 
            heatmap_data = filtered_df.set_index("Id")[
                ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
            ].sort_index()
            fig, ax = plt.subplots(figsize=(10, 15))
            sns.heatmap(heatmap_data, cmap="YlOrRd", annot=False, ax=ax)
            ax.set_title(f"Heatmap of Features for {species_select}")
 
            ax.set_ylabel("Sample Id")
            st.pyplot(fig)
 