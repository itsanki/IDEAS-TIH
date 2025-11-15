import numpy as np
import pandas as pd


def train_test_split(iris_data):
    X = iris_data[
        ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    ].values
    y_species = iris_data["Species"].values

    species_map = {"Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}
    y = np.array([species_map[s] for s in y_species])

    class IrisData:
        data = X
        target = y
        target_names = np.array(["setosa", "versicolor", "virginica"])
        feature_names = [
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ]

    iris = IrisData()

    df = pd.DataFrame(X, columns=iris.feature_names)
    df["species"] = iris.target_names[y]
    df["species_code"] = y

    print("Dataset loaded successfully!")
    print(f"  • Total samples: {len(df)}")
    print(f"  • Total features: {X.shape[1]}")
    print(f"  • Target classes: {len(iris.target_names)}")
    print(f"  • Classes: {', '.join(iris.target_names)}\n")

    return X, iris, y
