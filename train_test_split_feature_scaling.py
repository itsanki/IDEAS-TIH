from train_test_split import train_test_split
from feature_scaling import feature_scaling


def train_test_split_n_feature_scaling(iris_data):
    X, iris, y = train_test_split(iris_data=iris_data)
    cv, X_train, y_train, X_test, y_test = feature_scaling(X, iris, y)
    return cv, X_train, y_train, X_test, y_test
