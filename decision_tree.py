# Model 2: Decision Tree
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def decision_tree(cv, X_train, y_train, X_test, y_test):
    print("\n2  Decision Tree Classifier")
    dt_params = {
        "max_depth": [3, 5, 7, 9, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "criterion": ["gini", "entropy"],
    }
    dt_grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        dt_params,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    dt_grid.fit(X_train, y_train)
    dt_best = dt_grid.best_estimator_
    # print(f"  Best parameters: {dt_grid.best_params_}")
    print(f"  Best CV Score: {dt_grid.best_score_:.4f}")

    # MODEL EVALUATION & COMPARISON
    print("\nTraining Set Performance:")

    print("-" * 43)

    y_train_pred = dt_best.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    train_f1 = f1_score(y_train, y_train_pred, average="weighted")
    print(f" Accuracy: {train_acc:.4f}  |  F1-Score: {train_f1:.4f}")

    print("-" * 43)

    print("\nTesting Set Performance:")

    print("-" * 43)

    y_dt_pred = dt_best.predict(X_test)
    test_acc = accuracy_score(y_test, y_dt_pred)
    test_f1 = f1_score(y_test, y_dt_pred, average="weighted")
    precision = precision_score(y_test, y_dt_pred, average="weighted")
    recall = recall_score(y_test, y_dt_pred, average="weighted")

    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {test_f1:.4f}")

    print("-" * 43)

    # confusion matrix

    cm = confusion_matrix(y_test, y_dt_pred)

    return cm, train_acc, train_f1, precision, recall
