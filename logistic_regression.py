from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def logistic_regression(cv, X_train, y_train, X_test, y_test):
    print("\n 1 Logistic Regression")

    lr_params = {
        "C": [0.001, 0.01, 0.1, 1, 10],
        "penalty": ["l2"],
        "solver": ["lbfgs", "liblinear"],
    }
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42),
        lr_params,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_best = lr_grid.best_estimator_
    # print(f"  Best parameters: {lr_grid.best_params_}")
    print(f"  Best CV Score: {lr_grid.best_score_:.4f}")

    # MODEL EVALUATION & COMPARISON
    print("\nTraining Set Performance:")

    print("-" * 43)

    y_train_pred = lr_best.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    train_f1 = f1_score(y_train, y_train_pred, average="weighted")
    print(f" Accuracy: {train_acc:.4f}  |  F1-Score: {train_f1:.4f}")

    print("-" * 43)

    print("\nTesting Set Performance:")

    print("-" * 43)

    y_lr_pred = lr_best.predict(X_test)
    test_acc = accuracy_score(y_test, y_lr_pred)
    test_f1 = f1_score(y_test, y_lr_pred, average="weighted")
    precision = precision_score(y_test, y_lr_pred, average="weighted")
    recall = recall_score(y_test, y_lr_pred, average="weighted")

    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {test_f1:.4f}")

    print("-" * 43)

    # confusion matrix
    cm = confusion_matrix(y_test, y_lr_pred)
    return cm, train_acc, train_f1, precision, recall
