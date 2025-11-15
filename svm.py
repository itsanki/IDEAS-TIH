from itertools import combinations
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

print("\n3 Support Vector Classifier")


def linear_kernel(x1, x2):
    return np.dot(x1, x2)


def polynomial_kernel(x1, x2, degree=3, coef0=1):
    return (np.dot(x1, x2) + coef0) ** degree


def rbf_kernel(x1, x2, gamma=0.5):
    diff = x1 - x2
    return np.exp(-gamma * np.dot(diff, diff))


class BinaryKernelSVM:
    def __init__(
        self,
        kernel="linear",
        C=1.0,
        learning_rate=0.001,
        n_iters=500,
        degree=3,
        gamma=0.5,
        coef0=1,
    ):
        self.C = C
        self.lr = learning_rate
        self.n_iters = n_iters
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0

        if kernel == "linear":
            self.kernel = linear_kernel
        elif kernel == "poly":
            self.kernel = lambda x1, x2: polynomial_kernel(
                x1, x2, degree=degree, coef0=coef0
            )
        elif kernel == "rbf":
            self.kernel = lambda x1, x2: rbf_kernel(x1, x2, gamma=gamma)
        else:
            raise ValueError("Unsupported kernel type")

    def fit(self, X, y):
        n_samples = X.shape[0]
        self.X = X
        self.y = np.where(y <= 0, -1, 1)
        self.alpha = np.zeros(n_samples)
        self.b = 0.0

        # Compute full kernel matrix
        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self.kernel(X[i], X[j])

        # Simple gradient-based optimization
        for _ in range(self.n_iters):
            for i in range(n_samples):
                condition = self.y[i] * (np.sum(self.alpha * self.y * K[:, i]) + self.b)
                if condition < 1:
                    self.alpha[i] += self.lr * (1 - condition)
                    self.alpha[i] = min(max(self.alpha[i], 0), self.C)
                else:
                    self.alpha[i] -= self.lr * self.C * self.alpha[i]

        # Support vectors
        self.sv_idx = self.alpha > 1e-5
        self.sv_alpha = self.alpha[self.sv_idx]
        self.sv_X = self.X[self.sv_idx]
        self.sv_y = self.y[self.sv_idx]

    def project(self, X):
        result = np.zeros(len(X))
        for i in range(len(X)):
            total = 0
            for a, sv_y, sv_x in zip(self.sv_alpha, self.sv_y, self.sv_X):
                total += a * sv_y * self.kernel(X[i], sv_x)
            result[i] = total + self.b
        return result

    def predict(self, X):
        return np.sign(self.project(X))


class MultiClassKernelSVM:
    def __init__(
        self,
        kernel="linear",
        C=1.0,
        learning_rate=0.001,
        n_iters=500,
        degree=3,
        gamma=0.5,
        coef0=1,
    ):
        self.kernel = kernel
        self.C = C
        self.lr = learning_rate
        self.n_iters = n_iters
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.models = []
        self.classes_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        pairs = list(combinations(self.classes_, 2))

        for cls1, cls2 in pairs:
            idx = np.where((y == cls1) | (y == cls2))[0]
            X_pair = X[idx]
            y_pair = np.where(y[idx] == cls1, 1, -1)
            model = BinaryKernelSVM(
                kernel=self.kernel,
                C=self.C,
                learning_rate=self.lr,
                n_iters=self.n_iters,
                degree=self.degree,
                gamma=self.gamma,
                coef0=self.coef0,
            )
            # print(f"Training SVM for classes {cls1} vs {cls2}")
            model.fit(X_pair, y_pair)
            self.models.append((cls1, cls2, model))

    def predict(self, X):
        votes = np.zeros((X.shape[0], len(self.classes_)))
        for cls1, cls2, model in self.models:
            preds = model.predict(X)
            for i, p in enumerate(preds):
                if p == 1:
                    votes[i, cls1] += 1
                else:
                    votes[i, cls2] += 1
        return np.argmax(votes, axis=1)


# Train model


def svm(X_train, y_train, X_test, y_test):
    svc_best = MultiClassKernelSVM(kernel="rbf", C=1.0, gamma=0.7, n_iters=800)
    svc_best.fit(X_train, y_train)

    # MODEL EVALUATION & COMPARISON
    print("\nTraining Set Performance:")

    print("-" * 43)

    y_train_pred = svc_best.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    train_f1 = f1_score(y_train, y_train_pred, average="weighted")
    print(f" Accuracy: {train_acc:.4f}  |  F1-Score: {train_f1:.4f}")

    print("-" * 43)

    print("\nTesting Set Performance:")

    print("-" * 43)

    y_svc_pred = svc_best.predict(X_test)
    test_acc = accuracy_score(y_test, y_svc_pred)
    test_f1 = f1_score(y_test, y_svc_pred, average="weighted")
    precision = precision_score(y_test, y_svc_pred, average="weighted")
    recall = recall_score(y_test, y_svc_pred, average="weighted")

    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {test_f1:.4f}")

    print("-" * 43)

    # confusion matrix

    cm = confusion_matrix(y_test, y_svc_pred)
    print(cm)
    return cm, train_acc, train_f1, precision, recall
