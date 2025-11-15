from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold


def feature_scaling(X, iris, y):
    scaler = StandardScaler()

    # Feature scaling
    scaler_standard = StandardScaler()
    scaler_robust = RobustScaler()

    X_scaled_standard = scaler_standard.fit_transform(X)
    X_scaled_robust = scaler_robust.fit_transform(X)

    print("Features scaled using StandardScaler")
    print(f"   Feature means: {X_scaled_standard.mean(axis=0).round(3)}")
    print(f"   Feature stds: {X_scaled_standard.std(axis=0).round(3)}\n")

    # Stratified train-test split (maintains class distribution)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled_standard, y, shuffle=True, test_size=0.3, random_state=42, stratify=y
    )

    print("Train-Test Split (Stratified):")
    print(
        f"   Training set: {X_train.shape[0]} samples ({X_train.shape[0] / len(X) * 100:.1f}%)"
    )
    print(
        f"  Testing set: {X_test.shape[0]} samples ({X_test.shape[0] / len(X) * 100:.1f}%)\n"
    )

    print("Training set class distribution:")
    for i, species in enumerate(iris.target_names):
        count = (y_train == i).sum()
        print(f"   {species}: {count} ({count / len(y_train) * 100:.1f}%)")

    print("\nTesting set class distribution:")
    for i, species in enumerate(iris.target_names):
        count = (y_test == i).sum()
        print(f"   {species}: {count} ({count / len(y_test) * 100:.1f}%)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    return cv, X_train, y_train, X_test, y_test
