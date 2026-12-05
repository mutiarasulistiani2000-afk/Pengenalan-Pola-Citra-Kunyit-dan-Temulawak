import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, LeaveOneOut, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance

DATASET_CSV = "dataset_empon_hsv_glcm_300.csv"
MODEL_PATH = "model_knn_empon.joblib"


def main():
    df = pd.read_csv(DATASET_CSV)
    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("=" * 72)
    print("  ANALISIS LANJUTAN PEMODELAN KNN (VALIDASI KETAT & IMPORTANCE FITUR)")
    print("=" * 72)

    # 1. Perbandingan Metrik Jarak & Bobot pada 10-Fold Stratified CV
    print("1. PERBANDINGAN METRIK JARAK & BOBOT (10-Fold Stratified CV, N=218):")
    skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    for metric in ["euclidean", "manhattan", "chebyshev"]:
        for weights in ["uniform", "distance"]:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=3, metric=metric, weights=weights)),
            ])
            scores = cross_val_score(pipe, X, y, cv=skf10, scoring="accuracy")
            print(f"   - K=3 | metric={metric:<10} | weights={weights:<8} | 10-Fold Acc = {scores.mean()*100:.2f}% (±{scores.std()*100:.2f}%)")

    # 2. Leave-One-Out Cross Validation (LOOCV - 218 iterasi)
    print("\n2. LEAVE-ONE-OUT CROSS VALIDATION (LOOCV, 218 Folds):")
    pipe_opt = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=3, metric="euclidean", weights="uniform")),
    ])
    loocv_scores = cross_val_score(pipe_opt, X, y, cv=LeaveOneOut(), scoring="accuracy")
    print(f"   - LOOCV Accuracy : {loocv_scores.mean()*100:.2f}% ({int(loocv_scores.sum())}/{len(y)} sampel tepat)")

    # 3. Permutation Feature Importance pada Data Uji
    print("\n3. PERMUTATION FEATURE IMPORTANCE (Peringkat Pengaruh 12 Fitur):")
    model = joblib.load(MODEL_PATH)
    perm = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=42)
    imp_df = pd.DataFrame({
        "fitur": X.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values(by="importance_mean", ascending=False)

    for idx, row in imp_df.iterrows():
        print(f"   - {row['fitur']:<20} : {row['importance_mean']:.4f} (±{row['importance_std']:.4f})")
    print("=" * 72)


if __name__ == "__main__":
    main()
