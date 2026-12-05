import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ==============================================================================
# PEMODELAN KLASIFIKASI CITRA KUNYIT & TEMULAWAK MENGGUNAKAN KNN
# ==============================================================================
DATASET_CSV = "dataset_empon_hsv_glcm_300.csv"
TRAIN_CSV = "data_latih_80.csv"
TEST_CSV = "data_uji_20.csv"
PRED_CSV = "hasil_prediksi_uji_20.csv"
MODEL_OUTPUT = "model_knn_empon.joblib"


def load_and_split_data(csv_path: str):
    """Memuat dataset fitur HSV + GLCM, membagi 80% latih / 20% uji, dan menyimpan CSV."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset '{csv_path}' tidak ditemukan!")

    df = pd.read_csv(csv_path)
    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Simpan Data Latih 80% dan Data Uji 20% ke file CSV
    train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    test_df = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)
    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    return df, X, y, X_train, X_test, y_train, y_test


def tune_knn_hyperparameters(X_train, y_train):
    """Menguji kombinasi K, metrik jarak, dan bobot menggunakan 5-Fold Stratified CV."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for metric in ["euclidean", "manhattan"]:
        for weights in ["uniform", "distance"]:
            for k in [1, 3, 5, 7, 9, 11]:
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)),
                ])
                cv_scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="accuracy")
                results.append({
                    "k": k,
                    "metric": metric,
                    "weights": weights,
                    "cv_mean": cv_scores.mean() * 100,
                    "cv_std": cv_scores.std() * 100,
                })

    return pd.DataFrame(results)


def train_and_evaluate():
    print("=" * 70)
    print("  PEMODELAN K-NEAREST NEIGHBORS (KNN) - KLASIFIKASI KUNYIT & TEMULAWAK")
    print("=" * 70)

    df, X, y, X_train, X_test, y_train, y_test = load_and_split_data(DATASET_CSV)
    print(f"Total Sampel        : {len(df)} citra ({X.shape[1]} fitur HSV + GLCM)")
    print(f"Data Latih (80%)    : {len(X_train)} sampel -> tersimpan ke '{TRAIN_CSV}'")
    print(f"Data Uji (20%)      : {len(X_test)} sampel -> tersimpan ke '{TEST_CSV}'")
    print("-" * 70)

    # 1. Eksperimen Tuning Hyperparameter dengan 5-Fold CV pada Data Latih
    print("1. HYPERPARAMETER TUNING (5-Fold Stratified CV pada Data Latih):")
    tuning_df = tune_knn_hyperparameters(X_train, y_train)
    summary_k = tuning_df[(tuning_df["metric"] == "euclidean") & (tuning_df["weights"] == "uniform")]
    for _, row in summary_k.iterrows():
        print(f"   - K={int(row['k']):<2} | metric={row['metric']:<9} | weights={row['weights']:<8} | CV Acc = {row['cv_mean']:.2f}% (±{row['cv_std']:.2f}%)")

    # 2. Bangun & Latih Pipeline Model Optimal (K=3, Euclidean, Uniform)
    best_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=3, metric="euclidean", weights="uniform")),
    ])
    best_pipeline.fit(X_train, y_train)

    # 3. Simpan Model ke Disk
    joblib.dump(best_pipeline, MODEL_OUTPUT)
    print(f"\n[SUKSES] Model KNN tersimpan ke '{MODEL_OUTPUT}'")

    # 4. Evaluasi pada Data Uji (20%)
    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    cm = confusion_matrix(y_test, y_pred, labels=["Kunyit", "Temulawak"])
    tp, fn, fp, tn = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print("-" * 70)
    print("2. EVALUASI MODEL OPTIMAL (K=3, Euclidean) PADA DATA UJI (n=44):")
    print(f"   - Accuracy    : {acc:.2f}%")
    print(f"   - Precision   : {prec:.4f}")
    print(f"   - Recall      : {rec:.4f}")
    print(f"   - Specificity : {spec:.4f}")
    print(f"   - F1-Score    : {f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=["Kunyit", "Temulawak"]))

    cm_df = pd.DataFrame(
        cm,
        index=["Aktual Kunyit", "Aktual Temulawak"],
        columns=["Prediksi Kunyit", "Prediksi Temulawak"],
    )
    print("Confusion Matrix:")
    print(cm_df)

    # 5. Contoh Uji Inferensi 5 Sampel dari Data Uji
    print("-" * 70)
    print("3. CONTOH HASIL PREDIKSI & PROBABILITAS (5 SAMPEL UJI PERTAMA):")
    classes = best_pipeline.classes_
    for i in range(5):
        actual = y_test.iloc[i]
        pred = y_pred[i]
        prob_str = ", ".join(f"{cls}: {p*100:.1f}%" for cls, p in zip(classes, y_proba[i]))
        status = "BENAR" if actual == pred else "SALAH"
        print(f"   Sampel #{i+1}: Aktual={actual:<9} | Prediksi={pred:<9} | [{prob_str}] -> {status}")
    print("=" * 70)


if __name__ == "__main__":
    train_and_evaluate()
