import os
import sys
import joblib
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

MODEL_PATH = "model_knn_empon.joblib"
IMG_SIZE = (300, 300)
FEATURE_COLS = [
    "hue_mean", "hue_std", "sat_mean", "sat_std", "val_mean", "val_std",
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
    "glcm_energy", "glcm_correlation", "glcm_asm",
]


def extract_features_from_image(image_path: str) -> pd.DataFrame:
    """Pra-pemrosesan citra (300x300) dan ekstraksi 12 fitur HSV + GLCM."""
    pil_img = Image.open(image_path).convert("RGB")
    pil_img = pil_img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 1. Fitur Warna HSV
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    hsv_features = [
        np.mean(h), np.std(h),
        np.mean(s), np.std(s),
        np.mean(v), np.std(v),
    ]

    # 2. Fitur Tekstur GLCM (32 level keabuan, d=1, angle=0)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    gray_scaled = (gray / 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_scaled, distances=[1], angles=[0], levels=32, symmetric=True, normed=True
    )
    glcm_features = [
        graycoprops(glcm, "contrast")[0, 0],
        graycoprops(glcm, "dissimilarity")[0, 0],
        graycoprops(glcm, "homogeneity")[0, 0],
        graycoprops(glcm, "energy")[0, 0],
        graycoprops(glcm, "correlation")[0, 0],
        graycoprops(glcm, "ASM")[0, 0],
    ]

    return pd.DataFrame([hsv_features + glcm_features], columns=FEATURE_COLS)


def predict_single_image(model, image_path: str):
    """Memprediksi kelas citra tunggal beserta probabilitas dan jarak 3 tetangga terdekat."""
    X_new = extract_features_from_image(image_path)
    pred = model.predict(X_new)[0]
    proba = model.predict_proba(X_new)[0]

    # Hitung jarak ke 3 tetangga terdekat di ruang fitur ternormalisasi
    X_scaled = model.named_steps["scaler"].transform(X_new)
    distances, indices = model.named_steps["knn"].kneighbors(X_scaled, n_neighbors=3)

    classes = model.classes_
    prob_str = ", ".join(f"{cls}: {p*100:.1f}%" for cls, p in zip(classes, proba))
    dist_str = ", ".join(f"{d:.4f}" for d in distances[0])

    print(f"File       : {image_path}")
    print(f"Prediksi   : {pred} ({prob_str})")
    print(f"Jarak K=3  : [{dist_str}]")
    print("-" * 65)
    return pred


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model '{MODEL_PATH}' belum ada. Jalankan 'python pemodelan_knn.py' terlebih dahulu."
        )

    model = joblib.load(MODEL_PATH)
    print("=" * 65)
    print("  UJI PREDIKSI CITRA BARU MENGGUNAKAN MODEL KNN TERSIMPAN")
    print("=" * 65)

    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            predict_single_image(model, path)
    else:
        # Uji otomatis pada 2 sampel Kunyit dan 2 sampel Temulawak
        samples = [
            os.path.join("Dataset_Empon_300", "Kunyit", "20261010_165747.jpg"),
            os.path.join("Dataset_Empon_300", "Kunyit", "20261010_165748.jpg"),
            os.path.join("Dataset_Empon_300", "Temulawak", "20261010_164827.jpg"),
            os.path.join("Dataset_Empon_300", "Temulawak", "20261010_164828.jpg"),
        ]
        for s in samples:
            if os.path.exists(s):
                predict_single_image(model, s)


if __name__ == "__main__":
    main()
