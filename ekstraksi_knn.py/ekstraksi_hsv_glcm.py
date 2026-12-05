import os
import cv2
import numpy as np #hitungan array, mean , std
import pandas as pd #menyimpan csv
from PIL import Image
import pillow_heif #membaca file.heic
from skimage.feature import graycomatrix, graycoprops
import joblib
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

# Daftarkan plugin HEIF agar Pillow bisa membaca file .heic
try:
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# Konfigurasi Direktori dan Ukuran Target (Disesuaikan dengan folder Kunyit & Temulawak)
CATEGORIES = ['Kunyit', 'Temulawak']
DATA_DIR = '.'                              # Folder utama tempat folder Kunyit & Temulawak berada
TARGET_DIR = "Dataset_Empon_300"            # Folder penyimpanan hasil konversi & resize fisik 300x300
NPZ_FILE = "dataset_empon_hsv_glcm_300.npz"
CSV_FILE = "dataset_empon_hsv_glcm_300.csv"
IMG_SIZE = (300, 300)                       # Ukuran fisik foto target 300x300 piksel
FORCE_REPROCESS = True                      # Set True agar proses konversi dan ekstraksi fitur TIDAK diskip

def convert_and_resize_images(categories, data_dir, target_dir, size, force=False):
    """
    Fungsi membaca dari folder Kunyit & Temulawak, mengubah .heic ke .jpg,
    meresize fisiknya menjadi 300x300, dan menyimpannya rapi ke folder target.
    """
    print("=" * 60)
    print("  KONVERSI .HEIC KE .JPG & RESIZE RESOLUSI MENJADI 300x300")
    print("=" * 60)
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    for category in categories:
        src_path = os.path.join(data_dir, category)
        tgt_path = os.path.join(target_dir, category)
        
        if not os.path.exists(src_path):
            print(f"[PERINGATAN] Folder sumber '{category}' tidak ditemukan.")
            continue
            
        if not os.path.exists(tgt_path):
            os.makedirs(tgt_path)
            
        count_converted = 0
        count_resized = 0
        
        for img_name in os.listdir(src_path):
            if img_name.startswith('.'):
                continue
                
            src_img_path = os.path.join(src_path, img_name)
            
            # Tentukan nama file tujuan (pastikan ekstensi menjadi .jpg jika heic)
            if img_name.lower().endswith('.heic'):
                new_name = os.path.splitext(img_name)[0] + '.jpg'
            else:
                new_name = img_name
                
            tgt_img_path = os.path.join(tgt_path, new_name)
            
            # Proses jika mode force aktif atau file target belum ada di folder tujuan
            if force or not os.path.exists(tgt_img_path):
                try:
                    img = Image.open(src_img_path).convert('RGB')
                    img = img.resize(size, Image.Resampling.LANCZOS)
                    img.save(tgt_img_path, 'JPEG', quality=90)
                    
                    if img_name.lower().endswith('.heic'):
                        count_converted += 1
                        print(f"  [HEIC->JPG & RESIZE] {img_name} -> {new_name}")
                    else:
                        count_resized += 1
                        print(f"  [RESIZE] {img_name} -> 300x300")
                except Exception as e:
                    print(f"  [GAGAL] Memproses {img_name}: {e}")
                    
        print(f"[INFO] Kategori '{category}': {count_converted} file HEIC dikonversi & {count_resized} file lainnya di-resize.\n")

def extract_hsv_color_features(img_cv):
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    features = [
        np.mean(h), np.std(h),
        np.mean(s), np.std(s),
        np.mean(v), np.std(v)
    ]
    return np.array(features)

def extract_glcm_texture_features(img_cv):
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    gray_scaled = (gray / 8).astype(np.uint8)
    glcm = graycomatrix(gray_scaled, distances=[1], angles=[0], levels=32, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    asm = graycoprops(glcm, 'ASM')[0, 0]
    
    features = np.array([contrast, dissimilarity, homogeneity, energy, correlation, asm])
    return features

def build_and_save_datasets(base_dir):
    X = []
    y = []
    
    classes = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and not d.startswith('.')]
    
    for label in classes:
        class_path = os.path.join(base_dir, label)
        print(f"Mengekstrak fitur kelas: {label}...")
        
        for img_name in os.listdir(class_path):
            if img_name.startswith('.'):
                continue
                
            img_path = os.path.join(class_path, img_name)
            try:
                pil_img = Image.open(img_path).convert("RGB")
                img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                
                hsv_features = extract_hsv_color_features(img_cv)
                glcm_features = extract_glcm_texture_features(img_cv)
                combined_features = np.hstack((hsv_features, glcm_features))
                
                X.append(combined_features)
                y.append(label)
            except Exception as e:
                print(f"Gagal memuat {img_path}: {e}")
                
    X = np.array(X)
    y = np.array(y)
    
    np.savez(NPZ_FILE, X=X, y=y)
    
    hsv_cols = ["hue_mean", "hue_std", "sat_mean", "sat_std", "val_mean", "val_std"]
    glcm_cols = ["glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "glcm_asm"]
    df = pd.DataFrame(X, columns=hsv_cols + glcm_cols)
    df['label'] = y
    try:
        df.to_csv(CSV_FILE, index=False)
        print(f"[SUKSES] Dataset fitur berhasil disimpan ke '{CSV_FILE}'")
    except PermissionError:
        alt_csv = "dataset_empon_hsv_glcm_300_baru.csv"
        df.to_csv(alt_csv, index=False)
        print(f"[PERINGATAN] File '{CSV_FILE}' sedang dibuka di Excel/program lain!")
        print(f"            Hasil otomatis dialihkan dan disimpan ke: '{alt_csv}'")
        print(f"            (Tutup file '{CSV_FILE}' di Excel jika ingin menimpa file aslinya)")
        
    return df, X, y

if __name__ == "__main__":
    # 1. Konversi file .heic dari folder Kunyit & Temulawak dan resize fisik ke folder Dataset_Empon_300 (300x300)
    convert_and_resize_images(CATEGORIES, DATA_DIR, TARGET_DIR, IMG_SIZE, force=FORCE_REPROCESS)
    
    # 2. Muat atau ekstrak fitur dari folder hasil pemrosesan
    if not FORCE_REPROCESS and os.path.exists(NPZ_FILE):
        print(f"\nMenemukan file '{NPZ_FILE}', memuat data fitur...")
        data = np.load(NPZ_FILE)
        X, y = data["X"], data["y"]
        
        hsv_cols = ["hue_mean", "hue_std", "sat_mean", "sat_std", "val_mean", "val_std"]
        glcm_cols = ["glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "glcm_asm"]
        df = pd.DataFrame(X, columns=hsv_cols + glcm_cols)
        df['label'] = y
    else:
        print("\nMembuat dataset fitur baru...")
        df, X, y = build_and_save_datasets(TARGET_DIR)
        
    if len(X) > 0:
        print("\n" + "="*40)
        print("PROSES EKSTRAKSI SELESAI!")
        print("="*40)
        print(f"Jumlah total data: {len(X)}")
        print(f"Jumlah data per kelas:\n{df['label'].value_counts()}")
        print("="*40)
        
        print(f"File fitur tersimpan di:\n  - {NPZ_FILE}\n  - {CSV_FILE}")
        print("="*40)

        # 3. Pembagian Data Latih 80% & Data Uji 20% (Stratified Split)
        X_df = df.drop(columns=['label'])
        y_s = df['label']
        X_train, X_test, y_train, y_test = train_test_split(
            X_df, y_s, test_size=0.20, random_state=42, stratify=y_s
        )
        train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
        test_df = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)
        train_df.to_csv("data_latih_80.csv", index=False)
        test_df.to_csv("data_uji_20.csv", index=False)
        print(f"[SUKSES] Data Latih 80% ({len(train_df)} sampel) disimpan ke 'data_latih_80.csv'")
        print(f"[SUKSES] Data Uji 20%   ({len(test_df)} sampel) disimpan ke 'data_uji_20.csv'")
        print("="*40)

        # 4. Pemodelan & Evaluasi K-Nearest Neighbors (KNN)
        print("\n" + "="*40)
        print("PEMODELAN K-NEAREST NEIGHBORS (KNN)")
        print("="*40)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for k in [1, 3, 5, 7]:
            pipe_cv = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="uniform")),
            ])
            cv_scores = cross_val_score(pipe_cv, X_train, y_train, cv=skf, scoring="accuracy")
            print(f"[5-Fold CV | K={k}] Akurasi Latih: {cv_scores.mean()*100:.2f}% (±{cv_scores.std()*100:.2f}%)")

        # Latih model optimal (K=3) & simpan ke disk
        knn_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=3, metric="euclidean", weights="uniform")),
        ])
        knn_pipeline.fit(X_train, y_train)
        joblib.dump(knn_pipeline, "model_knn_empon.joblib")
        print("\n[SUKSES] Model KNN optimal (K=3) disimpan ke 'model_knn_empon.joblib'")

        # Evaluasi pada Data Uji 20%
        y_pred = knn_pipeline.predict(X_test)
        y_proba = knn_pipeline.predict_proba(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=["Kunyit", "Temulawak"])
        tp, fn, fp, tn = cm.ravel()
        acc = accuracy_score(y_test, y_pred) * 100
        prec = precision_score(y_test, y_pred, pos_label="Kunyit")
        rec = recall_score(y_test, y_pred, pos_label="Kunyit")
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = f1_score(y_test, y_pred, pos_label="Kunyit")

        print(f"\nRingkasan Metrik Evaluasi Data Uji (20%, n={len(X_test)}):")
        print(f"  - Accuracy     : {acc:.2f}%")
        print(f"  - Precision    : {prec:.4f}")
        print(f"  - Recall       : {rec:.4f}")
        print(f"  - Specificity  : {spec:.4f}")
        print(f"  - F1-Score     : {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Kunyit", "Temulawak"]))
        print("Confusion Matrix:")
        print(pd.DataFrame(
            cm,
            index=["Aktual Kunyit", "Aktual Temulawak"],
            columns=["Prediksi Kunyit", "Prediksi Temulawak"],
        ))

        # Simpan hasil prediksi data uji ke CSV
        pred_df = test_df.copy()
        pred_df["prediksi_knn"] = y_pred
        pred_df["prob_kunyit"] = y_proba[:, list(knn_pipeline.classes_).index("Kunyit")]
        pred_df["prob_temulawak"] = y_proba[:, list(knn_pipeline.classes_).index("Temulawak")]
        pred_df["status"] = np.where(pred_df["label"] == pred_df["prediksi_knn"], "BENAR", "SALAH")
        pred_df.to_csv("hasil_prediksi_uji_20.csv", index=False)
        print("[SUKSES] Hasil prediksi data uji disimpan ke 'hasil_prediksi_uji_20.csv'")
        print("="*40)
    else:
        print("Dataset kosong atau tidak ditemukan.")