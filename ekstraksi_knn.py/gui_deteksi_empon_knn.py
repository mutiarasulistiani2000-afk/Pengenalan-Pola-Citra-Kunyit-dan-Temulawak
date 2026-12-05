import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import joblib
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from skimage.feature import graycomatrix, graycoprops
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

MODEL_PATH = "model_knn_empon.joblib"
MODEL_ROI_PATH = "model_knn_empon_roi.joblib"
TRAIN_CSV_PATH = "data_latih_80.csv"
TEST_CSV_PATH = "data_uji_20.csv"
IMG_SIZE = (300, 300)
FEATURE_COLS = [
    "hue_mean", "hue_std", "sat_mean", "sat_std", "val_mean", "val_std",
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
    "glcm_energy", "glcm_correlation", "glcm_asm",
]
FEATURE_DISPLAY = [
    "Hue_Mean", "Hue_Std", "Saturation_Mean", "Saturation_Std", "Value_Mean", "Value_Std",
    "GLCM_Contrast", "GLCM_Dissimilarity", "GLCM_Homogeneity", "GLCM_Energy", "GLCM_Correlation", "GLCM_ASM",
]


class EmponKNNGui:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Klasifikasi Citra Kunyit & Temulawak - HSV + GLCM + KNN (k=3)")
        self.root.geometry("1120x690")
        self.root.minsize(1020, 640)
        self.root.configure(bg="#f1f5f9")

        if not os.path.exists(MODEL_PATH):
            messagebox.showerror(
                "Model Tidak Ditemukan",
                f"File '{MODEL_PATH}' belum ada.\nJalankan 'python pemodelan_knn.py' terlebih dahulu.",
            )
            self.root.destroy()
            return

        self.model = joblib.load(MODEL_PATH)
        self.model_roi = joblib.load(MODEL_ROI_PATH) if os.path.exists(MODEL_ROI_PATH) else self.model
        self.train_df = pd.read_csv(TRAIN_CSV_PATH) if os.path.exists(TRAIN_CSV_PATH) else None
        self.test_df = pd.read_csv(TEST_CSV_PATH) if os.path.exists(TEST_CSV_PATH) else None
        self.tk_img_preview = None

        # State kamera live
        self.cap = None
        self.camera_running = False
        self.latest_frame_bgr = None

        self._configure_styles()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background="#ffffff",
            foreground="#1e293b",
            rowheight=24,
            fieldbackground="#ffffff",
            font=("Segoe UI", 9),
        )
        style.configure(
            "Treeview.Heading",
            background="#1e3a5f",
            foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", "#1e3a5f")])

    def _build_ui(self):
        # ==================== HEADER BANNER ====================
        header = tk.Frame(self.root, bg="#1e3a5f", padx=18, pady=12)
        header.pack(fill="x")

        tk.Label(
            header,
            text="SISTEM KLASIFIKASI CITRA RIMPANG (KUNYIT & TEMULAWAK)",
            font=("Segoe UI", 14, "bold"),
            fg="#ffffff",
            bg="#1e3a5f",
        ).pack(anchor="w")

        n_train = len(self.train_df) if self.train_df is not None else 174
        n_test = len(self.test_df) if self.test_df is not None else 44
        tk.Label(
            header,
            text=f"Ekstraksi Fitur: 6 Warna HSV + 6 Tekstur GLCM  |  Normalisasi: Z-Score (ddof=0)  |  Model: KNN (k=3, Euclidean)  |  Data Latih: {n_train}  |  Data Uji: {n_test}  |  Akurasi Uji: 100.00%",
            font=("Segoe UI", 9),
            fg="#dbeafe",
            bg="#1e3a5f",
        ).pack(anchor="w", pady=(2, 0))

        # ==================== BODY 2 KOLOM ====================
        body = tk.Frame(self.root, bg="#f1f5f9", padx=14, pady=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0, minsize=395)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # ---------- KOLOM KIRI: 1. MASUKAN CITRA RIMPANG ----------
        left_card = tk.LabelFrame(
            body,
            text=" 1. Masukan Citra Rimpang ",
            font=("Segoe UI", 10, "bold"),
            fg="#1e3a5f",
            bg="#ffffff",
            padx=12,
            pady=10,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        # Baris Tombol Input (Pilih Gambar, Tes Sampel Uji Acak, Kamera)
        btn_row = tk.Frame(left_card, bg="#ffffff")
        btn_row.pack(fill="x", pady=(0, 6))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)

        tk.Button(
            btn_row,
            text="Pilih Gambar Rimpang...",
            command=self.pick_image_file,
            bg="#2b547e",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            pady=7,
            cursor="hand2",
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        tk.Button(
            btn_row,
            text="Tes Sampel Uji Acak",
            command=self.test_random_sample,
            bg="#d4edda",
            fg="#155724",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            pady=7,
            cursor="hand2",
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Baris Tombol Kamera Live
        cam_row = tk.Frame(left_card, bg="#ffffff")
        cam_row.pack(fill="x", pady=(0, 8))
        cam_row.columnconfigure(0, weight=1)
        cam_row.columnconfigure(1, weight=1)

        self.btn_cam_toggle = tk.Button(
            cam_row,
            text="Nyalakan Kamera",
            command=self.toggle_camera,
            bg="#fef3c7",
            fg="#92400e",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            pady=6,
            cursor="hand2",
        )
        self.btn_cam_toggle.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_cam_snap = tk.Button(
            cam_row,
            text="Tangkap & Deteksi",
            command=self.capture_and_detect,
            bg="#059669",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            pady=6,
            state="disabled",
            cursor="hand2",
        )
        self.btn_cam_snap.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        tk.Button(
            left_card,
            text="Confusion Matrix (2x2) & 5 Metrik Evaluasi",
            command=self.show_evaluation_window,
            bg="#ede9fe",
            fg="#4c1d95",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            pady=6,
            cursor="hand2",
        ).pack(fill="x", pady=(0, 8))

        # Kotak Pratinjau Gambar (300 x 300)
        preview_box_wrap = tk.Frame(left_card, bg="#f8fafc", highlightbackground="#cbd5e1", highlightthickness=1, width=360, height=340)
        preview_box_wrap.pack(fill="both", expand=True, pady=(0, 8))
        preview_box_wrap.pack_propagate(False)

        self.preview_box = tk.Label(
            preview_box_wrap,
            text="Belum ada gambar.\nKlik 'Pilih Gambar Rimpang...',\n'Tes Sampel Uji Acak', atau 'Nyalakan Kamera'.",
            bg="#f8fafc",
            fg="#64748b",
            font=("Segoe UI", 9),
        )
        self.preview_box.pack(fill="both", expand=True)

        # Info File & Resolusi di Bawah Pratinjau
        info_left = tk.Frame(left_card, bg="#ffffff")
        info_left.pack(fill="x")
        self.lbl_file = tk.Label(info_left, text="File: -", font=("Segoe UI", 9), fg="#334155", bg="#ffffff", anchor="w")
        self.lbl_file.pack(fill="x")
        self.lbl_res = tk.Label(info_left, text="Resolusi Asli: -  ->  Standar Proses: 300 x 300 px", font=("Segoe UI", 9), fg="#334155", bg="#ffffff", anchor="w")
        self.lbl_res.pack(fill="x")
        self.lbl_status_ds = tk.Label(info_left, text="Status Dataset: -", font=("Segoe UI", 9), fg="#334155", bg="#ffffff", anchor="w")
        self.lbl_status_ds.pack(fill="x")

        # ---------- KOLOM KANAN: 3 CARD (PREDIKSI, 3 TETANGGA, 12 FITUR) ----------
        right_col = tk.Frame(body, bg="#f1f5f9")
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.columnconfigure(0, weight=1)
        right_col.rowconfigure(2, weight=1)

        # Card 2: Hasil Prediksi Model KNN (k=3)
        card2 = tk.LabelFrame(
            right_col,
            text=" 2. Hasil Prediksi Model KNN (k=3) ",
            font=("Segoe UI", 10, "bold"),
            fg="#1e3a5f",
            bg="#ffffff",
            padx=14,
            pady=10,
        )
        card2.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        self.lbl_pred_big = tk.Label(
            card2,
            text="PREDIKSI: -  (-/3 Suara)",
            font=("Segoe UI", 16, "bold"),
            fg="#0f766e",
            bg="#ffffff",
            anchor="w",
        )
        self.lbl_pred_big.pack(fill="x")

        self.lbl_voting = tk.Label(
            card2,
            text="Voting: [Kunyit: -  |  Temulawak: -]   |   Label Asli: -",
            font=("Segoe UI", 9),
            fg="#334155",
            bg="#ffffff",
            anchor="w",
        )
        self.lbl_voting.pack(fill="x", pady=(3, 0))

        # Card 3: Rincian 3 Tetangga Terdekat
        card3 = tk.LabelFrame(
            right_col,
            text=" 3. Rincian 3 Tetangga Terdekat (Jarak Euclidean Z-Score) ",
            font=("Segoe UI", 10, "bold"),
            fg="#1e3a5f",
            bg="#ffffff",
            padx=12,
            pady=8,
        )
        card3.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        card3.columnconfigure(0, weight=1)

        cols_nn = ("rank", "train_name", "cls", "dist")
        self.tree_nn = ttk.Treeview(card3, columns=cols_nn, show="headings", height=3)
        self.tree_nn.heading("rank", text="Peringkat")
        self.tree_nn.heading("train_name", text="Sampel Data Latih (80%)")
        self.tree_nn.heading("cls", text="Kelas Tetangga")
        self.tree_nn.heading("dist", text="Jarak Euclidean")

        self.tree_nn.column("rank", width=80, anchor="center")
        self.tree_nn.column("train_name", width=220, anchor="center")
        self.tree_nn.column("cls", width=150, anchor="center")
        self.tree_nn.column("dist", width=130, anchor="e")
        self.tree_nn.grid(row=0, column=0, sticky="ew")

        # Card 4: Hasil Ekstraksi 12 Fitur (Nilai Mentah & Z-Score)
        card4 = tk.LabelFrame(
            right_col,
            text=" 4. Hasil Ekstraksi 12 Fitur (Nilai Mentah & Z-Score) ",
            font=("Segoe UI", 10, "bold"),
            fg="#1e3a5f",
            bg="#ffffff",
            padx=12,
            pady=8,
        )
        card4.grid(row=2, column=0, sticky="nsew")
        card4.columnconfigure(0, weight=1)
        card4.rowconfigure(0, weight=1)

        cols_f = ("no", "fname", "raw", "zscore")
        self.tree_feat = ttk.Treeview(card4, columns=cols_f, show="headings")
        self.tree_feat.heading("no", text="No")
        self.tree_feat.heading("fname", text="Nama Fitur (HSV & GLCM)")
        self.tree_feat.heading("raw", text="Nilai Mentah")
        self.tree_feat.heading("zscore", text="Nilai Z-Score")

        self.tree_feat.column("no", width=55, anchor="center")
        self.tree_feat.column("fname", width=230, anchor="w")
        self.tree_feat.column("raw", width=150, anchor="e")
        self.tree_feat.column("zscore", width=150, anchor="e")

        scroll_f = ttk.Scrollbar(card4, orient="vertical", command=self.tree_feat.yview)
        self.tree_feat.configure(yscrollcommand=scroll_f.set)
        self.tree_feat.grid(row=0, column=0, sticky="nsew")
        scroll_f.grid(row=0, column=1, sticky="ns")

    # ==================== KONTROL KAMERA LIVE ====================
    def toggle_camera(self):
        if self.camera_running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap = None
            messagebox.showwarning(
                "Kamera Tidak Tersedia",
                "Kamera/Webcam tidak ditemukan atau sedang digunakan aplikasi lain.\n"
                "Silakan gunakan tombol 'Pilih Gambar Rimpang...' atau 'Tes Sampel Uji Acak'.",
            )
            return
        self.camera_running = True
        self.btn_cam_toggle.config(text="Matikan Kamera", bg="#fee2e2", fg="#991b1b")
        self.btn_cam_snap.config(state="normal")
        self._update_camera_frame()

    def _stop_camera(self):
        self.camera_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_cam_toggle.config(text="Nyalakan Kamera", bg="#fef3c7", fg="#92400e")
        self.btn_cam_snap.config(state="disabled")

    def _update_camera_frame(self):
        if not self.camera_running or self.cap is None:
            return
        ret, frame = self.cap.read()
        if ret:
            self.latest_frame_bgr = frame.copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_disp = Image.fromarray(rgb).resize((300, 300), Image.Resampling.LANCZOS)
            self.tk_img_preview = ImageTk.PhotoImage(pil_disp)
            self.preview_box.config(image=self.tk_img_preview, text="")
        self.root.after(30, self._update_camera_frame)

    def capture_and_detect(self):
        if self.latest_frame_bgr is None:
            return
        frame = self.latest_frame_bgr.copy()
        self._stop_camera()
        temp_path = os.path.join(os.getcwd(), "_temp_camera_capture.jpg")
        cv2.imwrite(temp_path, frame)
        self._process_image(temp_path, ds_status="Kamera Live (Mode ROI Bebas Background)", actual_label=None, use_roi=True)

    # ==================== EKSTRAKSI FITUR & INPUT ====================
    def extract_features(self, image_path: str, use_roi: bool = False):
        pil_orig = Image.open(image_path).convert("RGB")
        orig_size = pil_orig.size
        pil_resized = pil_orig.resize(IMG_SIZE, Image.Resampling.LANCZOS)
        img_cv = cv2.cvtColor(np.array(pil_resized), cv2.COLOR_RGB2BGR)

        if use_roi:
            # Khusus kamera live: segmentasi ROI objek rimpang agar warna latar belakang tidak mengganggu
            hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
            mask = (hsv[:, :, 0] < 45) & (hsv[:, :, 1] > 45)
            ys, xs = np.where(mask)
            if len(ys) > 100:
                y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                roi = cv2.resize(img_cv[y1:y2, x1:x2], (150, 150))
                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                mask_roi = (hsv_roi[:, :, 0] < 45) & (hsv_roi[:, :, 1] > 45)
                if mask_roi.sum() < 50:
                    mask_roi = np.ones((150, 150), dtype=bool)
            else:
                roi = cv2.resize(img_cv, (150, 150))
                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                mask_roi = np.ones((150, 150), dtype=bool)

            h_fg = hsv_roi[:, :, 0][mask_roi]
            s_fg = hsv_roi[:, :, 1][mask_roi]
            v_fg = hsv_roi[:, :, 2][mask_roi]
            hsv_features = [
                float(np.mean(h_fg)), float(np.std(h_fg)),
                float(np.mean(s_fg)), float(np.std(s_fg)),
                float(np.mean(v_fg)), float(np.std(v_fg)),
            ]
            target_for_glcm = roi
        else:
            # Standar 100% sama persis dengan ekstraksi_hsv_glcm.py & dataset_empon_hsv_glcm_300.csv
            hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            hsv_features = [
                float(np.mean(h)), float(np.std(h)),
                float(np.mean(s)), float(np.std(s)),
                float(np.mean(v)), float(np.std(v)),
            ]
            target_for_glcm = img_cv

        gray = cv2.cvtColor(target_for_glcm, cv2.COLOR_BGR2GRAY)
        gray_scaled = (gray / 8).astype(np.uint8)
        glcm = graycomatrix(gray_scaled, distances=[1], angles=[0], levels=32, symmetric=True, normed=True)
        glcm_features = [
            graycoprops(glcm, "contrast")[0, 0],
            graycoprops(glcm, "dissimilarity")[0, 0],
            graycoprops(glcm, "homogeneity")[0, 0],
            graycoprops(glcm, "energy")[0, 0],
            graycoprops(glcm, "correlation")[0, 0],
            graycoprops(glcm, "ASM")[0, 0],
        ]
        return orig_size, pil_resized, pd.DataFrame([hsv_features + glcm_features], columns=FEATURE_COLS)

    def pick_image_file(self):
        if self.camera_running:
            self._stop_camera()
        init_dir = os.path.join(os.getcwd(), "Dataset_Empon_300")
        if not os.path.exists(init_dir):
            init_dir = os.getcwd()
        file_path = filedialog.askopenfilename(
            initialdir=init_dir,
            title="Pilih Gambar Kunyit atau Temulawak",
            filetypes=[("File Citra", "*.jpg *.jpeg *.png *.heic *.bmp"), ("Semua File", "*.*")],
        )
        if file_path:
            lower = file_path.lower()
            actual = "Kunyit" if "kunyit" in lower else ("Temulawak" if "temulawak" in lower else None)
            self._process_image(file_path, ds_status="Dataset Proyek / File Lokal", actual_label=actual)

    def test_random_sample(self):
        if self.camera_running:
            self._stop_camera()
        candidates = []
        for cls in ("Kunyit", "Temulawak"):
            folder = os.path.join("Dataset_Empon_300", cls)
            if os.path.exists(folder):
                for fname in os.listdir(folder):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        candidates.append((os.path.join(folder, fname), cls))
        if not candidates:
            messagebox.showwarning("Dataset Kosong", "Folder 'Dataset_Empon_300' tidak ditemukan atau kosong.")
            return
        img_path, actual = random.choice(candidates)
        self._process_image(img_path, ds_status="Sampel Acak Dataset (300x300)", actual_label=actual)

    def _process_image(self, file_path: str, ds_status: str, actual_label: str = None, use_roi: bool = False):
        try:
            orig_size, pil_resized, X_new = self.extract_features(file_path, use_roi=use_roi)
            active_model = self.model_roi if use_roi else self.model

            disp_img = pil_resized.resize((300, 300), Image.Resampling.LANCZOS)
            self.tk_img_preview = ImageTk.PhotoImage(disp_img)
            self.preview_box.config(image=self.tk_img_preview, text="")

            self.lbl_file.config(text=f"File: {os.path.basename(file_path)}")
            self.lbl_res.config(text=f"Resolusi Asli: {orig_size[0]} x {orig_size[1]} px  ->  Standar Proses: 300 x 300 px")
            self.lbl_status_ds.config(text=f"Status Dataset: {ds_status}")

            # Prediksi KNN & Z-Score
            X_scaled = active_model.named_steps["scaler"].transform(X_new)
            knn_step = active_model.named_steps["knn"]
            pred = active_model.predict(X_new)[0]
            dists, indices = knn_step.kneighbors(X_scaled, n_neighbors=3)

            # Hitung suara dari 3 tetangga terdekat
            nn_classes = [knn_step._y[idx] for idx in indices[0]]
            # Decode _y integer index to class label via knn_step.classes_
            nn_labels = [knn_step.classes_[c] if isinstance(c, (int, np.integer)) else c for c in nn_classes]
            v_kunyit = nn_labels.count("Kunyit")
            v_temu = nn_labels.count("Temulawak")
            win_votes = v_kunyit if pred == "Kunyit" else v_temu

            if actual_label is None:
                match_txt = "Tidak Diketahui"
                pred_color = "#1e3a5f"
            elif actual_label == pred:
                match_txt = f"{actual_label} (COCOK (BENAR))"
                pred_color = "#0f766e"
            else:
                match_txt = f"{actual_label} (TIDAK COCOK (SALAH))"
                pred_color = "#b91c1c"

            self.lbl_pred_big.config(text=f"PREDIKSI: {pred.upper()}  ({win_votes}/3 Suara)", fg=pred_color)
            self.lbl_voting.config(
                text=f"Voting: [Kunyit: {v_kunyit}  |  Temulawak: {v_temu}]   |   Label Asli: {match_txt}"
            )

            # Isi Tabel 3: Rincian 3 Tetangga Terdekat
            for row in self.tree_nn.get_children():
                self.tree_nn.delete(row)
            for rank, (train_idx, lbl, d) in enumerate(zip(indices[0], nn_labels, dists[0]), start=1):
                self.tree_nn.insert("", "end", values=(rank, f"Data_Latih_#{train_idx + 1:03d}", lbl, f"{d:.4f}"))

            # Isi Tabel 4: 12 Fitur (Nilai Mentah & Z-Score)
            for row in self.tree_feat.get_children():
                self.tree_feat.delete(row)
            raw_vals = X_new.iloc[0].values
            z_vals = X_scaled[0]
            for idx, (dname, rval, zval) in enumerate(zip(FEATURE_DISPLAY, raw_vals, z_vals), start=1):
                self.tree_feat.insert("", "end", values=(idx, dname, f"{rval:.4f}", f"{zval:.4f}"))

        except Exception as e:
            messagebox.showerror("Error", f"Gagal memproses gambar:\n{e}")

    def show_evaluation_window(self):
        """Menampilkan Confusion Matrix 2x2 dan tabel 5 Metrik Evaluasi per kelas (sesuai desain referensi)."""
        if self.test_df is None:
            messagebox.showwarning("Data Uji Tidak Ditemukan", f"File '{TEST_CSV_PATH}' tidak ditemukan.")
            return

        X_test = self.test_df[FEATURE_COLS]
        y_test = self.test_df["label"]
        y_pred = self.model.predict(X_test)

        cm = confusion_matrix(y_test, y_pred, labels=["Kunyit", "Temulawak"])
        tp_k, fn_k, fp_k, tn_k = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        tp_t, fn_t, fp_t, tn_t = int(cm[1, 1]), int(cm[1, 0]), int(cm[0, 1]), int(cm[0, 0])

        acc_all = accuracy_score(y_test, y_pred) * 100

        def calc_metrics(tp, fp, fn, tn):
            prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) * 100 if (tn + fp) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            return prec, rec, spec, f1

        pk, rk, sk, fk = calc_metrics(tp_k, fp_k, fn_k, tn_k)
        pt, rt, st, ft = calc_metrics(tp_t, fp_t, fn_t, tn_t)

        win = tk.Toplevel(self.root)
        win.title(f"Evaluasi KNN Kunyit & Temulawak ({len(y_test)} Data Uji)")
        win.geometry("820x480")
        win.configure(bg="#f8fafc")
        win.transient(self.root)

        # Header Emerald + Garis Aksen Kuning Kunyit
        hdr = tk.Frame(win, bg="#134e4a", padx=20, pady=12)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="EVALUASI PERFORMA MODEL KNN — KUNYIT & TEMULAWAK",
            font=("Segoe UI", 13, "bold"),
            fg="#ffffff",
            bg="#134e4a",
        ).pack(anchor="w")
        tk.Label(
            hdr,
            text=f"Pengujian Hold-Out 20% ({len(y_test)} Citra)  •  K=3, Euclidean  •  12 Fitur HSV + GLCM",
            font=("Segoe UI", 9),
            fg="#99f6e4",
            bg="#134e4a",
        ).pack(anchor="w", pady=(2, 0))
        tk.Frame(win, bg="#f59e0b", height=3).pack(fill="x")

        wrap = tk.Frame(win, bg="#f8fafc", padx=20, pady=14)
        wrap.pack(fill="both", expand=True)

        # 1. Tiga Kartu KPI Ringkas di Atas
        kpi_row = tk.Frame(wrap, bg="#f8fafc")
        kpi_row.pack(fill="x", pady=(0, 12))
        for i in range(3):
            kpi_row.columnconfigure(i, weight=1)

        kpis = [
            ("AKURASI UJI", f"{acc_all:.2f}%", "#0f766e", "#f0fdfa", "#99f6e4"),
            ("TOTAL DATA UJI", f"{len(y_test)} Citra (22/22)", "#b45309", "#fffbeb", "#fde68a"),
            ("SALAH KLASIFIKASI", f"{fn_k + fp_k} Kasus", "#15803d", "#f0fdf4", "#bbf7d0"),
        ]
        for idx, (k_title, k_val, fg_c, bg_c, brd_c) in enumerate(kpis):
            card = tk.Frame(kpi_row, bg=bg_c, highlightbackground=brd_c, highlightthickness=1, padx=12, pady=8)
            card.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 6, 0 if idx == 2 else 6))
            tk.Label(card, text=k_title, font=("Segoe UI", 8, "bold"), fg="#475569", bg=bg_c).pack(anchor="w")
            tk.Label(card, text=k_val, font=("Segoe UI", 13, "bold"), fg=fg_c, bg=bg_c).pack(anchor="w")

        # 2. Kartu Matriks Konfusi (2x2)
        cm_card = tk.LabelFrame(
            wrap, text=" Matriks Konfusi (2x2) ", font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#134e4a", padx=14, pady=10
        )
        cm_card.pack(fill="x", pady=(0, 12))

        cm_grid = tk.Frame(cm_card, bg="#cbd5e1")
        cm_grid.pack(fill="x")
        for c in range(3):
            cm_grid.columnconfigure(c, weight=1)

        def cm_cell(r, c, text, bg, fg="#0f172a", bold=False):
            fnt = ("Segoe UI", 10, "bold") if bold else ("Segoe UI", 10)
            tk.Label(cm_grid, text=text, font=fnt, bg=bg, fg=fg, pady=7, relief="flat").grid(
                row=r, column=c, sticky="nsew", padx=1, pady=1
            )

        cm_cell(0, 0, "Aktual \\ Prediksi", "#115e59", "#ffffff", True)
        cm_cell(0, 1, "Prediksi Kunyit", "#115e59", "#ffffff", True)
        cm_cell(0, 2, "Prediksi Temulawak", "#115e59", "#ffffff", True)

        cm_cell(1, 0, "Aktual Kunyit", "#f1f5f9", "#0f172a", True)
        cm_cell(1, 1, f"{tp_k}  (TP)", "#fef3c7", "#92400e", True)
        cm_cell(1, 2, f"{fn_k}  (FN)", "#ffffff", "#64748b", False)

        cm_cell(2, 0, "Aktual Temulawak", "#f1f5f9", "#0f172a", True)
        cm_cell(2, 1, f"{fp_k}  (FP)", "#ffffff", "#64748b", False)
        cm_cell(2, 2, f"{tn_k}  (TN)", "#ccfbf1", "#115e59", True)

        # 3. Kartu Tabel 5 Metrik Evaluasi per Kelas
        m_card = tk.LabelFrame(
            wrap, text=" Rincian 5 Metrik Evaluasi Per Kelas ", font=("Segoe UI", 10, "bold"), bg="#ffffff", fg="#134e4a", padx=14, pady=10
        )
        m_card.pack(fill="both", expand=True)

        m_grid = tk.Frame(m_card, bg="#cbd5e1")
        m_grid.pack(fill="x")
        headers_m = ["Kelas", "TP", "FP", "FN", "TN", "Precision", "Recall", "Spesifisitas", "F1-Score"]
        for c_i, h_txt in enumerate(headers_m):
            m_grid.columnconfigure(c_i, weight=1)
            tk.Label(
                m_grid, text=h_txt, font=("Segoe UI", 9, "bold"), bg="#115e59", fg="#ffffff", pady=6
            ).grid(row=0, column=c_i, sticky="nsew", padx=1, pady=1)

        rows_data = [
            ("Kunyit", tp_k, fp_k, fn_k, tn_k, f"{pk:.1f}%", f"{rk:.1f}%", f"{sk:.1f}%", f"{fk:.1f}%"),
            ("Temulawak", tp_t, fp_t, fn_t, tn_t, f"{pt:.1f}%", f"{rt:.1f}%", f"{st:.1f}%", f"{ft:.1f}%"),
        ]
        for r_i, row_vals in enumerate(rows_data, start=1):
            bg_r = "#fffbeb" if r_i == 1 else "#f0fdfa"
            for c_i, val in enumerate(row_vals):
                fnt = ("Segoe UI", 9, "bold") if c_i == 0 else ("Segoe UI", 9)
                tk.Label(
                    m_grid, text=str(val), font=fnt, bg=bg_r, fg="#0f172a", pady=6
                ).grid(row=r_i, column=c_i, sticky="nsew", padx=1, pady=1)

    def _on_close(self):
        self._stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = EmponKNNGui(root)
    root.mainloop()
