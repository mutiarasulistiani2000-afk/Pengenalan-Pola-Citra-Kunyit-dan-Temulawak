import cv2
import csv

# 1. Baca citra menggunakan OpenCV
path_gambar = "Dataset_Empon_300/Kunyit/20261010_165747.jpg"
img_bgr = cv2.imread(path_gambar)

# 2. OpenCV membaca urutan BGR, konversi ke RGB agar urutannya [Red, Green, Blue]
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# 3. Tentukan 30 piksel berurutan dalam satu baris (seperti tabel Excel)
Y = 182          # baris (y) -> ubah sesuai keinginan
X_AWAL = 103     # kolom awal (x) -> ubah sesuai keinginan
JUMLAH = 30      # jumlah piksel

# 4. Tampilkan nilai R, G, B dengan format sejajar seperti kolom di Excel
print(f"{'Piksel & Koordinat (y, x)':<28}{'R':>5}{'G':>5}{'B':>5}")
print("-" * 43)

hasil = []
for i in range(JUMLAH):
    x = X_AWAL + i
    r, g, b = (int(v) for v in img_rgb[Y, x])
    label = f"P_{i+1:02d} (y={Y}, x={x})"
    print(f"{label:<28}{r:>5}{g:>5}{b:>5}")
    hasil.append([label, r, g, b])

# 5. Simpan ke CSV supaya mudah di-copy ke Excel
with open("piksel_rgb_30.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Piksel & Koordinat (y, x)", "R (Input)", "G (Input)", "B (Input)"])
    w.writerows(hasil)

print