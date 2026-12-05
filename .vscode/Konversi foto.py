import os
from PIL import Image
from pillow_heif import register_heif_opener

# Daftarkan heif opener agar Python bisa membaca file .HEIC
try:
    register_heif_opener()
except ImportError:
    pass

# Folder kategori sesuai yang ada di panel kiri VS Code Anda
categories = ['Kunyit', 'Temulawak']
data_dir = '.'  # Berada di direktori utama project
TARGET_SIZE = (300, 300)  # Ukuran resolusi target (300 x 300 piksel)

print("=" * 60)
print("  KONVERSI .HEIC KE .JPG & RESIZE RESOLUSI MENJADI 300x300")
print("=" * 60)

for category in categories:
    path = os.path.join(data_dir, category)
    if not os.path.exists(path):
        print(f"[PERINGATAN] Folder '{category}' tidak ditemukan.")
        continue
        
    count_converted = 0
    count_resized = 0
    
    for img_name in os.listdir(path):
        if img_name.startswith('.'):
            continue
            
        img_path = os.path.join(path, img_name)
        
        try:
            # Buka gambar menggunakan Pillow
            img = Image.open(img_path).convert('RGB')
            
            # Ubah ukuran (resize) menjadi 300x300 dengan kualitas tinggi (LANCZOS)
            img = img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            
            # Cek apakah file aslinya berformat HEIC
            if img_name.lower().endswith('.heic'):
                # Buat nama baru dengan ekstensi .jpg
                new_name = os.path.splitext(img_name)[0] + '.jpg'
                new_path = os.path.join(path, new_name)
                
                # Simpan sebagai JPG dan hapus file HEIC aslinya
                img.save(new_path, 'JPEG', quality=90)
                os.remove(img_path)
                count_converted += 1
                print(f"  [HEIC->JPG & RESIZE] {img_name} -> {new_name}")
            else:
                # Jika sudah JPG/PNG, timpa langsung dengan ukuran 300x300 yang baru
                img.save(img_path, 'JPEG', quality=90)
                count_resized += 1
                print(f"  [RESIZE SAJA] {img_name} diubah ke 300x300")
                
        except Exception as e:
            print(f"  [GAGAL] Memproses {img_name}: {e}")
            
    print(f"[INFO] Kategori '{category}': {count_converted} file HEIC dikonversi & {count_resized} file lainnya di-resize ke 300x300.\n")

print("=" * 60)
print("✨ SELESAI! Semua foto kini sudah berformat JPG dan berukuran 300x300.")
print("=" * 60)