import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


def build_complete_knn_excel():
    src_xlsx = "Hitungan_Manual_Lengkap_RGB_HSV_GLCM_80_20.xlsx"
    out_xlsx = "Hitungan_Manual_Lengkap_RGB_HSV_GLCM_KNN.xlsx"

    if not os.path.exists(src_xlsx):
        raise FileNotFoundError(f"File '{src_xlsx}' tidak ditemukan!")

    wb = openpyxl.load_workbook(src_xlsx)

    # Styles
    f_title = Font(name="Segoe UI", size=14, bold=True, color="1F497D")
    f_subtitle = Font(name="Segoe UI", size=10, italic=True, color="595959")
    f_section = Font(name="Segoe UI", size=11, bold=True, color="1F497D")
    f_header = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    f_body = Font(name="Segoe UI", size=10)
    f_bold = Font(name="Segoe UI", size=10, bold=True)
    f_link = Font(name="Segoe UI", size=10, bold=True, color="0563C1", underline="single")
    f_success = Font(name="Segoe UI", size=10, bold=True, color="1E4620")

    fill_navy = PatternFill("solid", fgColor="1F497D")
    fill_blue = PatternFill("solid", fgColor="2F5597")
    fill_sub = PatternFill("solid", fgColor="D9E1F2")
    fill_green = PatternFill("solid", fgColor="E2EFDA")
    fill_highlight = PatternFill("solid", fgColor="FFF2CC")
    fill_zebra = PatternFill("solid", fgColor="F8FAFC")

    bd_thin = Side(style="thin", color="D9D9D9")
    border_all = Border(left=bd_thin, right=bd_thin, top=bd_thin, bottom=bd_thin)

    feature_cols = [
        "hue_mean", "hue_std", "sat_mean", "sat_std", "val_mean", "val_std",
        "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
        "glcm_energy", "glcm_correlation", "glcm_asm",
    ]

    # =========================================================================
    # 1. TAMBAHKAN MEAN & STD DEV POPULASI DI BAWAH DATA LATIH (ROWS 180-181)
    # =========================================================================
    ws_train = wb["Data_Latih_80_Persen"]
    ws_train.cell(row=180, column=1, value="Mean").font = f_bold
    ws_train.cell(row=181, column=1, value="Std Dev (P)").font = f_bold
    for c_idx in range(2, 14):
        col_let = get_column_letter(c_idx)
        c_mean = ws_train.cell(row=180, column=c_idx, value=f"=AVERAGE({col_let}5:{col_let}178)")
        c_std = ws_train.cell(row=181, column=c_idx, value=f"=STDEV.P({col_let}5:{col_let}178)")
        for cell in (c_mean, c_std):
            cell.font = f_bold
            cell.fill = fill_sub
            cell.number_format = "0.000000"
            cell.alignment = Alignment(horizontal="right")
            cell.border = border_all
    ws_train.cell(row=180, column=14, value="Acuan StandardScaler").font = f_subtitle
    ws_train.cell(row=181, column=14, value="ddof=0 (STDEV.P)").font = f_subtitle

    # =========================================================================
    # 2. SHEET 7: NORMALISASI STANDARDSCALER (DATA LATIH 174 + DATA UJI 44)
    # =========================================================================
    s_norm = "Normalisasi_StandardScaler"
    if s_norm in wb.sheetnames:
        del wb[s_norm]
    ws_norm = wb.create_sheet(title=s_norm)
    ws_norm.views.sheetView[0].showGridLines = True

    ws_norm["A1"] = "NORMALISASI Z-SCORE (STANDARDSCALER): DATA LATIH (174) & DATA UJI (44)"
    ws_norm["A1"].font = f_title
    ws_norm["A2"] = "Rumus Excel pada setiap sel: =(Nilai_Asli - Mean_Data_Latih) / StdDevP_Data_Latih. Klik sel mana saja untuk melihat rumusnya."
    ws_norm["A2"].font = f_subtitle

    # Bagian A: Data Latih Ternormalisasi (Rows 5..178)
    ws_norm["A3"] = "BAGIAN A: DATA LATIH TERNORMALISASI (174 SAMPEL)"
    ws_norm["A3"].font = f_section
    headers_norm = ["No (Latih/Uji)"] + feature_cols + ["label"]
    for c_idx, h in enumerate(headers_norm, start=1):
        cell = ws_norm.cell(row=4, column=c_idx, value=h)
        cell.font = f_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center")
        cell.border = border_all

    for i in range(174):
        src_r = 5 + i
        dst_r = 5 + i
        c_no = ws_norm.cell(row=dst_r, column=1, value=f"=Data_Latih_80_Persen!A{src_r}")
        c_no.alignment = Alignment(horizontal="center")
        c_no.border = border_all

        for c_idx in range(2, 14):
            col_let = get_column_letter(c_idx)
            formula = f"=(Data_Latih_80_Persen!{col_let}{src_r}-Data_Latih_80_Persen!{col_let}$180)/Data_Latih_80_Persen!{col_let}$181"
            cell = ws_norm.cell(row=dst_r, column=c_idx, value=formula)
            cell.number_format = "0.000000"
            cell.alignment = Alignment(horizontal="right")
            cell.border = border_all
            if i % 2 == 1:
                cell.fill = fill_zebra

        c_lbl = ws_norm.cell(row=dst_r, column=14, value=f"=Data_Latih_80_Persen!N{src_r}")
        c_lbl.alignment = Alignment(horizontal="center")
        c_lbl.border = border_all

    # Bagian B: Data Uji Ternormalisasi (Rows 183..226)
    ws_norm["A181"] = "BAGIAN B: DATA UJI TERNORMALISASI (44 SAMPEL - MENGGUNAKAN MEAN & STD DATA LATIH)"
    ws_norm["A181"].font = f_section
    for c_idx, h in enumerate(headers_norm, start=1):
        cell = ws_norm.cell(row=182, column=c_idx, value=h)
        cell.font = f_header
        cell.fill = fill_blue
        cell.alignment = Alignment(horizontal="center")
        cell.border = border_all

    for i in range(44):
        src_r = 5 + i
        dst_r = 183 + i
        c_no = ws_norm.cell(row=dst_r, column=1, value=f"=Data_Uji_20_Persen!A{src_r}")
        c_no.alignment = Alignment(horizontal="center")
        c_no.border = border_all

        for c_idx in range(2, 14):
            col_let = get_column_letter(c_idx)
            formula = f"=(Data_Uji_20_Persen!{col_let}{src_r}-Data_Latih_80_Persen!{col_let}$180)/Data_Latih_80_Persen!{col_let}$181"
            cell = ws_norm.cell(row=dst_r, column=c_idx, value=formula)
            cell.number_format = "0.000000"
            cell.alignment = Alignment(horizontal="right")
            cell.border = border_all
            if i % 2 == 1:
                cell.fill = fill_zebra

        c_lbl = ws_norm.cell(row=dst_r, column=14, value=f"=Data_Uji_20_Persen!N{src_r}")
        c_lbl.alignment = Alignment(horizontal="center")
        c_lbl.border = border_all

    ws_norm.column_dimensions["A"].width = 14
    for c_idx in range(2, 15):
        ws_norm.column_dimensions[get_column_letter(c_idx)].width = 17

    # =========================================================================
    # 3. SHEET 8: MATRIKS JARAK EUCLIDEAN KNN (174 DATA LATIH x 44 DATA UJI)
    # =========================================================================
    s_dist = "Matriks_Jarak_Euclidean_KNN"
    if s_dist in wb.sheetnames:
        del wb[s_dist]
    ws_dist = wb.create_sheet(title=s_dist)
    ws_dist.views.sheetView[0].showGridLines = True

    ws_dist["A1"] = "MATRIKS JARAK EUCLIDEAN KNN (174 DATA LATIH x 44 DATA UJI)"
    ws_dist["A1"].font = f_title
    ws_dist["A2"] = "Setiap sel menghitung jarak Euclidean 12 dimensi: =SQRT(SUMXMY2(Fitur_Latih_Ternormalisasi, Fitur_Uji_Ternormalisasi))."
    ws_dist["A2"].font = f_subtitle

    ws_dist.cell(row=4, column=1, value="No Latih").font = f_header
    ws_dist.cell(row=4, column=1).fill = fill_navy
    ws_dist.cell(row=4, column=1).alignment = Alignment(horizontal="center")
    ws_dist.cell(row=4, column=1).border = border_all

    ws_dist.cell(row=4, column=2, value="Label Latih").font = f_header
    ws_dist.cell(row=4, column=2).fill = fill_navy
    ws_dist.cell(row=4, column=2).alignment = Alignment(horizontal="center")
    ws_dist.cell(row=4, column=2).border = border_all

    for j in range(44):
        col_idx = 3 + j
        cell = ws_dist.cell(row=4, column=col_idx, value=f"Uji_{j+1}")
        cell.font = f_header
        cell.fill = fill_blue
        cell.alignment = Alignment(horizontal="center")
        cell.border = border_all
        ws_dist.column_dimensions[get_column_letter(col_idx)].width = 13

    for i in range(174):
        r_idx = 5 + i
        norm_train_r = 5 + i
        c_id = ws_dist.cell(row=r_idx, column=1, value=f"=Normalisasi_StandardScaler!A{norm_train_r}")
        c_id.alignment = Alignment(horizontal="center")
        c_id.border = border_all

        c_lbl = ws_dist.cell(row=r_idx, column=2, value=f"=Normalisasi_StandardScaler!N{norm_train_r}")
        c_lbl.alignment = Alignment(horizontal="center")
        c_lbl.border = border_all

        for j in range(44):
            col_idx = 3 + j
            norm_test_r = 183 + j
            formula = (
                f"=SQRT(SUMXMY2("
                f"Normalisasi_StandardScaler!$B{norm_train_r}:$M{norm_train_r},"
                f"Normalisasi_StandardScaler!$B${norm_test_r}:$M${norm_test_r}))"
            )
            c_d = ws_dist.cell(row=r_idx, column=col_idx, value=formula)
            c_d.number_format = "0.0000"
            c_d.alignment = Alignment(horizontal="right")
            c_d.border = border_all

    ws_dist.column_dimensions["A"].width = 10
    ws_dist.column_dimensions["B"].width = 14

    # =========================================================================
    # 4. SHEET 9: PERHITUNGAN KNN (K=3), CONFUSION MATRIX & EVALUASI AKURASI
    # =========================================================================
    s_knn = "Perhitungan_KNN_&_Evaluasi"
    if s_knn in wb.sheetnames:
        del wb[s_knn]
    ws_knn = wb.create_sheet(title=s_knn)
    ws_knn.views.sheetView[0].showGridLines = True

    ws_knn["A1"] = "PERHITUNGAN LENGKAP K-NEAREST NEIGHBORS (KNN, K=3) & EVALUASI DATA UJI (44 SAMPEL)"
    ws_knn["A1"].font = f_title
    ws_knn["A2"] = "Menggunakan rumus SMALL, INDEX/MATCH, COUNTIF, IF, dan COUNTIFS untuk mencari 3 tetangga terdekat, voting mayoritas, dan Confusion Matrix."
    ws_knn["A2"].font = f_subtitle

    headers_knn = [
        "No Uji", "Sampel", "Label Aktual",
        "Jarak d1 (Terdekat 1)", "Label Tetangga 1",
        "Jarak d2 (Terdekat 2)", "Label Tetangga 2",
        "Jarak d3 (Terdekat 3)", "Label Tetangga 3",
        "Suara Kunyit", "Suara Temulawak",
        "Prediksi KNN (K=3)", "Status Prediksi"
    ]
    for c_idx, h in enumerate(headers_knn, start=1):
        cell = ws_knn.cell(row=4, column=c_idx, value=h)
        cell.font = f_header
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_all

    for j in range(44):
        r_idx = 5 + j
        dist_col = get_column_letter(3 + j)
        uji_r = 5 + j

        ws_knn.cell(row=r_idx, column=1, value=j + 1).alignment = Alignment(horizontal="center")
        ws_knn.cell(row=r_idx, column=2, value=f"Uji_{j+1}").alignment = Alignment(horizontal="center")
        ws_knn.cell(row=r_idx, column=3, value=f"=Data_Uji_20_Persen!N{uji_r}").alignment = Alignment(horizontal="center")

        # 3 Nearest Neighbors (SMALL + INDEX/MATCH)
        ws_knn.cell(row=r_idx, column=4, value=f"=SMALL(Matriks_Jarak_Euclidean_KNN!{dist_col}$5:{dist_col}$178, 1)").number_format = "0.0000"
        ws_knn.cell(row=r_idx, column=5, value=f"=INDEX(Matriks_Jarak_Euclidean_KNN!$B$5:$B$178, MATCH(D{r_idx}, Matriks_Jarak_Euclidean_KNN!{dist_col}$5:{dist_col}$178, 0))").alignment = Alignment(horizontal="center")

        ws_knn.cell(row=r_idx, column=6, value=f"=SMALL(Matriks_Jarak_Euclidean_KNN!{dist_col}$5:{dist_col}$178, 2)").number_format = "0.0000"
        ws_knn.cell(row=r_idx, column=7, value=f"=INDEX(Matriks_Jarak_Euclidean_KNN!$B$5:$B$178, MATCH(F{r_idx}, Matriks_Jarak_Euclidean_KNN!{dist_col}$5:{dist_col}$178, 0))").alignment = Alignment(horizontal="center")

        ws_knn.cell(row=r_idx, column=8, value=f"=SMALL(Matriks_Jarak_Euclidean_KNN!{dist_col}$5:{dist_col}$178, 3)").number_format = "0.0000"
        ws_knn.cell(row=r_idx, column=9, value=f"=INDEX(Matriks_Jarak_Euclidean_KNN!$B$5:$B$178, MATCH(H{r_idx}, Matriks_Jarak_Euclidean_KNN!{dist_col}$5:{dist_col}$178, 0))").alignment = Alignment(horizontal="center")

        # Majority Voting
        ws_knn.cell(row=r_idx, column=10, value=f'=COUNTIF(E{r_idx},"Kunyit")+COUNTIF(G{r_idx},"Kunyit")+COUNTIF(I{r_idx},"Kunyit")').alignment = Alignment(horizontal="center")
        ws_knn.cell(row=r_idx, column=11, value=f'=COUNTIF(E{r_idx},"Temulawak")+COUNTIF(G{r_idx},"Temulawak")+COUNTIF(I{r_idx},"Temulawak")').alignment = Alignment(horizontal="center")
        ws_knn.cell(row=r_idx, column=12, value=f'=IF(J{r_idx}>K{r_idx},"Kunyit","Temulawak")').alignment = Alignment(horizontal="center")

        c_stat = ws_knn.cell(row=r_idx, column=13, value=f'=IF(L{r_idx}=C{r_idx},"BENAR","SALAH")')
        c_stat.font = f_success
        c_stat.fill = fill_green
        c_stat.alignment = Alignment(horizontal="center")

        for c_i in range(1, 14):
            cell = ws_knn.cell(row=r_idx, column=c_i)
            cell.border = border_all
            if c_i != 13:
                cell.font = f_body
                if j % 2 == 1:
                    cell.fill = fill_zebra

    # Ringkasan Confusion Matrix & Metrik Evaluasi (Mulai Baris 51)
    ws_knn["A51"] = "RINGKASAN CONFUSION MATRIX & METRIK EVALUASI (OTOMATIS DENGAN RUMUS EXCEL)"
    ws_knn["A51"].font = f_section

    # Confusion Matrix Table
    ws_knn.cell(row=53, column=2, value="Confusion Matrix").font = f_header
    ws_knn.cell(row=53, column=2).fill = fill_navy
    ws_knn.cell(row=53, column=3, value="Prediksi Kunyit").font = f_header
    ws_knn.cell(row=53, column=3).fill = fill_navy
    ws_knn.cell(row=53, column=4, value="Prediksi Temulawak").font = f_header
    ws_knn.cell(row=53, column=4).fill = fill_navy

    ws_knn.cell(row=54, column=2, value="Aktual Kunyit").font = f_bold
    ws_knn.cell(row=54, column=2).fill = fill_sub
    ws_knn.cell(row=54, column=3, value='=COUNTIFS(C5:C48,"Kunyit",L5:L48,"Kunyit")').font = f_bold
    ws_knn.cell(row=54, column=4, value='=COUNTIFS(C5:C48,"Kunyit",L5:L48,"Temulawak")').font = f_body

    ws_knn.cell(row=55, column=2, value="Aktual Temulawak").font = f_bold
    ws_knn.cell(row=55, column=2).fill = fill_sub
    ws_knn.cell(row=55, column=3, value='=COUNTIFS(C5:C48,"Temulawak",L5:L48,"Kunyit")').font = f_body
    ws_knn.cell(row=55, column=4, value='=COUNTIFS(C5:C48,"Temulawak",L5:L48,"Temulawak")').font = f_bold

    for rr in range(53, 56):
        for cc in range(2, 5):
            ws_knn.cell(row=rr, column=cc).border = border_all
            ws_knn.cell(row=rr, column=cc).alignment = Alignment(horizontal="center")

    # Metrik Evaluasi Table
    metrics = [
        ("Total Data Latih (80%)", "=COUNTA(Data_Latih_80_Persen!N5:N178)", "0"),
        ("Total Data Uji (20%)", "=COUNTA(C5:C48)", "0"),
        ("Jumlah Prediksi Benar", '=COUNTIF(M5:M48,"BENAR")', "0"),
        ("Accuracy (%)", "=(C54+D55)/SUM(C54:D55)", "0.00%"),
        ("Precision (Kunyit)", "=C54/(C54+C55)", "0.0000"),
        ("Recall (Kunyit)", "=C54/(C54+D54)", "0.0000"),
        ("F1-Score (Kunyit)", "=2*G57*G58/(G57+G58)", "0.0000"),
    ]
    ws_knn.cell(row=52, column=6, value="Metrik Evaluasi").font = f_header
    ws_knn.cell(row=52, column=6).fill = fill_blue
    ws_knn.cell(row=52, column=7, value="Nilai (Rumus Excel)").font = f_header
    ws_knn.cell(row=52, column=7).fill = fill_blue
    ws_knn.cell(row=52, column=6).border = border_all
    ws_knn.cell(row=52, column=7).border = border_all

    for idx, (m_lbl, m_form, m_fmt) in enumerate(metrics):
        rr = 53 + idx
        c1 = ws_knn.cell(row=rr, column=6, value=m_lbl)
        c1.font = f_bold
        c1.fill = fill_highlight if "Accuracy" in m_lbl else fill_sub
        c1.border = border_all

        c2 = ws_knn.cell(row=rr, column=7, value=m_form)
        c2.font = f_bold
        c2.number_format = m_fmt
        c2.alignment = Alignment(horizontal="right")
        c2.border = border_all

    knn_widths = [8, 10, 14, 15, 16, 15, 16, 15, 16, 13, 15, 17, 15]
    for idx, w in enumerate(knn_widths, start=1):
        ws_knn.column_dimensions[get_column_letter(idx)].width = w

    # =========================================================================
    # 5. TAMBAHKAN NAVIGASI HYPERLINK KLIK LANGSUNG DI SHEET 1
    # =========================================================================
    ws1 = wb["Alur_&_Penjelasan_Matematika"]
    nav_start = 35
    ws1.cell(row=nav_start, column=1, value="6. NAVIGASI KLIK LANGSUNG ANTAR SHEET (END-TO-END PIPELINE)").font = f_section
    nav_items = [
        ("Tahap 1: Asal RGB & Konversi RGB -> HSV", "Asal_RGB_&_Konversi_HSV", "A1"),
        ("Tahap 2: Konversi RGB -> Grayscale & Kuantisasi 32", "30_Piksel_Grayscale_Manual", "A1"),
        ("Tahap 3: Simulasi Matriks GLCM & 6 Fitur Haralick", "Simulasi_GLCM_Patch_Manual", "A1"),
        ("Tahap 4: Dataset Latih 80% (174 Sampel + Mean/StdDev)", "Data_Latih_80_Persen", "A1"),
        ("Tahap 5: Dataset Uji 20% (44 Sampel)", "Data_Uji_20_Persen", "A1"),
        ("Tahap 6: Normalisasi Z-Score (StandardScaler)", "Normalisasi_StandardScaler", "A1"),
        ("Tahap 7: Matriks Jarak Euclidean (174 x 44)", "Matriks_Jarak_Euclidean_KNN", "A1"),
        ("Tahap 8: Perhitungan KNN (K=3), Voting & Confusion Matrix", "Perhitungan_KNN_&_Evaluasi", "A1"),
    ]
    for idx, (label, target_sheet, target_cell) in enumerate(nav_items, start=1):
        rr = nav_start + idx
        c_lbl = ws1.cell(row=rr, column=2, value=label)
        c_lbl.font = f_bold
        c_lnk = ws1.cell(row=rr, column=3, value=f"Buka Sheet '{target_sheet}'")
        c_lnk.hyperlink = f"#'{target_sheet}'!{target_cell}"
        c_lnk.font = f_link

    wb.save(out_xlsx)
    print(f"[SUKSES] Workbook lengkap berhasil dibuat: '{out_xlsx}'")
    print("Total Sheets:", len(wb.sheetnames), "->", wb.sheetnames)


if __name__ == "__main__":
    build_complete_knn_excel()
