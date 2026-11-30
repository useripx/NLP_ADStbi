import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from preprocessing import case_folding, cleaning, tokenisasi, hapus_stopword, stemming, preprocess

# 10 contoh kalimat (5 sarkasme, 5 non-sarkasme) agar tabel mudah dibaca saat presentasi
data_sampel = [
    ("pinter juga bayi bayi di zaman sekarang", 1),
    ("selamat malam mantan, kamu menyesal kan sekarang?", 1),
    ("selalu bermutu di mana pun berada", 1),
    ("hebat sekali kinerjanya sampai semua masalah makin parah", 1),
    ("wah rajin banget datang rapat setelah acaranya selesai", 1),
    ("2 dari 3 orang indonesia hidup di bawah kemiskinan", 0),
    ("saya gak paham logika orang jahat", 0),
    ("nah, ini yang ditunggu tunggu. keren", 0),
    ("harga bahan pokok mulai naik menjelang akhir tahun", 0),
    ("terima kasih atas bantuan dan dukungannya selama ini", 0),
]

wb = openpyxl.Workbook()

# gaya dasar tabel
biru_header = PatternFill(start_color="007ACC", end_color="007ACC", fill_type="solid")
biru_sub = PatternFill(start_color="D6EAF8", end_color="D6EAF8", fill_type="solid")
putih_teks = Font(color="FFFFFF", bold=True, size=11)
bold_font = Font(bold=True, size=10)
thin_border = Border(
    left=Side(style='thin', color='CCCCCC'),
    right=Side(style='thin', color='CCCCCC'),
    top=Side(style='thin', color='CCCCCC'),
    bottom=Side(style='thin', color='CCCCCC')
)

def rapi_header(ws, row_idx, cols):
    for c_idx in range(1, cols + 1):
        cell = ws.cell(row=row_idx, column=c_idx)
        cell.fill = biru_header
        cell.font = putih_teks
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border

# ==========================================
# SHEET 1: PREPROCESSING
# ==========================================
ws1 = wb.active
ws1.title = "1_Preprocessing"
ws1["A1"] = "SIMULASI TAHAP 1: PREPROCESSING TEKS (ADStbi)"
ws1["A1"].font = Font(bold=True, size=13, color="007ACC")

headers1 = ["No", "Teks Asli", "Label (1=Sarkas, 0=Non)", "Case Folding", "Cleaning", "Tokenisasi", "Stopword Removal", "Stemming (Sastrawi)"]
ws1.append([])
ws1.append(headers1)
rapi_header(ws1, 3, len(headers1))

hasil_tokens = []
for i, (teks, label) in enumerate(data_sampel, start=1):
    cf = case_folding(teks)
    cl = cleaning(cf)
    tk = tokenisasi(cl)
    sw = hapus_stopword(tk)
    st = stemming(sw)
    hasil_tokens.append((st, label))

    row = [i, teks, label, cf, cl, ", ".join(tk), ", ".join(sw), " ".join(st)]
    ws1.append(row)
    for c in range(1, len(headers1) + 1):
        cell = ws1.cell(row=3 + i, column=c)
        cell.border = thin_border
        cell.alignment = Alignment(vertical="center", wrap_text=True)

lebar1 = [5, 38, 18, 35, 35, 35, 32, 32]
for idx, w in enumerate(lebar1, start=1):
    ws1.column_dimensions[get_column_letter(idx)].width = w

# ==========================================
# SHEET 2: BAG OF WORDS
# ==========================================
ws2 = wb.create_sheet("2_Bag_of_Words")
ws2["A1"] = "SIMULASI TAHAP 2: BAG OF WORDS (BoW)"
ws2["A1"].font = Font(bold=True, size=13, color="007ACC")

# ambil vocabulary unik terurut
vocab = sorted(list({kata for tokens, _ in hasil_tokens for kata in tokens}))

headers2 = ["Dokumen", "Label"] + vocab + ["Total Kata"]
ws2.append([])
ws2.append(headers2)
rapi_header(ws2, 3, len(headers2))

for i, (tokens, label) in enumerate(hasil_tokens, start=1):
    row_idx = 3 + i
    row = [f"D{i}", label] + [tokens.count(k) for k in vocab]
    ws2.append(row)
    # rumus SUM untuk Total Kata
    col_awal = get_column_letter(3)
    col_akhir = get_column_letter(2 + len(vocab))
    total_cell = ws2.cell(row=row_idx, column=3 + len(vocab))
    total_cell.value = f"=SUM({col_awal}{row_idx}:{col_akhir}{row_idx})"
    total_cell.font = bold_font

    for c in range(1, len(headers2) + 1):
        cell = ws2.cell(row=row_idx, column=c)
        cell.border = thin_border
        cell.alignment = Alignment(horizontal="center", vertical="center")

ws2.column_dimensions["A"].width = 12
ws2.column_dimensions["B"].width = 8
for c in range(3, len(headers2) + 1):
    ws2.column_dimensions[get_column_letter(c)].width = 12

# ==========================================
# SHEET 3: TF-IDF (MENGGUNAKAN RUMUS EXCEL)
# ==========================================
ws3 = wb.create_sheet("3_TF_IDF")
ws3["A1"] = "SIMULASI TAHAP 3: PERHITUNGAN TF-IDF (RUMUS EXCEL)"
ws3["A1"].font = Font(bold=True, size=13, color="007ACC")

# Bagian A: Tabel TF
ws3["A3"] = "A. Term Frequency (TF = Frekuensi Kata / Total Kata di Dokumen)"
ws3["A3"].font = bold_font

headers3 = ["Dokumen"] + vocab
ws3.append(headers3) # baris 4
rapi_header(ws3, 4, len(headers3))

col_total_bow = get_column_letter(3 + len(vocab))
for i in range(1, len(hasil_tokens) + 1):
    r_bow = 3 + i
    r_tf = 4 + i
    ws3.cell(row=r_tf, column=1, value=f"D{i}").border = thin_border
    for v_idx in range(len(vocab)):
        c_bow = get_column_letter(3 + v_idx)
        cell = ws3.cell(row=r_tf, column=2 + v_idx)
        cell.value = f"=IF('2_Bag_of_Words'!${col_total_bow}{r_bow}=0, 0, '2_Bag_of_Words'!{c_bow}{r_bow}/'2_Bag_of_Words'!${col_total_bow}{r_bow})"
        cell.number_format = "0.000"
        cell.border = thin_border

# Bagian B: DF dan IDF
row_df = 16
row_idf = 17
ws3.cell(row=row_df, column=1, value="DF (Jml Dok)").font = bold_font
ws3.cell(row=row_idf, column=1, value="IDF = LOG10(N/DF)").font = bold_font
ws3.cell(row=row_df, column=1).fill = biru_sub
ws3.cell(row=row_idf, column=1).fill = biru_sub

for v_idx in range(len(vocab)):
    col_l_bow = get_column_letter(3 + v_idx)
    col_l_tf = get_column_letter(2 + v_idx)
    c_df = ws3.cell(row=row_df, column=2 + v_idx)
    c_df.value = f"=COUNTIF('2_Bag_of_Words'!{col_l_bow}4:{col_l_bow}13, \">0\")"
    c_df.border = thin_border
    c_df.fill = biru_sub

    c_idf = ws3.cell(row=row_idf, column=2 + v_idx)
    c_idf.value = f"=IF({col_l_tf}{row_df}=0, 0, LOG10(10/{col_l_tf}{row_df}))"
    c_idf.number_format = "0.000"
    c_idf.border = thin_border
    c_idf.fill = biru_sub

# Bagian C: TF-IDF = TF * IDF
ws3["A19"] = "B. Nilai TF-IDF (TF x IDF)"
ws3["A19"].font = bold_font
for c_idx, h in enumerate(headers3, start=1):
    ws3.cell(row=20, column=c_idx, value=h)
rapi_header(ws3, 20, len(headers3))

for i in range(1, len(hasil_tokens) + 1):
    r_tf = 4 + i
    r_tfidf = 20 + i
    ws3.cell(row=r_tfidf, column=1, value=f"D{i}").border = thin_border
    for v_idx in range(len(vocab)):
        col_l = get_column_letter(2 + v_idx)
        cell = ws3.cell(row=r_tfidf, column=2 + v_idx)
        cell.value = f"={col_l}{r_tf}*{col_l}${row_idf}"
        cell.number_format = "0.000"
        cell.border = thin_border

ws3.column_dimensions["A"].width = 20
for c in range(2, len(headers3) + 1):
    ws3.column_dimensions[get_column_letter(c)].width = 12

# ==========================================
# SHEET 4: KLASIFIKASI NAIVE BAYES
# ==========================================
ws4 = wb.create_sheet("4_Klasifikasi_Naive_Bayes")
ws4["A1"] = "SIMULASI TAHAP 4: KLASIFIKASI NAIVE BAYES (LAPLACE SMOOTHING)"
ws4["A1"].font = Font(bold=True, size=13, color="007ACC")

kalimat_uji = "pinter banget bayi zaman sekarang"
tokens_uji = stemming(hapus_stopword(tokenisasi(cleaning(case_folding(kalimat_uji)))))

ws4["A3"] = "Kalimat Uji Baru:"
ws4["B3"] = kalimat_uji
ws4["B3"].font = bold_font
ws4["A4"] = "Hasil Preprocessing:"
ws4["B4"] = " ".join(tokens_uji)
ws4["B4"].font = bold_font

# ringkasan training
total_dok = len(hasil_tokens)
dok_sarkas = sum(1 for _, l in hasil_tokens if l == 1)
dok_non = sum(1 for _, l in hasil_tokens if l == 0)
kata_sarkas = [k for t, l in hasil_tokens if l == 1 for k in t]
kata_non = [k for t, l in hasil_tokens if l == 0 for k in t]

ws4["A6"] = "Parameter"
ws4["B6"] = "Sarkasme (1)"
ws4["C6"] = "Non-Sarkasme (0)"
rapi_header(ws4, 6, 3)

ws4.append(["Jumlah Dokumen", dok_sarkas, dok_non])
ws4.append(["Prior P(Kelas)", "=B7/(B7+C7)", "=C7/(B7+C7)"])
ws4.append(["Total Kata di Kelas", len(kata_sarkas), len(kata_non)])
ws4.append(["Ukuran Vocabulary |V|", len(vocab), len(vocab)])

for r in range(7, 11):
    for c in range(1, 4):
        cell = ws4.cell(row=r, column=c)
        cell.border = thin_border
        if r == 8 and c > 1:
            cell.number_format = "0.000"

# tabel likelihood per kata uji
ws4["A12"] = "Kata Uji"
ws4["B12"] = "Freq di Sarkasme"
ws4["C12"] = "Freq di Non-Sarkas"
ws4["D12"] = "P(Kata | Sarkasme)"
ws4["E12"] = "P(Kata | Non-Sarkas)"
rapi_header(ws4, 12, 5)

for idx, k in enumerate(tokens_uji, start=1):
    r = 12 + idx
    f_s = kata_sarkas.count(k)
    f_n = kata_non.count(k)
    ws4.cell(row=r, column=1, value=k).border = thin_border
    ws4.cell(row=r, column=2, value=f_s).border = thin_border
    ws4.cell(row=r, column=3, value=f_n).border = thin_border
    c_ps = ws4.cell(row=r, column=4, value=f"=(B{r}+1)/($B$9+$B$10)")
    c_ps.number_format = "0.0000"
    c_ps.border = thin_border
    c_pn = ws4.cell(row=r, column=5, value=f"=(C{r}+1)/($C$9+$C$10)")
    c_pn.number_format = "0.0000"
    c_pn.border = thin_border

r_akhir = 12 + len(tokens_uji)
r_skor = r_akhir + 2
ws4.cell(row=r_skor, column=1, value="Skor Posterior (Prior x Likelihood)").font = bold_font
ws4.cell(row=r_skor, column=4, value=f"=B8*PRODUCT(D13:D{r_akhir})").number_format = "0.00000000"
ws4.cell(row=r_skor, column=5, value=f"=C8*PRODUCT(E13:E{r_akhir})").number_format = "0.00000000"
ws4.cell(row=r_skor, column=4).font = bold_font
ws4.cell(row=r_skor, column=5).font = bold_font

r_hasil = r_skor + 2
ws4.cell(row=r_hasil, column=1, value="KESIMPULAN PREDIKSI:").font = bold_font
c_pred = ws4.cell(row=r_hasil, column=2, value=f'=IF(D{r_skor}>E{r_skor}, "SARKASME", "NON-SARKASME")')
c_pred.font = Font(bold=True, size=12, color="007ACC")

for idx, w in enumerate([28, 18, 18, 22, 22], start=1):
    ws4.column_dimensions[get_column_letter(idx)].width = w

base_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(base_dir, "simulasi_perhitungan.xlsx")
wb.save(out_path)
print("File simulasi berhasil disimpan di:", out_path)
