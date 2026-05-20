import pandas as pd

# 1. Buka File CSV Mentahan BPS (skip 3 baris pertama)
df_tpk = pd.read_csv('Tingkat Penghunian Kamar pada Hotel Bintang, 2025.csv', skiprows=3)
df_menginap = pd.read_csv('Rata-rata Lama Menginap Tamu Asing dan Tamu dalam Negeri pada Hotel Berbintang di Indonesia, 2025.csv', skiprows=3)
df_wisata = pd.read_csv('Jumlah Perjalanan Wisatawan Nusantara Menurut Provinsi Tujuan, 2025.csv', skiprows=3)

# 2. Bersihkan spasi tersembunyi di nama kolom
df_tpk.columns = df_tpk.columns.str.strip()
df_menginap.columns = df_menginap.columns.str.strip()
df_wisata.columns = df_wisata.columns.str.strip()

# Rename kolom pertama biar jadi 'Provinsi'
df_tpk.rename(columns={'Unnamed: 0': 'Provinsi'}, inplace=True)
df_menginap.rename(columns={'Unnamed: 0': 'Provinsi'}, inplace=True)
df_wisata.rename(columns={'Unnamed: 0': 'Provinsi'}, inplace=True)

# Bersihkan baris kosong dan baris rekap 'INDONESIA'
for df in [df_tpk, df_menginap, df_wisata]:
    df.dropna(subset=['Provinsi'], inplace=True)
    df.drop(df[df['Provinsi'].astype(str).str.contains('INDONESIA', na=False, case=False)].index, inplace=True)

# 3. Siapkan List Bulan
bulan_cols = ['Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 
              'Juli', 'Agustus', 'September', 'Oktober', 'November', 'Desember']

# 4. PROSES INTI: MELT (Patahkan kolom bulan ke bawah)
df_tpk_melt = df_tpk.melt(id_vars=['Provinsi'], value_vars=bulan_cols, var_name='Bulan', value_name='TPK')
df_menginap_melt = df_menginap.melt(id_vars=['Provinsi'], value_vars=bulan_cols, var_name='Bulan', value_name='Lama_Menginap')
df_wisata_melt = df_wisata.melt(id_vars=['Provinsi'], value_vars=bulan_cols, var_name='Bulan', value_name='Total_Wisatawan')

# 5. GABUNGKAN KE-3 DATA (Berdasarkan Provinsi dan Bulan)
df_final = df_tpk_melt.merge(df_menginap_melt, on=['Provinsi', 'Bulan']).merge(df_wisata_melt, on=['Provinsi', 'Bulan'])

# 6. Bersihkan Data (Ubah format teks jadi angka, buang tanda koma)
df_final['TPK'] = pd.to_numeric(df_final['TPK'].astype(str).str.replace(',', ''), errors='coerce')
df_final['Lama_Menginap'] = pd.to_numeric(df_final['Lama_Menginap'].astype(str).str.replace(',', ''), errors='coerce')
df_final['Total_Wisatawan'] = pd.to_numeric(df_final['Total_Wisatawan'].astype(str).str.replace(',', ''), errors='coerce')

# Hapus baris jika ada data bulan yang kosong/belum dirilis BPS
df_final.dropna(inplace=True)

# 7. Simpan Hasilnya ke CSV Baru
df_final.to_csv('Data_Pariwisata_Bulanan.csv', index=False)

print("=== PROSES MERGING SELESAI ===")
print(f"Total Baris Data (Sample) Sekarang: {len(df_final)}")
print("\nPreview Data (5 Baris Teratas):")
print(df_final.head())