import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

# 1. LOAD DATA & SCALING
df = pd.read_csv('Data_Pariwisata_Bulanan.csv')
X = df[['TPK', 'Lama_Menginap', 'Total_Wisatawan']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. JALANKAN HIERARCHICAL K=3 (Sang Juara)
hc = AgglomerativeClustering(n_clusters=3)
df['Cluster'] = hc.fit_predict(X_scaled)

# 3. HITUNG RATA-RATA (CENTROID) TIAP CLUSTER DARI DATA ASLI
centroid = df.groupby('Cluster')[['TPK', 'Lama_Menginap', 'Total_Wisatawan']].mean().round(2)

print("="*70)
print(" KARAKTERISTIK (RATA-RATA) MASING-MASING CLUSTER")
print("="*70)
print(centroid)
print("="*70)

# Tambahan: Hitung ada berapa baris data (bulan) di tiap cluster
jumlah_anggota = df['Cluster'].value_counts().sort_index()
print("\nJUMLAH ANGGOTA (BARIS DATA) TIAP CLUSTER:")
print(jumlah_anggota)