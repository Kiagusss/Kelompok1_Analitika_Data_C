import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# 1. LOAD DATA & SCALING

df = pd.read_csv('Data_Pariwisata_Bulanan.csv')
X = df[['TPK', 'Lama_Menginap', 'Total_Wisatawan']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 2. EKSEKUSI MODEL SANG JUARA (Hierarchical K=3)

hc = AgglomerativeClustering(n_clusters=3)
# Masukkan hasil label cluster langsung ke dalam tabel data asli kita
df['Cluster'] = hc.fit_predict(X_scaled) 


# 3. VISUALISASI GRAFIK 3D (BUAT SCREENSHOT LAPORAN)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Bikin titik-titik scatter 3D, warnanya dipisah berdasarkan hasil Cluster
scatter = ax.scatter(X_scaled[:, 0], X_scaled[:, 1], X_scaled[:, 2], 
                     c=df['Cluster'], cmap='viridis', s=60, alpha=0.8, edgecolors='w')

# Percantik tampilan grafik
ax.set_title('Visualisasi 3D Hierarchical Clustering (K=3)\nPemetaan Pariwisata 38 Provinsi', fontsize=14, pad=20)
ax.set_xlabel('Tingkat Penghunian Kamar (Scaled)')
ax.set_ylabel('Lama Menginap (Scaled)')
ax.set_zlabel('Total Wisatawan (Scaled)')

# Tambahin keterangan warna (Legend)
legend1 = ax.legend(*scatter.legend_elements(), title="Klaster")
ax.add_artist(legend1)

plt.tight_layout()
plt.show() # Ini bakal memunculkan pop-up grafiknya


# 4. REKAP ANGGOTA CLUSTER (BAHAN BAKU BAB 5)

print("\n" + "="*60)
print(" REKAP DISTRIBUSI PROVINSI KE DALAM CLUSTER (SELAMA 12 BULAN)")
print("="*60)

# Bikin tabel tabulasi silang: Provinsi vs Cluster
rekap_provinsi = pd.crosstab(df['Provinsi'], df['Cluster'])
print(rekap_provinsi)
print("="*60)