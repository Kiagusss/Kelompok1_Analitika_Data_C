import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# 1. LOAD DATA & SCALING
df = pd.read_csv('Data_Pariwisata_Bulanan.csv')
X = df[['TPK', 'Lama_Menginap', 'Total_Wisatawan']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("="*85)
print(f"{'EVALUASI K-MEANS CLUSTERING':^85}")
print("="*85)
print(f"{'Nilai K':<10} | {'Silhouette (Makin BESAR Bagus)':<30} | {'DBI (Makin KECIL Bagus)':<20} | {'CHI (Makin BESAR Bagus)'}")
print("-" * 85)
for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    chi = calinski_harabasz_score(X_scaled, labels)
    print(f"K={k:<8} | {sil:<30.4f} | {dbi:<20.4f} | {chi:.4f}")

print("\n" + "="*85)
print(f"{'EVALUASI HIERARCHICAL CLUSTERING (AGGLOMERATIVE)':^85}")
print("="*85)
print(f"{'Nilai K':<10} | {'Silhouette (Makin BESAR Bagus)':<30} | {'DBI (Makin KECIL Bagus)':<20} | {'CHI (Makin BESAR Bagus)'}")
print("-" * 85)
for k in range(2, 7):
    hc = AgglomerativeClustering(n_clusters=k)
    labels = hc.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    chi = calinski_harabasz_score(X_scaled, labels)
    print(f"K={k:<8} | {sil:<30.4f} | {dbi:<20.4f} | {chi:.4f}")

print("\n" + "="*85)
print(f"{'EVALUASI DBSCAN (AUTO CLUSTERING)':^85}")
print("="*85)
dbscan = DBSCAN(eps=0.8, min_samples=10)
labels_dbscan = dbscan.fit_predict(X_scaled)
n_clusters_dbscan = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)

if n_clusters_dbscan > 1:
    sil_db = silhouette_score(X_scaled, labels_dbscan)
    dbi_db = davies_bouldin_score(X_scaled, labels_dbscan)
    chi_db = calinski_harabasz_score(X_scaled, labels_dbscan)
    print(f"Terbentuk {n_clusters_dbscan} Cluster | Silhouette: {sil_db:.4f} | DBI: {dbi_db:.4f} | CHI: {chi_db:.4f}")
else:
    print("DBSCAN gagal membentuk cluster yang valid (terlalu banyak noise).")
print("="*85)