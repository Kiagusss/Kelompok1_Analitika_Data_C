import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load data mentah (sebelum di-scaling)
df = pd.read_csv('Data_Pariwisata_Bulanan.csv')
features = ['TPK', 'Lama_Menginap', 'Total_Wisatawan']

# 2. Visualisasi 1: Distribusi Data (Histogram & KDE)
plt.figure(figsize=(15, 5))
for i, col in enumerate(features):
    plt.subplot(1, 3, i+1)
    sns.histplot(df[col], kde=True, color='skyblue')
    plt.title(f'Distribusi {col}')
plt.tight_layout()
plt.show() # Screenshot ini buat nunjukin sebaran data lu

# 3. Visualisasi 2: Matriks Korelasi (Heatmap)
plt.figure(figsize=(8, 6))
sns.heatmap(df[features].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Matriks Korelasi Antar Variabel')
plt.show() 