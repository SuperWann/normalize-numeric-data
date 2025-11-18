Memuat file heart.csv yang kamu upload.

Melakukan normalisasi (StandardScaler) pada kolom numerik.

Mencoba beberapa nilai k dan memilih k terbaik untuk Agglomerative berdasarkan silhouette score (hasil: k=2).

Mencoba beberapa nilai eps untuk DBSCAN dan memilih yang terbaik (hasil: eps=0.3 dari kandidat); DBSCAN menghasilkan beberapa klaster kecil + noise.

<------------- Menghasilkan visualisasi: ---------------->

Heatmap korelasi (matplotlib imshow).

PCA 2D scatter untuk Agglomerative dan DBSCAN.

Radar chart (polar) untuk rata-rata fitur tiap klaster (normalisasi 0–1 agar perbandingan jelas).

Menyimpan hasil dengan label klaster di /mnt/data/heart_clustered_results.csv.

Memberi interpretasi singkat: ukuran klaster dan 3 fitur paling berbeda dari rata-rata global untuk tiap klaster.