# Mini Project: Prediksi Kelulusan Siswa

## Tujuan
Memprediksi apakah siswa lulus mata pelajaran matematika (nilai akhir G3 >= 10 dari 20), agar siswa berisiko bisa didampingi lebih awal.

## Instalasi dan menjalankan
    pip install -r requirements.txt
    python train_model.py          # melatih ulang dan membuat model_siswa.joblib
    streamlit run app_streamlit.py

## Struktur
- `train_model.py`: pelatihan, baseline, dan evaluasi
- `app_streamlit.py`: aplikasi
- `data/student-mat.csv`: data
- `model_siswa.joblib`: pipeline terlatih
- `notebook/`: notebook praktikum (Kegiatan 1-7)

## Sumber data
Student Performance Dataset (P. Cortez dan A. Silva, 2008), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance
Salinan CSV diambil dari https://github.com/arunk13/MSDA-Assignments (IS607Fall2015/Assignment3).

## Hasil (data uji 79 siswa)
| Model | Akurasi | F1 (lulus) | Recall tidak lulus |
|---|---|---|---|
| Baseline (kelas mayoritas) | 0,671 | 0,803 | 0,000 |
| Random Forest | 0,861 | 0,889 | 0,923 |

## Keterbatasan
- Hanya 395 siswa dari dua sekolah di Portugal; belum tentu berlaku di Indonesia.
- Sangat bergantung pada nilai G1 dan G2; tanpa keduanya akurasi uji 0,646, di bawah baseline.
- Hasil hanya alat bantu, bukan dasar keputusan tentang siswa.
