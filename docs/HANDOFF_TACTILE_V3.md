# Handoff Model Tactile V3

Dokumen ini adalah sumber konteks utama untuk teman atau Codex yang melanjutkan pekerjaan. Baca seluruh dokumen sebelum mengubah data, training, evaluasi, atau integrasi mobile.

## Tujuan produk

Target akhirnya adalah aplikasi kamera mobile yang membantu pengguna tunanetra:

- tetap mengikuti jalur tactile/blind pedestrian path;
- mendapat arahan `Lurus`, `Belok kiri`, atau `Belok kanan` setelah arah stabil;
- mengetahui orang atau penghalang yang memotong koridor berjalan;
- menerima perintah `STOP` saat ada lubang, drop-off, tepi peron, rel, atau celah kereta;
- menggunakan target observasi hingga **5 meter** jika ada depth dan kalibrasi yang memadai;
- menyelesaikan demo terkontrol hingga masuk gerbong Commuter.

Lima meter adalah target observasi, bukan jaminan keselamatan dari kamera monokular. Melintasi celah peron–kereta harus membutuhkan konfirmasi pengguna atau pengawasan manusia. Hazard selalu mengalahkan instruksi arah. Data hilang, frame basi, confidence rendah, atau keadaan ambigu harus menghasilkan `STOP` atau `Uncertain`.

## Batas model yang sedang dikerjakan

Model saat ini adalah instance segmentation satu kelas: `tactile_paving`. Model ini hanya ditargetkan menghasilkan mask koridor tactile yang stabil. Model ini belum mendeteksi orang, penghalang, lubang, tepi peron, rel, pintu kereta, celah kereta, arah belok, atau jarak.

Fungsi-fungsi tersebut memerlukan model hazard/obstacle terpisah, depth atau distance estimation, temporal stability, dan decision layer. Karena itu kandidat saat ini berstatus **not mobile-ready** sampai seluruh gate terkait lulus.

## Arsitektur target multi-model

Checkpoint `models/guidetwsi/yolo11n_tactile.pt` hanya pretrained untuk segmentasi satu kelas `tactile_paving`. Checkpoint ini tidak otomatis mendeteksi orang atau semua objek. Sistem lengkap memerlukan komponen terpisah berikut:

| Komponen | Model atau sumber | Tanggung jawab | Status |
| --- | --- | --- | --- |
| Tactile segmentation | Checkpoint GuideTWSI | Menghasilkan mask jalur tactile/blind path | Kandidat 2:1 selesai tetapi ditolak gate protected test |
| Object detection umum | YOLO11 pretrained COCO | Mendeteksi orang, kursi, tas, koper, meja, kendaraan, dan objek umum lain | Belum diintegrasikan dan dievaluasi |
| Model hazard khusus stasiun | Dataset dan model khusus | Mendeteksi lubang, tepi peron, rel, celah peron-kereta, step-down/drop-off, dan penghalang di luar kelas COCO | Belum dilatih dan dievaluasi |
| Depth/distance estimation | Sensor depth atau estimasi yang dikalibrasi | Mengukur jarak hingga target observasi 5 meter | Belum dikalibrasi; sistem tidak boleh menyebut jarak meter |
| Decision layer | Fusi mask, objek, hazard, depth, dan status frame | Memilih `Lurus`, `Kiri`, `Kanan`, `STOP`, atau `Uncertain` | Belum diimplementasikan dan divalidasi sebagai sistem lengkap |

Objek yang memotong koridor tactile harus memicu peringatan. Hazard selalu mengalahkan arahan perjalanan. Confidence rendah, frame stale, kamera gagal, atau kondisi ambigu wajib menghasilkan `STOP` atau `Uncertain`. Deteksi orang, objek, lubang, rel, dan arah belok tetap pekerjaan yang belum selesai sampai model terkait dilatih, diintegrasikan, dan dievaluasi.

## Progres dan score terbaru

Kandidat pembanding 2:1 selesai dilatih dan dievaluasi pada 11 September 2026. Training memakai Google Colab Tesla T4 selama 7.420,44 detik (2 jam 3 menit 40 detik), berhenti pada epoch 55 karena early stopping dari batas maksimum 80 epoch. Inisialisasi tetap memakai `models/guidetwsi/yolo11n_tactile.pt`, seed `42`, image size `640`, batch `8`, dan Ultralytics `8.4.138`.

Artefak kandidat: `artifacts/candidates/tactile-one-class-v3-public2-station1`. SHA-256 `best.pt`: `acb3b61192ad4ca92cc05f00051b04287ad62d1931eed78930075e555027660c`.

### Training validation

| Metric | Kandidat 4:1 | Kandidat 2:1 | Perubahan 2:1 |
| --- | ---: | ---: | ---: |
| Box precision | 90.05% | 89.61% | -0.44 pp |
| Box recall | 73.54% | 79.04% | +5.50 pp |
| Box mAP50 | 83.78% | 85.45% | +1.67 pp |
| Box mAP50-95 | 69.84% | 72.95% | +3.11 pp |
| Mask precision | 89.58% | 94.11% | +4.53 pp |
| Mask recall | 73.85% | 76.80% | +2.95 pp |
| Mask mAP50 | **82.50%** | **85.75%** | **+3.25 pp** |
| Mask mAP50-95 | **69.79%** | **73.01%** | **+3.22 pp** |

### Protected test

Protected test berisi 17 gambar: 11 positif dan 6 negatif. Threshold confidence `0.05` dipilih dari validation biasa lalu dikunci sebelum satu kali evaluasi protected. Protected ground truth tidak masuk training atau tuning.

| Metric | Kandidat 4:1 | Kandidat 2:1 | Target | Status 2:1 |
| --- | ---: | ---: | ---: | --- |
| Mask recall | 100.00% | **100.00%** | >= 90% | Lulus |
| Positive mean IoU | 56.41% | **62.39%** | >= 75% | Gagal |
| Precision | 64.71% | **78.57%** | Informasi | Tercatat |
| False-positive rate | 100.00% | **50.00%** | <= 50% | Lulus di batas |
| Median CPU latency | 92.1 ms | **105.1 ms** | Belum ditetapkan | Sementara |

Kandidat 2:1 memperbaiki overlap mask dan mengurangi false positive, tetapi positive mean IoU masih 12,61 poin persentase di bawah gate. Hasil keseluruhan tetap **rejected / not mobile-ready**. Score ini hanya menilai segmentasi `tactile_paving`; score tidak membuktikan deteksi orang, objek umum, hazard stasiun, arah belok, atau jarak.

## Pekerjaan yang belum selesai

- Tambah hard negative legal dan perbaiki polygon tanpa memakai protected ground truth untuk training atau tuning.
- Latih dan evaluasi model hazard khusus stasiun secara terpisah.
- Integrasikan YOLO11 COCO untuk objek umum, lalu ukur perilaku objek yang memotong koridor.
- Kalibrasi depth sebelum aplikasi menyebut jarak dalam meter.
- Implementasikan decision layer dengan prioritas hazard dan fallback `STOP`/`Uncertain`.
- Jalankan pengujian berulang dan uji pengguna terkontrol sebelum mempertimbangkan mobile export.

## Branch dan notebook

- Repository: `Riqqi15/Yoloooo`
- Branch: `main`
- Notebook: `notebooks/train_tactile_v3_public_colab.ipynb`
- Ultralytics: `8.4.138`
- Seed: `42`
- Image size: `640`
- Epoch maksimum: `80`
- Batch: `8`
- Device wajib: CUDA GPU

Notebook harus tetap bersih, tanpa output tersimpan, tanpa cell percobaan, tanpa upload manual, dan tanpa akses ke protected ground truth. Dari runtime Colab baru, pilih GPU lalu jalankan semua cell secara berurutan.

## Inventaris data dan artefak

| Path | Isi |
| --- | --- |
| `models/guidetwsi/yolo11n_tactile.pt` | Checkpoint awal GuideTWSI |
| `data/public/guidetwsi-rbar-v1/guidetwsi-rbar-v1.zip` | Cache publik immutable, 3.960 file, 345.332.596 byte |
| `data/public/guidetwsi-rbar-v1/sha256.txt` | SHA-256 ZIP publik |
| `data/public/guidetwsi-rbar-v1/provenance.json` | Provenance sumber publik |
| `data/training/manifests/guidetwsi-rbar-2k-v1.json` | Manifest seleksi publik |
| `artifacts/datasets/station-tactile-v2` | Dataset station yang sudah direview |
| `artifacts/candidates/tactile-one-class-v3-public4-station1` | Kandidat 4:1 selesai dan ditolak gate |
| `artifacts/candidates/tactile-one-class-v3-public2-station1` | Kandidat 2:1 selesai dan ditolak gate |

ZIP publik memiliki SHA-256 `4796d2eea993f62b2db0934b3fe639c4d33b7bf481281509d33e3901c8dbd99e` dan tercatat berlisensi CC0/Public Domain. File besar disimpan melalui Git LFS. Mengganti ZIP mewajibkan pembaruan checksum, provenance, manifest, dan jumlah file secara bersamaan.

Foto sumber yang memiliki trolley sengaja dikeluarkan berdasarkan review pengguna. Jangan memasukkan kembali sumber trolley tersebut secara diam-diam. Trolley dan penghalang lain nantinya harus masuk ke dataset obstacle yang terpisah dan direview.

## Yang harus dilakukan penerus

1. Buka notebook dari branch `main` di Google Colab.
2. Pilih runtime GPU dan pastikan `torch.cuda.is_available()` bernilai benar.
3. Pilih **Jalankan semua**. Notebook akan mengambil LFS yang diperlukan, memeriksa checksum ZIP, mengekstrak 3.960 file, membangun dataset 2:1, lalu training.
4. Jangan mengubah rasio, seed, split, threshold, atau hyperparameter dalam eksperimen pembanding pertama.
5. Setelah selesai, pastikan bundle berisi `best.pt`, `metrics.json`, `training_config.json`, `MODEL_CARD.md`, dan `sha256.txt`.
6. Unduh `tactile-one-class-v3-public2-station1.zip` dari cell terakhir.
7. Kirim ZIP kandidat kepada pemilik repository. Jangan mengunggah protected ground truth ke Colab atau GitHub.
8. Pemilik repository menjalankan protected evaluation lokal satu kali menggunakan threshold yang dipilih dari validation biasa.
9. Bandingkan kandidat 2:1, kandidat 4:1, dan baseline memakai seluruh gate di bawah.

## Gate sebelum mobile export

Semua syarat berikut wajib lulus bersamaan:

- candidate bundle lengkap dan checksum valid;
- class map hanya `tactile_paving` dan sesuai pipeline;
- protected/local-test mask recall >= 0.90;
- protected/local-test positive mean IoU >= 0.75;
- protected/local-test false-positive rate <= baseline 0.50;
- kandidat mengalahkan baseline tanpa class mismatch;
- failure case dicatat di model card;
- nol critical miss dalam 20 pengulangan untuk jalur lurus, jalur tertutup orang/tas, belok kiri/kanan, dan yellow non-tactile hard negative.

Training mAP tinggi, file export berhasil dibuat, atau satu demo berhasil bukan bukti bahwa gate telah lulus.

## Roadmap improvement

### Selesai — perbandingan awal 4:1 dan 2:1

- Kandidat 2:1 dilatih dengan konfigurasi terkunci dan bundle lulus validasi integritas.
- Threshold dipilih dari validation biasa, lalu protected test dijalankan satu kali.
- Kandidat 2:1 mengungguli 4:1 pada mask mAP dan protected mean IoU serta menurunkan false-positive rate.
- Kedua kandidat tetap ditolak karena seluruh gate keselamatan belum lulus.

### P0 — perbaiki false positive dan mask

- Prioritaskan hard negative legal: ubin kuning biasa, garis cat, marka peron, sambungan lantai, bayangan, rel, tepi peron, dan tekstur berulang mirip tactile.
- Audit polygon untuk jalur tipis/jauh, belokan, persimpangan, perspective narrowing, partial visibility, occlusion, low light, blur, glare, dan cropped path.
- Jangan menyalin gambar atau label protected test ke training. Cari contoh training baru yang secara visual serupa.
- Gunakan augmentasi yang realistis dan tidak merusak geometri tactile.

### P1 — perkuat data dan evaluasi

- Perluas validation station; manifest station saat ini hanya memiliki 13 contoh validation.
- Pisahkan data berdasarkan station, source group, atau capture sequence dan audit hash/near-duplicate agar scene terkait tidak bocor antar-split.
- Beri tag skenario dan laporkan metric per kondisi: lurus, belok, persimpangan, jauh, occlusion, gelap, blur, glare, permukaan kuning non-tactile, tepi peron, dan ramai.
- Perluas protected set dari 17 gambar sambil menjaganya immutable dan tidak dapat diakses notebook training.
- Ulangi konfigurasi pemenang dengan seed tambahan ketika kuota GPU tersedia.
- Simpan overlay kegagalan dan bedakan model error, label error, serta scene ambigu.
- Catat image-level false-positive rate dan jumlah region false positive.

### P1 — validasi navigasi video

- Buat walkable corridor dari mask hanya setelah gate segmentasi lulus.
- Butuhkan minimal tiga frame confident berturut-turut sebelum mengumumkan belok.
- Catat direction accuracy, path-departure rate, hazard recall, false alarm per menit, warning lead time, stale-frame detection, end-to-end latency, dan recovery setelah occlusion.
- Uji 20 kali per skenario; nilai rata-rata tidak boleh menyembunyikan critical failure.
- Uji target 5 meter dengan jarak terukur, tinggi/sudut kamera berbeda, siang/malam, motion blur, dan beberapa HP.

### P2 — tambahkan komponen keselamatan

- Tambahkan detector orang/obstacle terpisah dan cek apakah deteksinya memotong koridor tactile.
- Buat kelas/model terpisah untuk lubang/drop-off, tepi peron/rel, pintu kereta, dan celah peron–kereta.
- Tambahkan depth terkalibrasi sebelum memberikan peringatan berbasis meter.
- Sediakan state audio/haptic yang berbeda: `Straight`, `Left`, `Right`, `Obstacle`, `STOP`, dan `Uncertain`.
- Benchmark langsung di HP: inference, camera pipeline, thermal throttling, memori, baterai, audio/haptic delay, serta kesetaraan FP32/FP16/INT8.

### P2 — validasi pengguna dan governance

- Rancang instruksi bersama pengguna blind/low-vision; uji bertahap dari video, mock route, closed route, protected platform simulation, lalu station trial berizin dan diawasi.
- Jangan memulai live test di dekat rel aktif. Gunakan sighted safety observer, exclusion zone, prosedur berhenti, dan manual override.
- Uji hujan, gelap, refleksi, crowd, kamera tertutup, frame drop, overheating, low battery, loss of depth, dan out-of-distribution scene. Semua degradasi harus fail closed.
- Lindungi wajah, suara, dan metadata lokasi; dapatkan informed consent untuk studi pengguna.
- Versioning wajib mencakup dataset, manifest, model, threshold, calibration profile, dan decision rules.
- Pertahankan provenance/lisensi, automated integrity checks, failure log, regression set, rollback, dan kill switch.

## Batas keselamatan

Ini adalah riset/prototipe offline. Jangan memakai kandidat sekarang sebagai alat navigasi mandiri atau sebagai bukti bahwa berjalan di peron/rel aman. Mobile integration tetap ditunda sampai segmentation gate lulus; hazard model dan supervised system testing tetap wajib sesudahnya.
