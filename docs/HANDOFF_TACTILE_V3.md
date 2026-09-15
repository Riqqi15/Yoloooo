# Handoff Model Tactile V4 Data-First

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
| Tactile segmentation | Checkpoint GuideTWSI | Menghasilkan mask jalur tactile/blind path | Kandidat V4 data-first 1:1 selesai tetapi ditolak gate protected test |
| Object detection umum | YOLO11 pretrained COCO | Mendeteksi orang, kursi, tas, koper, meja, kendaraan, dan objek umum lain | Belum diintegrasikan dan dievaluasi |
| Model hazard khusus stasiun | Dataset dan model khusus | Mendeteksi lubang, tepi peron, rel, celah peron-kereta, step-down/drop-off, dan penghalang di luar kelas COCO | Belum dilatih dan dievaluasi |
| Depth/distance estimation | Sensor depth atau estimasi yang dikalibrasi | Mengukur jarak hingga target observasi 5 meter | Belum dikalibrasi; sistem tidak boleh menyebut jarak meter |
| Decision layer | Fusi mask, objek, hazard, depth, dan status frame | Memilih `Lurus`, `Kiri`, `Kanan`, `STOP`, atau `Uncertain` | Belum diimplementasikan dan divalidasi sebagai sistem lengkap |

Objek yang memotong koridor tactile harus memicu peringatan. Hazard selalu mengalahkan arahan perjalanan. Confidence rendah, frame stale, kamera gagal, atau kondisi ambigu wajib menghasilkan `STOP` atau `Uncertain`. Deteksi orang, objek, lubang, rel, dan arah belok tetap pekerjaan yang belum selesai sampai model terkait dilatih, diintegrasikan, dan dievaluasi.

## Progres dan score terbaru

Kandidat V4 data-first rasio publik:station 1:1 selesai dilatih dan dievaluasi pada 15 September 2026. Training memakai Google Colab Tesla T4 selama 12.785 detik (3 jam 33 menit 05 detik), berhenti pada epoch 59 karena early stopping dari batas maksimum 80 epoch. Best checkpoint berasal dari epoch 44. Inisialisasi tetap memakai `models/guidetwsi/yolo11n_tactile.pt`, seed `42`, image size `640`, batch `8`, dan Ultralytics `8.4.138`.

Artefak kandidat: `artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst`. SHA-256 `best.pt`: `a47967425de2f9d6c7688a7ee941b165488083faaa656d82c4bbc92eff595f17`.

Manifest gabungan training yang direkonstruksi secara deterministik berada di `data/training/manifests/tactile-v4-public1-station1-datafirst.json`, dengan SHA-256 byte canonical LF `f811b40cb354117723cfa125c9824fa2e2043c615ce096a11bbebe74e59493d4`. Isinya mencatat 1.607 public train, 1.607 station train (45 unik, sisanya oversampling), 178 public validation, dan 13 station validation. Ringkasan audit validation lintas perangkat berada di `validation_audit_summary.json` dalam direktori kandidat.

### Training validation V4

| Metric | V3 2:1 | V4 data-first 1:1 | Perubahan V4 |
| --- | ---: | ---: | ---: |
| Mask precision | 94.11% | 90.48% | -3.63 pp |
| Mask recall | 76.80% | 79.38% | +2.58 pp |
| Mask mAP50 | 85.75% | 86.92% | +1.17 pp |
| Mask mAP50-95 | 73.01% | 73.09% | +0.08 pp |

### Validation-only audit V4

Threshold confidence `0.10` dipilih dari validation biasa dan dikunci sebelum protected test. Audit menghasilkan recall 85.71%, precision 100.00%, mean IoU 42.10%, false-positive rate 0.00%, dan mean boundary F1 31.58%. Terdapat tiga kasus yang ditandai: satu missed positive dan dua low IoU. Median latency adalah 214.99 ms pada Colab Tesla T4 dan 481.26 ms pada CPU lokal; perbedaan perangkat/runtime membuat angka latency tersebut tidak dapat dibandingkan sebagai perubahan model saja.

### Protected test V4

Protected test berisi 17 gambar: 11 positif dan 6 negatif. Protected ground truth tidak masuk training atau tuning. Evaluasi V4 dijalankan satu kali setelah threshold dikunci.

| Metric | V3 2:1 | V4 data-first 1:1 | Target | Status V4 |
| --- | ---: | ---: | ---: | --- |
| Mask recall | 100.00% | **81.82%** | >= 90% | Gagal |
| Positive mean IoU | 62.39% | **61.20%** | >= 75% | Gagal |
| Precision | 78.57% | **81.82%** | Informasi | Tercatat |
| False-positive rate | 50.00% | **33.33%** | <= 50% | Lulus |
| Median CPU latency | 105.1 ms | **315.9 ms** | Belum ditetapkan | Tercatat |

V4 menurunkan false-positive rate, tetapi recall dan positive mean IoU memburuk pada protected test. Kandidat V4 tetap **rejected / not mobile-ready**. Score ini hanya menilai segmentasi `tactile_paving`; score tidak membuktikan deteksi orang, objek umum, hazard stasiun, arah belok, atau jarak.

### Riwayat kandidat V3 2:1

Kandidat V3 2:1 dilatih pada 11 September 2026 menggunakan Tesla T4 selama 7.420,44 detik (2 jam 3 menit 40 detik). Training berhenti pada epoch 55. Artefaknya berada di `artifacts/candidates/tactile-one-class-v3-public2-station1`, dengan SHA-256 `best.pt` `acb3b61192ad4ca92cc05f00051b04287ad62d1931eed78930075e555027660c`.

Sebagai baseline historis, kandidat V3 4:1 memperoleh training mask mAP50 82.50%, protected recall 100.00%, dan protected mean IoU 56.41%. Angka lama ini dipertahankan untuk traceability, bukan sebagai score terbaru.

## Pekerjaan yang belum selesai

- Kandidat V4 belum memenuhi gate protected test; jangan tuning ulang kandidat yang sama menggunakan hasil protected.
- Tambah hard negative legal dan perbaiki polygon tanpa memakai protected ground truth untuk training atau tuning.
- Latih dan evaluasi model hazard khusus stasiun secara terpisah.
- Integrasikan YOLO11 COCO untuk objek umum, lalu ukur perilaku objek yang memotong koridor.
- Kalibrasi depth sebelum aplikasi menyebut jarak dalam meter.
- Implementasikan decision layer dengan prioritas hazard dan fallback `STOP`/`Uncertain`.
- Jalankan pengujian berulang dan uji pengguna terkontrol sebelum mempertimbangkan mobile export.

## Branch dan notebook

- Repository: `Riqqi15/Yoloooo`
- Branch: `main`
- Notebook terbaru: `notebooks/train_tactile_v4_data_first_colab.ipynb`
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
| `artifacts/candidates/tactile-one-class-v4-public1-station1-datafirst` | Kandidat V4 data-first 1:1 selesai dan ditolak gate |
| `data/training/manifests/tactile-v4-public1-station1-datafirst.json` | Manifest gabungan training V4 yang deterministik |
| `notebooks/train_tactile_v4_data_first_colab.ipynb` | Notebook training V4 dengan konfigurasi data-first |

ZIP publik memiliki SHA-256 `4796d2eea993f62b2db0934b3fe639c4d33b7bf481281509d33e3901c8dbd99e` dan tercatat berlisensi CC0/Public Domain. File besar disimpan melalui Git LFS. Mengganti ZIP mewajibkan pembaruan checksum, provenance, manifest, dan jumlah file secara bersamaan.

Foto sumber yang memiliki trolley sengaja dikeluarkan berdasarkan review pengguna. Jangan memasukkan kembali sumber trolley tersebut secara diam-diam. Trolley dan penghalang lain nantinya harus masuk ke dataset obstacle yang terpisah dan direview.

## Yang harus dilakukan penerus

1. Jangan menjalankan ulang protected test atau memilih threshold baru untuk checkpoint V4 saat ini.
2. Kumpulkan dan review data training/validation legal baru, terutama positive station yang sulit dan hard negative, tanpa memakai protected ground truth.
3. Perluas validation set secara immutable dan audit kebocoran scene atau near-duplicate antar-split.
4. Latih kandidat baru hanya setelah review data selesai; kunci konfigurasi dan threshold dari validation biasa.
5. Jalankan protected evaluation satu kali untuk checkpoint baru setelah seluruh keputusan tuning dikunci.
6. Kerjakan object detector, hazard model, depth calibration, dan decision layer sebagai komponen terpisah; score tactile tidak mewakili komponen tersebut.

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

### Selesai - perbandingan awal 4:1, 2:1, dan V4 data-first 1:1

- Kandidat 2:1 dilatih dengan konfigurasi terkunci dan bundle lulus validasi integritas.
- Threshold dipilih dari validation biasa, lalu protected test dijalankan satu kali.
- Kandidat 2:1 mengungguli 4:1 pada mask mAP dan protected mean IoU serta menurunkan false-positive rate.
- Kandidat V4 data-first 1:1 meningkatkan sedikit training mask mAP dan menurunkan protected false-positive rate, tetapi protected recall dan mean IoU tidak memenuhi gate.
- Semua kandidat tetap ditolak karena seluruh gate keselamatan belum lulus.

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
