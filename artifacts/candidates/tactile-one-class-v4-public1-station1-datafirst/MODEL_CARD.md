# Tactile Candidate V4 Data-First

## Status

`mobile_export_rejected`

Kandidat ini hanya melakukan instance segmentation satu kelas `tactile_paving`. Model belum aman untuk navigasi mandiri dan tidak mendeteksi orang, objek umum, lubang, rel, tepi peron, celah peron-kereta, arah belok, atau jarak.

## Reproducibility

- Candidate: `tactile-one-class-v4-public1-station1-datafirst`
- Dataset: `tactile-v4-public1-station1-datafirst`
- Dataset manifest: `data/training/manifests/tactile-v4-public1-station1-datafirst.json`
- Dataset manifest SHA-256 (canonical LF bytes): `f811b40cb354117723cfa125c9824fa2e2043c615ce096a11bbebe74e59493d4`
- Training mix: 1,607 public + 1,607 station entries; 178 public + 13 station validation entries
- Initialization: GuideTWSI SHA-256 `79f0bb39a354dd66d367bb5b97184df626c85f91568456e099e49a8cdbfcd878`
- `best.pt` SHA-256: `a47967425de2f9d6c7688a7ee941b165488083faaa656d82c4bbc92eff595f17`
- GPU: Tesla T4
- Ultralytics: `8.4.138`
- Seed: `42`
- Image size: `640`
- Batch: `8`
- Epochs: `59/80` (early stopping, patience `15`)
- Best epoch: `44`
- Training time: `12,785.0` seconds (3h 33m 05s)

## Training Validation

| Metric | Value |
| --- | ---: |
| Box precision | 89.89% |
| Box recall | 79.42% |
| Box mAP50 | 86.91% |
| Box mAP50-95 | 74.51% |
| Mask precision | 90.48% |
| Mask recall | 79.38% |
| Mask mAP50 | 86.92% |
| Mask mAP50-95 | 73.09% |

## Validation-Only Audit

Threshold `0.10` dipilih dan dikunci dari validation biasa sebelum protected test.

| Metric | Value |
| --- | ---: |
| Recall | 85.71% |
| Precision | 100.00% |
| Mean IoU | 42.10% |
| False-positive rate | 0.00% |
| Mean boundary F1 | 31.58% |
| Flagged cases | 3 (1 missed positive, 2 low IoU) |
| Median latency, Colab Tesla T4 | 214.99 ms |
| Median latency, local CPU | 481.26 ms |

Latency bergantung pada perangkat dan runtime. Angka tersebut tidak boleh dibandingkan sebagai perubahan model saja.
Sumber ringkas angka validation tersedia di `validation_audit_summary.json`.

## Protected Test

Protected ground truth tidak digunakan untuk training atau tuning. Evaluasi dijalankan satu kali setelah threshold dikunci.

| Metric | Result | Gate | Status |
| --- | ---: | ---: | --- |
| Recall | 81.82% (9 TP, 2 FN) | >= 90% | Gagal |
| Positive mean IoU | 61.20% | >= 75% | Gagal |
| False-positive rate | 33.33% (2 FP, 4 TN) | <= 50% | Lulus |
| Precision | 81.82% | Informasi | Tercatat |
| Median local CPU latency | 315.93 ms | Belum ditetapkan | Tercatat |

Karena recall dan positive mean IoU gagal memenuhi gate, kandidat ditolak untuk mobile export.

## Limitations And Safety

- Foto sumber trolley yang telah dikecualikan tetap tidak digunakan.
- Protected test tidak boleh digunakan untuk memperbaiki kandidat ini atau memilih threshold baru.
- Model objek umum, hazard khusus stasiun, depth terkalibrasi, temporal stability, dan decision layer `STOP`/`Uncertain` masih harus dibuat serta dievaluasi terpisah.
- Jangan menggunakan kandidat ini sebagai alat navigasi mandiri atau bukti bahwa berjalan di peron atau dekat rel aman.
