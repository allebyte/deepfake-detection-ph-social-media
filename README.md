# Comparative Analysis of AI-Driven Models for Detecting Deepfake Videos in the Philippine Social Media

Undergraduate Computer Science thesis repository (San Pablo Colleges, College of Computer Studies) by **Nica Joy Catipon** and **Ellaine B. Emralino**.

Evaluates five open-source deepfake detectors—**EfficientNet-B0**, **Xception**, **CNN+LSTM**, **GenConViT-ED**, and **FakeFormer-S**—across clean and FFmpeg-degraded benchmark splits (`test_180`, *N* = 180 drawn across FaceForensics++, Celeb-DF, and DFDC) and an exploratory Philippine social media set (`ph_in_the_wild`, *N* = 20), using *K* = 16 uniformly sampled facial frames per video.

## December 13, 2026 Post-Fix Update

During post-validation auditing, the evaluation logic (executed inside `notebooks/00_Setup_and_Training.ipynb` via the shared `video_fake_prob` helper, corresponding to the `evaluate_models.py` and `evaluate_ph.py` modules documented in the validation addendum) was corrected so **GenConViT-ED** extracts its class-1 (deepfake) probability using 2-class softmax (`[:, 1]`) rather than averaging logistic sigmoid outputs across both logits.

- Single-logit architectures (**EfficientNet-B0**, **Xception**, **CNN+LSTM**, **FakeFormer-S**) produced identical predictions.
- No model checkpoints (`genconvit_fold0_best.pth`–`genconvit_fold4_best.pth`), hyperparameters, dataset manifests (`test_180.csv`, `ph_test.csv`), or *K* = 16 face-crop tensors were modified or retrained.
- All benchmark tables, inferential statistics, plots in `results/`, and Tesla T4 latency benchmarks were regenerated on December 13, 2026. Pre-fix outputs are archived offline outside this repository (`10_RESULTS/backup_pre_softmax_fix/`).

## Repository Layout

| Path | Role |
| :--- | :--- |
| `notebooks/00_Setup_and_Training.ipynb` | Colab setup, preprocessing, 5-fold training, evaluation (`video_fake_prob`), statistical tests, and Tesla T4 profiling |
| `src/prepare_ph_dataset.py` | Philippine social media dataset preparation script |
| `results/` | Post-fix December 13, 2026 CSV summaries and 300-DPI plots, plus unchanged 5-fold training CV summaries and `ph_pairs_preview.jpg` |
| `metadata/` | Dataset split metadata files |
| `logs/` | Training logs |

## Post-Fix Results Summary (December 13, 2026)

### 5-Fold Mean ROC-AUC Across Evaluation Conditions

| Architecture | Clean (`test_180`) | Tier 1 Moderate | Tier 2 Heavy | Philippine Set (`ph_in_the_wild`, *N* = 20) |
| :--- | :---: | :---: | :---: | :---: |
| EfficientNet-B0 | 0.8491 | 0.7694 | 0.6053 | 0.6540 |
| Xception | **0.9593** | **0.8793** | 0.6576 | **0.6840** |
| CNN+LSTM | 0.8015 | 0.7194 | 0.5389 | 0.6240 |
| GenConViT-ED | 0.8554 | 0.8127 | 0.6700 | 0.6240 |
| FakeFormer-S | 0.8069 | 0.7814 | **0.7122** | 0.6080 |

- **Clean accuracy (5-fold mean):** Xception 89.00% (*SD* = 1.64%; ensemble 92.78%, ensemble AUC 0.9726), EfficientNet-B0 78.56% ± 3.01%, GenConViT-ED 77.67% ± 3.27% (ensemble AUC 0.8885), FakeFormer-S 74.11% ± 3.06%, CNN+LSTM 73.33% ± 2.86%.
- **Omnibus & post-hoc inference (α = .05, *df* = 4):** Cochran's *Q* was significant on Clean (*Q* = 32.0750, *p* = 1.85 × 10⁻⁶), Tier 1 (*Q* = 13.3333, *p* = .0098), and Tier 2 (*Q* = 15.5523, *p* = .0037), and non-significant on `ph_in_the_wild` (*Q* = 1.1765, *p* = .8820). After Holm–Bonferroni adjustment, Xception outperformed all four peers on Clean (Holm *p* ≤ 2.51 × 10⁻⁴), Tier 1 pairwise gaps were non-significant (Holm *p* = .0549–.0878), and FakeFormer-S outperformed CNN+LSTM on Tier 2 (Holm *p* = .0155).

### Computational Efficiency Profile (NVIDIA Tesla T4, 16 GB VRAM, *K* = 16 Frames)

| Architecture | Input (px) | Latency (ms/video) | Model Size (MB) | Trainable Params | Weight RAM (MB) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| EfficientNet-B0 | 224 × 224 | 20.11 | 15.58 | 4.01M (4,008,829) | 15.29 | 217.59 |
| Xception | 299 × 299 | 142.23 | 79.68 | 20.81M (20,809,001) | 79.38 | 696.12 |
| CNN+LSTM | 224 × 224 | 22.89 | 21.58 | 5.58M (5,582,717) | 21.30 | 223.60 |
| GenConViT-ED | 224 × 224 | 169.79 | 211.27 | 55.35M (55,345,628) | 211.13 | 464.83 |
| FakeFormer-S | 112 × 112 | 61.06 | 81.86 | 21.44M (21,444,865) | 81.81 | 147.81 |
