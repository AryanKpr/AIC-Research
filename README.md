# Bit-flip faults in neural networks

AIC R&D project in the Digital System Design, Test, Verification and Fault Tolerance Research
Group (UC Davis). We inject single-bit faults into the stored weights of neural networks and
measure when they are masked, cause silent data corruption (SDC) or produce inf/NaN outputs.
The small networks here build and test the method for the main study on diffusion models.

## Research questions (main study)
- **RQ1.** Under randomly chosen persistent single-bit FP16 weight faults, how do the text
  encoder, UNet blocks and VAE decoder differ in their rates of human-validated semantic change
  and visual corruption?
- **RQ2.** With the same model and sampler, do more denoising steps reduce the effect of a
  transient fault injected at the same noise level and size?
- **RQ3.** Do conclusions from a small model hold for full Stable Diffusion 1.5?

## Progress
| Week | Work | Write-up | Notebook |
|---|---|---|---|
| 1 | Fault injection on an FP16 MLP (MNIST), 4,800 faults | [docs/week1_mlp.md](docs/week1_mlp.md) | `notebooks/week1_mlp.ipynb` |
| 2 | Small VGG trained on Fashion-MNIST and CIFAR-10, frozen and hashed | [docs/week2_training.md](docs/week2_training.md) | `notebooks/week2_train.ipynb` |
| 3 | VGG fault campaigns by bit and by layer, 11,200 faults per dataset | [docs/week3_vgg_results.md](docs/week3_vgg_results.md) | `notebooks/week3_campaign.ipynb` |
| 4 | Rerun saving which predictions change; graded SDC rates, borderline images, stored-bit split | [docs/week4_results.md](docs/week4_results.md), [tables](docs/week4_tables_run3.md) | `notebooks/week4_changed_images.ipynb` |
| — | Fact sheet: datasets, networks, weight sizes, exponent bits | [docs/datasets.md](docs/datasets.md) | — |

## Repository layout
```
docs/        write-ups, one per week, and the dataset fact sheet
src/         all code (run from the repo root: python src/<script>.py)
logs/        raw results (one row per fault), summaries and run metadata (JSON)
configs/     the sampled fault elements for each campaign
figures/     plots made by the analysis scripts
notebooks/   the Colab notebooks that ran each week
```

| Script | Week | Purpose |
|---|---|---|
| `common.py`, `train.py`, `test_flip.py`, `step4.py`, `campaign.py`, `analyze.py` | 1 | MLP: train, test the flip, one-weight walk-through, campaign, per-bit analysis |
| `seeds.py`, `models.py`, `data.py`, `train_cnn.py`, `check_cnn.py` | 2 | CNNs: seeds, architectures, datasets, train once, verify the saved weights |
| `faults.py`, `campaign_cnn.py`, `analyze_cnn.py` | 3 | CNN campaign and per-bit / per-layer analysis |
| `dataset_info.py` | 3 | Writes `docs/datasets.md` |
| `flips.py`, `analyze_week4.py` | 4 | Stores and loads the changed-image indices; graded SDC tables and figure |

## Reproducibility
- **Master seed `20261104`.** Every random choice comes from it through NumPy `SeedSequence`,
  one stream per purpose. Roles 0–3: week 1 MLP (training, step 4, two matrices). Role 4:
  CNN training seed. Role 5: CNN fault-element draw, one stream per layer.
- **Frozen weights.** GPU training is not bit-for-bit repeatable, so each CNN was trained once.
  Every script loads the weights through `load_trained()`, which refuses a file whose SHA-256
  differs from the training log.

  | Network | File | SHA-256 |
  |---|---|---|
  | VGG, Fashion-MNIST | `models/vgg_fmnist_fp32.pt` | `41bb17a5b5bc26b5cbcbcb3e80a9d43c807d05c8adf7425b284a171d8056765d` |
  | VGG, CIFAR-10 | `models/vgg_cifar10_fp32.pt` | `a60d257c4d2e68ac4531edc44b66eb6351f1d6a93ff80edd132141f4fba4a288` |

  The weight files are not in git (they are on the team's Google Drive, folder `aic_models`).
  Copy them into `models/` before running anything from week 2 on.
- **Environment.** Google Colab, Tesla T4 GPU, versions pinned in `requirements.txt`
  (week 1 ran on torch 2.11.0; see its write-up). Reruns are identical within one Colab setup.
  A later session with the same GPU type and versions can change near-tied predictions, so
  compare campaigns with SDC ≥ 10 rather than SDC ≥ 1
  ([week 4](docs/week4_results.md), section 7).

## Quick start (Colab, T4 GPU)
```bash
git clone https://github.com/AryanKpr/AIC-Research.git && cd AIC-Research
# copy the two .pt files from Drive into models/, then:
python src/check_cnn.py                    # both lines must say "SHA ok"
python src/dataset_info.py                 # regenerates docs/datasets.md
python src/analyze_cnn.py vgg cifar10 run1 # regenerates week 3 tables and figures
python src/analyze_week4.py run3           # regenerates week 4 tables and figure
```
Each write-up lists the commands that reproduce its own results.

## Working conventions
- `git pull` before you start; one person edits a given file at a time.
- Commit messages say what changed (for example "Week 3: per-layer heatmaps"), not "updates".
- Never commit `.pt` files, datasets or tokens. Clear notebook outputs that show a token.
- New weeks go in `docs/weekN_<topic>.md` and `notebooks/weekN_<topic>.ipynb`.

## Team
Aryan Kapoor, Jai Totla. Mentor: Parnian Kamran. PI: Prof. Hussain Al-Asaad.
