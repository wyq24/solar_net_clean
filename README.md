# SolarCleanNet

**Solar-dedicated neural imaging for full-disk microwave radio interferometry.**

SolarCleanNet (SNC) combines learned image updates with repeated feedback through a radio-interferometric measurement operator. It adapts the R2D2/R3D3 residual-series framework with U-WDSR networks and solar-specific losses for the extended disk and bright compact structures.

[Read the preprint](paper/SolarCleanNet__A_Fast_Neural_Imager_for_Full_disk_Microwave_Spectroscopy_with_FASR.pdf) · [Data format](docs/DATA_FORMAT.md) · [Release scope](docs/RELEASE_SCOPE.md) · [Report an issue](https://github.com/wyq24/solar_net_clean/issues)

> **Release status:** This repository contains the main research implementation and the earlier FASR workshop training recipe. It includes source code and the draft preprint, but **does not include datasets or trained checkpoints**. The workshop recipe is not the final six-anchor experiment configuration reported in the preprint. See [release scope and reproducibility](docs/RELEASE_SCOPE.md) before comparing results.

## Method

Starting from a dirty image and an initial image estimate, each stage predicts an image correction. The measurement operator projects the updated estimate back into visibility space and produces the residual supplied to the next learned update. Training proceeds stage by stage, using reconstruction/residual products from the preceding stage.

```mermaid
flowchart LR
    D[Dirty image + initial estimate] --> N1[N1: initial reconstruction]
    N1 --> R1[Visibility-operator residual]
    R1 --> N2[N2: refinement]
    N2 --> R2[Visibility-operator residual]
    R2 --> N3[N3: bright-source refinement]
    N3 --> R3[Visibility-operator residual]
    R3 --> N4[N4: active-region booster]
    N4 --> O[Reconstruction + residual FITS]
```

The included training recipe selects these implementations:

| Stage | Model profile | Main implementation | Purpose |
| --- | --- | --- | --- |
| N1 | `start_vis` | `src/model/R2D2_model.py` | Initial image reconstruction |
| N2 | `start_vis` | `src/model/R2D2_model.py` | Refine the preceding estimate |
| N3 | `residual` | `src/model/R2D2_model_residual.py` | Bright-source residual refinement |
| N4 | `booster_aggressive` | `src/model/R2D2_model_residual_booster_aggressive.py` | Active-region correction |

Each model's corresponding loss is in `src/model/`. The NUFFT operator is implemented in `src/lib/operator.py`, with data loading and weighting in `src/utils/io_model.py`.

## Preprint

**SolarCleanNet: A Solar-dedicated Deep-learning Method for High-fidelity Radio Interferometric Imaging**
Draft version dated December 8, 2026, as printed in the supplied PDF.

The draft studies a simulated 120-antenna FASR configuration over 52 frequencies from 1.1 to 17.7 GHz on a 1024 × 1024 image grid. It reports the following results for its experiment setup:

| Measurement | Reported result |
| --- | --- |
| Fidelity gain over a solar-retrained R2D2 baseline, in the 0.5–0.9 peak-brightness band | 26% at 9.9 GHz; 36% at 14.4 GHz |
| Fidelity gain over multi-scale CLEAN, in the same band | 47% at 9.9 GHz; 67% at 14.4 GHz |
| Reconstruction with resident weights on one A100 | 1.76 s per frequency for four stages; 0.89 s for two stages |
| Full 52-frequency cube from prepared inputs on one GPU | 101 s |

These are manuscript results, not benchmarks rerun for this source release. Read the PDF for the evaluation protocol, resolution matching, timing boundaries, and limitations. The PDF is provided unchanged; its filename retains an earlier title and its author line still contains the placeholder “Authors.”

## Installation

Use **Python 3.10–3.12** in a fresh environment. Linux with an NVIDIA CUDA GPU is the intended training platform. CPU execution is useful for diagnostics; full-size training is computationally demanding. The code does not explicitly select Apple's MPS backend.

```bash
git clone https://github.com/wyq24/solar_net_clean.git
cd solar_net_clean
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

For Linux with CUDA 12.1, install the matching PyTorch and torchvision wheels, then the remaining requirements:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For a CPU environment on Linux, use `--index-url https://download.pytorch.org/whl/cpu` in the first command. On an Apple Silicon Mac, omit `--index-url`. Other supported combinations are listed in the [official PyTorch installation archive](https://pytorch.org/get-started/previous-versions/).

The scientific package versions in `requirements.txt` follow the preprint's software list. Supporting dependencies are constrained separately; this file is not a complete environment lockfile. CASA is not needed for training with prepared FITS/MAT products. The optional MeasurementSet conversion script requires `python-casacore` in an appropriate radio-astronomy environment.

Check imports and the command-line entry points:

```bash
python -c "import torch, lightning, torchkbnufft; print('CUDA available:', torch.cuda.is_available())"
python scripts/train_fasr_workshop.py --help
python src/imager_dup_reuse_ckpt.py --help
```

## Prepare the data

Supply prepared FITS images and processed MAT operator data under a data root such as `data/sun_spw42`. Every split uses matching sample identifiers:

```text
data/sun_spw42/
├── trainingset_fullnumpy/          # <sample>_gdth.fits
├── trainingset_fullnumpy_dirty/    # <sample>_dirty.fits
├── trainingset_fullnumpy_PSF/      # <sample>_PSF.fits
├── trainingset_fullnumpy_mat/      # <sample>.mat
├── validationset_fullnumpy/        # same four-directory pattern
├── validationset_fullnumpy_dirty/
├── validationset_fullnumpy_PSF/
├── validationset_fullnumpy_mat/
├── testset_fullnumpy/
├── testset_fullnumpy_dirty/
├── testset_fullnumpy_PSF/
└── testset_fullnumpy_mat/
```

Use the same image geometry, pixel scale, uv convention, and weighting for data preparation, training, and imaging. The [data-format guide](docs/DATA_FORMAT.md) describes the expected products and half-weight convention. No example observations or download links for trained weights are bundled with this release.

Inspect a prepared dataset before training:

```bash
python scripts/diagnostics/check_inputs.py --data-path /absolute/path/to/sun_spw42 --limit 10
```

## Train

The canonical entry point is `scripts/train_fasr_workshop.py`, which delegates to `scripts/training/train_fasr_workshop.py`.

```bash
python scripts/train_fasr_workshop.py \
  --config config/training/fasr_workshop_2026_04_10.yaml \
  --profile local_relative \
  --data-path /absolute/path/to/sun_spw42 \
  --exp-dir /absolute/path/to/experiments
```

The public recipe uses relative paths. Its main defaults are:

| Setting | Workshop value |
| --- | --- |
| Series / backbone | `R3D3` / `uwdsr` |
| Layers per stage / outer stages | 3 / N1–N4 |
| Image dimensions / pixel scale | 512 × 512 / 4.80132 arcsec |
| Batch size | 5 for N1–N3; 4 for N4 |
| Epoch budget | 50 for N1–N3; 25 for N4 |
| Learning rate / random seed | `1e-5` / `137` |
| Precision | `bf16-mixed` |

Edit the YAML to suit your prepared data and hardware. Use precision `"32"` when BF16 is unavailable. This recipe intentionally retains the workshop settings; it should not be relabeled as the manuscript recipe.

The runner trains each stage and generates intermediate reconstruction/residual FITS files for the next stage. These products are essential for an N1→N4 run. The default recipe does not image after the final stage; set `imaging.image_after_final_iter: true` to generate final N4 products automatically.

For a small smoke run, edit the settings at the top of `scripts/run_fasr_workshop_easy.py`, set `DATA_PATH_OVERRIDE` to your prepared data, and run:

```bash
python scripts/run_fasr_workshop_easy.py
```

That helper defaults to one sample per split, one epoch, batch size one, N1 only, and no follow-up imaging. It is a pipeline check, not a scientific training configuration. `DRY_RUN = True` prints the resolved recipe; prepared data are still needed to build its limited subset.

To resume an interrupted stage:

```bash
python scripts/train_fasr_workshop.py \
  --profile local_relative \
  --data-path /absolute/path/to/sun_spw42 \
  --exp-dir /absolute/path/to/experiments \
  --resume-from-ckpt /absolute/path/to/checkpoint_N2.ckpt
```

For N2 and later, retain the preceding stages' checkpoints and generated products. `--no-imaging` is appropriate only when required intermediate products already exist, or when deliberately stopping after N1.

## Image a prepared sample

Copy the public example and replace its sample and checkpoint paths:

```bash
cp config/imaging/solarcleannet_example.yaml config/imaging/local.yaml
# Edit config/imaging/local.yaml to match your data and checkpoint architecture.
python src/imager_dup_reuse_ckpt.py --yaml_file config/imaging/local.yaml
```

The checkpoint directory must contain **exactly one selected checkpoint per requested stage**, with names ending in `N1.ckpt`, `N2.ckpt`, and so on. Match the backbone and number of layers to the saved models. Use checkpoints from a trusted source: the loader uses PyTorch's full checkpoint deserialization.

This snapshot's imaging loader requires a ground-truth FITS file, its matching dirty image and PSF, and a processed MAT file. It is designed around prepared simulation products. The network receives the estimate and residual; the loader also reads the target for evaluation. A target-free observational inference interface is not included in this snapshot.

Reconstruction and residual FITS files are written to paired directories, for example `results/testset_fullnumpy_recN4` and `results/testset_fullnumpy_resN4`. Keep the `_recN4` output-directory suffix, since the writer derives the output filenames from it. Existing output filenames are overwritten. Keep `save_all_outputs: false`; the legacy intermediate-output branch is incomplete.

## Repository layout

```text
src/
├── model/                 # Model stages, solar-specific losses, U-Net/U-WDSR
├── lib/operator.py        # Weighted NUFFT forward/adjoint and residual operator
├── data/transforms.py     # Image normalization and training transforms
├── utils/                 # FITS/MAT I/O, arguments, checkpoints, metrics, weights
├── imager_dup_reuse_ckpt.py # Imaging with reusable loaded checkpoints
├── imager_dup.py          # Legacy imaging entry point
└── data_generation.py     # Legacy data-generation utilities
scripts/
├── train_fasr_workshop.py  # Canonical training launcher
├── training/              # Config-driven stage training and intermediate imaging
├── run_fasr_workshop_easy.py
├── diagnostics/           # Input, metric, and operator inspection
└── data_generation/ms2mat/ # Optional MeasurementSet conversion
config/                    # Training and imaging YAML files
docs/                      # Data format, source provenance, release limitations
paper/                     # Unmodified draft preprint
requirements.txt
```

Historical imaging templates and data-generation utilities are included as references. Use `solarcleannet_example.yaml` for the documented imaging path. Experiment archives, server job histories, local credentials, raw observations, and trained weights are excluded.

## Diagnostics and troubleshooting

```bash
python -m compileall -q src scripts
MPLBACKEND=Agg python scripts/diagnostics/operator_selfcheck.py
```

The existing operator diagnostic prints numerical comparisons and saves quick-look PNGs under `data_inspection/operator_test/outputs`; it is not an assertion-based test suite.

- **Missing modules:** activate the environment and install `requirements.txt`. Install PyTorch and torchvision as a matching pair.
- **Missing or skipped samples:** check matching sample stems, FITS suffixes, MAT directories, and PSF header metadata.
- **Checkpoint conflicts:** keep one selected checkpoint per stage in the inference directory. A training checkpoint folder may contain multiple candidates.
- **CUDA memory pressure:** reduce the batch size. Changing the layer count changes the network architecture and requires compatible weights.
- **Unexpected residual amplitudes:** verify the half-weight convention and image geometry before interpreting image quality.
- **Paper reproduction:** use the exact experiment configurations, checkpoint selection, data split manifests, and evaluation settings. These are not all supplied by this main-code snapshot.

## Citation and acknowledgements

For scientific use, cite the [bundled SolarCleanNet preprint](paper/SolarCleanNet__A_Fast_Neural_Imager_for_Full_disk_Microwave_Spectroscopy_with_FASR.pdf) and identify the repository commit used. The supplied draft's author list is unfinished, so this release does not invent a final author list, DOI, or arXiv identifier.

SolarCleanNet builds on the [R2D2/R3D3 framework](https://basp-group.github.io/BASPLib/R2D2_RI/) and uses PyTorch, Lightning, torchkbnufft, Astropy, NumPy, and SciPy. Existing source attribution is retained.

No project-wide `LICENSE` file is included in this snapshot. Please use [GitHub issues](https://github.com/wyq24/solar_net_clean/issues) for questions about the release, data, or checkpoints.
