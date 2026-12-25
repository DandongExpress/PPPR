# PPPR: Person Parametric Physics-informed Representation for mmWave-based Human Pose Estimation

> **Person Parametric Physics-informed Representation for mmWave-based Human Pose Estimation**
> [Shuntian Zheng](https://zhengshuntian.github.io/), Jiaqi Li, Guangming Wang, Minzhe Ni, Arnad Palit, Giovanni Montana, Yu Guan
> University of Warwick · University of Cambridge
>
> Accepted at ACM IMWUT (Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies)
>
> [Interactive demo](https://dandongexpress.github.io/PPPR/) | [Paper (arXiv)](https://arxiv.org/abs/2512.23054) | [Tutorial in Colab](https://colab.research.google.com/github/DandongExpress/PPPR/blob/main/notebooks/heatmap_to_pppr.ipynb)

***Update: runnable code and pre-trained weights are available. One command prepares the data, computes the PPPR of every frame and tests the models.***

[![A squat in five views: radar heatmap, point cloud, PPPR, PPPR-Heatmap and PPPR-PC](assets/demo.gif)](https://dandongexpress.github.io/PPPR/)

*A squat as (1) heatmap, (2) point cloud, (3) PPPR, (4) PPPR-Heatmap and (5) PPPR-PC. Dashed: motion capture, only for comparison. Turn the views and choose other movements in the [interactive demo](https://dandongexpress.github.io/PPPR/).*

**New here?** The [tutorial](https://colab.research.google.com/github/DandongExpress/PPPR/blob/main/notebooks/heatmap_to_pppr.ipynb) makes these five views from a real radar recording, step by step. It runs in the browser without a GPU.

---

## Overview

mmWave radar-based Human Pose Estimation (HPE) faces a fundamental **signal-noise dilemma**:

| Input Format | Problem |
|---|---|
| **Heatmap** | Retains human reflections but embeds heavy environmental clutter |
| **Point Cloud (PC)** | Suppresses noise but discards informative human reflections |

We propose **PPPR**, a physics-informed parametric intermediate representation that models each human joint as a **Gaussian primitive** encoding:

- **Kinematic properties**: position, velocity, orientation
- **Electromagnetic properties**: scattering intensity, Doppler signature

PPPR is optimized via **MmWave Human Parameterization (MHP)**, a differentiable pipeline enforcing dual physics-informed constraints.

![PPPR and MHP](first_look.png)

PPPR is an **input**, not a network: it takes the place of the heatmap or the point cloud in front of a pose network. PPPR can also be turned back into a heatmap (PPPR-Heatmap) or a point cloud (PPPR-PC) for networks that need the usual formats.

---

## Method

Each joint $`j`$ is one primitive $`\Theta_j = \{\mathbf{p}_j, \mathbf{s}_j, \mathbf{q}_j, \mathbf{v}_j, \beta_j, \boldsymbol{\omega}_j\}`$: position, scale, rotation, velocity, opacity (scattering efficiency) and Doppler features.

1. **Initialization** (`pppr/initialization.py`). Radar reflections give positions and radial velocities. They are clustered, mapped to the human skeleton, and every cluster becomes the primitive of its joint.
2. **Radar simulation** (`pppr/radar_simulation.py`). A differentiable forward model turns the primitives back into a heatmap, $`H_{\mathrm{sim}}=\sum_j M_{\mathrm{atten}}M_{\mathrm{range}}M_{\mathrm{Dopp}}M_{\mathrm{angle}}\mathcal{R}_j`$, with the range, Doppler and angle processing of the target radar.
3. **Dual-constraint optimization** (`pppr/mhp.py`, `pppr/losses.py`). 100 Adam steps on $`\mathcal{L}_{\mathrm{total}}=w_{\mathrm{EM}}\mathcal{L}_{\mathrm{EM}}+w_{\mathrm{kine}}\mathcal{L}_{\mathrm{kine}}`$ with $`w_{\mathrm{EM}}=w_{\mathrm{kine}}=0.5`$:
   - $`\mathcal{L}_{\mathrm{EM}}=1-\mathrm{IoU}(\mathcal{B}_{\mathrm{sim}},\mathcal{B}_{\mathrm{ori}})`$, where the masks $`\mathcal{B}`$ are the strongest $`\tau_{\mathrm{pct}}`$ = 10 % of the cells of the simulated and the original heatmap
   - $`\mathcal{L}_{\mathrm{kine}}=\mathcal{L}_{\mathrm{bone}}+\mathcal{L}_{\mathrm{rigid}}+\mathcal{L}_{\mathrm{joint}}`$: bone lengths, rigid bone motion and joint angle limits

MHP does not use the pose labels of a frame. Its prior knowledge is the average skeleton of the training people. The implementation details are described in the comments of each file.

---

## Results

Within-dataset results reported in the paper, MAJPE / PA-MAJPE in mm (lower is better). The pose network stays the same and only its input changes.

| Pose network | Input | Parameters | MMVR | HuPR | XRF55 |
|---|---|---|---|---|---|
| RETR | Heatmap | 76.9 M | 73.05 / 66.97 | 78.09 / 72.54 | 81.77 / 78.90 |
| | **PPPR** | 12.9 M | **64.71 / 58.91** | **73.74 / 67.70** | **72.00 / 68.71** |
| | PPPR-Heatmap | 76.9 M | 69.30 / 61.60 | 75.90 / 70.84 | 77.51 / 71.90 |
| HuprModel | Heatmap | 524.9 M | 70.24 / 64.88 | 65.37 / 58.11 | 80.26 / 76.06 |
| | **PPPR** | 370.6 M | **60.34 / 55.07** | **62.27 / 53.64** | **71.04 / 67.83** |
| | PPPR-Heatmap | 524.9 M | 63.56 / 57.80 | 63.21 / 55.57 | 75.72 / 69.30 |
| mmDiff | Point cloud | 362.8 M | 68.62 / 62.11 | 75.54 / 70.02 | 79.06 / 74.31 |
| | **PPPR** | 91.2 M | **61.57 / 54.99** | **70.95 / 62.44** | **69.75 / 67.03** |
| | PPPR-PC | 87.2 M | 67.90 / 59.07 | 73.98 / 69.11 | 70.47 / 69.17 |
| PoseformerV2 | **PPPR** | 112.0 M | 62.42 / 56.93 | 63.34 / 54.87 | 72.07 / 69.15 |

This table is from the paper, on [MMVR](https://zenodo.org/records/12611978), [HuPR](https://github.com/robert80203/HuPR-A-Benchmark-for-Human-Pose-Estimation-Using-Millimeter-Wave-Radar) and [XRF55](https://github.com/aiotgroup/XRF55-repo). The code and weights in this repository are set up for another public dataset, mmRadPose, with [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) (ICML 2026) as the pose network, so the output of `run.py` is not comparable with the table.

---

## Getting Started

### Requirements

- Python >= 3.9, PyTorch >= 2.4 (tested with Python 3.11 and PyTorch 2.14)
- An NVIDIA GPU with about 6 GB of memory
- 32 GB of RAM, or the prepared data on an SSD
- Disk space for mmRadPose: 71 GB for the download, 71 GB unpacked, 25 GB for the prepared data

```bash
git clone https://github.com/DandongExpress/PPPR.git
cd PPPR
pip install -r requirements.txt
```

### Quick start: mmRadPose in one command

1. Download `mmRadPose_rawdata.tar` from [Zenodo](https://zenodo.org/records/14738837) and unpack it into `data/`:

   ```bash
   tar -xf mmRadPose_rawdata.tar -C data/
   ```

2. Run

   ```bash
   python run.py --data data/mmRadPose_rawdata
   ```

   The first run converts the data and computes the PPPR of all frames; later runs reuse both. The command then loads the [pre-trained weights](#pre-trained-weights) and tests them on the test people.

3. To also train every input from scratch and test the result in the same way, add `--train`:

   ```bash
   python run.py --data data/mmRadPose_rawdata --train
   ```

   If the training is interrupted, run the same command again; it continues after the last finished epoch.

Useful options: `--inputs pppr` for a single input, `--seeds 0` to test one checkpoint per input, `--train_seeds 0 1 2` for several trainings. `python run.py --help` lists all of them.

**Split.** The split is by person: participants 1, 2 and 12 are the test set, participant 3 is the validation set, the other eight are the training set.

### Inputs

| `--input` | What the network reads |
|---|---|
| `heatmap` | the original heatmap |
| `pppr` | PPPR: one token per joint |
| `pppr-heatmap` | PPPR-Heatmap: PPPR turned back into a heatmap by the radar simulation |
| `heatmap+pppr` | an extra option of this code: the heatmap and PPPR together |

### Step by step

```bash
python tools/preprocess_mmradpose.py --data data/mmRadPose_rawdata      # raw recordings -> data/mmradpose_prepared
python prepare_pppr.py --training                                       # MHP: radar frames -> PPPR
python train.py --input pppr --seed 0 --out runs/pppr_seed0             # train one network
python evaluate.py --ckpt runs/pppr_seed0/last.pt                       # test it
```

Single settings can be changed without editing the file, for example `--set mhp.steps=0` for the initialization alone.

### Use PPPR in your own code

```python
import torch, yaml
from pppr import MHP, Radar, SkeletonPrior
from pppr.reconstruction import to_heatmap, to_point_cloud

cfg = yaml.safe_load(open("configs/mmradpose.yaml"))
radar = Radar(**cfg["radar"])
mhp = MHP(radar, SkeletonPrior.load(cfg["prior"], "cuda"))

# cubes: complex range-Doppler data [frames, 12 antennas, 48 range bins, 48 Doppler bins], see pppr.radar.range_doppler
theta = mhp(cubes)                    # theta.p, .s, .q, .v, .beta, .omega
x = theta.pack()                      # [frames, 26 joints, 30], the input of a pose network
heatmap = to_heatmap(theta, radar)    # PPPR-Heatmap, for networks that need the usual formats
clouds = to_point_cloud(theta, radar) # PPPR-PC, one [points, 5] tensor per frame: x, y, z, velocity, power
```

---

## Pre-trained Weights

| Input | `--input` | Files |
|---|---|---|
| Heatmap | `heatmap` | [seed 0](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-heatmap_mmRadPose_26j_test-p1p2p12_ep20_seed0.pt) · [seed 1](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-heatmap_mmRadPose_26j_test-p1p2p12_ep20_seed1.pt) · [seed 2](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-heatmap_mmRadPose_26j_test-p1p2p12_ep20_seed2.pt) |
| PPPR | `pppr` | [seed 0](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-PPPR_mmRadPose_26j_test-p1p2p12_ep20_seed0.pt) · [seed 1](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-PPPR_mmRadPose_26j_test-p1p2p12_ep20_seed1.pt) · [seed 2](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-PPPR_mmRadPose_26j_test-p1p2p12_ep20_seed2.pt) |
| PPPR-Heatmap | `pppr-heatmap` | [seed 0](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-PPPR-Heatmap_mmRadPose_26j_test-p1p2p12_ep20_seed0.pt) · [seed 1](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-PPPR-Heatmap_mmRadPose_26j_test-p1p2p12_ep20_seed1.pt) · [seed 2](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-PPPR-Heatmap_mmRadPose_26j_test-p1p2p12_ep20_seed2.pt) |
| Heatmap + PPPR | `heatmap+pppr` | [seed 0](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-heatmap-PPPR_mmRadPose_26j_test-p1p2p12_ep20_seed0.pt) · [seed 1](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-heatmap-PPPR_mmRadPose_26j_test-p1p2p12_ep20_seed1.pt) · [seed 2](https://github.com/DandongExpress/PPPR/releases/download/v2.0/PULSE-heatmap-PPPR_mmRadPose_26j_test-p1p2p12_ep20_seed2.pt) |

`run.py` downloads the files into `checkpoints/` and checks them against `weights.json`. They are trained on mmRadPose without participants 1, 2, 3 and 12. Each file holds the weights and the full configuration.

---

## Repository Structure

```
PPPR/
├── run.py                     # Everything in one command: data, PPPR, weights, test, training
├── prepare_pppr.py            # MHP for all frames: radar -> PPPR
├── train.py                   # Train a pose network with one of the inputs
├── evaluate.py                # Test checkpoints
├── configs/                   # Radar, MHP and training settings; mean skeleton of the training people
├── checkpoints/               # Pre-trained weights, downloaded by run.py
├── pppr/
│   ├── representation.py      # Theta_j = {p, s, q, v, beta, omega}
│   ├── radar.py               # Radar geometry, reflections, heatmap
│   ├── initialization.py      # Reflections -> clusters on the skeleton (Sec. 4.1)
│   ├── radar_simulation.py    # Differentiable range, angle and Doppler response (Sec. 4.2)
│   ├── losses.py              # L_EM and L_kine (Sec. 4.3)
│   ├── mhp.py                 # The optimization
│   ├── perturbation.py        # Perturbed versions for training
│   ├── reconstruction.py      # PPPR -> heatmap / point cloud
│   ├── skeleton.py            # Joints, bones, hinges
│   └── metrics.py             # MAJPE, PA-MAJPE, MPJVE, AKV
├── models/                    # PULSE and its versions with PPPR as input
├── datasets/mmradpose.py      # Prepared data, split by person, batches
├── tools/preprocess_mmradpose.py
├── notebooks/                 # Tutorial: from a radar heatmap to PPPR
└── tests/test_pppr.py         # python tests/test_pppr.py, no dataset needed
```

---

## Related Projects

- [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) (ICML 2026): the pose network used here
- [Agile mmWave HPE](https://github.com/DandongExpress/Agile-MmWave-Hpe) (ICME 2026): a small model that replaces the learned radar front end with fixed physics
- [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox): tutorial, shared data loaders, metrics and models for mmWave human pose estimation
- [VideoRadarSim](https://github.com/DandongExpress/VideoRadarSim): turns videos of people into simulated mmWave radar data with 3D poses, with one command
- [RadarSceneStudio](https://github.com/DandongExpress/RadarSceneStudio): turns a sentence or a few lines of text into a room with people who move, as input for VideoRadarSim

---

## Citation

```bibtex
@article{zheng2025person,
  title={Person Parametric Physics-informed Representation for mmWave-based Human Pose Estimation},
  author={Zheng, Shuntian and Li, Jiaqi and Wang, Guangming and Ni, Minzhe and Palit, Arnad and Montana, Giovanni and Guan, Yu},
  journal={arXiv preprint arXiv:2512.23054},
  year={2025}
}
```

---

## License

This project is released under the [MIT License](LICENSE). The mmRadPose dataset has its own licence (CC BY-SA 4.0); see its [download page](https://zenodo.org/records/14738837). The animation above and the figures in the notebook are made from it and have the same licence.
