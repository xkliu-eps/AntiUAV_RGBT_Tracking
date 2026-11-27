# AntiUAV RGBT Tracking

This repository builds on **pyTrackBridge**, a non-intrusive multi-modal (infrared + visible) extension of **PyTracking**, and currently includes **OCTA-SOT** — *Online Cross-Modal Trajectory Adjustment for RGBT Anti-UAV Single Object Tracking under Spatio-Temporal Misalignment* (ECCV 2026). New trackers can be added on top of the framework.

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────┐
│  pyTrackBridge   ← Multi-modal patch layer            │
│  ├── rig.py          Runtime replacement engine       │
│  ├── core/           Templates & replacement rules    │
│  ├── tracker/        Multi-modal trackers (OCTA-SOT)  │
│  ├── dataset/        Multi-modal dataset adapters     │
│  └── script/         Experiment configs               │
├──────────────────────────────────────────────────────┤
│  pytracking        ← Single-modal tracking & eval     │
│  ltr               ← Training framework               │
└──────────────────────────────────────────────────────┘
```

- 🔷 **PyTracking** — single-modal tracking framework (ATOM, DiMP, PrDiMP, KYS, LWL, KeepTrack, ToMP, RTS, TaMOs, ...)
- 🔶 **pyTrackBridge** — non-intrusive runtime extension layer for dual-modal (infrared + visible) inputs
- 🏅 **OCTA-SOT** (ECCV 2026) — multi-modal tracker built on pyTrackBridge, using cross-modal alignment and Kalman-filter fusion

---

## 🧩 Framework: pyTrackBridge

pyTrackBridge is a non-intrusive multi-modal extension layer for PyTracking. Its design follows four principles:

- **Non-intrusive** — PyTracking's source is never modified; every change is applied at runtime.
- **Minimal** — an experiment is a short config file; no registry or boilerplate.
- **Transparent** — every replacement point is declared explicitly in the config's `call_tree_text`.
- **Flat** — no inheritance hierarchy; templates, adapters and trackers are imported and used directly.

An experiment is launched from the `pyTrackBridge/` directory with:

```bash
python rig.py <config.py>
```

where `<config.py>` is the experiment config (for example, `script/OCTA_SOT.0.1.py`).

### How runtime replacement works

1. `rig.py` loads an experiment config.
2. It reads `call_tree_text`, a list of rules such as:
   ```text
   pytracking.evaluation.tracker @ Tracker._read_image -> read_image
   ```
3. Each rule monkey-patches the target function at runtime; the original is kept as `<name>_old`, so it can be restored or chained.
4. The patched PyTracking experiment is launched through `target_script` / `script_args`.

### What an experiment config defines

- `get_tracker_list()` — tracker setup and mode (`combin`, `function`, `params`).
- `get_sequence_list()` — the dataset adapter.
- The included template (`core/*.py`) provides `target_script`, `script_args` and the replacement list.

### Extension points

- `core/` — templates bundling a replacement set and run settings.
- `dataset/` — dataset adapters returning paired infrared/visible sequences.
- `tracker/` — multi-modal trackers; OCTA-SOT currently lives here.
- `script/` — experiment configs.

Batch evaluation is also patched: `run_dataset` supports multi-process execution, and each child process re-applies the same replacement set through `rig.main(..., loadCache=True)`.

---

## 🏅 OCTA-SOT

**OCTA-SOT** (Online Cross-Modal Trajectory Adjustment for RGBT Anti-UAV Single Object Tracking under Spatio-Temporal Misalignment) tackles robust RGBT anti-UAV tracking under realistic spatio-temporal misalignment between sensors — a previously unaddressed problem that existing multi-modal trackers overlook by assuming perfectly calibrated inputs.

<p align="center">
  <img src="meta/method/OCTA/Challenges.png" alt="Challenges in RGBT anti-UAV tracking" width="100%">
</p>

OCTA-SOT is a **training-free, plug-and-play** online adjustment module that can be applied to any off-the-shelf single-modal tracker without retraining. It maintains per-modality trajectory history and reliability, calibrates cross-modal mappings via a Kalman-driven mechanism, and adaptively adjusts degraded tracker states to produce robust final outputs.

<p align="center">
  <img src="meta/method/OCTA/overview.png" alt="OCTA-SOT overview" width="100%">
</p>

On the Anti-UAV300 dataset, OCTA-SOT boosts the DiMP tracker by **+9.3% AUC, +12.9% Precision, and +11.9% Normalized Precision**, surpassing state-of-the-art methods.

> Accepted by ECCV 2026.

---

## ⚙️ Setup

### 🔧 Step 1: Dependencies and local config

This repository already contains the PyTracking and LTR code. Install the dependencies required by PyTracking, or follow the original environment setup in the upstream repository:

- [visionml/pytracking](https://github.com/visionml/pytracking)
- Upstream `INSTALL.md` / `install.sh`

Verify that the following local config files exist (generate them if needed):

- `pytracking/evaluation/local.py` — dataset paths, network weights path, results path
- `ltr/admin/local.py` — training workspace, pretrained networks path

If not auto-generated:

```python
from pytracking.evaluation.environment import create_default_local_file
create_default_local_file()

from ltr.admin.environment import create_default_local_file
create_default_local_file()
```

### ⬇️ Step 2: Place tracker weights

General PyTracking checkpoints are listed in the upstream [MODEL_ZOO.md](https://github.com/visionml/pytracking/blob/master/MODEL_ZOO.md). OCTA-SOT uses two fine-tuned DiMP50 checkpoints (not part of the upstream model zoo), distributed as a single archive on [Google Drive](https://drive.google.com/file/d/1XT6P6I1QALCEuDtAhMKNLLUedxchnyZr/view?usp=sharing). Extract the archive and place the two checkpoint folders as follows:

- `pytracking/networks/dimp50_uav300infrared/DiMPnet_ep0015.pth.tar`
- `pytracking/networks/dimp50_uav300visible/DiMPnet_ep0015.pth.tar`

### 🗂️ Step 3: Dataset

The original data comes from [ZhaoJ9014/Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV). For OCTA-SOT it is prepared as follows:

1. Resize the infrared and visible frames to 960×540.
2. Split the data into train/val/test; the split lists are in `meta/AntiUAV300/`.
3. Extract the videos into per-frame images.

No other preprocessing is applied; annotations are used as provided. Set `uav300_path` in `pyTrackBridge/script/OCTA_SOT.0.1.py` to the dataset root. The expected layout is:

```
<root>/<split>/<sequence>/infrared/{frame}.jpg
<root>/<split>/<sequence>/visible/{frame}.jpg
<root>/<split>/<sequence>/infrared.json
<root>/<split>/<sequence>/visible.json
```

### 🔌 Step 4: pyTrackBridge

No additional dependencies are required. Multi-modal datasets (MMMUAV, Anti-UAV300, etc.) need to be downloaded separately and their paths configured in the experiment scripts.

---

## 🚀 Quick Start

### 🎯 Multi-modal tracking (pyTrackBridge)

```bash
cd pyTrackBridge

# General form: <config.py> is an experiment config
python rig.py <config.py>

# Run OCTA-SOT
python rig.py script/OCTA_SOT.0.1.py
```

### 🏠 Single-modal tracking (original PyTracking)

```bash
cd pytracking

# Webcam demo
python run_webcam.py dimp dimp50

# Single sequence evaluation
python run_tracker.py dimp dimp50 --dataset_name otb --sequence Soccer

# Batch experiment
python run_experiment.py myexperiments uav_test --dataset_name uav
```

---

## 📝 Experiment Configs

A pyTrackBridge config is a concise Python file:

```python
# include "core.multiModeTrack"

def get_tracker_list():
    return [{
        'name': 'my_experiment',
        'tracker_setting': {
            'type': 'combin',            # Dual independent trackers
            'infrared_params': 'dimp.dimp50',
            'visible_params': 'dimp.dimp50',
        }
    }]

def get_sequence_list():
    import pyTrackBridge.dataset.my_dataset as ds
    return ds.get_sequence_list()
```

**Tracker modes:**
- 🔗 `combin` — Dual independent trackers (one tracker per modality)
- 🧠 `function` — Custom fusion tracker (e.g., OCTA-SOT), created via a callable
- 📦 `params` — Load a tracker from `pyTrackBridge/tracker/` with its parameter file

---

## 📂 Directory Structure

```
AntiUAV_RGBT_Tracking/
├── pytracking/            # Single-modal tracking inference & evaluation
│   ├── tracker/           #   Tracker implementations (ATOM, DiMP, ToMP, ...)
│   ├── evaluation/        #   Dataset interfaces & evaluation tools
│   ├── parameter/         #   Tracker parameter files
│   └── ...
├── ltr/                   # Training framework
│   ├── train_settings/    #   Per-tracker training configurations
│   ├── models/            #   Network model definitions
│   └── ...
├── pyTrackBridge/         # Multi-modal patch layer
│   ├── rig.py             #   Runtime replacement engine
│   ├── core/              #   Templates & replacement rules
│   ├── tracker/           #   Multi-modal trackers (includes OCTA-SOT)
│   ├── dataset/           #   Multi-modal dataset adapters
│   └── script/            #   Experiment config files
└── README.md
```

---

## 📖 Citation

For the original PyTracking framework and trackers (ATOM, DiMP, PrDiMP, KYS, LWL, KeepTrack, ToMP, RTS, TaMOs), please refer to the corresponding papers listed in the upstream [MODEL_ZOO.md](https://github.com/visionml/pytracking/blob/master/MODEL_ZOO.md).

For OCTA-SOT and the pyTrackBridge multi-modal extension, please cite:

```bibtex
@inproceedings{liu2026octa,
  title={OCTA-SOT: Online Cross-modal Trajectory Adjustment for RGBT Anti-UAV Single Object Tracking Under Spatio-Temporal Misalignment},
  author={Liu, Xiaokang and Jia, Qi and Wang, Jinrui and Li, Chengzhou and Liu, Yu and Wang, Weimin},
  booktitle={European Conference on Computer Vision},
  pages={306--323},
  year={2026},
  organization={Springer}
}
```

---

## 🙏 Acknowledgments

This project is built on [visionml/pytracking](https://github.com/visionml/pytracking). We thank the original authors for their outstanding work.
