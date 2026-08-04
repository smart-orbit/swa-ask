# Learning to Dance in the Storm: Space Weather-aware Autonomous Station-keeping of LEO Satellites

<p align="center">
  <strong>Space-Weather-Aware Autonomous LEO Station-Keeping via RL</strong>
</p>

---

## 📖 Overview

SWA-ASK is a **Reinforcement Learning (RL)** framework for autonomous
satellite orbit station-keeping. It uses [OrbitZoo](https://github.com/orbitzoo/orbit_zoo)
as the astrodynamics simulation backend and [Stable-Baselines3 (SB3)](https://github.com/DLR-RM/stable-baselines3)
SAC algorithm to train agents that maintain LEO orbits under varying
space-weather conditions.

### Key Features

- **Multi-mode space-weather observations**: Baseline / Ap / F10.7 / Density
  — 4 observation modes in total
- **NRLMSISE-00 atmosphere model**: Orekit's NRLMSISE-00 density model with
  Switch 9 configuration
- **Date-switching mechanism**: Automatically cycles through different
  space-weather event dates during training/evaluation for generalisation
- **350 km LEO**: Optimised for low-Earth orbit station-keeping at 350 km
- **Comprehensive evaluation**: Computes da (semi-major axis deviation),
  RMSE, fuel consumption rate, and more

---

## 🏗️ Project Structure

```
SWA-ASK/
├── swa_ask/                      # Importable Python package
│   ├── __init__.py
│   ├── config.py                 # Spacecraft / env / reward / SAC parameters
│   ├── callbacks.py              # Custom TensorBoard callback
│   ├── train.py                  # SAC training logic
│   ├── eval.py                   # Model evaluation logic
│   └── envs/
│       ├── __init__.py           # Lazy imports (orekit-free for tests)
│       ├── core_env.py           # Core environment (OrbitZoo subclass)
│       ├── hybrid_env.py         # SB3/Gymnasium wrapper + date switching
│       └── utils.py              # Date-config parser (no orekit dependency)
├── scripts/                      # CLI entry points & batch scripts
│   └── train_all_modes.sh        # Batch-train all weather modes
├── tests/                        # Unit tests
│   ├── test_config.py
│   ├── test_date_config.py
│   ├── test_env.py
│   └── test_reward.py
├── data/                         # Date configuration (space-weather events)
│   ├── date_config_train.txt
│   └── date_config_eval.txt
├── model/                        # Trained model weights (gitignored)
├── tensorboard/                  # TensorBoard logs (gitignored)
├── eval_data/                    # Evaluation results (gitignored)
├── pyproject.toml                # Build config + ruff/black/isort/pytest
├── requirements.txt              # Pinned dependencies
├── CONTRIBUTING.md               # Contribution guidelines
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### 1. Environment Setup

This project builds on [OrbitZoo](https://github.com/orbitzoo/orbit_zoo) as the
underlying dynamics engine and RL framework. Please follow the
**[OrbitZoo setup guide](https://github.com/orbitzoo/orbit_zoo#readme)** to
install all dependencies (Python, orekit + JRE, NRLMSISE-00 data, etc.).

Once OrbitZoo is ready, install SWA-ASK itself:

```bash
pip install -e ".[dev]"
```

### 2. Training

#### Single-mode training (MLP policy)

```bash
# Train Baseline mode (no space-weather obs)
python -m swa_ask.train --weather-obs-mode Baseline --total-timesteps 5000000 --n-envs 4

# Train Ap observation mode
python -m swa_ask.train --weather-obs-mode A --total-timesteps 5000000 --n-envs 4

# Resume from checkpoint
python -m swa_ask.train --weather-obs-mode A \
    --resume-from model/checkpoints_a/herrera_sac_model_a_10000_steps.zip
```

#### Batch-train all modes

```bash
TOTAL_TIMESTEPS=5000000 N_ENVS=6 bash scripts/train_all_modes.sh
```

### 3. Evaluation

```bash
# Evaluate Baseline model
python -m swa_ask.eval \
    --model-path model/sb3_herrera_hybrid_sac_baseline \
    --weather-obs-mode Baseline \
    --episodes 60

# Evaluate Ap model
python -m swa_ask.eval \
    --model-path model/sb3_herrera_hybrid_sac_a \
    --weather-obs-mode A \
    --episodes 60
```

Results are written to `eval_data/`:
- `eval_summary_<mode>.json` — summary statistics
- `episode_metrics_<mode>.csv` — per-episode metrics
- `step_metrics_<mode>.csv` — per-step detailed metrics

### 4. Visualise Training Curves

```bash
tensorboard --logdir tensorboard
```

### 5. Run Tests

```bash
pytest
```

---

## 📁 Output Structure

Training produces the following directory layout (project root):

```
model/
├── sb3_herrera_hybrid_sac_baseline.zip   # final model (per mode)
├── sb3_herrera_hybrid_sac_a.zip
├── sb3_herrera_hybrid_sac_f.zip
├── sb3_herrera_hybrid_sac_d.zip
├── checkpoints_baseline/                  # periodic checkpoints (every 2000 steps)
│   ├── herrera_sac_model_baseline_2000_steps.zip
│   ├── herrera_sac_model_baseline_4000_steps.zip
│   └── ...
├── checkpoints_a/
├── checkpoints_f/
└── checkpoints_d/

tensorboard/
└── herrera_hybrid_sac_baseline_1/         # TB logs (SB3 auto-suffixes run number)
    └── events.out.tfevents.*
```

---

## ⚙️ Configuration

All key parameters are centralised in `swa_ask/config.py`:

| Config | Description |
|--------|-------------|
| `SPACECRAFTS` | Spacecraft parameters (initial state, fuel, mass, thrust, etc.) |
| `ENV_PARAMS` | Environment parameters (step size, max steps, target deviation) |
| `REWARD_PARAMS` | Reward function parameters (termination thresholds, reward/penalty scales) |
| `SAC_PARAMS` | SAC algorithm hyper-parameters (learning rate, batch size, network architecture) |
| `TRAINING_CONFIG` | Training configuration (total timesteps, number of envs, checkpoint frequency) |

### Weather Observation Modes

| Mode | Description | Observation Dim |
|------|-------------|-----------------|
| `Baseline` | No space weather | 9 |
| `A` | Add Ap geomagnetic index | 10 |
| `F` | Add F10.7 solar radio flux | 10 |
| `D` | Add atmospheric density | 10 |

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| `da_mean_m` | Mean semi-major axis deviation (metres) |
| `da_rmse_m` | RMS semi-major axis deviation (metres) |
| `fuel_per_hour_kg` | Fuel consumption rate (kg/h) |
| `return_mean` | Mean episode return |

---

##  License

This project is released under the [MIT License](LICENSE).

---

##  References

- [OrbitZoo](https://github.com/orbitzoo/orbit_zoo) — Astrodynamics simulation environment
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — Reinforcement learning library
- [Orekit](https://www.orekit.org/) — Space flight dynamics framework
