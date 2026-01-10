# Hand Gesture Segmentation with Liquid Neural Networks

[![Python 3.10.16](https://img.shields.io/badge/python-3.10.16-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Research Replication**: This repository replicates the Hand Gesture Segmentation experiment from the original [Liquid Time-Constant Networks](https://arxiv.org/abs/2006.04439) paper (Hasani et al., 2020), comparing standard LSTM, custom-coded LTC, and Neural Circuit Policies (NCP) on temporal gesture recognition.

## 🎯 Experiment Overview

**Task**: Temporal segmentation of hand gestures from motion sensor data.

**Dataset**: Seven recordings of individuals performing sequential hand gesticulations (Wagner et al., 2014).

**Challenge**: Classify time-series motion data into one of five gesture phases:
- 🟢 **Rest Position**
- 🔵 **Preparation**
- 🟡 **Stroke**
- 🟠 **Hold**
- 🔴 **Retraction**

**Input**: 32-dimensional motion sensor features at each timestep  
**Output**: Per-timestep gesture classification  
**Sequence Length**: 32 timesteps (overlapping windows)

## 📊 Results Summary

### Performance at Epoch 100

| Model | Train Acc | Val Acc | Train Loss | Val Loss | Generalization Gap |
|-------|-----------|---------|------------|----------|-------------------|
| **LSTM** (Baseline) | 88.96% | 54.01% | 0.366 | 2.464 | **34.95%** ⚠️ |
| **LTC** (Ours) | 77.95% | **54.64%** | 0.602 | **1.490** | **23.31%** ✅ |
| **NCP** (Sparse) | 82.15% | 43.75% | 0.530 | 2.002 | **38.40%** ⚠️ |

### Training Dynamics

![Model Comparison](model_comparison.png)

### Key Findings

1. **LSTM**: Classic overfitting behavior
   - Memorized training patterns (89% train acc)
   - Poor generalization (54% val acc)
   - Validation loss exploded to 2.46 → model divergence

2. **LTC**: Best generalization (Winner 🏆)
   - **Time-aware dynamics**: Uses `dt` (time delta) in ODE formulation
   - Acts as implicit regularizer through continuous-time constraints
   - Stable validation loss (1.49) indicates robust learning
   - Lower train acc (78%) but **higher val acc (55%)** = true learning vs. memorization

3. **NCP**: High potential, needs tuning
   - Peaked early (52.5% @ epoch 26), then destabilized
   - Sparse wiring diagram sensitive to learning rate
   - Learning rate 0.01 was too aggressive for sparse connectivity
   - Motor neuron outputs harder to train than separate readout layer

## 🔬 Why LTC Outperforms

### The Physics of Time

Unlike standard RNNs that treat time as discrete steps, **LTC cells** solve a Continuous-Time ODE:

```
dh/dt = (1/τ) · (h_∞ - h) + gate · f(x, h)
```

Where:
- `dt`: Actual elapsed time between samples (temporal resolution awareness)
- `τ`: Learned time constants per neuron
- `h_∞`: Target equilibrium state

**Advantage**: The model learns **causality** and **temporal smoothness** inherently. This prevents wild oscillations and forces physically plausible state transitions—critical for robotics/medical time-series.

**In This Experiment**: While the gesture data has uniform timesteps (`dt=1.0`), the ODE formulation still enforces smooth dynamics, acting as a regularizer that prevents overfitting to high-frequency noise.

## 🛠️ Methodology

### 1. Data Preprocessing

```python
# Pipeline
├── Load _va3.csv files (preprocessed sensor data)
├── Windowing: 32-timestep overlapping sequences
├── Normalization: Zero mean, unit variance (StandardScaler)
└── Split: 75% train / 10% val / 15% test
```

**Final Shape**: `(605 sequences, 32 timesteps, 32 features)`

### 2. Model Architectures

| Model | Implementation | Parameters | Key Feature |
|-------|---------------|------------|-------------|
| LSTM | PyTorch `nn.LSTM` | ~50K | Vanilla recurrence |
| LTC | Custom (Hasani et al.) | ~45K | ODE-based cell with time constants |
| NCP | `ncps` library | ~40K | Sparse wiring (AutoNCP topology) |

**Shared Config**:
- Hidden size: 64 neurons
- Learning rate: 0.01
- Optimizer: Adam
- Loss: CrossEntropyLoss
- Epochs: 100
- Batch size: 64

### 3. Training Strategy

```python
# Per-timestep classification
for batch_X, batch_y, batch_t in dataloader:
    logits = model(batch_X, batch_t)  # (batch, time, classes)
    loss = criterion(logits.view(-1, 5), batch_y.view(-1))
```

- **LTC & LSTM**: Used `batch_t` for time-aware training
- **NCP**: Omitted `batch_t` due to uniform timesteps (all dt=1.0)

## 📁 Repository Structure

```
hand_gesture_lnn/
├── models/
│   ├── lstm.py          # Baseline LSTM implementation
│   ├── ltc.py           # Custom LTC cell (from scratch)
│   ├── ncp.py           # NCP with AutoNCP wiring
│   └── checkpoints/
│       ├── lstm/        # lstm_epoch_{50,100}.pth
│       ├── lnn/         # ltc_epoch_{50,100}.pth
│       └── ncp/         # ncp_epoch_{50,100}.pth
├── logs/
│   ├── lstm_training.log
│   ├── lnn_training.log
│   └── ncp_training.log
├── preprocess_data.py   # Data loading & preprocessing
├── train_gesture.py     # Training script
├── analyze_results.py   # Visualization script
├── environment.yaml     # Conda environment
└── README.md
```

## 🚀 Reproduction Steps

### 1. Environment Setup

```bash
# Clone repository
git clone https://github.com/Param302/hand_gesture_lnn.git
cd hand_gesture_lnn

# Create conda environment (Python 3.10.16)
conda env create -f environment.yaml
conda activate torch

# Verify installation
python --version  # Should output: Python 3.10.16
```

### 2. Data Preparation

Download the gesture dataset from the [original LTC repository](https://github.com/mlech26l/liquid_time_constant_networks) and place CSV files in:
```
D:/ML/Datasets/liquid_time_constant_networks/gesture/
```

Or update `DATA_DIR` in [`train_gesture.py`](train_gesture.py).

### 3. Training

```bash
# Train all models (uncomment desired model in train_gesture.py)
python train_gesture.py

# Models are saved to: models/checkpoints/{lstm,lnn,ncp}/
# Logs are written to: logs/{lstm,lnn,ncp}_training.log
```

### 4. Analysis

```bash
# Generate comparison plots
python analyze_results.py

# Output: model_comparison.png
```

## 📚 Related Work

This experiment is part of a larger replication effort:

**Full Repository**: [Param302/liquid_time_constant_networks](https://github.com/Param302/liquid_time_constant_networks)  
Contains implementations of all experiments from the original paper, including:
- Walker2D continuous control
- Ozone prediction
- Traffic volume forecasting
- Atari game playing

## 💡 Key Takeaways

1. **Time-awareness matters**: LTC's explicit `dt` modeling provides robustness
2. **Smoothness as regularization**: ODE constraints prevent overfitting
3. **Sparse networks need care**: NCP requires lower learning rates (~0.001)
4. **Validation metrics > Training metrics**: LTC's lower train acc but stable val loss indicates true generalization

## 🔮 Future Work

- [ ] Hyperparameter tuning for NCP (lr=0.001, adaptive scheduling)
- [ ] Test on non-uniform timesteps (variable sensor sampling rates)
- [ ] Ablation study: Remove `dt` from LTC to quantify time-awareness impact
- [ ] Deploy on edge hardware (Raspberry Pi gesture recognition)

## 📧 Contact

**Author**: Param Thakkar  
**Email**: [connectwithparam.30@gmail.com](mailto:connectwithparam.30@gmail.com)  
**GitHub**: [@Param302](https://github.com/Param302)

---

## 📜 Citation

If you use this code in your research, please cite the original LTC paper:

```bibtex
@article{hasani2020liquid,
  title={Liquid time-constant networks},
  author={Hasani, Ramin and Lechner, Mathias and Amini, Alexander and Rus, Daniela and Grosu, Radu},
  journal={arXiv preprint arXiv:2006.04439},
  year={2020}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

*"In time-series, time is not just an index—it's information."* 🕰️