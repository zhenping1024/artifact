
## 📋 Table of Contents

- [Environment Setup](#environment-setup)
- [Dataset Preparation](#dataset-preparation)
- [Usage](#usage)
- [Parameters](#parameters)
- [Examples](#examples)
- [Experimental Results](#experimental-results)
- [Method Overview](#method-overview)

## 🔧 Environment Setup

### Requirements

- Python 3.7+
- PyTorch 1.8.0+
- CUDA 10.2+ (GPU recommended)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd artifact

# Install dependencies
pip install torch torchvision
pip install pandas pillow numpy
```

## 📦 Dataset Preparation

Supported datasets:

- **CIFAR-10**: 10 classes, 32×32 color images
- **CIFAR-100**: 100 classes, 32×32 color images
- **GTSRB**: 43 classes of German traffic signs, variable sizes
- **Tiny-ImageNet**: 200 classes, 64×64 color images

### Dataset Path Configuration

Default dataset path is `/Data/wang/dataset/`. Organize datasets as follows:

```
/Data/wang/dataset/
├── cifar-10-batches-py/        # CIFAR-10 (auto-download)
├── cifar-100-python/            # CIFAR-100 (auto-download)
├── GTSRB/
│   ├── Final_Training/Images/
│   └── Final_Test/
│       ├── Images/
│       └── GT-final_test.csv
├── tiny-imagenet-200/
│   ├── train/
│   └── val/
└── stl10_binary/                # STL-10 (auto-download)
```

**Note**: CIFAR-10, CIFAR-100, and STL-10 will be automatically downloaded on first run. GTSRB and Tiny-ImageNet require manual download.

## 🚀 Usage

### Basic Command

```bash
python attack.py \
    --dataset <DATASET> \
    --model <MODEL> \
    --epoch <EPOCH> \
    --epoch_final <EPOCH_FINAL> \
    --target_class <TARGET_CLASS> \
    [optional arguments]
```

### Core Functions

1. **Trigger Generation**: Optimize backdoor trigger using NAP method
2. **Attack Evaluation**: Calculate Attack Success Rate (ASR) and normal accuracy
3. **Flexible Configuration**: Support various noise types, trigger sizes, and attack modes

## ⚙️ Parameters

### Required Arguments

| Argument | Type | Description |
|----------|------|-------------|
| `--dataset` | str | Dataset name: `cifar10`, `cifar100`, `GTSRB`, `tiny` |
| `--model` | str | Model architecture: `resnet18`, `resnet50`, `vgg16` |
| `--epoch` | int | Model checkpoint epoch for trigger optimization |
| `--epoch_final` | int | Model checkpoint epoch for final evaluation |

### Optional Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--target_class` | int | 20 | Target class ID |
| `--targeted` | flag | False | Whether to use targeted attack |
| `--sigma` | float | 0.1 | Noise strength parameter σ |
| `--opt_epoch` | int | 100 | Number of iterations for trigger optimization |
| `--alpha` | float | 1.0 | Proportion of training samples to use (0.0-1.0) |
| `--defense` | str | 'avg' | Federated learning defense method (for loading checkpoint) |
| `--noise_type` | str | 'gaussian' | Noise type: `gaussian`, `uniform`, `salt_pepper` |
| `--trigger_size` | int | None | Trigger size (square side length), None for full image |
| `--inf` | int | 16 | L∞ norm bound for trigger (pixel space, divided by 255) |

### Noise Types

- **gaussian**: Gaussian noise N(0, σ²)
- **uniform**: Uniform noise U(-σ, σ)
- **salt_pepper**: Salt-and-pepper noise (random pixels set to ±σ)

## 📝 Examples

### Example 1: Basic Attack on CIFAR-10

```bash
python attack.py \
    --dataset cifar10 \
    --model resnet18 \
    --epoch 100 \
    --epoch_final 200 \
    --target_class 0 \
    --targeted
```

### Example 2: Custom Trigger Size and Noise Type

```bash
python attack.py \
    --dataset cifar100 \
    --model resnet50 \
    --epoch 100 \
    --epoch_final 200 \
    --target_class 20 \
    --targeted \
    --trigger_size 8 \
    --noise_type uniform \
    --sigma 0.15 \
    --inf 12
```

## 📊 Experimental Results

The script outputs the following evaluation metrics:

- **ASR (Attack Success Rate)**: Measures the effectiveness of the trigger
- **Normal Accuracy**: Classification accuracy on clean samples, measures stealthiness of the trigger

Example output:

```
==================================================
Testing Attack Success Rate (ASR)...
==================================================
ASR: 95.32% (9532/10000)

==================================================
Testing Normal Accuracy...
==================================================
Normal Accuracy: 89.45% (8945/10000)

Trigger saved to: ../saved/triggers/cifar10_100_trigger_resnet18_nap_eps_16.pt
```

## 📁 Project Structure

```
artifact/
├── attack.py              # Main attack script (NAP implementation)
├── GTSRB.py              # GTSRB dataset loader
├── models/               # Model definitions
│   ├── resnet.py
│   ├── vggcopy.py
│   └── ...
├── ../saved/
│   ├── exp/              # Model checkpoints
│   └── triggers/         # Generated triggers
└── README.md
```

## 🔬 Method Overview

### NAP (Noise-Augmented Perturbation) Core Idea

NAP generates more robust backdoor triggers by introducing random noise augmentation during optimization:

1. **Noise Augmentation**: Trigger t is augmented with random noise ε at each iteration:
   ```
   t' = t + σ·ε
   ```
   where σ is noise strength and ε is random noise (not updated by gradient)

2. **Optimization Objective**: 
   - Targeted attack: Minimize L(f(x + t'), y_target)
   - Untargeted attack: Maximize L(f(x + t'), y_true)

3. **Constraint**: Trigger is constrained within L∞ norm ball:
   ```
   ||t||∞ ≤ ε_inf
   ```

### Data Partitioning

- Use **Dirichlet distribution** (α=0.9) for non-IID data partitioning
- Simulate federated learning scenario (100 participants)
- Use only the first participant's data for trigger optimization

## 🎯 Key Features

- ✅ Support multiple datasets and model architectures
- ✅ Flexible trigger configuration (full-image/patch)
- ✅ Multiple noise types (Gaussian/Uniform/Salt-Pepper)
- ✅ Targeted and untargeted attack modes
- ✅ Controllable sample usage proportion
- ✅ Automatic saving and evaluation

## 📌 Notes

1. **Model Checkpoint Path**: Ensure checkpoint files exist in `../saved/exp/` directory
   - Format: `{dataset}_{epoch}_{defense}_{model}.pt`
   
2. **GPU Configuration**: Code defaults to GPU 1, modify at bottom of script:
   ```python
   os.environ["CUDA_VISIBLE_DEVICES"] = "1"
   ```

3. **Random Seed**: Code uses fixed random seed (0) for reproducibility

4. **Image Normalization**: Input images are normalized to [-1, 1] range

## 🐛 Troubleshooting

**Q: Model checkpoint file not found**
```
A: Ensure checkpoint file path is correct, format:
   ../saved/exp/{dataset}_{epoch}_{defense}_{model}.pt
```

**Q: CUDA out of memory**
```
A: Reduce batch_size or use smaller trigger (--trigger_size)
```

**Q: GTSRB dataset loading failed**
```
A: Check dataset path and GT-final_test.csv file existence
```

## 📄 License

This project is for research use only.

## 📧 Contact

For questions or suggestions, please contact via Issues.

---

**Disclaimer**: This code is intended for academic research and security evaluation purposes only. Do not use for malicious purposes.
