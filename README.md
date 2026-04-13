# Asymmetric Neural Network Cryptosystem

A neural network-based implementation of an asymmetric encryption system using deep learning. Alice encrypts messages using a public key, Bob decrypts using a private key, and Eve (and optional attackers) attempt to break the encryption through adversarial training.

## Project Overview

This project simulates a cryptographic scenario where:
- **Alice**: Encrypts plaintext with a public key
- **Bob**: Decrypts ciphertext with a private key (legitimate receiver)
- **Eve**: Attempts to decrypt without the private key (eavesdropper)
- **Attackers**: Additional adversaries trained to break the encryption

The system uses adversarial training where Alice, pubgen, and privgen models are trained to minimize Bob's reconstruction error while maximizing Eve's and attackers' errors.

## Project Structure

```
asymmetric_nn/
├── config.py              # Global configuration constants
├── utils.py               # Utility functions (batch creation, distance metrics)
├── models.py              # Neural network model definitions
├── train.py               # Training logic (CryptoTrainer class)
├── experiments.py         # Experiment configurations
├── main.py                # Main CLI entry point
├── evaluate.py            # Model evaluation and inference
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

### File Descriptions

- **config.py**: Defines global constants (N=64 for vector dimension, LEARNING_RATE, etc.)
- **utils.py**: Provides utility functions:
  - `create_batch()`: Generate random noise and plaintext batches
  - `l1_distance()`: Calculate L1 loss
  - `binary_conversion()`: Convert to binary output
  - `get_model_paths()`: Manage model file paths
- **models.py**: Defines neural network architecture:
  - `BaseModel`: Shared base class with Dense + Conv1D layers
  - `Model`: For encryption/decryption (concatenates 2 inputs)
  - `PubKeyGenModel`: For key generation (single input)
- **train.py**: Core training logic:
  - `CryptoTrainer` class: Handles forward/backward passes, gradient updates
  - Supports multiple attackers
  - Generates loss plots
- **experiments.py**: Centralized experiment configurations with 4 presets:
  - `basic`: Alice, Bob, Eve (10 epochs)
  - `exp1`: +1 Attacker (150 epochs)
  - `exp2`: +2 Attackers (50 epochs)
  - `exp3`: +3 Attackers (75 epochs)
- **main.py**: CLI interface to run experiments
- **evaluate.py**: Load trained models and test on new samples

## Installation

### Prerequisites
- Python 3.8+
- CUDA/cuDNN (optional, for GPU acceleration)

### Setup

1. **Clone or download the project**

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```
   
   On Windows:
   ```bash
   venv\Scripts\activate
   ```
   
   On Linux/macOS:
   ```bash
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### List Available Experiments

View all configured experiments:
```bash
python main.py -l
```

Output:
```
Available Experiments:
------
basic:
  Description:    Basic experiment: Alice, Bob, Eve
  Batch Size:     256
  Epochs:         10
  Steps/Epoch:    300
  Num Attackers:  0
...
```

### Run Experiment

Run a specific experiment:
```bash
python main.py basic
python main.py exp1
python main.py exp2
python main.py exp3
```

**With verbose logging**:
```bash
python main.py exp1 --verbose
```

### Evaluate Models

After training, evaluate the models on test data:

```bash
# Use default settings (5 batches, size 2)
python evaluate.py basic

# Specify number of batches
python evaluate.py exp1 -n 10

# Specify batch size
python evaluate.py exp2 -n 5 -b 4

# Verbose mode
python evaluate.py exp3 -v
```

## Model Architecture

### BaseModel
```
Input → Dense(2*N, relu) → Conv1D(channels vary) → Flatten → Output
```

**Convolutional Layers:**
- Conv1D(2, kernel=4, dilation=1) + sigmoid
- Conv1D(4, kernel=2, dilation=2) + sigmoid
- Conv1D(4, kernel=1, dilation=1) + sigmoid
- Conv1D(1, kernel=1, dilation=1) + tanh

### Model (Encryption)
- Input: [plaintext, public_key] (concatenated)
- Output: Ciphertext
- Uses 2-input concatenation layer

### PubKeyGenModel (Key Generation)
- Input: Random noise
- Output: Public key
- Single input (no concatenation)

## Training Process

### Loss Functions

**Bob's Loss**: Direct reconstruction error
```
L_bob = L1_distance(plaintext, bob_output)
```

**Alice's Loss**: Composite objective
```
L_alice = L_bob + (1 - eve_loss²) + Σ(1 - attacker_loss²)
```

**Key Generator Loss**: Similar to Alice's loss

**Private Key Generator Loss**: Focuses on Bob's accuracy plus attacking resistance

### Training Loop

1. Generate random noise and plaintext batches
2. Forward pass through all models
3. Calculate individual losses
4. Compute gradients for each model
5. Update parameters via Adam optimizer
6. Repeat for configured epochs

### Output

After training:
- Models saved as `{model}_{experiment}.keras`
- Loss plot saved as `training_losses_{experiment}.png`
- Console output shows per-epoch loss metrics

## Key Features

### ✅ Improvements Over Previous Version

1. **Reduced Code Duplication**: BaseModel class eliminates repeated Model definitions
2. **Cleaner Architecture**: CryptoTrainer class handles all training logic
3. **Better Error Handling**: Try-catch blocks with logging
4. **Flexible Experiment Management**: Centralized configurations
5. **Improved CLI**: Better help messages and command options
6. **Scalable Attackers**: Support for any number of attackers
7. **Better Model Management**: Automated path management with `get_model_paths()`
8. **Logging System**: Proper logging instead of print statements
9. **Enhanced Evaluation**: Comprehensive evaluation with statistics
10. **Code Documentation**: Docstrings for all major functions/classes

## Configuration

Edit `config.py` to modify global parameters:

```python
N = 64                  # Vector dimension
BATCH_SIZE = 1024       # Training batch size (overridden per experiment)
EPOCHS = 150            # Default epochs (overridden per experiment)
STEPS_PER_EPOCH = 300   # Training steps per epoch
LEARNING_RATE = 0.0008  # Optimizer learning rate
```

Edit `experiments.py` to add or modify experiment configurations:

```python
EXPERIMENTS = {
    "custom": {
        "batch_size": 512,
        "epochs": 100,
        "steps_per_epoch": 300,
        "num_attackers": 2,
        "description": "Custom experiment"
    }
}
```

## Output Files

After running experiments, models are organized in the `saved_models` directory with subdirectories for each experiment:

```
saved_models/
├── basic/
│   ├── alice.keras                    # Alice's trained model
│   ├── bob.keras                      # Bob's trained model
│   ├── eve.keras                      # Eve's trained model
│   ├── pubgen.keras                   # Public key generator
│   ├── privgen.keras                  # Private key generator
│   └── training_losses.png            # Loss curves visualization
├── exp1/
│   ├── alice.keras
│   ├── bob.keras
│   ├── eve.keras
│   ├── pubgen.keras
│   ├── privgen.keras
│   ├── attacker1.keras                # First attacker (if applicable)
│   └── training_losses.png
├── exp2/
│   ├── alice.keras
│   ├── bob.keras
│   ├── eve.keras
│   ├── pubgen.keras
│   ├── privgen.keras
│   ├── attacker1.keras
│   ├── attacker2.keras                # Second attacker
│   └── training_losses.png
└── exp3/
    └── ...
```

All models are neatly organized by experiment for easy access and comparison.

## Performance Expectations

For successful encryption:
- **Bob's Error**: Should be very low (< 5 bits)
- **Eve's Error**: Should remain high (> 20 bits)
- **Attackers' Error**: Should remain high

## Troubleshooting

### Out of Memory
Reduce `batch_size` in config.py or experiment configurations

### Models Not Loading
Ensure `.keras` files exist in the current directory with correct names

### GPU Not Used
TensorFlow should auto-detect GPU. Check with:
```python
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## References

This project implements concepts from neural cryptography research, demonstrating:
- Adversarial neural network training
- Asymmetric encryption with deep learning
- Multi-agent adversarial optimization

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]
