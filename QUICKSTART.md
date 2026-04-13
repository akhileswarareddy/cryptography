# Quick Start Guide

## 5-Minute Setup

### 1. Install Dependencies (1 min)
```bash
pip install -r requirements.txt
```

### 2. Run Your First Experiment (2 min)
```bash
# List available experiments
python main.py -l

# Run the quick basic experiment
python main.py basic
```

### 3. View Results (1 min)
```bash
# Evaluate the trained model
python evaluate.py basic

# Training losses plot saves to: training_losses_basic.png
```

## Common Commands

### Training
```bash
# Run each experiment
python main.py basic     # ~1-2 minutes
python main.py exp1      # ~10-15 minutes (longer)
python main.py exp2      # ~5-10 minutes
python main.py exp3      # ~5-10 minutes

# With verbose output
python main.py exp1 --verbose
```

### Evaluation
```bash
# Evaluate with default settings (5 batches, size 2)
python evaluate.py basic

# Evaluate with more batches
python evaluate.py exp1 -n 10

# Evaluate with larger batch size
python evaluate.py exp2 -n 5 -b 8

# Everything
python evaluate.py exp3 -n 10 -b 4 --verbose
```

## What to Expect

### During Training
- Progress bars show loss metrics for each component
- Lower Bob loss = better decryption
- Higher Eve loss = better security
- Takes 1-15 minutes depending on experiment

### After Training
- Files created:
  - `alice_basic.keras`, `bob_basic.keras`, etc. (model files)
  - `training_losses_basic.png` (loss curves)
- Console shows completion message

### During Evaluation
- Shows bit error rates for each model
- Bob should have LOW error (< 5 bits)
- Eve should have HIGH error (> 20 bits)
- Summary statistics provided

## File Organization

After running experiments, all models are saved in organized directories:

```
saved_models/
├── basic/                          # Experiment models
│   ├── alice.keras
│   ├── bob.keras
│   ├── eve.keras
│   ├── pubgen.keras
│   ├── privgen.keras
│   └── training_losses.png
├── exp1/                           # Experiment models
│   ├── *.keras files
│   ├── attacker1.keras
│   └── training_losses.png
├── exp2/
│   └── ...
└── exp3/
    └── ...
```

Each experiment's models are in its own folder inside `saved_models/` for organized storage and easy comparison.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Module not found | Run `pip install -r requirements.txt` |
| CUDA out of memory | Reduce batch_size in config.py or use CPU |
| Models not loading | Ensure .keras files in current directory |
| Slow performance | Use GPU or reduce batch_size |

## Next Steps

1. Read [README.md](README.md) for detailed documentation
2. Check [IMPROVEMENTS.md](IMPROVEMENTS.md) for architecture details
3. Modify [experiments.py](experiments.py) to create custom experiments
4. Edit [config.py](config.py) to tune hyperparameters

## Tips & Tricks

### Speed Up Training
```bash
# Use basic experiment (fastest)
python main.py basic

# Or reduce batch size in config.py
```

### Use GPU
```bash
# Check if TensorFlow sees GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Create Custom Experiment
Edit `experiments.py`:
```python
"my_experiment": {
    "batch_size": 256,
    "epochs": 20,
    "steps_per_epoch": 300,
    "num_attackers": 1,
    "description": "My custom experiment"
}
```

Then run:
```bash
python main.py my_experiment
```

## Getting Help

```bash
# See all options
python main.py --help
python evaluate.py --help

# Run with verbose logging
python main.py exp1 --verbose
python evaluate.py basic --verbose
```

Enjoy experimenting! 🚀
