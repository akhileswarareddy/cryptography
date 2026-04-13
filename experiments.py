"""
Centralized experiment configurations for neural cryptography
"""

EXPERIMENTS = {
    "basic": {
        "batch_size": 256,
        "epochs": 10,
        "steps_per_epoch": 300,
        "num_attackers": 0,
        "description": "Basic experiment: Alice, Bob, Eve",
    },
    "exp1": {
        "batch_size": 1024,
        "epochs": 150,
        "steps_per_epoch": 300,
        "num_attackers": 1,
        "description": "Experiment 1: Alice, Bob, Eve, Attacker1",
    },
    "exp2": {
        "batch_size": 512,
        "epochs": 50,
        "steps_per_epoch": 300,
        "num_attackers": 2,
        "description": "Experiment 2: Alice, Bob, Eve, Attacker1, Attacker2",
    },
    "exp3": {
        "batch_size": 512,
        "epochs": 75,
        "steps_per_epoch": 300,
        "num_attackers": 3,
        "description": "Experiment 3: Alice, Bob, Eve, Attacker1, Attacker2, Attacker3",
    },
}

def get_experiment_config(name):
    """Get configuration for an experiment"""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {name}. Available: {list(EXPERIMENTS.keys())}")
    return EXPERIMENTS[name]

def list_experiments():
    """Print all available experiments"""
    print("\nAvailable Experiments:")
    print("-" * 70)
    for name, config in EXPERIMENTS.items():
        print(f"\n{name}:")
        print(f"  Description:    {config['description']}")
        print(f"  Batch Size:     {config['batch_size']}")
        print(f"  Epochs:         {config['epochs']}")
        print(f"  Steps/Epoch:    {config['steps_per_epoch']}")
        print(f"  Num Attackers:  {config['num_attackers']}")
