"""
Utility functions for neural cryptography experiments
"""

import os
import tensorflow as tf
from keras.losses import MeanAbsoluteError
from config import N


def l1_distance(a, b):
    """Calculate L1 distance between two tensors"""
    return MeanAbsoluteError()(a, b)


def create_batch(batch_size):
    """
    Create random batch of noise and plaintext in range [-1, 1]
    
    Args:
        batch_size (int): Number of samples in batch
        
    Returns:
        tuple: (random_noise, plaintext) both in shape (batch_size, N)
    """
    # Generate random integers and convert to float
    rnd_noise = tf.random.uniform(shape=(batch_size, N), minval=0, maxval=2, seed=42, dtype=tf.int32)
    rnd_noise = tf.cast(rnd_noise, tf.float32)
    rnd_noise = (rnd_noise - 0.5) * 2  # Convert to [-1, 1]
    
    plain_txt = tf.random.uniform(shape=(batch_size, N), minval=0, maxval=2, seed=42, dtype=tf.int32)
    plain_txt = tf.cast(plain_txt, tf.float32)
    plain_txt = (plain_txt - 0.5) * 2  # Convert to [-1, 1]
    
    return rnd_noise, plain_txt


def binary_conversion(input_tensor):
    """Convert tensor values to binary {0, 1}"""
    return tf.where(input_tensor >= 0, 1, 0)


def get_model_paths(experiment_name):
    """Get paths for saving/loading models for a given experiment in saved_models directory"""
    saved_models_dir = "saved_models"
    experiment_dir = os.path.join(saved_models_dir, experiment_name)
    os.makedirs(experiment_dir, exist_ok=True)
    
    return {
        "alice": os.path.join(experiment_dir, "alice.keras"),
        "bob": os.path.join(experiment_dir, "bob.keras"),
        "eve": os.path.join(experiment_dir, "eve.keras"),
        "pubgen": os.path.join(experiment_dir, "pubgen.keras"),
        "privgen": os.path.join(experiment_dir, "privgen.keras"),
        "attackers": [os.path.join(experiment_dir, f"attacker{i+1}.keras") for i in range(10)],
        "plot": os.path.join(experiment_dir, "training_losses.png"),
    }