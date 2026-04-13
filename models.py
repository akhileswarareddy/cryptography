"""
Neural network model definitions for cryptosystem
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from config import N


@keras.saving.register_keras_serializable()
class BaseModel(keras.Model):
    """Base model class for shared architecture"""
    
    def __init__(self, n, use_concatenate=False, **kwargs):
        super().__init__(**kwargs)
        self.n = n
        self.use_concatenate = use_concatenate
        self.fc = layers.Dense(2 * n, activation='relu')
        
        if use_concatenate:
            self.combine = layers.Concatenate()
        
        # Convolutional layers
        self.conv1 = layers.Conv1D(2, 4, 1, 'same', activation='sigmoid')
        self.conv2 = layers.Conv1D(4, 2, 2, 'valid', activation='sigmoid')
        self.conv3 = layers.Conv1D(4, 1, 1, 'same', activation='sigmoid')
        self.conv4 = layers.Conv1D(1, 1, 1, 'same', activation='tanh')
        self.flatten = layers.Flatten()

    def call(self, inputs):
        # Handle concatenation if needed
        if self.use_concatenate:
            x = self.combine(inputs)
        else:
            x = inputs
            
        x = self.fc(x)
        x = self.conv1(x[..., tf.newaxis])
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        output = self.flatten(x)
        return output
        
    def get_config(self):
        config = super().get_config()
        config.update({
            'n': self.n,
            'use_concatenate': self.use_concatenate
        })
        return config

    @classmethod
    def from_config(cls, config):
        n = config.pop('n')
        use_concatenate = config.pop('use_concatenate', False)
        return cls(n, use_concatenate, **config)


@keras.saving.register_keras_serializable()
class Model(BaseModel):
    """Encryption/Decryption model (uses concatenation for two inputs)"""
    
    def __init__(self, n, **kwargs):
        super().__init__(n, use_concatenate=True, **kwargs)


@keras.saving.register_keras_serializable()
class PubKeyGenModel(BaseModel):
    """Public key generation model (single input)"""
    
    def __init__(self, n, **kwargs):
        super().__init__(n, use_concatenate=False, **kwargs)