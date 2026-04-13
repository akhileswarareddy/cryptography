import tensorflow as tf
from tensorflow import keras
from config import N, LEARNING_RATE
from utils import create_batch, l1_distance
from models import Model, PubKeyGenModel
from train import create_train_step, train

# Override for basic experiment
BATCH_SIZE = 256
EPOCHS = 10
STEPS_PER_EPOCH = 300

# Instantiate models
alice = Model(N)
bob = Model(N)
eve = Model(N)
pubgen = PubKeyGenModel(N)
privgen = Model(N)

# Optimizers
alice_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
bob_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
eve_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
pubgen_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
privgen_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

# Loss function
loss_fn = l1_distance

# Create train step
train_step_fn = create_train_step(alice, bob, eve, pubgen, privgen, alice_optim, bob_optim, eve_optim, pubgen_optim, privgen_optim, loss_fn)

# Modify create_batch for different batch size
def create_batch_fn():
    return create_batch(BATCH_SIZE)

# Train
bob_losses, eve_losses = train(EPOCHS, STEPS_PER_EPOCH, train_step_fn, create_batch_fn, attacker1=False)

# Save models
alice.save("alice.keras")
bob.save("bob.keras")
eve.save("eve.keras")
pubgen.save("pubgen.keras")
privgen.save("privgen.keras")