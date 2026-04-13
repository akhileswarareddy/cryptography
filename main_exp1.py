from config import N, EPOCHS, STEPS_PER_EPOCH, LEARNING_RATE
from utils import create_batch, l1_distance
from models import Model, PubKeyGenModel
from train import create_train_step, train
import tensorflow as tf

# Instantiate models
alice = Model(N)
bob = Model(N)
eve = Model(N)
pubgen = PubKeyGenModel(N)
privgen = Model(N)
attacker1 = Model(N)

# Optimizers
alice_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
bob_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
eve_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
pubgen_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
privgen_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
attacker1_optim = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

# Loss function
loss_fn = l1_distance

# Create train step
train_step_fn = create_train_step(alice, bob, eve, pubgen, privgen, alice_optim, bob_optim, eve_optim, pubgen_optim, privgen_optim, loss_fn, attacker1, attacker1_optim)

# Train
bob_losses, eve_losses, attacker1_losses = train(EPOCHS, STEPS_PER_EPOCH, train_step_fn, lambda: create_batch(BATCH_SIZE), attacker1=True)

# Save models
alice.save("alice.keras")
bob.save("bob.keras")
eve.save("eve.keras")
pubgen.save("pubgen.keras")
privgen.save("privgen.keras")
attacker1.save("attacker1.keras")