"""
Training logic for neural cryptography experiments
"""

import tensorflow as tf
import matplotlib.pyplot as plt
from tqdm import tqdm
from utils import l1_distance


class CryptoTrainer:
    """Handles training of cryptographic models"""
    
    def __init__(self, alice, bob, eve, pubgen, privgen, loss_fn, learning_rate, attackers=None):
        """
        Initialize trainer
        
        Args:
            alice: Encryption model
            bob: Bob's decryption model
            eve: Eve's decryption model
            pubgen: Public key generation model
            privgen: Private key generation model
            loss_fn: Loss function
            learning_rate: Learning rate for optimizers
            attackers: Optional list of attacker models
        """
        self.alice = alice
        self.bob = bob
        self.eve = eve
        self.pubgen = pubgen
        self.privgen = privgen
        self.loss_fn = loss_fn
        self.attackers = attackers or []
        
        # Initialize optimizers
        self.optimizers = {
            'alice': tf.keras.optimizers.Adam(learning_rate=learning_rate),
            'bob': tf.keras.optimizers.Adam(learning_rate=learning_rate),
            'eve': tf.keras.optimizers.Adam(learning_rate=learning_rate),
            'pubgen': tf.keras.optimizers.Adam(learning_rate=learning_rate),
            'privgen': tf.keras.optimizers.Adam(learning_rate=learning_rate),
        }
        
        for i in range(len(self.attackers)):
            self.optimizers[f'attacker{i+1}'] = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    @tf.function
    def train_step(self, rnd_noise, plain_txt):
        """Execute single training step"""
        num_attackers = len(self.attackers)
        losses_dict = {}
        
        # Create gradient tapes
        with tf.GradientTape() as alice_tape, \
             tf.GradientTape() as bob_tape, \
             tf.GradientTape() as eve_tape, \
             tf.GradientTape() as pubgen_tape, \
             tf.GradientTape() as privgen_tape:
            
            # Forward pass
            pubkey = self.pubgen(rnd_noise)
            privkey = self.privgen([rnd_noise, pubkey])
            ciphertext = self.alice([plain_txt, pubkey])
            bob_output = self.bob([ciphertext, privkey])
            eve_output = self.eve([ciphertext, pubkey])
            
            # Attacker outputs
            attacker_outputs = [att([ciphertext, privkey]) for att in self.attackers]
            
            # Calculate base losses
            loss_bob = self.loss_fn(plain_txt, bob_output)
            loss_eve = self.loss_fn(plain_txt, eve_output)
            
            # Add attacker losses to dictionary
            for i, att_output in enumerate(attacker_outputs):
                losses_dict[f'attacker{i+1}'] = self.loss_fn(plain_txt, att_output)
            
            # Composite loss for Alice (wants Bob to succeed, Eve to fail)
            loss_alice = loss_bob + (1 - (loss_eve ** 2))
            for att_loss in losses_dict.values():
                loss_alice += (1 - (att_loss ** 2))
            
            # Pubgen should help Bob while hurting Eve
            loss_pubgen = loss_bob + (1 - (loss_eve ** 2))
            for att_loss in losses_dict.values():
                loss_pubgen += (1 - (att_loss ** 2))
            
            # Privgen should help Bob
            loss_privgen = loss_bob
            for att_loss in losses_dict.values():
                loss_privgen += (1 - (att_loss ** 2))
        
        # Store losses for return
        losses_dict['bob'] = loss_bob
        losses_dict['eve'] = loss_eve
        
        # Apply gradients
        alice_grad = alice_tape.gradient(loss_alice, self.alice.trainable_variables)
        self.optimizers['alice'].apply_gradients(zip(alice_grad, self.alice.trainable_variables))
        
        bob_grad = bob_tape.gradient(loss_bob, self.bob.trainable_variables)
        self.optimizers['bob'].apply_gradients(zip(bob_grad, self.bob.trainable_variables))
        
        eve_grad = eve_tape.gradient(loss_eve, self.eve.trainable_variables)
        self.optimizers['eve'].apply_gradients(zip(eve_grad, self.eve.trainable_variables))
        
        pubgen_grad = pubgen_tape.gradient(loss_pubgen, self.pubgen.trainable_variables)
        self.optimizers['pubgen'].apply_gradients(zip(pubgen_grad, self.pubgen.trainable_variables))
        
        privgen_grad = privgen_tape.gradient(loss_privgen, self.privgen.trainable_variables)
        self.optimizers['privgen'].apply_gradients(zip(privgen_grad, self.privgen.trainable_variables))
        
        # Apply attacker gradients
        for i, attacker in enumerate(self.attackers):
            attacker_tape = tf.GradientTape()
            with attacker_tape:
                att_output = attacker([ciphertext, privkey])
                att_loss = self.loss_fn(plain_txt, att_output)
            att_grad = attacker_tape.gradient(att_loss, attacker.trainable_variables)
            self.optimizers[f'attacker{i+1}'].apply_gradients(zip(att_grad, attacker.trainable_variables))
        
        return losses_dict

    def train(self, epochs, steps_per_epoch, create_batch_fn, save_plot=True, plot_filename="training_losses.png"):
        """
        Train the models
        
        Args:
            epochs (int): Number of training epochs
            steps_per_epoch (int): Steps per epoch
            create_batch_fn: Function that creates batches
            save_plot (bool): Whether to save the plot
            plot_filename (str): Filename for saving plot
            
        Returns:
            dict: Loss history for all models
        """
        loss_history = {
            'bob': [],
            'eve': [],
        }
        
        for i in range(len(self.attackers)):
            loss_history[f'attacker{i+1}'] = []
        
        # Initialize metrics
        loss_averages = {}
        for key in loss_history.keys():
            loss_averages[key] = tf.keras.metrics.Mean()
        
        # Training loop
        for epoch in range(epochs):
            with tqdm(total=steps_per_epoch, desc=f'Epoch {epoch + 1}/{epochs}', unit='batch') as pbar:
                for step in range(steps_per_epoch):
                    rnd_noise, plain_txt = create_batch_fn()
                    losses_dict = self.train_step(rnd_noise, plain_txt)
                    
                    # Update metrics
                    for key, loss_value in losses_dict.items():
                        if key in loss_averages:
                            loss_averages[key].update_state(loss_value)
                    
                    # Update progress bar
                    postfix = {
                        'Bob': f"{loss_averages['bob'].result():.4f}",
                        'Eve': f"{loss_averages['eve'].result():.4f}",
                    }
                    for i in range(len(self.attackers)):
                        key = f'attacker{i+1}'
                        postfix[f'A{i+1}'] = f"{loss_averages[key].result():.4f}"
                    
                    pbar.set_postfix(postfix)
                    pbar.update()
            
            # Record epoch losses
            for key in loss_history.keys():
                loss_history[key].append(loss_averages[key].result().numpy() / 2)
                loss_averages[key].reset_state()
        
        # Plot losses
        if save_plot:
            self._plot_losses(loss_history, plot_filename)
        
        return loss_history

    def _plot_losses(self, loss_history, filename):
        """Plot training losses"""
        plt.figure(figsize=(12, 6))
        for key, losses in loss_history.items():
            plt.plot(losses, label=key.replace('attacker', 'Attacker ').title(), marker='o', markersize=3)
        
        plt.xlabel('Epochs')
        plt.ylabel('Bits Error')
        plt.title('Training Progress')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filename, dpi=150)
        print(f"\nPlot saved to {filename}")
        plt.show()