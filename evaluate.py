"""
Model evaluation and inference script
"""

import argparse
import logging
import sys
import tensorflow as tf
from tensorflow import keras
from config import N
from utils import create_batch, l1_distance, binary_conversion, get_model_paths
from experiments import EXPERIMENTS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CryptoEvaluator:
    """Evaluate trained cryptosystem models"""
    
    def __init__(self, experiment_name):
        """Load models for a given experiment"""
        self.experiment_name = experiment_name
        self.model_paths = get_model_paths(experiment_name)
        
        logger.info(f"Loading models for experiment: {experiment_name}")
        logger.info(f"From directory: saved_models/{experiment_name}/")
        
        try:
            self.pubgen = keras.models.load_model(self.model_paths["pubgen"])
            self.privgen = keras.models.load_model(self.model_paths["privgen"])
            self.alice = keras.models.load_model(self.model_paths["alice"])
            self.bob = keras.models.load_model(self.model_paths["bob"])
            self.eve = keras.models.load_model(self.model_paths["eve"])
            
            # Load attackers if they exist
            self.attackers = []
            for i in range(10):  # Try loading up to 10 attackers
                try:
                    attacker = keras.models.load_model(self.model_paths["attackers"][i])
                    self.attackers.append(attacker)
                except:
                    break  # Stop when no more attackers found
            
            logger.info(f"Loaded {len(self.attackers)} attacker models")
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
    
    def infer(self, rnd_noise, plain_txt):
        """
        Run inference on batch
        
        Returns:
            dict: Outputs from each model
        """
        pubkey = self.pubgen(rnd_noise)
        privkey = self.privgen([rnd_noise, pubkey])
        ciphertext = self.alice([plain_txt, pubkey])
        
        bob_output = self.bob([ciphertext, privkey])
        eve_output = self.eve([ciphertext, pubkey])
        
        attacker_outputs = []
        for attacker in self.attackers:
            att_output = attacker([ciphertext, privkey])
            attacker_outputs.append(att_output)
        
        return {
            'bob': binary_conversion(bob_output),
            'eve': binary_conversion(eve_output),
            'attackers': [binary_conversion(att) for att in attacker_outputs],
            'plaintext': binary_conversion(plain_txt)
        }
    
    def evaluate(self, num_batches=5, batch_size=2):
        """
        Evaluate model on random batches
        
        Args:
            num_batches (int): Number of batches to evaluate
            batch_size (int): Batch size
        """
        logger.info(f"\nEvaluating on {num_batches} batches of size {batch_size}...")
        print("-" * 70)
        
        bob_errors = []
        eve_errors = []
        attacker_errors = [[] for _ in range(len(self.attackers))]
        
        for batch_num in range(num_batches):
            rnd, plain = create_batch(batch_size)
            outputs = self.infer(rnd, plain)
            
            plain_binary = outputs['plaintext']
            bob_output = outputs['bob']
            eve_output = outputs['eve']
            
            # Calculate errors
            bob_error = l1_distance(plain_binary, bob_output).numpy() * N
            eve_error = l1_distance(plain_binary, eve_output).numpy() * N
            
            bob_errors.append(bob_error)
            eve_errors.append(eve_error)
            
            print(f"\nBatch {batch_num + 1}:")
            print(f"  Bob Error:  {bob_error:.2f} bits")
            print(f"  Eve Error:  {eve_error:.2f} bits")
            
            # Attacker errors
            for i, att_output in enumerate(outputs['attackers']):
                att_error = l1_distance(plain_binary, att_output).numpy() * N
                attacker_errors[i].append(att_error)
                print(f"  Attacker{i+1} Error: {att_error:.2f} bits")
        
        # Print summary
        print("\n" + "-" * 70)
        print("Summary Statistics:")
        print(f"  Bob Error     - Mean: {sum(bob_errors)/len(bob_errors):.2f}, Min: {min(bob_errors):.2f}, Max: {max(bob_errors):.2f}")
        print(f"  Eve Error     - Mean: {sum(eve_errors)/len(eve_errors):.2f}, Min: {min(eve_errors):.2f}, Max: {max(eve_errors):.2f}")
        
        for i in range(len(self.attackers)):
            errors = attacker_errors[i]
            mean_err = sum(errors) / len(errors)
            print(f"  Attacker{i+1} Error - Mean: {mean_err:.2f}, Min: {min(errors):.2f}, Max: {max(errors):.2f}")
        
        print("-" * 70)
        
        return {
            'bob': bob_errors,
            'eve': eve_errors,
            'attackers': attacker_errors
        }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained neural cryptography models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py basic       # Evaluate basic experiment
  python evaluate.py exp1 -n 10  # Evaluate exp1 with 10 batches
  python evaluate.py exp2 -n 5 -b 4  # 5 batches of size 4
        """
    )
    
    parser.add_argument(
        "experiment",
        nargs="?",
        choices=list(EXPERIMENTS.keys()),
        help="Experiment to evaluate"
    )
    
    parser.add_argument(
        "-n", "--num-batches",
        type=int,
        default=5,
        help="Number of batches to evaluate (default: 5)"
    )
    
    parser.add_argument(
        "-b", "--batch-size",
        type=int,
        default=2,
        help="Batch size (default: 2)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if not args.experiment:
        parser.print_help()
        logger.error("Please specify an experiment to evaluate")
        return 1
    
    try:
        evaluator = CryptoEvaluator(args.experiment)
        evaluator.evaluate(
            num_batches=args.num_batches,
            batch_size=args.batch_size
        )
        return 0
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())