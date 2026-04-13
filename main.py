"""
Main entry point for neural cryptography experiments
"""

import argparse
import logging
import sys
import tensorflow as tf
from config import N, LEARNING_RATE
from utils import create_batch, l1_distance, get_model_paths
from models import Model, PubKeyGenModel
from train import CryptoTrainer
from experiments import EXPERIMENTS, get_experiment_config, list_experiments as print_experiments

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_experiment(experiment_name):
    """Run a specific experiment"""
    try:
        config = get_experiment_config(experiment_name)
    except ValueError as e:
        logger.error(f"Invalid experiment: {e}")
        return False
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Running: {config['description']}")
    logger.info(f"{'='*70}\n")
    logger.info(f"Configuration:")
    for key, value in config.items():
        if key != 'description':
            logger.info(f"  {key}: {value}")
    logger.info("")
    
    batch_size = config["batch_size"]
    epochs = config["epochs"]
    steps_per_epoch = config["steps_per_epoch"]
    num_attackers = config["num_attackers"]
    
    try:
        # Instantiate core models
        logger.info("Initializing models...")
        alice = Model(N)
        bob = Model(N)
        eve = Model(N)
        pubgen = PubKeyGenModel(N)
        privgen = Model(N)
        
        # Create attacker models
        attackers = [Model(N) for _ in range(num_attackers)]
        
        # Create trainer
        logger.info("Creating trainer...")
        trainer = CryptoTrainer(
            alice=alice,
            bob=bob,
            eve=eve,
            pubgen=pubgen,
            privgen=privgen,
            loss_fn=l1_distance,
            learning_rate=LEARNING_RATE,
            attackers=attackers
        )
        
        # Create batch function
        def create_batch_fn():
            return create_batch(batch_size)
        
        # Get model paths and create directory
        model_paths = get_model_paths(experiment_name)
        
        # Train
        logger.info("Starting training...")
        loss_history = trainer.train(
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            create_batch_fn=create_batch_fn,
            save_plot=True,
            plot_filename=model_paths["plot"]
        )
        
        # Save models
        logger.info("Saving models...")
        
        alice.save(model_paths["alice"])
        bob.save(model_paths["bob"])
        eve.save(model_paths["eve"])
        pubgen.save(model_paths["pubgen"])
        privgen.save(model_paths["privgen"])
        
        for i, attacker in enumerate(attackers):
            attacker.save(model_paths["attackers"][i])
        
        logger.info(f"\nModels saved in: saved_models/{experiment_name}/")
        logger.info(f"Experiment '{experiment_name}' completed successfully!\n")
        
        return True
        
    except Exception as e:
        logger.error(f"Error during experiment: {e}", exc_info=True)
        return False


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Neural Cryptography Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py basic           # Run basic experiment
  python main.py exp1            # Run experiment 1
  python main.py -l              # List all experiments
  python main.py exp2 --verbose  # Run exp2 with verbose output
        """
    )
    
    parser.add_argument(
        "experiment",
        nargs="?",
        choices=list(EXPERIMENTS.keys()),
        help="Experiment to run"
    )
    
    parser.add_argument(
        "-l", "--list",
        action="store_true",
        help="List all available experiments"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    if args.list:
        print_experiments()
        return 0
    
    if not args.experiment:
        parser.print_help()
        logger.error("Please specify an experiment to run or use -l to list experiments")
        return 1
    
    # Run experiment
    success = run_experiment(args.experiment)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
    main()
