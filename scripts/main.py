import os
import time
import logging
import argparse
from pathlib import Path

# Import local modules
from configs.config import get_args
from src.utils import fix_all_seeds, init_logger
from src.data_loader import download_dataset, convert_examples_to_features, get_train_tfdataset, get_validation_tfdataset
from src.model import setup_strategy, load_model
from src.train import Trainer
from src.predict import predict_from_dataset, predict_from_text
from src.deploy import ModelDeployer

def run_training(args):
    """Main training function."""
    logger.info("Starting training / evaluation")

    logger.info("Downloading Data Files")
    dataset_path = download_dataset(args.cache_dir)

    logger.info("Loading Data Files")
    dataset = load_dataset('json', data_files=dataset_path)
    dataset = dataset['train'].train_test_split(0.1, shuffle=False)

    logger.info("Initializing Tokenizer")
    from transformers import RobertaTokenizer
    tokenizer = RobertaTokenizer.from_pretrained(args.tokenizer_name)

    logger.info("Preparing Features")
    dataset = dataset.map(convert_examples_to_features, batched=True, fn_kwargs={"tokenizer": tokenizer, "args": args})

    logger.info("Initializing training and validation dataset")
    train_dataset = dataset['train']
    num_train_examples = len(dataset['train'])
    validation_dataset = dataset['test']
    num_validation_examples = len(dataset['test'])

    logger.info(f'Initializing model | {args.model_type.upper()}')
    strategy = setup_strategy(xla=True, fp16=False, no_cuda=False)

    model = load_model(args, strategy)

    # Create TensorFlow datasets
    tf_train_dataset = get_train_tfdataset(train_dataset, num_train_examples, args, strategy)
    tf_validation_dataset = get_validation_tfdataset(validation_dataset, num_validation_examples, args, strategy)

    # Train the model
    trainer = Trainer(model, args, tf_train_dataset, tf_validation_dataset, num_train_examples, num_validation_examples)
    trainer.train(strategy)

    # Save tokenizer
    tokenizer.save_pretrained(args.save_dir)

def run_prediction(args):
    """Run prediction examples."""
    logger.info("Starting prediction")

    # Example predictions
    predict_from_dataset(args)
    predict_from_dataset(args)
    predict_from_dataset(args)

    # Custom text predictions
    predict_from_text(args, "Write a function to add two random numbers")
    predict_from_text(args, "Write a function to find the frequency of items in a list")
    predict_from_text(args, "Write a function to concatenate two dictionary")

def run_deployment(args, platform=None):
    """Deploy the model to specified platform."""
    logger.info(f"Starting deployment to {platform}")

    try:
        deployer = ModelDeployer(args)
        deployer.deploy(platform)
        logger.info(f"Successfully deployed to {platform}")
    except Exception as e:
        logger.error(f"Deployment to {platform} failed: {str(e)}")
        raise

def main():
    """Main execution function with command line arguments."""
    parser = argparse.ArgumentParser(description="Text-to-Code Generation with CodeT5")
    parser.add_argument('--mode', choices=['train', 'predict', 'deploy'], default='auto',
                        help='Mode to run: train, predict, deploy, or auto (default)')
    parser.add_argument('--platform', choices=['aws', 'gcp', 'azure', 'local'],
                        help='Deployment platform (required for deploy mode)')
    parser.add_argument('--model-path', type=str, help='Path to trained model')
    parser.add_argument('--config-file', type=str, help='Path to configuration file')

    args = parser.parse_args()

    # Load configuration
    config = get_args()
    if args.config_file:
        # In a real implementation, you'd load from file
        pass

    if args.model_path:
        config.save_dir = args.model_path

    # Initialize logger
    log_file = os.path.join(config.logging_dir, f"{config.model_type}-{time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime())}.log")
    logger = init_logger(log_file=log_file)

    # Fix seeds
    fix_all_seeds(config.seed)

    try:
        if args.mode == 'train':
            logger.info("Starting training mode")
            run_training(config)
        elif args.mode == 'predict':
            logger.info("Starting prediction mode")
            if not os.path.exists(config.save_dir):
                raise FileNotFoundError(f"Model not found at {config.save_dir}. Please train first or specify --model-path.")
            run_prediction(config)
        elif args.mode == 'deploy':
            if not args.platform:
                raise ValueError("Platform must be specified for deployment mode")
            logger.info(f"Starting deployment to {args.platform}")
            run_deployment(config, args.platform)
        else:  # auto mode
            if os.path.exists(config.save_dir):
                logger.info("Saved model found, running predictions")
                run_prediction(config)
            else:
                logger.info("No saved model found, starting training")
                run_training(config)

    except Exception as e:
        logger.error(f"Execution failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
