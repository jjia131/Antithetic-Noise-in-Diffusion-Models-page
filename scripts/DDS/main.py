#!/usr/bin/env python3
"""
MRI Diffusion Model Inference Script

This script runs diffusion model sampling for MRI reconstruction tasks.
Supports various sampling strategies and configurations.

Usage:
    python main.py <seed> <use_neg> <group> <gpu_id>

Examples:
    python main.py 60 0 neg 0
    python main.py 60 1 pos 1
    python main.py 80 0 rand1 2
    python main.py 90 0 rand2 3

Arguments:
    seed (int): Random seed for antithetic noise generation
    use_neg (int): Whether to use negative sampling (0 or 1)
    group (str): Experiment group name
    gpu_id (int): GPU device ID to use
"""

import argparse
import traceback
import logging
import yaml
import sys
import os
from pathlib import Path
from typing import Tuple, Any

import torch
import numpy as np

from solver_2d import Diffusion as Diffusion_2d

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('experiment.log')
    ]
)

torch.set_printoptions(sci_mode=False)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run MRI diffusion model sampling",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("seed", type=int, help="Random seed for reproducibility")
    parser.add_argument("use_neg", type=int, choices=[0, 1], 
                       help="Whether to use negative sampling (0 or 1)")
    parser.add_argument("group", type=str, help="Experiment group name")
    parser.add_argument("gpu_id", type=int, help="GPU device ID to use")
    
    # Optional arguments with defaults
    parser.add_argument("--config", type=str, default="fastmri_knee_320_complex.yml",
                       help="Configuration file name")
    parser.add_argument("--type", type=str, default="2d", help="Model type")
    parser.add_argument("--deg", type=str, default="MRI-multi", help="Degradation type")
    parser.add_argument("--dataset_path", type=str, 
                       default="./indist_samples/MRI/file1000033",
                       help="Path to dataset")
    parser.add_argument("--exp", type=str, default="./exp", help="Experiment directory")
    parser.add_argument("--ckpt_load_name", type=str, 
                       default="fastmri_knee_320_complex_1m.pt",
                       help="Checkpoint file name")
    parser.add_argument("--sigma_y", type=float, default=0.01, help="Noise level")
    parser.add_argument("--eta", type=float, default=0.0, 
                       help="DDIM randomness (0 for deterministic)")
    parser.add_argument("--rho", type=float, default=10.0, help="Rho parameter")
    parser.add_argument("--lamb", type=float, default=0.04, help="Lambda parameter")
    parser.add_argument("--gamma", type=float, default=1.0, help="Gamma parameter")
    parser.add_argument("--T_sampling", type=int, default=50, 
                       help="Number of sampling steps")
    parser.add_argument("--image_folder", type=str, default="./results",
                       help="Output directory for results")
    parser.add_argument("--CG_iter", type=int, default=5, 
                       help="Conjugate gradient iterations")
    parser.add_argument("--Nview", type=int, default=16, help="Number of views")
    parser.add_argument("--epoch_numbers", type=int, default=100, 
                       help="Number of epochs")
    parser.add_argument("--mask_type", type=str, default="uniform1d",
                       help="MRI mask type")
    parser.add_argument("--acc_factor", type=int, default=4,
                       help="Acceleration factor")
    parser.add_argument("--nspokes", type=int, default=30, help="Number of spokes")
    parser.add_argument("--center_fraction", type=float, default=0.08,
                       help="Center fraction for MRI sampling")
    
    return parser.parse_args()


def load_config(config_file: str) -> dict:
    """Load configuration from YAML file.
    
    Args:
        config_file: Path to the configuration file
        
    Returns:
        Dictionary containing configuration parameters
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is malformed
    """
    config_path = os.path.join("configs/vp", config_file)
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        return config
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing configuration file: {e}")


def dict2namespace(config: dict) -> argparse.Namespace:
    """Convert nested dictionary to namespace object.
    
    Args:
        config: Dictionary to convert
        
    Returns:
        Namespace object with nested structure preserved
    """
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def setup_device(gpu_id: int) -> torch.device:
    """Setup and return the appropriate device.
    
    Args:
        gpu_id: GPU device ID to use
        
    Returns:
        torch.device object
    """
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        logging.info(f"Using GPU device: {device}")
    else:
        device = torch.device("cpu")
        logging.warning("CUDA not available, using CPU")
    
    return device


def set_random_seeds(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Enable cudnn benchmark for better performance
    torch.backends.cudnn.benchmark = True
    logging.info(f"Random seed set to: {seed}")


def setup_output_directory(args: argparse.Namespace) -> Path:
    """Setup output directory structure.
    
    Args:
        args: Parsed arguments
        
    Returns:
        Path to the output directory
    """
    output_dir = (Path(args.image_folder) / 
                  f"{args.deg}" / 
                  f"{args.mask_type}_acc{args.acc_factor}")
    
    output_dir.mkdir(exist_ok=True, parents=True)
    logging.info(f"Output directory: {output_dir}")
    
    return output_dir


def validate_arguments(args: argparse.Namespace) -> None:
    """Validate command line arguments.
    
    Args:
        args: Parsed arguments
        
    Raises:
        ValueError: If arguments are invalid
    """
    if args.seed < 0:
        raise ValueError("Seed must be non-negative")
    
    if args.gpu_id < 0:
        raise ValueError("GPU ID must be non-negative")
    
    if not os.path.exists(args.dataset_path):
        logging.warning(f"Dataset path does not exist: {args.dataset_path}")
    
    logging.info(f"Arguments validated - Seed: {args.seed}, "
                f"Use negative: {bool(args.use_neg)}, Group: {args.group}")


def main() -> int:
    """Main execution function.
    
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    try:
        # Parse arguments
        args = parse_arguments()
        
        # Validate arguments
        validate_arguments(args)
        
        # Load configuration
        config_dict = load_config(args.config)
        config = dict2namespace(config_dict)
        
        # Setup device and seeds
        device = setup_device(args.gpu_id)
        config.device = device
        set_random_seeds(args.seed)
        
        # Setup output directory
        args.image_folder = setup_output_directory(args)
        
        # Log configuration
        logging.info("Starting diffusion sampling with configuration:")
        logging.info(f"  Config file: {args.config}")
        logging.info(f"  Sampling steps: {args.T_sampling}")
        logging.info(f"  Acceleration factor: {args.acc_factor}")
        
        # Initialize and run diffusion model
        runner = Diffusion_2d(args, config, device=device)
        runner.sample()
        
        logging.info("Sampling completed successfully")
        return 0
        
    except Exception as e:
        logging.error(f"Error during execution: {str(e)}")
        logging.error(f"Traceback: {traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())