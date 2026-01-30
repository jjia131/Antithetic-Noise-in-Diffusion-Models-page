#!/usr/bin/env python3
"""
Glow Normalizing Flow Symmetry Analysis

This script analyzes the antisymmetry properties of Glow normalizing flow models
using interpolated sampling. It computes antisymmetry scores across different
pixel coordinates and visualizes the results.

Usage:
    python norm_flow_as_score.py
"""

import os
import random
from typing import List, Tuple, Optional

import numpy as np
import torch
import torchvision as tv
import normflows as nf
import matplotlib.pyplot as plt
from torchvision.utils import save_image
from tqdm import tqdm


class GlowSymmetryAnalyzer:
    """Analyzes antisymmetry properties of Glow normalizing flow models."""
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (3, 32, 32),
                 hidden_channels: int = 512,
                 num_levels: int = 3,
                 num_blocks: int = 16,
                 num_classes: int = 10,
                 device_id: int = 0,
                 checkpoint_path: Optional[str] = None):
        """
        Initialize the Glow symmetry analyzer.
        
        Args:
            input_shape: Shape of input images (C, H, W)
            hidden_channels: Number of hidden channels in Glow blocks
            num_levels: Number of levels in multiscale architecture
            num_blocks: Number of Glow blocks per level
            num_classes: Number of classes for conditional generation
            device_id: CUDA device ID to use
            checkpoint_path: Path to model checkpoint
        """
        self.input_shape = input_shape
        self.hidden_channels = hidden_channels
        self.num_levels = num_levels
        self.num_blocks = num_blocks
        self.num_classes = num_classes
        self.n_dims = np.prod(input_shape)
        self.channels = input_shape[0]
        
        # Setup device
        self.device = torch.device(f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Model configuration
        self.split_mode = 'channel'
        self.scale = True
        
        # Set checkpoint path
        self.checkpoint_path = checkpoint_path or f'ckpts/glow/{hidden_channels}-final.pth'
        
        self._build_model()
        self._load_checkpoint()
    
    def _build_model(self):
        """Build the multiscale Glow model architecture."""
        print("Building Glow model...")
        
        # Initialize components
        q0 = []
        merges = []
        flows = []
        
        # Build each level of the multiscale architecture
        for i in range(self.num_levels):
            flows_ = []
            
            # Add Glow blocks for current level
            for j in range(self.num_blocks):
                flows_ += [nf.flows.GlowBlock(
                    self.channels * 2 ** (self.num_levels + 1 - i), 
                    self.hidden_channels,
                    split_mode=self.split_mode, 
                    scale=self.scale
                )]
            
            # Add squeeze operation
            flows_ += [nf.flows.Squeeze()]
            flows += [flows_]
            
            # Add merge operations and distributions
            if i > 0:
                merges += [nf.flows.Merge()]
                latent_shape = (
                    self.input_shape[0] * 2 ** (self.num_levels - i), 
                    self.input_shape[1] // 2 ** (self.num_levels - i), 
                    self.input_shape[2] // 2 ** (self.num_levels - i)
                )
            else:
                latent_shape = (
                    self.input_shape[0] * 2 ** (self.num_levels + 1), 
                    self.input_shape[1] // 2 ** self.num_levels, 
                    self.input_shape[2] // 2 ** self.num_levels
                )
            
            q0 += [nf.distributions.ClassCondDiagGaussian(latent_shape, self.num_classes)]
        
        # Construct the multiscale flow model
        self.model = nf.MultiscaleFlow(q0, flows, merges)
        self.model = self.model.to(self.device)
        
        print("Model built successfully!")
    
    def _load_checkpoint(self):
        """Load model weights from checkpoint."""
        try:
            print(f"Loading checkpoint from: {self.checkpoint_path}")
            self.model.load(self.checkpoint_path)
            print("Checkpoint loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            print("Proceeding with randomly initialized model.")
    
    @staticmethod
    def compute_antisymmetry_score(x: np.ndarray, f_values: np.ndarray) -> float:
        """
        Compute the antisymmetry score for a function.
        
        Args:
            x: Input values (lambdas)
            f_values: Function values at each x
            
        Returns:
            Antisymmetry score between 0 and 1
        """
        f_mean = np.mean(f_values)
        f_neg = f_values[::-1]  # Reverse the array
        
        numerator = np.trapz((0.5 * f_neg + 0.5 * f_values - f_mean) ** 2, x)
        denominator = np.trapz((f_values - f_mean) ** 2, x)
        
        return 1 - numerator / denominator if denominator != 0 else 0.0
    
    def generate_random_indices(self, num_indices: int = 10, seed: int = 42) -> List[Tuple[int, int, int]]:
        """
        Generate random pixel coordinates for analysis.
        
        Args:
            num_indices: Number of random indices to generate
            seed: Random seed for reproducibility
            
        Returns:
            List of (channel, height, width) tuples
        """
        random.seed(seed)
        indices = []
        
        for i in range(num_indices):
            channel = random.randint(0, self.input_shape[0] - 1)
            height = random.randint(0, self.input_shape[1] - 1)
            width = random.randint(0, self.input_shape[2] - 1)
            indices.append((channel, height, width))
        
        return indices
    
    def get_predefined_indices(self) -> List[Tuple[int, int, int]]:
        """
        Get predefined pixel coordinates for consistent analysis.
        
        Returns:
            List of strategically chosen (channel, height, width) tuples
        """
        h, w = self.input_shape[1], self.input_shape[2]
        
        indices = [(0, 0, 0),     # Top-left pixel, channel 0
                   (1, 10, 10),   # Center-ish pixel, channel 1
                   (2, 20, 20),   # Bottom-right-ish pixel, channel 2
                   (0, 15, 15),   # Middle pixel, channel 0
                   (1, 5, 25),    # Top-right area, channel 1
                   (2, 25, 5),    # Bottom-left area, channel 2
                   (0, 31, 31),   # Bottom-right corner, channel 0
                   (1, 0, 31),    # Top-right corner, channel 1
                   (2, 31, 0),     # Bottom-left corner, channel 2
                   (0, 27, 16)     # Bottom-left corner, channel 2
                  ]
        
        return indices
    
    def extract_pixel_values(self, 
                           interpolated_output: List[Tuple], 
                           indices: List[Tuple[int, int, int]]) -> Tuple[List[float], List[List[float]]]:
        """
        Extract pixel values from interpolated samples.
        
        Args:
            interpolated_output: Output from model.sample_interpolated()
            indices: List of pixel coordinates to extract
            
        Returns:
            Tuple of (lambda values, pixel values for each index)
        """
        f_values_list = [[] for _ in range(len(indices))]
        lambdas = []
        
        print("Extracting pixel values from interpolated samples...")
        
        for lam, z, log_q in tqdm(interpolated_output):
            # Clamp values to valid range and reshape
            img = torch.clamp(z, 0, 1)
            img = img.view(1, *self.input_shape)  # Ensure shape is (1, C, H, W)
            
            lambdas.append(lam)
            
            # Extract values at specified coordinates
            for idx, (c, h, w) in enumerate(indices):
                val = img[0, c, h, w].detach().cpu().item()
                f_values_list[idx].append(val)
        
        return lambdas, f_values_list
    
    def compute_scores(self, 
                      lambdas: List[float], 
                      f_values_list: List[List[float]], 
                      indices: List[Tuple[int, int, int]]) -> List[float]:
        """
        Compute antisymmetry scores for all indices.
        
        Args:
            lambdas: Lambda values from interpolation
            f_values_list: Pixel values for each index
            indices: Pixel coordinates
            
        Returns:
            List of antisymmetry scores
        """
        x_vals = np.array(lambdas)
        as_scores = []
        
        print("\nComputing antisymmetry scores:")
        
        for idx, f_values in enumerate(f_values_list):
            f_values = np.array(f_values)
            as_score = self.compute_antisymmetry_score(x_vals, f_values)
            as_scores.append(as_score)
            
            print(f"  Index {indices[idx]} -> AS(f) = {as_score:.4f}")
        
        return as_scores
    
    def create_visualization(self, 
                           lambdas: List[float], 
                           f_values_list: List[List[float]], 
                           indices: List[Tuple[int, int, int]],
                           output_filename: str = "glow_symmetry_analysis.png"):
        """
        Create and save visualization of the analysis results.
        
        Args:
            lambdas: Lambda values from interpolation
            f_values_list: Pixel values for each index
            indices: Pixel coordinates
            output_filename: Name of output file
        """
        x_vals = np.array(lambdas)
        num_indices = len(indices)
        
        # Calculate subplot layout
        cols = min(5, num_indices)
        rows = int(np.ceil(num_indices / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.5))
        if rows == 1 and cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if rows > 1 or cols > 1 else [axes]
        
        # Plot each index
        for idx, f_values in enumerate(f_values_list):
            f_values = np.array(f_values)
            axes[idx].plot(x_vals, f_values, linewidth=2)
            axes[idx].set_title(f"Index {indices[idx]}", fontsize=10)
            axes[idx].set_xlabel("λ", fontsize=9)
            axes[idx].set_ylabel("Pixel Value", fontsize=9)
            axes[idx].grid(True, alpha=0.3)
            axes[idx].tick_params(labelsize=8)
        
        # Remove unused subplots
        for j in range(num_indices, len(axes)):
            fig.delaxes(axes[j])
        
        plt.tight_layout()
        plt.savefig(output_filename, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"Saved visualization as {output_filename}")
    
    def run_analysis(self, 
                    seed: int = 30,
                    num_samples: int = 1,
                    use_predefined_indices: bool = True,
                    num_random_indices: int = 10,
                    output_filename: str = "glow_symmetry_analysis.png"):
        """
        Run the complete symmetry analysis.
        
        Args:
            seed: Random seed for reproducibility
            num_samples: Number of samples for interpolation
            use_predefined_indices: Whether to use predefined or random indices
            num_random_indices: Number of random indices if not using predefined
            output_filename: Name of output visualization file
        """
        print("Glow Symmetry Analysis")
        print("=" * 50)
        
        # Set seed for reproducibility
        torch.manual_seed(seed)
        
        # Choose indices for analysis
        if use_predefined_indices:
            indices = self.get_predefined_indices()
            print(f"Using {len(indices)} predefined pixel coordinates")
        else:
            indices = self.generate_random_indices(num_random_indices, seed)
            print(f"Using {len(indices)} random pixel coordinates")
        
        # Generate interpolated samples
        print(f"\nGenerating {num_samples} interpolated samples...")
        with torch.no_grad():
            interpolated_output = self.model.sample_interpolated(num_samples=num_samples)
        
        print(f"Generated {len(interpolated_output)} interpolation points")
        
        # Extract pixel values
        lambdas, f_values_list = self.extract_pixel_values(interpolated_output, indices)
        
        # Compute antisymmetry scores
        as_scores = self.compute_scores(lambdas, f_values_list, indices)
        
        # Create visualization
        self.create_visualization(lambdas, f_values_list, indices, output_filename)
        
        print(f"\nAnalysis completed! Average AS score: {np.mean(as_scores):.4f}")
        
        return {
            'indices': indices,
            'lambdas': lambdas,
            'f_values_list': f_values_list,
            'as_scores': as_scores
        }


def main():
    """Main execution function."""
    # Configuration
    CONFIG = {
        'input_shape': (3, 32, 32),
        'hidden_channels': 512,
        'num_levels': 3,
        'num_blocks': 16,
        'num_classes': 10,
        'device_id': 0,  # Changed from 6 to 0 for more common usage
        'checkpoint_path': None,  # Will use default path
        'seed': 30,
        'num_samples': 1,
        'use_predefined_indices': False,  # Set to True for consistent analysis
        'num_random_indices': 10,
        'output_filename': "symmetry/glow_symmetry_analysis.png"
    }

    def ensure_folder_exists(path: str):
        """Ensure that the given folder exists, create it if not."""
        os.makedirs(path, exist_ok=True)
    
    # Example usage
    ensure_folder_exists("symmetry")

    print("Glow Normalizing Flow Symmetry Analysis")
    print("=" * 60)
    print(f"Configuration:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print("=" * 60)
    
    try:
        # Initialize analyzer
        analyzer = GlowSymmetryAnalyzer(
            input_shape=CONFIG['input_shape'],
            hidden_channels=CONFIG['hidden_channels'],
            num_levels=CONFIG['num_levels'],
            num_blocks=CONFIG['num_blocks'],
            num_classes=CONFIG['num_classes'],
            device_id=CONFIG['device_id'],
            checkpoint_path=CONFIG['checkpoint_path']
        )
        
        # Run analysis
        results = analyzer.run_analysis(
            seed=CONFIG['seed'],
            num_samples=CONFIG['num_samples'],
            use_predefined_indices=CONFIG['use_predefined_indices'],
            num_random_indices=CONFIG['num_random_indices'],
            output_filename=CONFIG['output_filename']
        )
        
        print("\nAnalysis completed successfully!")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        raise


if __name__ == "__main__":
    main()