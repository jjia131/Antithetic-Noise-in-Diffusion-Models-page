#!/usr/bin/env python3
"""
DiT (Diffusion Transformer) Symmetry Analysis

This script analyzes the antisymmetry properties of diffusion models during the denoising process.
It computes antisymmetry scores across different timesteps and visualizes the results.

Dependencies:
    - torch
    - torchvision
    - diffusers
    - PIL
    - matplotlib
    - numpy
    - tqdm

Usage:
    python symmetry_analysis.py
"""

import os
import random
from typing import List, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL

# Local imports
from diffusion import create_diffusion
from download import find_model
from models import DiT_XL_2


class SymmetryAnalyzer:
    def __init__(self, image_size: int = 256):
        """
        Initialize the symmetry analyzer.
        
        Args:
            image_size: Size of generated images (256 or 512)
        """
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.image_size = image_size
        self.latent_size = image_size // 8
        
        # Disable gradients for inference
        torch.set_grad_enabled(False)
        
        if self.device == "cpu":
            print("GPU not found. Using CPU instead.")
        
        self._load_models()
        self._setup_output_directory()
    
    def _load_models(self):
        """Load the DiT model."""
        print("Loading models...")
        
        # Load DiT model
        self.model = DiT_XL_2(input_size=self.latent_size).to(self.device)
        state_dict = find_model(f"DiT-XL-2-{self.image_size}x{self.image_size}.pt")
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        print("Models loaded successfully!")
    
    def _setup_output_directory(self):
        """Create output directory for plots."""
        os.makedirs("symmetry", exist_ok=True)
    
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
        
        numerator = np.trapezoid((0.5 * f_neg + 0.5 * f_values - f_mean) ** 2, x)
        denominator = np.trapezoid((f_values - f_mean) ** 2, x)
        
        return 1 - numerator / denominator if denominator != 0 else 0.0
    
    def analyze_timestep(self, 
                        noise: torch.Tensor, 
                        t_step: int, 
                        index: Tuple[int, int, int],
                        lambdas: List[float],
                        diffusion,
                        model_kwargs: dict) -> Tuple[List[float], float]:
        """
        Analyze antisymmetry for a specific timestep.
        
        Args:
            noise: Input noise tensor
            t_step: Diffusion timestep
            index: Coordinate indices (channel, height, width)
            lambdas: Range of lambda values for scaling
            diffusion: Diffusion scheduler
            model_kwargs: Model keyword arguments
            
        Returns:
            Tuple of (function values, antisymmetry score)
        """
        first_coordinates_t = []
        index_1, index_2, index_3 = index
        
        for lam in lambdas:
            z_scaled = noise * lam
            x = torch.cat([z_scaled, z_scaled], 0)
            B = x.shape[0]
            t = torch.tensor([t_step] * B, device=x.device)
            
            # Get model prediction
            out = diffusion.p_mean_variance(
                self.model.forward_with_cfg,
                x, 
                t,
                clip_denoised=False, 
                denoised_fn=None,
                model_kwargs=model_kwargs
            )
            
            # Predict epsilon from x_start
            eps = diffusion._predict_eps_from_xstart(x, t, out["pred_xstart"])
            first_coordinates_t.append(eps[0, index_1, index_2, index_3].item())
        
        f_values = np.array(first_coordinates_t)
        x_vals = np.array(lambdas)
        as_score = self.compute_antisymmetry_score(x_vals, f_values)
        
        return first_coordinates_t, as_score
    
    def create_plot(self, 
                   timesteps_to_plot: List[int],
                   all_results: List[Tuple[List[float], float]],
                   index: Tuple[int, int, int],
                   lambdas: List[float]):
        """
        Create and save the symmetry analysis plot.
        
        Args:
            timesteps_to_plot: List of timesteps analyzed
            all_results: Results from analysis
            index: Coordinate indices
            lambdas: Lambda values used
        """
        index_1, index_2, index_3 = index
        rows = 2
        cols = (len(timesteps_to_plot) + 1) // rows
        
        plt.figure(figsize=(3 * cols, 6))
        
        for idx, (t_step, (first_coordinates_t, _)) in enumerate(zip(timesteps_to_plot, all_results)):
            plt.subplot(rows, cols, idx + 1)
            plt.plot(lambdas, first_coordinates_t)
            plt.title(f"t={t_step}")
            plt.xlabel("λ")
            plt.ylabel(f"({index_1}, {index_2}, {index_3})")
            plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"symmetry/{index_1}_{index_2}_{index_3}.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved plot as symmetry/{index_1}_{index_2}_{index_3}.png")
    
    def run_analysis(self, 
                    seed: int = 37,
                    num_sampling_steps: int = 50,
                    cfg_scale: int = 4,
                    epochs: int = 10):
        """
        Run the complete symmetry analysis.
        
        Args:
            seed: Random seed for reproducibility
            num_sampling_steps: Number of diffusion steps
            cfg_scale: Classifier-free guidance scale
            epochs: Number of analysis epochs
        """
        # Set seeds for reproducibility
        torch.manual_seed(seed)
        random.seed(seed)
        
        # Setup diffusion scheduler
        diffusion = create_diffusion(str(num_sampling_steps))
        
        # Generate noise
        n = 1
        noise = torch.randn(n, 4, self.latent_size, self.latent_size, device=self.device)
        
        # Analysis parameters
        timesteps_to_plot = [1, 5, 10, 15, 20, 25, 30, 35, 40, 49]
        lambdas = list(np.arange(-1, 1.01, 0.01))
        
        # Model configuration
        y_null = torch.tensor([1000] * n, device=self.device)
        y_full = torch.cat([y_null, y_null], 0)
        model_kwargs = dict(y=y_full, cfg_scale=cfg_scale)
        
        # Predefined indices for analysis
        indices = [
            (2, 23, 3), (1, 23, 4), (1, 18, 14),
            (2, 9, 31), (2, 27, 1), (1, 11, 25),
            (0, 8, 1), (2, 22, 3), (0, 4, 15)
        ]
        
        print(f"Starting analysis for {epochs} epochs...")
        
        for count in range(epochs):
            if count >= len(indices):
                print(f"Warning: Only {len(indices)} predefined indices available, stopping at epoch {count}")
                break
                
            index = indices[count]
            #index = random.randint(0,3), random.randint(0,31), random.randint(0,31)
            print(f"\nAnalyzing coordinates: {index}")
            
            # Analyze all timesteps for current index
            all_results = []
            as_scores = []
            
            for t_step in tqdm(timesteps_to_plot, desc="Processing timesteps"):
                first_coordinates_t, as_score = self.analyze_timestep(
                    noise, t_step, index, lambdas, diffusion, model_kwargs
                )
                all_results.append((first_coordinates_t, as_score))
                as_scores.append(as_score)
            
            # Create and save plot
            self.create_plot(timesteps_to_plot, all_results, index, lambdas)
            
            # Print results
            print("Antisymmetry scores:")
            for t_step, as_score in zip(timesteps_to_plot, as_scores):
                print(f"  t={t_step}: AS(f)={as_score:.4f}")


def main():
    """Main execution function."""
    # Configuration
    CONFIG = {
        'image_size': 256,
        'seed': 37,
        'num_sampling_steps': 50,
        'cfg_scale': 4,
        'epochs': 10
    }
    
    print("DiT Symmetry Analysis")
    print("=" * 50)
    print(f"Configuration: {CONFIG}")
    print("=" * 50)
    
    # Initialize and run analysis
    analyzer = SymmetryAnalyzer(
        image_size=CONFIG['image_size']
    )
    
    analyzer.run_analysis(
        seed=CONFIG['seed'],
        num_sampling_steps=CONFIG['num_sampling_steps'],
        cfg_scale=CONFIG['cfg_scale'],
        epochs=CONFIG['epochs']
    )
    
    print("\nAnalysis completed successfully!")


if __name__ == "__main__":
    main()