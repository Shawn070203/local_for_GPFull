#!/usr/bin/env python3
"""
Gamma Parameter Optimization for Similarity Merge Algorithm

This script automatically finds the optimal gamma parameter for the similarity_merge method
using grid search and Bayesian optimization approaches.
"""

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import time
import random
from datetime import datetime
import os
import json
from typing import List, Tuple, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import ParameterGrid
from scipy.optimize import minimize
from scipy.stats import uniform
import warnings
warnings.filterwarnings('ignore')

# Import the main algorithm
import sys
import os
sys.path.append('/root/continuous-MCTS-aggregate-methods')
sys.path.append('/root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src')

from root_parallel import noisy_teleporter_RP

class GammaOptimizer:
    """
    Optimizer for finding the best gamma parameter in similarity_merge algorithm
    """
    
    def __init__(self, 
                 start: Tuple[float, float] = (0, 0),
                 goal: Tuple[float, float] = (100, 100),
                 radius: float = 25,
                 max_action_dist: float = 5,
                 num_trials: int = 10,
                 num_runs: int = 8,
                 jobs: int = 4,
                 time_limit: int = 100):
        """
        Initialize the gamma optimizer
        
        Args:
            start: Starting position
            goal: Goal position  
            radius: Goal radius
            max_action_dist: Maximum action distance
            num_trials: Number of trials per gamma value
            num_runs: Number of parallel runs
            jobs: Number of parallel jobs
            time_limit: Time limit for each trial
        """
        self.start = start
        self.goal = goal
        self.radius = radius
        self.max_action_dist = max_action_dist
        self.num_trials = num_trials
        self.num_runs = num_runs
        self.jobs = jobs
        self.time_limit = time_limit
        
        # Results storage
        self.results = []
        self.best_gamma = None
        self.best_score = float('inf')
        
    def evaluate_gamma(self, gamma: float, seed: int) -> Dict[str, Any]:
        """
        Evaluate a single gamma value with one trial
        
        Args:
            gamma: Gamma parameter value
            seed: Random seed for reproducibility
            
        Returns:
            Dictionary containing trial results
        """
        try:
            # Create RP instance with algorithm 2 (similarity_merge)
            rp = noisy_teleporter_RP(
                start=self.start,
                goal=self.goal,
                seed=seed,
                algorithm=2,  # similarity_merge
                jobs=self.jobs,
                num_runs=self.num_runs,
                radius=self.radius,
                max_action_dist=self.max_action_dist
            )
            
            # Modify the similarity_merge method to use the specified gamma
            original_similarity_merge = rp.similarity_merge
            
            def modified_similarity_merge(best_actions, all_root_stats, gamma_param=gamma):
                return original_similarity_merge(best_actions, all_root_stats, gamma_param)
            
            rp.similarity_merge = modified_similarity_merge
            
            # Run the trial
            result, at_goal, inference_time, trial_time = rp.run()
            
            return {
                'gamma': gamma,
                'seed': seed,
                'steps': result,
                'success': at_goal,
                'inference_time': inference_time,
                'trial_time': trial_time,
                'score': result if at_goal else result + 1000  # Penalty for failure
            }
            
        except Exception as e:
            print(f"Error evaluating gamma={gamma}, seed={seed}: {e}")
            return {
                'gamma': gamma,
                'seed': seed,
                'steps': float('inf'),
                'success': False,
                'inference_time': 0,
                'trial_time': 0,
                'score': float('inf')
            }
    
    def grid_search(self, gamma_range: Tuple[float, float] = (0.1, 50.0), 
                   num_points: int = 20, verbose: bool = True) -> Dict[str, Any]:
        """
        Perform grid search over gamma values
        
        Args:
            gamma_range: Range of gamma values to search
            num_points: Number of points in the grid
            verbose: Whether to print progress
            
        Returns:
            Dictionary containing optimization results
        """
        print(f"Starting grid search for gamma in range {gamma_range} with {num_points} points")
        
        # Create gamma grid
        gamma_values = np.logspace(np.log10(gamma_range[0]), np.log10(gamma_range[1]), num_points)
        
        all_results = []
        
        for i, gamma in enumerate(gamma_values):
            if verbose:
                print(f"Evaluating gamma={gamma:.3f} ({i+1}/{num_points})")
            
            # Run multiple trials for this gamma value
            trial_results = []
            seeds = [random.randint(1, 10000) for _ in range(self.num_trials)]
            
            # Use parallel processing for trials
            with ProcessPoolExecutor(max_workers=self.jobs) as executor:
                futures = {executor.submit(self.evaluate_gamma, gamma, seed): seed 
                          for seed in seeds}
                
                for future in as_completed(futures):
                    result = future.result()
                    trial_results.append(result)
                    all_results.append(result)
            
            # Calculate statistics for this gamma
            scores = [r['score'] for r in trial_results]
            successes = [r['success'] for r in trial_results]
            
            gamma_stats = {
                'gamma': gamma,
                'mean_score': np.mean(scores),
                'std_score': np.std(scores),
                'min_score': np.min(scores),
                'max_score': np.max(scores),
                'success_rate': np.mean(successes),
                'num_trials': len(trial_results)
            }
            
            if verbose:
                print(f"  Mean score: {gamma_stats['mean_score']:.2f} ± {gamma_stats['std_score']:.2f}")
                print(f"  Success rate: {gamma_stats['success_rate']:.2%}")
            
            # Update best gamma
            if gamma_stats['mean_score'] < self.best_score:
                self.best_score = gamma_stats['mean_score']
                self.best_gamma = gamma
                if verbose:
                    print(f"  *** New best gamma: {gamma:.3f} with score {self.best_score:.2f}")
        
        self.results = all_results
        return {
            'best_gamma': self.best_gamma,
            'best_score': self.best_score,
            'all_results': all_results,
            'method': 'grid_search'
        }
    
    def bayesian_optimization(self, n_iterations: int = 50, 
                            gamma_range: Tuple[float, float] = (0.1, 50.0),
                            verbose: bool = True) -> Dict[str, Any]:
        """
        Perform Bayesian optimization for gamma parameter
        
        Args:
            n_iterations: Number of optimization iterations
            gamma_range: Range of gamma values to search
            verbose: Whether to print progress
            
        Returns:
            Dictionary containing optimization results
        """
        print(f"Starting Bayesian optimization for gamma with {n_iterations} iterations")
        
        # Simple acquisition function (Upper Confidence Bound)
        def acquisition_function(gamma, explored_gammas, explored_scores, kappa=2.0):
            if len(explored_gammas) == 0:
                return float('inf')
            
            # Simple UCB: mean - kappa * std
            gamma_array = np.array(explored_gammas)
            scores_array = np.array(explored_scores)
            
            # Find nearby points
            distances = np.abs(gamma_array - gamma)
            weights = np.exp(-distances / (gamma_range[1] - gamma_range[0]) * 10)
            weights = weights / np.sum(weights)
            
            weighted_mean = np.sum(weights * scores_array)
            weighted_std = np.sqrt(np.sum(weights * (scores_array - weighted_mean)**2))
            
            return weighted_mean - kappa * weighted_std
        
        explored_gammas = []
        explored_scores = []
        all_results = []
        
        for iteration in range(n_iterations):
            if verbose:
                print(f"Iteration {iteration+1}/{n_iterations}")
            
            # Choose next gamma to evaluate
            if iteration < 5:  # Random exploration for first few iterations
                gamma = np.random.uniform(gamma_range[0], gamma_range[1])
            else:
                # Optimize acquisition function
                def neg_acquisition(gamma):
                    return -acquisition_function(gamma, explored_gammas, explored_scores)
                
                result = minimize(neg_acquisition, 
                                x0=np.random.uniform(gamma_range[0], gamma_range[1]),
                                bounds=[gamma_range],
                                method='L-BFGS-B')
                gamma = result.x[0]
            
            # Evaluate gamma
            seeds = [random.randint(1, 10000) for _ in range(self.num_trials)]
            trial_results = []
            
            with ProcessPoolExecutor(max_workers=self.jobs) as executor:
                futures = {executor.submit(self.evaluate_gamma, gamma, seed): seed 
                          for seed in seeds}
                
                for future in as_completed(futures):
                    result = future.result()
                    trial_results.append(result)
                    all_results.append(result)
            
            # Calculate mean score for this gamma
            scores = [r['score'] for r in trial_results]
            mean_score = np.mean(scores)
            
            explored_gammas.append(gamma)
            explored_scores.append(mean_score)
            
            if verbose:
                print(f"  Gamma: {gamma:.3f}, Mean score: {mean_score:.2f}")
            
            # Update best gamma
            if mean_score < self.best_score:
                self.best_score = mean_score
                self.best_gamma = gamma
                if verbose:
                    print(f"  *** New best gamma: {gamma:.3f} with score {self.best_score:.2f}")
        
        self.results = all_results
        return {
            'best_gamma': self.best_gamma,
            'best_score': self.best_score,
            'all_results': all_results,
            'method': 'bayesian_optimization'
        }
    
    def save_results(self, filename: str = None):
        """
        Save optimization results to file
        
        Args:
            filename: Output filename (optional)
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"gamma_optimization_results_{timestamp}.json"
        
        # Prepare results for saving
        save_data = {
            'best_gamma': self.best_gamma,
            'best_score': self.best_score,
            'optimization_params': {
                'start': self.start,
                'goal': self.goal,
                'radius': self.radius,
                'max_action_dist': self.max_action_dist,
                'num_trials': self.num_trials,
                'num_runs': self.num_runs,
                'jobs': self.jobs,
                'time_limit': self.time_limit
            },
            'results': self.results
        }
        
        with open(filename, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"Results saved to {filename}")
    
    def plot_results(self, save_plot: bool = True):
        """
        Plot optimization results
        
        Args:
            save_plot: Whether to save the plot
        """
        if not self.results:
            print("No results to plot")
            return
        
        # Convert results to DataFrame
        df = pd.DataFrame(self.results)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Score vs Gamma
        gamma_scores = df.groupby('gamma')['score'].agg(['mean', 'std', 'count']).reset_index()
        axes[0, 0].errorbar(gamma_scores['gamma'], gamma_scores['mean'], 
                           yerr=gamma_scores['std'], fmt='o-', capsize=5)
        axes[0, 0].set_xscale('log')
        axes[0, 0].set_xlabel('Gamma')
        axes[0, 0].set_ylabel('Mean Score')
        axes[0, 0].set_title('Score vs Gamma')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Success Rate vs Gamma
        success_rates = df.groupby('gamma')['success'].mean().reset_index()
        axes[0, 1].plot(success_rates['gamma'], success_rates['success'], 'o-')
        axes[0, 1].set_xscale('log')
        axes[0, 1].set_xlabel('Gamma')
        axes[0, 1].set_ylabel('Success Rate')
        axes[0, 1].set_title('Success Rate vs Gamma')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Inference Time vs Gamma
        inference_times = df.groupby('gamma')['inference_time'].mean().reset_index()
        axes[1, 0].plot(inference_times['gamma'], inference_times['inference_time'], 'o-')
        axes[1, 0].set_xscale('log')
        axes[1, 0].set_xlabel('Gamma')
        axes[1, 0].set_ylabel('Mean Inference Time (s)')
        axes[1, 0].set_title('Inference Time vs Gamma')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Score Distribution
        axes[1, 1].hist(df['score'], bins=50, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(self.best_score, color='red', linestyle='--', 
                          label=f'Best Score: {self.best_score:.2f}')
        axes[1, 1].set_xlabel('Score')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Score Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_filename = f"gamma_optimization_plot_{timestamp}.png"
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {plot_filename}")
        
        plt.show()


def main():
    """
    Main function to run gamma optimization
    """
    print("Gamma Parameter Optimization for Similarity Merge")
    print("=" * 50)
    
    # Initialize optimizer
    optimizer = GammaOptimizer(
        start=(0, 0),
        goal=(100, 100),
        radius=25,
        max_action_dist=5,
        num_trials=5,  # Reduced for faster testing
        num_runs=4,
        jobs=2,
        time_limit=50
    )
    
    # Choose optimization method
    method = input("Choose optimization method (1: Grid Search, 2: Bayesian Optimization): ")
    
    if method == "1":
        # Grid search
        result = optimizer.grid_search(
            gamma_range=(0.1, 50.0),
            num_points=15,
            verbose=True
        )
    elif method == "2":
        # Bayesian optimization
        result = optimizer.bayesian_optimization(
            n_iterations=30,
            gamma_range=(0.1, 50.0),
            verbose=True
        )
    else:
        print("Invalid choice, using grid search")
        result = optimizer.grid_search(verbose=True)
    
    # Print results
    print("\n" + "=" * 50)
    print("OPTIMIZATION RESULTS")
    print("=" * 50)
    print(f"Best Gamma: {result['best_gamma']:.4f}")
    print(f"Best Score: {result['best_score']:.2f}")
    print(f"Method: {result['method']}")
    
    # Save results
    optimizer.save_results()
    
    # Plot results
    optimizer.plot_results()
    
    return result


if __name__ == "__main__":
    result = main()
