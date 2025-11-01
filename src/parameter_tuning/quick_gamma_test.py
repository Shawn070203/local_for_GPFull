#!/usr/bin/env python3
"""
Quick Gamma Parameter Test for Similarity Merge Algorithm

This script provides a quick way to test different gamma values and find the optimal one.
"""

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import time
import random
from datetime import datetime
import os
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import the main algorithm
import sys
import os
sys.path.append('/root/continuous-MCTS-aggregate-methods')
sys.path.append('/root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src')

from root_parallel import noisy_teleporter_RP

def test_gamma_value(gamma: float, num_trials: int = 5, verbose: bool = False) -> dict:
    """
    Test a single gamma value with multiple trials
    
    Args:
        gamma: Gamma parameter value to test
        num_trials: Number of trials to run
        verbose: Whether to print detailed output
        
    Returns:
        Dictionary with test results
    """
    results = []
    seeds = [random.randint(1, 10000) for _ in range(num_trials)]
    
    for i, seed in enumerate(seeds):
        try:
            # Create RP instance
            rp = noisy_teleporter_RP(
                start=(0, 0),
                goal=(100, 100),
                seed=seed,
                algorithm=1,  # similarity_merge
                jobs=2,
                num_runs=4,
                radius=25,
                max_action_dist=5
            )
            
            # Modify similarity_merge to use our gamma
            # original_method = rp.similarity_merge
            original_method = rp.similarity_vote
            
            # def modified_similarity_merge(best_actions, all_root_stats, gamma_param=gamma):
            #     return original_method(best_actions, all_root_stats, gamma_param)
            def modified_similarity_vote(best_actions, all_root_stats, gamma_param=gamma):
                return original_method(best_actions, all_root_stats, gamma_param)
            
            # rp.similarity_merge = modified_similarity_merge
            rp.similarity_vote = modified_similarity_vote
            
            # Run trial
            result, at_goal, inference_time, trial_time = rp.run()
            
            trial_result = {
                'gamma': gamma,
                'seed': seed,
                'steps': result,
                'success': at_goal,
                'inference_time': inference_time,
                'trial_time': trial_time,
                'score': result if at_goal else result + 1000
            }
            
            results.append(trial_result)
            
            if verbose:
                print(f"  Trial {i+1}: steps={result}, success={at_goal}, score={trial_result['score']}")
                
        except Exception as e:
            if verbose:
                print(f"  Trial {i+1} failed: {e}")
            results.append({
                'gamma': gamma,
                'seed': seed,
                'steps': float('inf'),
                'success': False,
                'inference_time': 0,
                'trial_time': 0,
                'score': float('inf')
            })
    
    # Calculate statistics
    scores = [r['score'] for r in results]
    successes = [r['success'] for r in results]
    steps = [r['steps'] for r in results if r['success']]
    
    stats = {
        'gamma': gamma,
        'mean_score': np.mean(scores),
        'std_score': np.std(scores),
        'min_score': np.min(scores),
        'max_score': np.max(scores),
        'success_rate': np.mean(successes),
        'mean_steps': np.mean(steps) if steps else float('inf'),
        'num_trials': len(results),
        'all_results': results
    }
    
    return stats

def quick_gamma_search(gamma_values: list = None, num_trials: int = 5, verbose: bool = True) -> dict:
    """
    Quick search over a list of gamma values
    
    Args:
        gamma_values: List of gamma values to test
        num_trials: Number of trials per gamma value
        verbose: Whether to print progress
        
    Returns:
        Dictionary with all results and best gamma
    """
    if gamma_values is None:
        # Default gamma values to test
        gamma_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0]
    
    print(f"Testing {len(gamma_values)} gamma values with {num_trials} trials each")
    print(f"Gamma values: {gamma_values}")
    print("-" * 60)
    
    all_results = []
    best_gamma = None
    best_score = float('inf')
    
    for i, gamma in enumerate(gamma_values):
        if verbose:
            print(f"Testing gamma={gamma:.1f} ({i+1}/{len(gamma_values)})")
        
        stats = test_gamma_value(gamma, num_trials, verbose=False)
        all_results.append(stats)
        
        if verbose:
            print(f"  Mean score: {stats['mean_score']:.2f} ± {stats['std_score']:.2f}")
            print(f"  Success rate: {stats['success_rate']:.2%}")
            print(f"  Mean steps (successful): {stats['mean_steps']:.1f}")
        
        # Update best gamma
        if stats['mean_score'] < best_score:
            best_score = stats['mean_score']
            best_gamma = gamma
            if verbose:
                print(f"  *** New best gamma: {gamma:.1f} with score {best_score:.2f}")
        
        print()
    
    return {
        'best_gamma': best_gamma,
        'best_score': best_score,
        'all_results': all_results,
        'gamma_values': gamma_values
    }

def plot_gamma_results(results: dict, save_plot: bool = True):
    """
    Plot the gamma optimization results
    
    Args:
        results: Results dictionary from quick_gamma_search
        save_plot: Whether to save the plot
    """
    all_results = results['all_results']
    
    # Extract data for plotting
    gammas = [r['gamma'] for r in all_results]
    mean_scores = [r['mean_score'] for r in all_results]
    std_scores = [r['std_score'] for r in all_results]
    success_rates = [r['success_rate'] for r in all_results]
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Score vs Gamma
    ax1.errorbar(gammas, mean_scores, yerr=std_scores, fmt='o-', capsize=5, linewidth=2, markersize=8)
    ax1.axhline(y=results['best_score'], color='red', linestyle='--', alpha=0.7, 
                label=f'Best Score: {results["best_score"]:.2f}')
    ax1.axvline(x=results['best_gamma'], color='red', linestyle='--', alpha=0.7,
                label=f'Best Gamma: {results["best_gamma"]:.1f}')
    ax1.set_xlabel('Gamma Parameter')
    ax1.set_ylabel('Mean Score')
    ax1.set_title('Score vs Gamma Parameter')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Success Rate vs Gamma
    ax2.plot(gammas, success_rates, 'o-', linewidth=2, markersize=8, color='green')
    ax2.axvline(x=results['best_gamma'], color='red', linestyle='--', alpha=0.7,
                label=f'Best Gamma: {results["best_gamma"]:.1f}')
    ax2.set_xlabel('Gamma Parameter')
    ax2.set_ylabel('Success Rate')
    ax2.set_title('Success Rate vs Gamma Parameter')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    
    if save_plot:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gamma_quick_test_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")
    
    plt.show()

def save_results_to_csv(results: dict, filename: str = None):
    """
    Save results to CSV file
    
    Args:
        results: Results dictionary from quick_gamma_search
        filename: Output filename (optional)
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gamma_test_results_{timestamp}.csv"
    
    # Flatten results for CSV
    csv_data = []
    for result in results['all_results']:
        csv_data.append({
            'gamma': result['gamma'],
            'mean_score': result['mean_score'],
            'std_score': result['std_score'],
            'min_score': result['min_score'],
            'max_score': result['max_score'],
            'success_rate': result['success_rate'],
            'mean_steps': result['mean_steps'],
            'num_trials': result['num_trials']
        })
    
    df = pd.DataFrame(csv_data)
    df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")

def main():
    """
    Main function for quick gamma testing
    """
    print("Quick Gamma Parameter Test for Similarity Merge")
    print("=" * 50)
    
    # Test different gamma ranges
    print("Choose gamma range:")
    print("1. Small range (0.1 - 10)")
    print("2. Medium range (0.1 - 50)")
    print("3. Large range (0.1 - 100)")
    print("4. Custom range")
    
    choice = input("Enter choice (1-4): ").strip()
    
    if choice == "1":
        gamma_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    elif choice == "2":
        gamma_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0]
    elif choice == "3":
        gamma_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0, 75.0, 100.0]
    elif choice == "4":
        start = float(input("Enter start value: "))
        end = float(input("Enter end value: "))
        num_points = int(input("Enter number of points: "))
        gamma_values = np.logspace(np.log10(start), np.log10(end), num_points).tolist()
    else:
        print("Invalid choice, using medium range")
        gamma_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0]
    
    # Get number of trials
    num_trials = int(input("Enter number of trials per gamma (default 5): ") or "5")
    
    # Run the test
    results = quick_gamma_search(gamma_values, num_trials, verbose=True)
    
    # Print summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Best Gamma: {results['best_gamma']:.4f}")
    print(f"Best Score: {results['best_score']:.2f}")
    
    # Show top 3 results
    sorted_results = sorted(results['all_results'], key=lambda x: x['mean_score'])
    print("\nTop 3 Gamma Values:")
    for i, result in enumerate(sorted_results[:3]):
        print(f"{i+1}. Gamma: {result['gamma']:.1f}, Score: {result['mean_score']:.2f}, "
              f"Success Rate: {result['success_rate']:.2%}")
    
    # Save and plot results
    save_results_to_csv(results)
    plot_gamma_results(results)
    
    return results

if __name__ == "__main__":
    results = main()
