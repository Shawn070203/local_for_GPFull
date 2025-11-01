#!/usr/bin/env python3
"""
Example usage of gamma optimization tools

This script demonstrates how to use the gamma optimization tools
to find the optimal gamma parameter for similarity_merge algorithm.
"""

import sys
import os
sys.path.append('/root/continuous-MCTS-aggregate-methods')
sys.path.append('/root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src')

from quick_gamma_test import quick_gamma_search, plot_gamma_results, save_results_to_csv

def example_quick_test():
    """
    Example of using the quick gamma test
    """
    print("=" * 60)
    print("EXAMPLE: Quick Gamma Test")
    print("=" * 60)
    
    # Define gamma values to test
    gamma_values = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
    
    # Run the test
    results = quick_gamma_search(
        gamma_values=gamma_values,
        num_trials=3,  # Small number for quick testing
        verbose=True
    )
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Best Gamma: {results['best_gamma']:.4f}")
    print(f"Best Score: {results['best_score']:.2f}")
    
    # Show all results
    print("\nAll Results:")
    print("Gamma\tMean Score\tStd Score\tSuccess Rate")
    print("-" * 50)
    for result in results['all_results']:
        print(f"{result['gamma']:.1f}\t{result['mean_score']:.2f}\t\t{result['std_score']:.2f}\t\t{result['success_rate']:.2%}")
    
    # Save results
    save_results_to_csv(results, "example_gamma_results.csv")
    
    # Plot results (optional - requires matplotlib)
    try:
        plot_gamma_results(results, save_plot=True)
        print("\nPlot saved as 'example_gamma_results.png'")
    except Exception as e:
        print(f"Could not create plot: {e}")
    
    return results

def example_custom_range():
    """
    Example of testing a custom range of gamma values
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Custom Range Test")
    print("=" * 60)
    
    # Test a focused range around a promising value
    import numpy as np
    gamma_values = np.linspace(1.0, 10.0, 10).tolist()  # 10 values between 1 and 10
    
    results = quick_gamma_search(
        gamma_values=gamma_values,
        num_trials=2,  # Quick test
        verbose=True
    )
    
    print(f"\nBest gamma in range [1.0, 10.0]: {results['best_gamma']:.4f}")
    return results

def example_fine_tuning():
    """
    Example of fine-tuning around a known good value
    """
    print("\n" + "=" * 60)
    print("EXAMPLE: Fine-tuning around known good value")
    print("=" * 60)
    
    # If we know gamma=5.0 is good, test around it
    base_gamma = 5.0
    gamma_values = [base_gamma + i * 0.5 for i in range(-4, 5)]  # 4.0, 4.5, 5.0, 5.5, 6.0, etc.
    
    results = quick_gamma_search(
        gamma_values=gamma_values,
        num_trials=3,
        verbose=True
    )
    
    print(f"\nBest gamma around {base_gamma}: {results['best_gamma']:.4f}")
    return results

def main():
    """
    Run all examples
    """
    print("Gamma Parameter Optimization Examples")
    print("This script demonstrates different ways to use the gamma optimization tools.")
    
    # Example 1: Quick test with predefined values
    results1 = example_quick_test()
    
    # Example 2: Custom range
    results2 = example_custom_range()
    
    # Example 3: Fine-tuning
    results3 = example_fine_tuning()
    
    # Compare results
    print("\n" + "=" * 60)
    print("COMPARISON OF ALL TESTS")
    print("=" * 60)
    print(f"Quick test best gamma: {results1['best_gamma']:.4f} (score: {results1['best_score']:.2f})")
    print(f"Custom range best gamma: {results2['best_gamma']:.4f} (score: {results2['best_score']:.2f})")
    print(f"Fine-tuning best gamma: {results3['best_gamma']:.4f} (score: {results3['best_score']:.2f})")
    
    # Find overall best
    all_results = [results1, results2, results3]
    best_overall = min(all_results, key=lambda x: x['best_score'])
    print(f"\nOverall best gamma: {best_overall['best_gamma']:.4f} (score: {best_overall['best_score']:.2f})")
    
    print("\n" + "=" * 60)
    print("RECOMMENDATION")
    print("=" * 60)
    print(f"Use gamma = {best_overall['best_gamma']:.4f} in your similarity_merge algorithm")
    print("You can modify the similarity_merge method call to use this value:")
    print(f"result = rp.similarity_merge(best_actions, all_root_stats, gamma={best_overall['best_gamma']:.4f})")

if __name__ == "__main__":
    main()
