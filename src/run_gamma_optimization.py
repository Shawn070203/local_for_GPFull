#!/usr/bin/env python3
"""
Simple runner script for gamma optimization

This script provides an easy interface to run gamma optimization
without needing to understand the underlying code.
"""

import sys
import os
sys.path.append('/root/continuous-MCTS-aggregate-methods')
sys.path.append('/root/continuous-MCTS-aggregate-methods/para_conti_algorithms/src')

def main():
    """
    Main menu for gamma optimization
    """
    print("=" * 60)
    print("GAMMA PARAMETER OPTIMIZATION FOR SIMILARITY MERGE")
    print("=" * 60)
    print()
    print("This tool helps you find the optimal gamma parameter")
    print("for the similarity_merge algorithm.")
    print()
    print("Choose an option:")
    print("1. Quick Test (Recommended for beginners)")
    print("2. Full Optimization (Advanced users)")
    print("3. Run Examples (See how it works)")
    print("4. Exit")
    print()
    
    while True:
        choice = input("Enter your choice (1-4): ").strip()
        
        if choice == "1":
            run_quick_test()
            break
        elif choice == "2":
            run_full_optimization()
            break
        elif choice == "3":
            run_examples()
            break
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")

def run_quick_test():
    """
    Run the quick gamma test
    """
    print("\n" + "=" * 60)
    print("QUICK GAMMA TEST")
    print("=" * 60)
    
    try:
        from quick_gamma_test import main as quick_main
        quick_main()
    except Exception as e:
        print(f"Error running quick test: {e}")
        import traceback
        traceback.print_exc()

def run_full_optimization():
    """
    Run the full gamma optimization
    """
    print("\n" + "=" * 60)
    print("FULL GAMMA OPTIMIZATION")
    print("=" * 60)
    
    try:
        from gamma_optimization import main as full_main
        full_main()
    except Exception as e:
        print(f"Error running full optimization: {e}")
        import traceback
        traceback.print_exc()

def run_examples():
    """
    Run the examples
    """
    print("\n" + "=" * 60)
    print("RUNNING EXAMPLES")
    print("=" * 60)
    
    try:
        from example_gamma_usage import main as example_main
        example_main()
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
