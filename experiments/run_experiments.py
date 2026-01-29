"""
Run all hyperparameter experiments for PPO and DQN.
Generates comparison plots and saves results summary.
"""

import os
import sys
import csv
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.hyperparams import PPO_EXPERIMENTS, DQN_EXPERIMENTS, TRAINING_CONFIG
from src.train_ppo import train_ppo
from src.train_dqn import train_dqn
from src.evaluate import evaluate_model
from utils.plotting import generate_all_plots


def run_all_experiments(
    run_ppo: bool = True,
    run_dqn: bool = True,
    timesteps: int = None,
):
    """
    Run all PPO and DQN experiments.
    
    Args:
        run_ppo: Whether to run PPO experiments
        run_dqn: Whether to run DQN experiments
        timesteps: Override for training timesteps
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    results = []
    
    # Run PPO experiments
    if run_ppo:
        print("\n" + "=" * 70)
        print("Running PPO Experiments")
        print("=" * 70)
        
        for exp_name in PPO_EXPERIMENTS.keys():
            print(f"\n>>> Starting experiment: {exp_name}")
            try:
                train_ppo(exp_name, timesteps=timesteps, verbose=1)
                
                # Evaluate the trained model
                model_path = os.path.join(project_root, "models", f"{exp_name}_final")
                metrics = evaluate_model(model_path, n_episodes=50)
                
                results.append({
                    "experiment": exp_name,
                    "algorithm": "PPO",
                    **PPO_EXPERIMENTS[exp_name],
                    **metrics,
                })
                
                print(f">>> Completed: {exp_name} | Mean Reward: {metrics['mean_reward']:.2f}")
                
            except Exception as e:
                print(f">>> Error in {exp_name}: {e}")
    
    # Run DQN experiments
    if run_dqn:
        print("\n" + "=" * 70)
        print("Running DQN Experiments")
        print("=" * 70)
        
        for exp_name in DQN_EXPERIMENTS.keys():
            print(f"\n>>> Starting experiment: {exp_name}")
            try:
                train_dqn(exp_name, timesteps=timesteps, verbose=1)
                
                # Evaluate the trained model
                model_path = os.path.join(project_root, "models", f"{exp_name}_final")
                metrics = evaluate_model(model_path, n_episodes=50)
                
                results.append({
                    "experiment": exp_name,
                    "algorithm": "DQN",
                    **DQN_EXPERIMENTS[exp_name],
                    **metrics,
                })
                
                print(f">>> Completed: {exp_name} | Mean Reward: {metrics['mean_reward']:.2f}")
                
            except Exception as e:
                print(f">>> Error in {exp_name}: {e}")
    
    # Save results to CSV
    if results:
        csv_path = os.path.join(results_dir, "experiment_results.csv")
        # Collect all unique fieldnames from all results
        all_fieldnames = set()
        for r in results:
            all_fieldnames.update(r.keys())
        fieldnames = sorted(all_fieldnames)
        
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to: {csv_path}")
    
    # Generate plots
    print("\n" + "=" * 70)
    print("Generating Plots")
    print("=" * 70)
    generate_all_plots(project_root)
    
    # Print summary
    print_summary(results)
    
    return results


def print_summary(results):
    """Print experiment summary with best configuration."""
    if not results:
        print("No results to summarize.")
        return
    
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    
    # Sort by mean reward
    sorted_results = sorted(results, key=lambda x: x["mean_reward"], reverse=True)
    
    print("\nRanking by Mean Reward:")
    print("-" * 50)
    for i, r in enumerate(sorted_results, 1):
        print(f"{i}. {r['experiment']}: {r['mean_reward']:.2f} ± {r['std_reward']:.2f}")
    
    best = sorted_results[0]
    print("\n" + "=" * 70)
    print(f"BEST CONFIGURATION: {best['experiment']}")
    print("=" * 70)
    print(f"Algorithm: {best['algorithm']}")
    print(f"Mean Reward: {best['mean_reward']:.2f} ± {best['std_reward']:.2f}")
    print(f"Success Rate: {best['success_rate']*100:.1f}%")
    print(f"\nHyperparameters:")
    if best['algorithm'] == 'PPO':
        print(f"  - learning_rate: {best['learning_rate']}")
        print(f"  - gamma: {best['gamma']}")
        print(f"  - n_steps: {best['n_steps']}")
    else:
        print(f"  - learning_rate: {best['learning_rate']}")
        print(f"  - gamma: {best['gamma']}")
        print(f"  - buffer_size: {best['buffer_size']}")
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    
    ppo_results = [r for r in sorted_results if r['algorithm'] == 'PPO']
    dqn_results = [r for r in sorted_results if r['algorithm'] == 'DQN']
    
    if ppo_results and dqn_results:
        ppo_best = max(r['mean_reward'] for r in ppo_results)
        dqn_best = max(r['mean_reward'] for r in dqn_results)
        
        if ppo_best > dqn_best:
            print(f"PPO outperformed DQN ({ppo_best:.2f} vs {dqn_best:.2f})")
            print("PPO typically converges faster on CartPole due to its on-policy nature.")
        else:
            print(f"DQN outperformed PPO ({dqn_best:.2f} vs {ppo_best:.2f})")
            print("DQN's experience replay helped achieve better sample efficiency.")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run all RL experiments")
    parser.add_argument("--ppo-only", action="store_true", help="Run only PPO experiments")
    parser.add_argument("--dqn-only", action="store_true", help="Run only DQN experiments")
    parser.add_argument("--timesteps", type=int, default=None, help="Override training timesteps")
    
    args = parser.parse_args()
    
    run_ppo = not args.dqn_only
    run_dqn = not args.ppo_only
    
    run_all_experiments(run_ppo=run_ppo, run_dqn=run_dqn, timesteps=args.timesteps)
