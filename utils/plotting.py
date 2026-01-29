"""
Plotting utilities for visualizing training results.
Generates reward curves and comparison plots.
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional


def load_monitor_data(log_dir: str) -> pd.DataFrame:
    """
    Load training data from monitor logs.
    
    Args:
        log_dir: Directory containing monitor.csv files
    
    Returns:
        DataFrame with timesteps and rewards
    """
    monitor_files = glob.glob(os.path.join(log_dir, "*.monitor.csv"))
    
    if not monitor_files:
        raise FileNotFoundError(f"No monitor files found in {log_dir}")
    
    dfs = []
    for f in monitor_files:
        df = pd.read_csv(f, skiprows=1)  # Skip the comment line
        dfs.append(df)
    
    data = pd.concat(dfs, ignore_index=True)
    data = data.sort_values("t").reset_index(drop=True)
    
    # Calculate cumulative timesteps
    data["timesteps"] = data["l"].cumsum()
    
    return data


def load_evaluations(log_dir: str) -> pd.DataFrame:
    """
    Load evaluation results from npz files.
    
    Args:
        log_dir: Directory containing evaluations.npz
    
    Returns:
        DataFrame with timesteps and mean rewards
    """
    eval_file = os.path.join(log_dir, "evaluations.npz")
    
    if not os.path.exists(eval_file):
        raise FileNotFoundError(f"No evaluation file found at {eval_file}")
    
    data = np.load(eval_file)
    
    df = pd.DataFrame({
        "timesteps": data["timesteps"],
        "mean_reward": data["results"].mean(axis=1),
        "std_reward": data["results"].std(axis=1),
    })
    
    return df


def smooth_rewards(rewards: np.ndarray, window: int = 100) -> np.ndarray:
    """Apply rolling mean smoothing to rewards."""
    return pd.Series(rewards).rolling(window=window, min_periods=1).mean().values


def plot_reward_curve(
    log_dir: str,
    experiment_name: str,
    save_path: Optional[str] = None,
    smooth_window: int = 100,
):
    """
    Plot reward curve for a single experiment.
    
    Args:
        log_dir: Directory containing logs
        experiment_name: Name of the experiment
        save_path: Path to save the plot (optional)
        smooth_window: Window size for smoothing
    """
    try:
        eval_data = load_evaluations(log_dir)
        use_eval = True
    except FileNotFoundError:
        eval_data = load_monitor_data(log_dir)
        eval_data["mean_reward"] = smooth_rewards(eval_data["r"].values, smooth_window)
        use_eval = False
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(eval_data["timesteps"], eval_data["mean_reward"], label=experiment_name, linewidth=2)
    
    if use_eval and "std_reward" in eval_data.columns:
        ax.fill_between(
            eval_data["timesteps"],
            eval_data["mean_reward"] - eval_data["std_reward"],
            eval_data["mean_reward"] + eval_data["std_reward"],
            alpha=0.3,
        )
    
    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title(f"Reward Curve: {experiment_name}", fontsize=14)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    # Add solved threshold line for CartPole
    ax.axhline(y=195, color="green", linestyle="--", alpha=0.7, label="Solved (195)")
    ax.axhline(y=500, color="red", linestyle="--", alpha=0.5, label="Max (500)")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to: {save_path}")
    
    plt.close()
    return fig


def plot_comparison(
    experiments: Dict[str, str],
    save_path: Optional[str] = None,
    title: str = "Algorithm Comparison",
):
    """
    Plot comparison of multiple experiments.
    
    Args:
        experiments: Dict mapping experiment names to log directories
        save_path: Path to save the plot (optional)
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(experiments)))
    
    for (name, log_dir), color in zip(experiments.items(), colors):
        try:
            eval_data = load_evaluations(log_dir)
            ax.plot(
                eval_data["timesteps"],
                eval_data["mean_reward"],
                label=name,
                linewidth=2,
                color=color,
            )
            if "std_reward" in eval_data.columns:
                ax.fill_between(
                    eval_data["timesteps"],
                    eval_data["mean_reward"] - eval_data["std_reward"],
                    eval_data["mean_reward"] + eval_data["std_reward"],
                    alpha=0.2,
                    color=color,
                )
        except FileNotFoundError:
            print(f"Warning: No data found for {name}")
            continue
    
    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add threshold lines
    ax.axhline(y=195, color="green", linestyle="--", alpha=0.5, label="Solved")
    ax.axhline(y=500, color="red", linestyle="--", alpha=0.3, label="Max")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved comparison plot to: {save_path}")
    
    plt.close()
    return fig


def generate_all_plots(project_root: str):
    """
    Generate all plots from available experiment logs.
    
    Args:
        project_root: Root directory of the project
    """
    logs_dir = os.path.join(project_root, "logs")
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Find all experiment directories
    experiment_dirs = [
        d for d in os.listdir(logs_dir)
        if os.path.isdir(os.path.join(logs_dir, d)) and d != "tensorboard"
    ]
    
    if not experiment_dirs:
        print("No experiment logs found.")
        return
    
    # Generate individual plots
    for exp in experiment_dirs:
        log_dir = os.path.join(logs_dir, exp)
        save_path = os.path.join(results_dir, f"{exp}_reward_curve.png")
        try:
            plot_reward_curve(log_dir, exp, save_path)
        except Exception as e:
            print(f"Error plotting {exp}: {e}")
    
    # Generate comparison plots
    ppo_experiments = {
        exp: os.path.join(logs_dir, exp)
        for exp in experiment_dirs
        if exp.startswith("ppo")
    }
    
    dqn_experiments = {
        exp: os.path.join(logs_dir, exp)
        for exp in experiment_dirs
        if exp.startswith("dqn")
    }
    
    if ppo_experiments:
        plot_comparison(
            ppo_experiments,
            os.path.join(results_dir, "ppo_comparison.png"),
            "PPO Hyperparameter Comparison",
        )
    
    if dqn_experiments:
        plot_comparison(
            dqn_experiments,
            os.path.join(results_dir, "dqn_comparison.png"),
            "DQN Hyperparameter Comparison",
        )
    
    # PPO vs DQN comparison (baseline only)
    all_baselines = {}
    if "ppo_baseline" in experiment_dirs:
        all_baselines["PPO Baseline"] = os.path.join(logs_dir, "ppo_baseline")
    if "dqn_baseline" in experiment_dirs:
        all_baselines["DQN Baseline"] = os.path.join(logs_dir, "dqn_baseline")
    
    if len(all_baselines) > 1:
        plot_comparison(
            all_baselines,
            os.path.join(results_dir, "ppo_vs_dqn.png"),
            "PPO vs DQN Comparison",
        )
    
    print(f"\nAll plots saved to: {results_dir}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        project_root = sys.argv[1]
    else:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    generate_all_plots(project_root)
