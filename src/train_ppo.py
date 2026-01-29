"""
PPO Training Script for CartPole-v1 environment.
Uses Stable-Baselines3 with configurable hyperparameters.
"""

import argparse
import os
import sys
from datetime import datetime

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.hyperparams import PPO_EXPERIMENTS, TRAINING_CONFIG


def train_ppo(experiment_name: str, timesteps: int = None, verbose: int = 1):
    """
    Train a PPO agent with specified hyperparameters.
    
    Args:
        experiment_name: Name of the experiment (key in PPO_EXPERIMENTS)
        timesteps: Total training timesteps (overrides config if provided)
        verbose: Verbosity level (0=silent, 1=progress, 2=debug)
    
    Returns:
        Trained PPO model
    """
    if experiment_name not in PPO_EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment_name}. Available: {list(PPO_EXPERIMENTS.keys())}")
    
    params = PPO_EXPERIMENTS[experiment_name]
    total_timesteps = timesteps or TRAINING_CONFIG["total_timesteps"]
    
    # Create directories
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(project_root, "logs", experiment_name)
    model_dir = os.path.join(project_root, "models")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # Create environment
    env = gym.make(TRAINING_CONFIG["env_id"])
    env = Monitor(env, log_dir)
    
    # Create evaluation environment
    eval_env = gym.make(TRAINING_CONFIG["env_id"])
    eval_env = Monitor(eval_env)
    
    # Setup evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(model_dir, experiment_name),
        log_path=log_dir,
        eval_freq=TRAINING_CONFIG["eval_freq"],
        n_eval_episodes=TRAINING_CONFIG["n_eval_episodes"],
        deterministic=True,
        render=False,
        verbose=verbose,
    )
    
    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=params["learning_rate"],
        gamma=params["gamma"],
        n_steps=params["n_steps"],
        batch_size=params["batch_size"],
        n_epochs=params["n_epochs"],
        tensorboard_log=os.path.join(project_root, "logs", "tensorboard"),
        seed=TRAINING_CONFIG["seed"],
        verbose=verbose,
    )
    
    print(f"\n{'='*60}")
    print(f"Training PPO: {experiment_name}")
    print(f"Hyperparameters: {params}")
    print(f"Total timesteps: {total_timesteps}")
    print(f"{'='*60}\n")
    
    # Train the model
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        tb_log_name=experiment_name,
    )
    
    # Save final model
    model_path = os.path.join(model_dir, f"{experiment_name}_final")
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Cleanup
    env.close()
    eval_env.close()
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train PPO agent on CartPole-v1")
    parser.add_argument(
        "--experiment",
        type=str,
        default="ppo_baseline",
        choices=list(PPO_EXPERIMENTS.keys()),
        help="Experiment name (hyperparameter configuration)",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Total training timesteps (default: from config)",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        help="Verbosity level (0=silent, 1=progress, 2=debug)",
    )
    
    args = parser.parse_args()
    
    train_ppo(
        experiment_name=args.experiment,
        timesteps=args.timesteps,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
