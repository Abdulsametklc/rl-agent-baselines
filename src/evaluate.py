"""
Model Evaluation Script.
Evaluates trained PPO/DQN models and generates performance metrics.
"""

import argparse
import os
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.evaluation import evaluate_policy

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.hyperparams import TRAINING_CONFIG


def evaluate_model(model_path: str, n_episodes: int = 100, render: bool = False):
    """
    Evaluate a trained model.
    
    Args:
        model_path: Path to the saved model
        n_episodes: Number of episodes to evaluate
        render: Whether to render the environment
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Determine model type from path
    if "ppo" in model_path.lower():
        model = PPO.load(model_path)
    elif "dqn" in model_path.lower():
        model = DQN.load(model_path)
    else:
        raise ValueError("Could not determine model type from path. Include 'ppo' or 'dqn' in the model name.")
    
    # Create environment
    render_mode = "human" if render else None
    env = gym.make(TRAINING_CONFIG["env_id"], render_mode=render_mode)
    
    # Evaluate using stable-baselines3 utility
    mean_reward, std_reward = evaluate_policy(
        model, env, n_eval_episodes=n_episodes, deterministic=True
    )
    
    # Manual evaluation for more detailed stats
    episode_rewards = []
    episode_lengths = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0
        
        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
    
    env.close()
    
    metrics = {
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "min_reward": np.min(episode_rewards),
        "max_reward": np.max(episode_rewards),
        "mean_episode_length": np.mean(episode_lengths),
        "success_rate": np.mean([r >= 195 for r in episode_rewards]),  # CartPole solved threshold
    }
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained RL models")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the saved model",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render the environment during evaluation",
    )
    
    args = parser.parse_args()
    
    print(f"\nEvaluating model: {args.model}")
    print(f"Episodes: {args.episodes}")
    print("=" * 50)
    
    metrics = evaluate_model(args.model, args.episodes, args.render)
    
    print(f"\nResults:")
    print(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"  Min/Max Reward: {metrics['min_reward']:.2f} / {metrics['max_reward']:.2f}")
    print(f"  Mean Episode Length: {metrics['mean_episode_length']:.2f}")
    print(f"  Success Rate (>=195): {metrics['success_rate']*100:.1f}%")


if __name__ == "__main__":
    main()
