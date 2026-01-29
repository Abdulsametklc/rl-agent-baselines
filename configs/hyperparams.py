"""
Hyperparameter configurations for PPO and DQN experiments.
"""

# PPO Hyperparameter Experiments
PPO_EXPERIMENTS = {
    "ppo_baseline": {
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "ppo_high_lr": {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "ppo_low_gamma": {
        "learning_rate": 3e-4,
        "gamma": 0.95,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "ppo_short_horizon": {
        "learning_rate": 3e-4,
        "gamma": 0.99,
        "n_steps": 1024,
        "batch_size": 64,
        "n_epochs": 10,
    },
    "ppo_long_horizon": {
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "n_steps": 4096,
        "batch_size": 64,
        "n_epochs": 10,
    },
}

# DQN Hyperparameter Experiments
DQN_EXPERIMENTS = {
    "dqn_baseline": {
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "buffer_size": 100000,
        "learning_starts": 1000,
        "batch_size": 32,
        "target_update_interval": 500,
    },
    "dqn_high_lr": {
        "learning_rate": 1e-3,
        "gamma": 0.99,
        "buffer_size": 100000,
        "learning_starts": 1000,
        "batch_size": 32,
        "target_update_interval": 500,
    },
    "dqn_low_gamma": {
        "learning_rate": 1e-4,
        "gamma": 0.95,
        "buffer_size": 100000,
        "learning_starts": 1000,
        "batch_size": 32,
        "target_update_interval": 500,
    },
}

# Training configuration
TRAINING_CONFIG = {
    "env_id": "CartPole-v1",
    "total_timesteps": 100000,
    "eval_freq": 1000,
    "n_eval_episodes": 10,
    "seed": 42,
}
