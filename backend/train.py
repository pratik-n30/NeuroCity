import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
import os
import shutil
from envs.traffic_env import TrafficEnv

def env_creator(env_config):
    return TrafficEnv(num_agents=1)

register_env("traffic_env", env_creator)

ray.init(ignore_reinit_error=True)

print("Setting up PPO Configuration...")
config = (
    PPOConfig()
    .environment("traffic_env")
    .framework("torch")
    .rollouts(num_rollout_workers=1)
    .training(
        model={"fcnet_hiddens": [64, 64]},
        gamma=0.99,
        lr=0.0005,
        train_batch_size=4000
    )
    .resources(num_gpus=0)
)

algo = config.build()

print("Training Started... (Press Ctrl+C to stop manually)")

checkpoint_dir = "models/ppo_traffic"

if os.path.exists(checkpoint_dir):
    shutil.rmtree(checkpoint_dir)

for i in range(20):
    result = algo.train()
    
    if 'episode_reward_mean' in result:
        mean_reward = result['episode_reward_mean']
    elif 'sampler_results' in result:
        mean_reward = result['sampler_results']['episode_reward_mean']
    else:
        mean_reward = 0.0
    
    print(f"Iteration: {i+1} | Reward (Mean): {mean_reward:.2f}")

    if (i+1) % 5 == 0:
        save_path = algo.save(checkpoint_dir)
        print(f"  -> Model saved at: {save_path}")

print("Training Complete!")