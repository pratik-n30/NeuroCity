import ray
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env
from envs.traffic_env import TrafficEnv
import time
import os

def env_creator(env_config):
    return TrafficEnv(num_agents=1)

register_env("traffic_env", env_creator)

current_dir = os.getcwd()
print(f"Current Working Directory: {current_dir}")

if current_dir.endswith("backend"):
    CHECKPOINT_PATH = os.path.join(current_dir, "models", "ppo_traffic")
else:
    CHECKPOINT_PATH = os.path.join(current_dir, "backend", "models", "ppo_traffic")

print(f"Looking for checkpoint at: {CHECKPOINT_PATH}")

if not os.path.exists(os.path.join(CHECKPOINT_PATH, "rllib_checkpoint.json")):
    print(f"CRITICAL ERROR: 'rllib_checkpoint.json' not found!")
    print(f"Please check if this folder exists: {CHECKPOINT_PATH}")
    exit()

print("Found checkpoint! Loading brain...")

algo = Algorithm.from_checkpoint(CHECKPOINT_PATH)

env = TrafficEnv(num_agents=1)
obs, _ = env.reset()

print("Running Simulation... (Press Ctrl+C to stop)")

try:
    while True:
        action = algo.compute_single_action(obs, explore=False)
        obs, reward, terminated, truncated, _ = env.step(action)
        env.render()
        
        if terminated or truncated:
            print(f"Goal Reached or Crash! Reward: {reward:.2f}")
            obs, _ = env.reset()
            time.sleep(1)
            
        time.sleep(0.05) 
except KeyboardInterrupt:
    print("Stopped.")