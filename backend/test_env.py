from envs.traffic_env import TrafficEnv
import time

env = TrafficEnv(num_agents=1)
obs, _ = env.reset()

print("Starting Simulation... (Press Ctrl+C to stop)")

for _ in range(100):
    # Pick a random action
    # 0: Idle, 1: Accel, 2: Brake, 3: Left, 4: Right
    action = env.action_space.sample() 
    
    # Step the environment
    obs, reward, done, _, _ = env.step(action)
    
    # Visualise
    env.render()
    
    if done:
        print("Episode finished (Crash or Goal)")
        env.reset()

print("Test Complete.")