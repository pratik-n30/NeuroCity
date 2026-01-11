import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from agents.car_agent import Car

class TrafficEnv(gym.Env):
    def __init__(self, num_agents=1):
        super(TrafficEnv, self).__init__()
        self.num_agents = num_agents
        self.boundary_size = 100 # 100x100 grid
        
        # Actions: 0: Idle, 1: Accel, 2: Brake, 3: Left, 4: Right
        self.action_space = spaces.Discrete(5)
        
        # Observation: [x, y, vx, vy, heading, dx, dy] (7 values per agent)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32)
        
        self.agents = []
        self.fig, self.ax = None, None # For rendering

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agents = []
        
        # Spawn 1 agent at (50, 50) trying to go to (90, 90)
        start_pos = [50, 50]
        goal_pos = [90, 90]
        self.agents.append(Car(0, start_pos, goal_pos))
        
        return self.agents[0].get_state(), {}

    def step(self, action):
        car = self.agents[0]
        
        # Calculate distance BEFORE moving
        prev_dist = np.sqrt((car.x - car.goal_x)**2 + (car.y - car.goal_y)**2)
        
        # 1. Update Physics
        car.update(action)
        
        # Calculate distance AFTER moving
        curr_dist = np.sqrt((car.x - car.goal_x)**2 + (car.y - car.goal_y)**2)
        
        # 2. Check Constraints
        reward = -0.1 # Living penalty (force speed)
        terminated = False
        
        # Hit Wall?
        if car.x < 0 or car.x > self.boundary_size or car.y < 0 or car.y > self.boundary_size:
            reward = -100.0
            terminated = True
            car.crashed = True

        # Reached Goal? (Within 10 units)
        if curr_dist < 10.0:
            reward = 100.0
            terminated = True
            car.reached_goal = True
            
        # 3. THE REWARD SHAPING
        # If it moved 1 unit closer, give +1. If it moved away, give -1.
        reward += (prev_dist - curr_dist) * 10.0 

        return car.get_state(), reward, terminated, False, {}

    def render(self):
        """
        Simple Matplotlib Animation
        """
        if self.fig is None:
            plt.ion() # Interactive mode on
            self.fig, self.ax = plt.subplots()
            self.ax.set_xlim(0, 100)
            self.ax.set_ylim(0, 100)
        
        self.ax.clear()
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 100)
        
        # Draw Goal
        car = self.agents[0]
        self.ax.plot(car.goal_x, car.goal_y, 'gx', markersize=10, label='Goal')
        
        # Draw Car
        self.ax.plot(car.x, car.y, 'bo', markersize=8, label='Car')
        
        # Draw Heading Arrow
        arrow_len = 5
        self.ax.arrow(car.x, car.y, 
                      arrow_len * np.cos(car.heading), 
                      arrow_len * np.sin(car.heading), 
                      head_width=2, color='black')
        
        plt.pause(0.05)