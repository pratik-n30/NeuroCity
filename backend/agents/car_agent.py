import numpy as np
import math

class Car:
    def __init__(self, id, start_pos, goal_pos):
        self.id = id
        
        # Physics State
        self.x = float(start_pos[0])
        self.y = float(start_pos[1])
        self.velocity = 0.0
        self.heading = 0.0  # Radians (0 = East)
        self.max_speed = 2.0
        
        # Target
        self.goal_x = float(goal_pos[0])
        self.goal_y = float(goal_pos[1])
        
        # Status
        self.crashed = False
        self.reached_goal = False

    def update(self, action):
        """
        Actions: 0: Idle, 1: Accel, 2: Brake, 3: Left, 4: Right
        """
        if self.crashed or self.reached_goal:
            return

        # 1. Apply Action (Change acceleration/heading)
        if action == 1: # Accel
            self.velocity += 0.1
        elif action == 2: # Brake
            self.velocity -= 0.1
        elif action == 3: # Turn Left
            self.heading += 0.1
        elif action == 4: # Turn Right
            self.heading -= 0.1
            
        # Friction/Decay (cars slow down naturally)
        self.velocity *= 0.95 
        
        # Cap speed
        self.velocity = np.clip(self.velocity, -0.5, self.max_speed)

        # 2. Update Position (x = x + v * cos(theta))
        self.x += self.velocity * math.cos(self.heading)
        self.y += self.velocity * math.sin(self.heading)

    def get_state(self):
        """
        Returns the observation for this car.
        [x, y, vx, vy, heading, target_dist_x, target_dist_y]
        """
        return np.array([
            self.x, 
            self.y, 
            self.velocity * math.cos(self.heading),
            self.velocity * math.sin(self.heading),
            self.heading,
            self.goal_x - self.x,
            self.goal_y - self.y
        ], dtype=np.float32)