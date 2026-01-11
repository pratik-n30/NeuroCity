from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import json
import asyncio
import os
import ray
import numpy as np 
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env
from envs.traffic_env import TrafficEnv

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALGO = None

def env_creator(env_config):
    return TrafficEnv(num_agents=1)

@app.on_event("startup")
async def startup_event():
    global ALGO
    register_env("traffic_env", env_creator)
    
    current_dir = os.getcwd()
    # Robust path finding
    if current_dir.endswith("backend"):
        checkpoint_path = os.path.join(current_dir, "models", "ppo_traffic")
    else:
        checkpoint_path = os.path.join(current_dir, "backend", "models", "ppo_traffic")
        
    print(f"Server loading brain from: {checkpoint_path}")
    
    try:
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)
        ALGO = Algorithm.from_checkpoint(checkpoint_path)
        print("✅ Brain Loaded Successfully!")
    except Exception as e:
        print(f"❌ Failed to load brain: {e}")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Client Connected!")
    
    env = TrafficEnv(num_agents=1)
    obs, _ = env.reset()
    
    try:
        while True:
        
            if ALGO:
                try:
                    action = ALGO.compute_single_action(obs, explore=False)
                except:
                    action = 0
            else:
                action = 0
            
            obs, reward, terminated, truncated, _ = env.step(action)
            
            is_crashed = bool(terminated) and float(reward) < 0
            is_goal = bool(terminated) and float(reward) > 0
            
            data = {
                "x": float(obs[0]),
                "y": float(obs[1]),
                "heading": float(obs[4]),
                "crashed": is_crashed, 
                "goal": is_goal        
            }
            
            await websocket.send_text(json.dumps(data))
            
            if terminated or truncated:
                print(f"Episode Done. Goal: {is_goal}")
                obs, _ = env.reset()
                if is_goal:
                    await asyncio.sleep(1.0) 
            
            await asyncio.sleep(0.033) 
            
    except Exception as e:
        print(f"Client Disconnected: {e}")
        import traceback
        traceback.print_exc()