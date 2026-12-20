import gymnasium as gym
import ale_py
import torch
from dqn import DQN, rollout, Memory

def main():
    env = gym.make("ALE/Breakout-v5",  obs_type="grayscale")
    memory = Memory(128)
    dqn = DQN()
    rollout(env, dqn, memory, 0.1, 0.01, 16)
    


if __name__ == "__main__":
    main()
