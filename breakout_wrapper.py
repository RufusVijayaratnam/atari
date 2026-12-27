import gymnasium as gym
import numpy as np

type Action = int | np.int64


class BreakoutActionWrapper[Obs](gym.ActionWrapper[Obs, Action, int]):
    def __init__(self, env: gym.Env[Obs, int]):
        super().__init__(env)
        self.action_map = (0, 2, 3)
        self.action_space = gym.spaces.Discrete(len(self.action_map))

    def action(self, action: Action) -> int:
        return self.action_map[action]
