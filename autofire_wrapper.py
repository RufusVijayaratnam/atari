from typing import Any, SupportsFloat

import gymnasium as gym


class AutoFireWrapper[Obs](gym.Wrapper[Obs, int, Obs, int]):
    def __init__(self, env: gym.Env[Obs, int], fire_steps: int = 3):
        super().__init__(env)
        self.fire_steps = fire_steps
        self.lives = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Obs, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)

        for _ in range(self.fire_steps):
            observation, _, terminated, truncated, info = self.env.step(1)

            if terminated or truncated:
                raise RuntimeError("Episode ended during initial serve")

        self.lives = info["lives"]
        return observation, info

    def step(self, action: int) -> tuple[Obs, SupportsFloat, bool, bool, dict[str, Any]]:
        # this won't do anything if a life has been lost
        observation, reward, terminated, truncated, info = self.env.step(action)
        reward = int(float(reward))

        if info["lives"] < self.lives and not (terminated or truncated):
            for _ in range(self.fire_steps):
                observation, fire_reward, terminated, truncated, info = self.env.step(1)
                reward += int(float(fire_reward))

                if terminated or truncated:
                    break

        self.lives = info["lives"]

        return observation, reward, terminated, truncated, info
