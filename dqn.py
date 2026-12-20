import torch
import torch.nn as nn
from cnn import CNN
import random
import gymnasium as gym
import ale_py


class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = nn.Sequential(CNN(), nn.LazyLinear(512), nn.ReLU(), nn.LazyLinear(3))

    def forward(self, x):
        return self.m(x)


class Memory:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.states = None
        self.rewards = None
        self.actions = None
        self.terminations = None
        self.truncated = None
        self.rollout = None
        self.episode_starts = None
        self.rollout_idx = 0
        self.idx = 0

    def append(
        self,
        state: torch.Tensor,
        action: int = -1,
        reward: float = -1,
        terminated: bool = False,
        truncated: bool = False,
    ):
        if self.states is None:
            self.states = torch.zeros(size=(self.capacity, *state.shape))
        if self.actions is None:
            self.actions = torch.zeros(size=(self.capacity,), dtype=torch.int8)
        if self.rewards is None:
            self.rewards = torch.zeros(size=(self.capacity,), dtype=torch.float32)
        if self.terminations is None:
            self.terminations = torch.zeros(size=(self.capacity,), dtype=torch.bool)
        if self.truncated is None:
            self.truncated = torch.zeros(size=(self.capacity,), dtype=torch.bool)
        if self.rollout is None:
            self.rollout = torch.full(size=(self.capacity,), fill_value=-1, dtype=torch.int32)
        if self.episode_starts is None:
            self.episode_starts = torch.full(
                size=(self.capacity,), fill_value=-1, dtype=torch.int32
            )

        self.states[self.idx] = state
        self.rewards[self.idx] = reward
        self.actions[self.idx] = action
        self.terminations[self.idx] = terminated
        self.truncated[self.idx] = truncated
        self.rollout[self.idx] = self.rollout_idx
        if self.episode_starts[self.rollout_idx] == -1:
            self.episode_starts[self.rollout_idx] = self.idx

        if terminated or truncated:
            print("here")
            self.rollout_idx += 1
        self.idx += 1

    def get_past_4_frames_stacked(self, idx: int) -> torch.Tensor:
        if self.terminations is None or self.rollout is None or self.states is None:
            raise ValueError("No data appended")
        for i in range(idx, idx - 4, -1):
            if self.terminations[i]:
                raise ValueError("Cannot have terminated")
            if self.rollout[i] != self.rollout_idx:
                raise ValueError("Cannot get frames from across rollouts")
        frames = []
        for i in range(idx - 4, idx):
            frames.append(self.states[i].detach())
        return torch.concat(frames)

    def sample(self, batch: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns [state, reward, action, terminated, next_state]"""
        if self.episode_starts is None or self.states is None or self.actions is None or self.rewards is None or self.terminations is None:
            raise ValueError("no data")

        starts = self.episode_starts[:self.rollout_idx]
        episode_lengths = starts[1:] - starts[:-1]
        valid_lengths = (episode_lengths - 4).clamp(min=0)

        if batch > valid_lengths.sum():
            raise ValueError("Batch size too big for number of transitions")

        idx = torch.multinomial(valid_lengths.float(), batch, replacement=True)
        offsets = (torch.rand(batch, device=starts.device) * valid_lengths[idx]).long()

        samples = starts[idx] + 3 + offsets

        state_indices = samples[:, None] + torch.arange(-3, 1, device=starts.device)
        next_state_indices = state_indices + 1

        states = self.states[state_indices]
        next_states = self.states[next_state_indices]
        rewards = self.rewards[samples]
        actions = self.actions[samples]
        terminated = self.terminations[samples]

        return states, rewards, actions, terminated, next_states


    def remaining_space(self) -> int:
        return self.capacity - self.idx

    def reset(self):
        self.states = None
        self.rewards = None
        self.actions = None
        self.terminations = None
        self.truncated = None
        self.rollout_idx = 0
        self.idx = 0


def rollout(env, dqn, memory, gamma, eps, max_rollout_length):
    action_map = {0: 0, 1: 2, 2: 3}  # network action to env action, noop, right, left

    # actual experience collect
    for _ in range(4):
        print("r")
        if memory.remaining_space() < 5:
            break
        observation, _ = env.reset()
        memory.append(torch.tensor(observation, dtype=torch.float32))
        for _ in range(0, 3):  # to build history of four
            observation, _, _, _, _ = env.step(
                1
            )  # fire action to start, does nothing apart from first one
            memory.append(torch.tensor(observation, dtype=torch.float32))
        for i in range(min(max_rollout_length - 4, memory.remaining_space())):
            state = memory.get_past_4_frames_stacked(memory.idx - 1)
            qvs = dqn(state.unsqueeze(0).unsqueeze(0)).squeeze(0)
            if random.uniform(0, 1) < eps:
                action_idx = int(torch.randint(0, 3, (1,)).item())
            else:
                action_idx = int(torch.argmax(qvs).item())
            qv = qvs[action_idx]
            action = action_map[action_idx]
            observation, reward, terminated, truncated, _ = env.step(action)
            truncated = i == min(max_rollout_length - 4, memory.remaining_space()) - 1
            memory.append(
                state=torch.tensor(observation, dtype=torch.float32),
                action=action_idx,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
            )
            # next_state = memory.get_past_4_frames_stacked()
            # if terminated:
            #     y = torch.tensor([reward], dtype=torch.float32)
            # else:
            #     with torch.no_grad():
            #         qvs_p = dqn(next_state)
            #     y = reward + gamma * torch.max(qvs_p)
            # loss = (y.detach() - qv) ** 2
    memory.sample(4)
