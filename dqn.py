import random
from dataclasses import dataclass
from time import time_ns

import gymnasium as gym
import mlflow
import torch
from codetiming import Timer
from mlflow.entities import Metric
from mlflow.pytorch import log_state_dict
from torch import nn

from cnn import CNN
from hyperparameters import Hyperparameters


class DQN(nn.Module):
    def __init__(self, action_space: gym.Space, hp: Hyperparameters):
        super().__init__()
        if not isinstance(action_space, gym.spaces.Discrete):
            raise TypeError("DQN requires a discrete action space")
        self.m = nn.Sequential(
            CNN(hp), nn.LazyLinear(hp.hidden_dim), nn.ReLU(), nn.LazyLinear(int(action_space.n))
        )

    def forward(self, x):
        return self.m(x)


class Memory:
    def __init__(self, obs_shape: tuple[int, ...], hp: Hyperparameters, device: torch.device):
        self.device = device
        self.capacity = hp.replay_capacity
        self.frame_stack = hp.frame_stack
        self.frames = torch.zeros((self.capacity, *obs_shape), dtype=torch.uint8, device=device)
        self.rewards = torch.zeros((self.capacity,), dtype=torch.float32, device=device)
        self.actions = torch.zeros((self.capacity,), dtype=torch.uint8, device=device)
        self.terminations = torch.full((self.capacity,), False, dtype=torch.bool, device=device)
        self.truncated = torch.full((self.capacity,), False, dtype=torch.bool, device=device)
        self.rollout = torch.zeros((self.capacity), dtype=torch.int, device=device)
        self.idx = 0
        self.size = 0
        self.rollout_idx = 0

    def append(
        self,
        next_state: torch.Tensor,
        reward: int = 0,
        action: int | None = None,
        terminated: bool = False,
        truncated: bool = False,
    ):
        self.idx %= self.capacity
        if action is not None:
            current = (self.idx - 1) % self.capacity
            self.actions[current] = action
            self.rewards[current] = reward
            self.terminations[current] = terminated
            self.truncated[current] = truncated

        self.size = min(self.size + 1, self.capacity)
        self.frames[self.idx, :] = next_state
        self.rollout[self.idx] = self.rollout_idx

        if terminated or truncated:
            self.rollout_idx += 1
        self.idx = (self.idx + 1) % self.capacity

    def get_state(self, indices: torch.Tensor):
        """
        indices is shape (1,) for the indices we want to build state for
        Responsiblity of callers to pass valid indices that don't cause read across rollout boundaries
        """
        hist_offsets = torch.arange(1 - self.frame_stack, 1, device=indices.device)
        frame_indices = indices.reshape(-1, 1) + hist_offsets
        return self.frames[frame_indices].to(dtype=torch.float32) / 255

    def sample_transitions(
        self, batch: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        oldest = (self.idx - self.size) % self.capacity
        ordered = torch.roll(self.rollout, shifts=-oldest, dims=0)[: self.size]
        starts = (ordered[1:] - ordered[:-1]).nonzero().flatten() + 1
        starts = torch.cat([starts.new_tensor([0]), starts, starts.new_tensor([self.size])])
        lengths = starts.diff()
        valid_lengths = (lengths - self.frame_stack).clamp(min=0)

        episodes = torch.multinomial(valid_lengths.to(torch.float32), batch, replacement=True)

        offsets = (torch.rand(batch, device=self.frames.device) * valid_lengths[episodes]).long()

        samples = (starts[episodes] + self.frame_stack - 1 + offsets + oldest) % self.capacity
        states = self.get_state(samples)
        next_states = self.get_state((samples + 1) % self.capacity)
        rewards = self.rewards[samples]
        actions = self.actions[samples]
        terminations = self.terminations[samples]
        truncations = self.truncated[samples]

        return states, rewards, actions, terminations, truncations, next_states


@dataclass
class EpisodeInfo:
    reward: int = 0
    steps: int = 0
    epsilon: float = 0.0
    terminated: bool = False
    truncated: bool = False


@torch.no_grad()
def collect_experience(
    env: gym.Env,
    dqn: torch.nn.Module,
    memory: Memory,
    hp: Hyperparameters,
    info: EpisodeInfo,
    agent_steps: int,
    reset: bool,
    device: torch.device,
    preview=None,
) -> EpisodeInfo:
    if reset:
        observation, _ = env.reset()
        frame = torch.as_tensor(observation, device=device, dtype=torch.uint8)
        for _ in range(hp.frame_stack):
            memory.append(frame)

    remaining_steps = hp.total_agent_steps - agent_steps
    for i in range(min(hp.steps_per_update, remaining_steps)):
        info.epsilon = decay_eps(hp.eps_init, agent_steps + i, hp.eps_final, hp.eps_decay_steps)
        state = memory.get_state(torch.tensor([memory.idx - 1]))
        qvs = dqn(state).squeeze(0)
        if random.uniform(0, 1) < info.epsilon:
            action = int(env.action_space.sample())
        else:
            action = int(torch.argmax(qvs).item())
        observation, reward, terminated, truncated, _ = env.step(action)

        info.steps += 1
        truncated = truncated or info.steps == hp.max_rollout_length

        memory.append(
            next_state=torch.tensor(observation, dtype=torch.float32),
            action=action,
            reward=int(float(reward)),
            terminated=terminated,
            truncated=truncated,
        )
        info.terminated = terminated
        info.truncated = truncated
        info.reward += int(float(reward))
        if preview is not None and (agent_steps + i + 1) % 10 == 0:
            preview(env)
        if terminated or truncated:
            break
    return info


def train_step(
    optim: torch.optim.Optimizer,
    policy: torch.nn.Module,
    target_policy: torch.nn.Module,
    memory: Memory,
    hp: Hyperparameters,
) -> float:
    optim.zero_grad()
    states, rewards, actions, terminations, _, next_states = memory.sample_transitions(
        hp.batch_size
    )
    # double dqn
    qvs = policy(states)
    q_pred = torch.gather(qvs, index=actions.reshape(-1, 1).long(), dim=-1).squeeze(-1)
    with torch.no_grad():
        # select actions always with the online network
        next_actions = torch.argmax(policy(next_states), dim=-1, keepdim=True)
        qvs_n = target_policy(next_states)
        # evaluate q of next action with target network
        next_action_qs = torch.gather(qvs_n, dim=-1, index=next_actions).squeeze(-1)
        y = torch.where(terminations, rewards, rewards + hp.gamma * next_action_qs)
    loss = ((y - q_pred) ** 2).mean()
    loss.backward()
    optim.step()
    with torch.no_grad():
        for pp, tp in zip(policy.parameters(), target_policy.parameters()):
            tp.lerp_(pp, hp.tau)
    return loss.item()


def train(
    optim: torch.optim.Optimizer,
    env: gym.Env,
    policy: torch.nn.Module,
    memory: Memory,
    hp: Hyperparameters,
    device: torch.device,
    preview=None,
):
    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("Training requires an active MLflow run")
    client = mlflow.MlflowClient()
    agent_steps = 0
    with torch.no_grad():
        policy(torch.zeros(1, hp.frame_stack, *memory.frames.shape[1:], device=device))
    target_policy = DQN(env.action_space, hp).to(device)
    target_policy.load_state_dict(policy.state_dict())
    info = EpisodeInfo()
    reset = True
    episode_timer = Timer(logger=None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metrics: list[Metric] = []
    episode_timer.start()
    prev_log_step = 0
    prev_save_step = 0
    try:
        while agent_steps < hp.total_agent_steps:
            previous_steps = info.steps
            with Timer(logger=None) as collection_timer:
                info = collect_experience(
                    env, policy, memory, hp, info, agent_steps, reset, device, preview
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            agent_steps += info.steps - previous_steps
            timestamp = time_ns() // 1_000_000
            metrics.append(
                Metric("perf/collection_ms", collection_timer.last * 1000, timestamp, agent_steps)
            )

            if agent_steps > hp.warmup_steps:
                with Timer(logger=None) as train_timer:
                    loss = train_step(optim, policy, target_policy, memory, hp)
                metrics.append(Metric("train/loss", loss, timestamp, agent_steps))
                metrics.append(
                    Metric("perf/train_step_ms", train_timer.last * 1000, timestamp, agent_steps)
                )

            reset = info.truncated or info.terminated
            if reset:
                steps_per_second = info.steps / episode_timer.stop()
                metrics.extend(
                    [
                        Metric("train/episode_length", info.steps, timestamp, agent_steps),
                        Metric("train/reward", info.reward, timestamp, agent_steps),
                        Metric("train/epsilon", info.epsilon, timestamp, agent_steps),
                        Metric("train/steps_per_second", steps_per_second, timestamp, agent_steps),
                    ]
                )
                info = EpisodeInfo()
                episode_timer.start()
            if agent_steps - prev_log_step >= hp.log_frequency:
                with Timer(logger=None) as logging_timer:
                    client.log_batch(run_id=run.info.run_id, metrics=metrics)
                prev_log_step = agent_steps
                metrics = [
                    Metric("perf/logging_ms", logging_timer.last * 1000, timestamp, agent_steps)
                ]
            if (
                agent_steps - prev_save_step >= hp.save_frequency
                or agent_steps == hp.total_agent_steps
            ):
                log_state_dict(
                    policy.state_dict(), artifact_path=f"checkpoints/policy_{agent_steps}"
                )
                prev_save_step = agent_steps

    finally:
        if metrics:
            client.log_batch(run_id=run.info.run_id, metrics=metrics)


def decay_eps(initial, steps, final, final_steps) -> float:
    if steps >= final_steps:
        return final
    dy = final - initial
    dx = final_steps
    eps = initial + dy / dx * steps
    return eps
