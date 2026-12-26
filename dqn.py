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
    def __init__(self, capacity: int, device: torch.device):
        self.device = device
        self.capacity = capacity
        self.frames = torch.zeros((self.capacity, 210, 160), dtype=torch.uint8, device=device)
        self.rewards = torch.zeros((self.capacity,), dtype=torch.float32, device=device)
        self.actions = torch.zeros((self.capacity,), dtype=torch.uint8, device=device)
        self.terminations = torch.full((self.capacity,), False, dtype=torch.bool, device=device)
        self.truncated = torch.full((self.capacity,), False, dtype=torch.bool, device=device)
        self.rollout = torch.zeros((self.capacity), dtype=torch.int, device=device)
        self.idx = 0
        self.size = 0
        self.rollout_idx = 0
        self.agent_steps = 0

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
            self.agent_steps += 1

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
        hist_offsets = torch.tensor(
            [-3, -2, -1, 0], dtype=indices.dtype, device=indices.device
        ).repeat(indices.shape[0], 1)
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
        valid_lengths = (lengths - 4).clamp(min=0)

        episodes = torch.multinomial(valid_lengths.to(torch.float32), batch, replacement=True)

        offsets = (torch.rand(batch, device=self.frames.device) * valid_lengths[episodes]).long()

        samples = (starts[episodes] + 3 + offsets + oldest) % self.capacity
        states = self.get_state(samples)
        next_states = self.get_state((samples + 1) % self.capacity)
        rewards = self.rewards[samples]
        actions = self.actions[samples]
        terminations = self.terminations[samples]
        truncations = self.truncated[samples]

        return states, rewards, actions, terminations, truncations, next_states


@torch.no_grad()
def rollout(env, dqn, memory, eps, max_rollout_length, device, preview=None):
    action_map = {0: 0, 1: 2, 2: 3}  # network action to env action, noop, right, left

    episode_reward = 0.0
    observation, info = env.reset()
    lives = info["lives"]
    memory.append(torch.tensor(observation, device=device, dtype=torch.uint8))
    for _ in range(3):  # to build history of 3 + current state
        observation, reward, _, _, _ = env.step(1)
        episode_reward += reward
        memory.append(torch.tensor(observation, dtype=torch.float32))

    for i in range(max_rollout_length - 4):
        state = memory.get_state(torch.tensor([memory.idx - 1]))
        qvs = dqn(state).squeeze(0)
        if random.uniform(0, 1) < eps:
            action_idx = int(torch.randint(0, 3, (1,)).item())
        else:
            action_idx = int(torch.argmax(qvs).item())
        action = action_map[action_idx]
        observation, reward, terminated, truncated, info = env.step(action)
        if info["lives"] < lives and not (terminated or truncated):
            observation, fire_reward, terminated, truncated, info = env.step(1)
            reward += fire_reward

        lives = info["lives"]
        truncated = truncated or i == max_rollout_length - 5
        episode_reward += reward

        memory.append(
            next_state=torch.tensor(observation, dtype=torch.float32),
            action=action_idx,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
        )
        if preview is not None and memory.agent_steps % 10 == 0:
            preview(env)
        if terminated or truncated:
            break
    return episode_reward


def log_episode(memory, reward, eps, loss=None):
    status = "warmup" if loss is None else f"loss={loss:.6g}"
    print(
        f"episode={memory.rollout_idx} agent_steps={memory.agent_steps} "
        f"reward={reward:g} epsilon={eps:.4f} {status}",
        flush=True,
    )


def train(
    optim: torch.optim.Optimizer,
    env: gym.Env,
    policy: torch.nn.Module,
    memory: Memory,
    rollouts_per_backprop,
    gamma,
    eps,
    max_rollout_length,
    device,
    preview=None,
):
    eps_init = eps
    with torch.no_grad():
        policy(torch.zeros(1, 4, 210, 160, device=device))  # init lazy linear
    target_policy: torch.nn.Module = DQN().to(device=device)
    target_policy.load_state_dict(policy.state_dict())
    tau = 0.005
    for _ in range(16):
        reward = rollout(env, policy, memory, eps, max_rollout_length, device, preview)
        log_episode(memory, reward, eps)
    while True:
        optim.zero_grad()
        reward = rollout(env, policy, memory, eps, max_rollout_length, device, preview)
        # backprop
        states, rewards, actions, terminations, _, next_states = memory.sample_transitions(512)
        qvs = policy(states)
        with torch.no_grad():
            qvs_n = target_policy(next_states)
            y = torch.where(
                terminations, rewards, rewards + gamma * torch.max(qvs_n, dim=-1).values
            )
        q_pred = torch.gather(qvs, dim=-1, index=actions.reshape(-1, 1).long()).squeeze(-1)
        loss = ((y - q_pred) ** 2).mean()
        loss.backward()
        optim.step()
        with torch.no_grad():
            for pp, tp in zip(policy.parameters(), target_policy.parameters()):
                tp.lerp_(pp, tau)
        log_episode(memory, reward, eps, loss.item())
        eps = decay_eps(eps_init, memory.agent_steps, 0.01, 100_000)


def decay_eps(initial, steps, final, final_steps) -> float:
    if steps >= final_steps:
        return final
    dy = final - initial
    dx = final_steps
    eps = initial + dy / dx * steps
    return eps
