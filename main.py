import gymnasium as gym
import ale_py
import pygame
import torch
from dqn import DQN, train, Memory


def render_preview(env):
    if not pygame.display.get_init():
        return
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.display.quit()
            return

    screen = pygame.display.get_surface()
    frame = pygame.surfarray.make_surface(env.render().swapaxes(0, 1))
    pygame.transform.scale(frame, screen.get_size(), screen)
    pygame.display.flip()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dqn = DQN().to(device)
    memory = Memory(8192 * 2, device)
    optim = torch.optim.Adam(dqn.parameters(), lr=1e-3)
    with gym.make("ALE/Breakout-v5", obs_type="grayscale", render_mode="rgb_array") as env:
        try:
            pygame.display.set_mode((480, 630))
            pygame.display.set_caption("Breakout training")
            train(
                optim,
                env,
                dqn,
                memory,
                12,
                gamma=0.99,
                eps=1.0,
                max_rollout_length=2048,
                device=device,
                preview=render_preview,
            )
        finally:
            pygame.display.quit()


if __name__ == "__main__":
    main()
