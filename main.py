import gymnasium as gym
import ale_py
import pygame
import torch
from dqn import DQN, train, Memory
from hyperparameters import Hyperparameters
import mlflow
from logger import start_mlflow_logging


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
    hp = Hyperparameters()
    with start_mlflow_logging("atari/breakout", "breakout-base"):
        mlflow.log_params(hp.model_dump())
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dqn = DQN(hp).to(device)
        memory = Memory(hp, device)
        optim = torch.optim.Adam(dqn.parameters(), lr=hp.learning_rate)

        with gym.make("ALE/Breakout-v5", obs_type="grayscale", render_mode="rgb_array") as env:
            try:
                pygame.display.set_mode((480, 630))
                pygame.display.set_caption("Breakout training")
                train(optim, env, dqn, memory, hp, device, preview=render_preview)
            finally:
                pygame.display.quit()


if __name__ == "__main__":
    main()
