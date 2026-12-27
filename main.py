from argparse import ArgumentParser

import ale_py
import gymnasium as gym
import mlflow
import torch
from gymnasium.wrappers import AtariPreprocessing

from autofire_wrapper import AutoFireWrapper
from breakout_wrapper import BreakoutActionWrapper
from dqn import DQN, Memory, train
from hyperparameters import Hyperparameters
from logger import start_mlflow_logging


def render_preview(env):
    import pygame

    if not pygame.display.get_init():
        return
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.display.quit()
            return

    screen = pygame.display.get_surface()
    if screen is None:
        return
    frame = pygame.surfarray.make_surface(env.render().swapaxes(0, 1))
    pygame.transform.scale(frame, screen.get_size(), screen)
    pygame.display.flip()


def create_argparser() -> ArgumentParser:
    parser = ArgumentParser(description="Train a DQN agent on Atari Breakout.")
    parser.add_argument(
        "--mode", choices=["train"], default="train", help="Run mode (default: train)"
    )
    parser.add_argument("--run", default="breakout-base", help="MLflow run name")
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], help="Training device (default: CUDA if available)"
    )
    parser.add_argument("--headless", action="store_true", help="Train without a preview window")
    return parser


def main():
    args = create_argparser().parse_args()
    hp = Hyperparameters()
    with start_mlflow_logging("atari/breakout", args.run):
        mlflow.log_params(hp.model_dump())
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

        render_mode = None if args.headless else "rgb_array"
        gym.register_envs(ale_py)
        with gym.make(
            "ALE/Breakout-v5", render_mode=render_mode, frameskip=1
        ) as base_env:
            env = BreakoutActionWrapper(AutoFireWrapper(AtariPreprocessing(base_env)))
            dqn = DQN(env.action_space, hp).to(device)
            optim = torch.optim.Adam(dqn.parameters(), lr=hp.learning_rate)
            obs_shape = env.observation_space.shape
            if obs_shape is None:
                raise TypeError("Replay memory requires a fixed observation shape")
            memory = Memory(obs_shape, hp, device)
            if args.headless:
                train(optim, env, dqn, memory, hp, device)
                return

            import pygame

            try:
                pygame.display.set_mode((480, 630))
                pygame.display.set_caption("Breakout training")
                train(optim, env, dqn, memory, hp, device, preview=render_preview)
            finally:
                pygame.display.quit()


if __name__ == "__main__":
    main()
