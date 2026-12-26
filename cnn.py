import torch
import torch.nn as nn

from hyperparameters import Hyperparameters


class CNN(nn.Module):
    def __init__(self, hp: Hyperparameters):
        super().__init__()
        layers = []
        channels = hp.frame_stack
        for out_channels, kernel_size, stride in hp.conv_layers:
            layers.extend([nn.Conv2d(channels, out_channels, kernel_size, stride), nn.ReLU()])
            channels = out_channels
        self.m = nn.Sequential(*layers, nn.Flatten())

    def forward(self, x):
        return self.m(x)
