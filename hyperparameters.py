from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class Hyperparameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    learning_rate: PositiveFloat = 1e-4
    gamma: float = Field(default=0.99, ge=0, le=1)
    tau: float = Field(default=0.005, gt=0, le=1)
    batch_size: PositiveInt = 32
    replay_capacity: PositiveInt = 65_536 * 8
    warmup_steps: NonNegativeInt = 80_000
    steps_per_update: PositiveInt = 4
    max_rollout_length: PositiveInt = 4096
    total_agent_steps: PositiveInt = 10_000_000

    eps_init: float = Field(default=1.0, ge=0, le=1)
    eps_final: float = Field(default=0.01, ge=0, le=1)
    eps_decay_steps: PositiveInt = 1_000_000

    frame_stack: PositiveInt = 4
    hidden_dim: PositiveInt = 512
    # Each layer specifies output channels, kernel size and stride.
    conv_layers: tuple[tuple[PositiveInt, PositiveInt, PositiveInt], ...] = (
        (32, 8, 4),
        (64, 4, 2),
        (64, 3, 1),
    )

    log_frequency: PositiveInt = 100
    save_frequency: PositiveInt = 100_000

    @model_validator(mode="after")
    def validate_replay_capacity(self) -> Self:
        if self.replay_capacity <= self.frame_stack:
            raise ValueError("Replay must hold a full frame stack and the next frame")
        return self
