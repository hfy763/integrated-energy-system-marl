"""Shared MAPPO continuous actors and centralized critics."""

from dataclasses import dataclass
from math import log

import torch
from torch import nn
from torch.distributions import Normal
from torch.distributions.transforms import TanhTransform


CONTINUOUS_DIM = 4

BUILDING_CONTINUOUS_LOW = (-1.0, -1.0, 0.0, 0.0)
BUILDING_CONTINUOUS_HIGH = (1.0, 1.0, 1.0, 1.0)
COMMUNITY_CONTINUOUS_LOW = (-1.0, 0.0, 0.0, 0.0)
COMMUNITY_CONTINUOUS_HIGH = (1.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True)
class ActorOutput:
    continuous_mean: torch.Tensor


@dataclass(frozen=True)
class ActionSample:
    raw_continuous: torch.Tensor
    continuous_actions: torch.Tensor
    log_prob: torch.Tensor


class ContinuousActor(nn.Module):
    """Shared homogeneous-agent actor with four continuous actions."""

    def __init__(
        self,
        observation_dim: int,
        continuous_low: tuple[float, ...],
        continuous_high: tuple[float, ...],
    ) -> None:
        super().__init__()
        self.observation_dim = observation_dim
        self.trunk = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.continuous_mean_head = nn.Linear(128, CONTINUOUS_DIM)
        self.log_std = nn.Parameter(torch.full((CONTINUOUS_DIM,), log(0.5)))
        self.register_buffer(
            "continuous_low",
            torch.tensor(continuous_low, dtype=torch.float32),
        )
        self.register_buffer(
            "continuous_high",
            torch.tensor(continuous_high, dtype=torch.float32),
        )
        self._tanh = TanhTransform(cache_size=0)

    def forward(self, observations: torch.Tensor) -> ActorOutput:
        features = self.trunk(observations)
        return ActorOutput(
            continuous_mean=self.continuous_mean_head(features),
        )

    def base_continuous_distribution(
        self,
        output: ActorOutput,
    ) -> Normal:
        return Normal(
            output.continuous_mean,
            self.log_std.exp().expand_as(output.continuous_mean),
        )

    def transform_continuous(
        self,
        raw_continuous: torch.Tensor,
    ) -> torch.Tensor:
        tanh_value = torch.tanh(raw_continuous)
        scale = (self.continuous_high - self.continuous_low) / 2.0
        offset = (self.continuous_high + self.continuous_low) / 2.0
        return offset + scale * tanh_value

    def _continuous_log_prob(
        self,
        output: ActorOutput,
        raw_continuous: torch.Tensor,
    ) -> torch.Tensor:
        distribution = self.base_continuous_distribution(output)
        tanh_value = torch.tanh(raw_continuous)
        tanh_log_det = self._tanh.log_abs_det_jacobian(
            raw_continuous,
            tanh_value,
        )
        scale = (self.continuous_high - self.continuous_low) / 2.0
        return distribution.log_prob(raw_continuous) - tanh_log_det - torch.log(scale)

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        raw_continuous: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self(observations)
        continuous_log_prob = self._continuous_log_prob(
            output,
            raw_continuous,
        )
        joint_log_prob = continuous_log_prob.sum(-1)
        return joint_log_prob, continuous_log_prob

    def sample_actions(
        self,
        observations: torch.Tensor,
    ) -> ActionSample:
        output = self(observations)
        continuous_distribution = self.base_continuous_distribution(output)
        raw_continuous = continuous_distribution.sample()
        continuous_actions = self.transform_continuous(raw_continuous)
        log_prob, _ = self.evaluate_actions(
            observations,
            raw_continuous,
        )
        return ActionSample(
            raw_continuous=raw_continuous,
            continuous_actions=continuous_actions,
            log_prob=log_prob,
        )

    def deterministic_actions(
        self,
        observations: torch.Tensor,
    ) -> torch.Tensor:
        output = self(observations)
        return self.transform_continuous(output.continuous_mean)

    def entropy(
        self,
        observations: torch.Tensor,
    ) -> torch.Tensor:
        output = self(observations)
        distribution = self.base_continuous_distribution(output)
        raw_sample = distribution.rsample()
        continuous_entropy = -self._continuous_log_prob(
            output,
            raw_sample,
        ).mean()
        return continuous_entropy


class CentralizedCritic(nn.Module):
    """Shared centralized critic with one output per homogeneous agent."""

    def __init__(self, global_state_dim: int, agent_count: int) -> None:
        super().__init__()
        self.global_state_dim = global_state_dim
        self.network = nn.Sequential(
            nn.Linear(global_state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, agent_count),
        )

    def forward(self, global_states: torch.Tensor) -> torch.Tensor:
        return self.network(global_states)
