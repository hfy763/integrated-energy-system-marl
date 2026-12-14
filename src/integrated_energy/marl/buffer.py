"""Rollout storage and two-stage GAE calculation for MAPPO."""

from dataclasses import dataclass

import torch


ADVANTAGE_EPSILON = 1e-8


@dataclass(frozen=True)
class PhaseEpisode:
    observations: torch.Tensor
    global_states: torch.Tensor
    continuous_actions: torch.Tensor
    raw_continuous_actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    rewards: torch.Tensor
    bootstrap_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


@dataclass(frozen=True)
class PhaseBatch:
    observations: torch.Tensor
    global_states: torch.Tensor
    continuous_actions: torch.Tensor
    raw_continuous_actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    rewards: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    episode_lengths: tuple[int, ...]

    @classmethod
    def concatenate(
        cls,
        episodes: list[PhaseEpisode],
    ) -> "PhaseBatch":
        return cls(
            observations=torch.cat([episode.observations for episode in episodes]),
            global_states=torch.cat([episode.global_states for episode in episodes]),
            continuous_actions=torch.cat(
                [episode.continuous_actions for episode in episodes]
            ),
            raw_continuous_actions=torch.cat(
                [episode.raw_continuous_actions for episode in episodes]
            ),
            old_log_probs=torch.cat([episode.old_log_probs for episode in episodes]),
            old_values=torch.cat([episode.old_values for episode in episodes]),
            rewards=torch.cat([episode.rewards for episode in episodes]),
            advantages=torch.cat([episode.advantages for episode in episodes]),
            returns=torch.cat([episode.returns for episode in episodes]),
            episode_lengths=tuple(episode.rewards.shape[0] for episode in episodes),
        )

    def normalized_advantages(self) -> torch.Tensor:
        mean = self.advantages.mean()
        standard_deviation = self.advantages.std(unbiased=False)
        return (self.advantages - mean) / (standard_deviation + ADVANTAGE_EPSILON)


@dataclass
class RolloutBuffer:
    building_episodes: list[PhaseEpisode]
    community_episodes: list[PhaseEpisode]

    def __init__(self) -> None:
        self.building_episodes = []
        self.community_episodes = []

    def add_episode(
        self,
        building_episode: PhaseEpisode,
        community_episode: PhaseEpisode,
    ) -> None:
        self.building_episodes.append(building_episode)
        self.community_episodes.append(community_episode)

    def building_batch(self) -> PhaseBatch:
        return PhaseBatch.concatenate(self.building_episodes)

    def community_batch(self) -> PhaseBatch:
        return PhaseBatch.concatenate(self.community_episodes)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute artificial-truncation GAE without crossing an episode boundary."""
    episode_length = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros_like(bootstrap_values)
    for step in range(episode_length - 1, -1, -1):
        next_value = (
            bootstrap_values if step == episode_length - 1 else values[step + 1]
        )
        delta = rewards[step] + gamma * next_value - values[step]
        advantage = delta + gamma * gae_lambda * next_advantage
        advantages[step] = advantage
        next_advantage = advantage
    returns = advantages + values
    return advantages, returns


def build_phase_episode(
    *,
    observations: torch.Tensor,
    global_states: torch.Tensor,
    continuous_actions: torch.Tensor,
    raw_continuous_actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    old_values: torch.Tensor,
    rewards: torch.Tensor,
    bootstrap_values: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> PhaseEpisode:
    advantages, returns = compute_gae(
        rewards,
        old_values,
        bootstrap_values,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    return PhaseEpisode(
        observations=observations,
        global_states=global_states,
        continuous_actions=continuous_actions,
        raw_continuous_actions=raw_continuous_actions,
        old_log_probs=old_log_probs,
        old_values=old_values,
        rewards=rewards,
        bootstrap_values=bootstrap_values,
        advantages=advantages,
        returns=returns,
    )
