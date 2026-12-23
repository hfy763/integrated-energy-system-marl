"""MAPPO optimization for the building and community decision stages."""

from dataclasses import dataclass

import torch

from .buffer import PhaseBatch
from .models import CentralizedCritic, ContinuousActor


@dataclass(frozen=True)
class PPOConfig:
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    clip_epsilon: float = 0.2
    update_epochs: int = 5
    minibatch_hours: int = 64
    continuous_entropy_coefficient: float = 0.01
    gradient_clip_norm: float = 0.5


class PPOUpdater:
    def __init__(
        self,
        *,
        building_actor: ContinuousActor,
        community_actor: ContinuousActor,
        building_critic: CentralizedCritic,
        community_critic: CentralizedCritic,
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        self.building_actor = building_actor
        self.community_actor = community_actor
        self.building_critic = building_critic
        self.community_critic = community_critic
        self.config = config
        self.device = device
        self.building_actor_optimizer = torch.optim.Adam(
            building_actor.parameters(),
            lr=config.actor_learning_rate,
        )
        self.community_actor_optimizer = torch.optim.Adam(
            community_actor.parameters(),
            lr=config.actor_learning_rate,
        )
        self.building_critic_optimizer = torch.optim.Adam(
            building_critic.parameters(),
            lr=config.critic_learning_rate,
        )
        self.community_critic_optimizer = torch.optim.Adam(
            community_critic.parameters(),
            lr=config.critic_learning_rate,
        )

    def update(
        self,
        building_batch: PhaseBatch,
        community_batch: PhaseBatch,
    ) -> dict[str, float]:
        building_metrics = self._update_phase(
            actor=self.building_actor,
            actor_optimizer=self.building_actor_optimizer,
            critic=self.building_critic,
            critic_optimizer=self.building_critic_optimizer,
            batch=building_batch,
        )
        community_metrics = self._update_phase(
            actor=self.community_actor,
            actor_optimizer=self.community_actor_optimizer,
            critic=self.community_critic,
            critic_optimizer=self.community_critic_optimizer,
            batch=community_batch,
        )
        return {
            **{f"building_{name}": value for name, value in building_metrics.items()},
            **{f"community_{name}": value for name, value in community_metrics.items()},
        }

    def _update_phase(
        self,
        *,
        actor: ContinuousActor,
        actor_optimizer: torch.optim.Optimizer,
        critic: CentralizedCritic,
        critic_optimizer: torch.optim.Optimizer,
        batch: PhaseBatch,
    ) -> dict[str, float]:
        normalized_advantages = batch.normalized_advantages()
        metric_totals = {
            "actor_loss": 0.0,
            "critic_mse": 0.0,
            "continuous_entropy": 0.0,
            "approximate_kl": 0.0,
            "clip_fraction": 0.0,
        }
        metric_weight = 0

        for _ in range(self.config.update_epochs):
            shuffled_hours = torch.randperm(batch.observations.shape[0])
            for start in range(
                0,
                shuffled_hours.shape[0],
                self.config.minibatch_hours,
            ):
                hour_indices = shuffled_hours[
                    start : start + self.config.minibatch_hours
                ]
                observations = batch.observations[hour_indices].to(self.device)
                global_states = batch.global_states[hour_indices].to(self.device)
                raw_continuous_actions = batch.raw_continuous_actions[hour_indices].to(
                    self.device
                )
                old_log_probs = batch.old_log_probs[hour_indices].to(self.device)
                advantages = normalized_advantages[hour_indices].to(self.device)
                returns = batch.returns[hour_indices].to(self.device)
                flattened_observations = observations.flatten(0, 1)
                flattened_raw = raw_continuous_actions.flatten(0, 1)
                flattened_old_log_probs = old_log_probs.flatten(0, 1)
                flattened_advantages = advantages.flatten(0, 1)

                new_log_probs, _ = actor.evaluate_actions(
                    flattened_observations,
                    flattened_raw,
                )
                log_ratio = new_log_probs - flattened_old_log_probs
                ratio = log_ratio.exp()
                unclipped = ratio * flattened_advantages
                clipped = (
                    ratio.clamp(
                        1.0 - self.config.clip_epsilon,
                        1.0 + self.config.clip_epsilon,
                    )
                    * flattened_advantages
                )
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                continuous_entropy = actor.entropy(flattened_observations)
                actor_loss = (
                    policy_loss
                    - self.config.continuous_entropy_coefficient * continuous_entropy
                )

                actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    actor.parameters(),
                    self.config.gradient_clip_norm,
                )
                actor_optimizer.step()

                value_prediction = critic(global_states)
                critic_loss = torch.mean((value_prediction - returns) ** 2)
                critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    critic.parameters(),
                    self.config.gradient_clip_norm,
                )
                critic_optimizer.step()

                minibatch_sample_count = flattened_advantages.numel()
                approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fraction = (
                    ((ratio - 1.0).abs() > self.config.clip_epsilon).float().mean()
                )
                metric_totals["actor_loss"] += (
                    actor_loss.item() * minibatch_sample_count
                )
                metric_totals["critic_mse"] += (
                    critic_loss.item() * minibatch_sample_count
                )
                metric_totals["continuous_entropy"] += (
                    continuous_entropy.item() * minibatch_sample_count
                )
                metric_totals["approximate_kl"] += (
                    approximate_kl.item() * minibatch_sample_count
                )
                metric_totals["clip_fraction"] += (
                    clip_fraction.item() * minibatch_sample_count
                )
                metric_weight += minibatch_sample_count

        return {name: value / metric_weight for name, value in metric_totals.items()}
