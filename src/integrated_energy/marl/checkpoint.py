"""Random-state, checkpoint, and resume utilities for MAPPO training."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .models import CentralizedCritic, ContinuousActor
from .ppo import PPOUpdater


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_random_states() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }


def restore_random_states(states: dict[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch_cpu"])
    if torch.cuda.is_available() and states["torch_cuda"]:
        torch.cuda.set_rng_state_all(states["torch_cuda"])


def _load_optimizer_state(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any],
    device: torch.device,
) -> None:
    for state in state_dict["state"].values():
        for name, value in state.items():
            if torch.is_tensor(value):
                state[name] = value.to(device)
    optimizer.load_state_dict(state_dict)


def save_checkpoint(
    path: str | Path,
    *,
    building_actor: ContinuousActor,
    community_actor: ContinuousActor,
    building_critic: CentralizedCritic,
    community_critic: CentralizedCritic,
    updater: PPOUpdater,
    data_sha256: str,
    training_progress: dict[str, Any],
    training_config: dict[str, Any],
    window_rng_state: dict[str, Any],
) -> None:
    checkpoint = {
        "building_actor": building_actor.state_dict(),
        "community_actor": community_actor.state_dict(),
        "building_critic": building_critic.state_dict(),
        "community_critic": community_critic.state_dict(),
        "building_actor_optimizer": updater.building_actor_optimizer.state_dict(),
        "community_actor_optimizer": updater.community_actor_optimizer.state_dict(),
        "building_critic_optimizer": updater.building_critic_optimizer.state_dict(),
        "community_critic_optimizer": updater.community_critic_optimizer.state_dict(),
        "training_progress": training_progress,
        "training_config": training_config,
        "dataset_sha256": data_sha256,
        "window_rng_state": window_rng_state,
        "random_states": capture_random_states(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path,
) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def load_training_state(
    checkpoint: dict[str, Any],
    *,
    building_actor: ContinuousActor,
    community_actor: ContinuousActor,
    building_critic: CentralizedCritic,
    community_critic: CentralizedCritic,
    updater: PPOUpdater,
) -> None:
    building_actor.load_state_dict(checkpoint["building_actor"])
    community_actor.load_state_dict(checkpoint["community_actor"])
    building_critic.load_state_dict(checkpoint["building_critic"])
    community_critic.load_state_dict(checkpoint["community_critic"])
    _load_optimizer_state(
        updater.building_actor_optimizer,
        checkpoint["building_actor_optimizer"],
        updater.device,
    )
    _load_optimizer_state(
        updater.community_actor_optimizer,
        checkpoint["community_actor_optimizer"],
        updater.device,
    )
    _load_optimizer_state(
        updater.building_critic_optimizer,
        checkpoint["building_critic_optimizer"],
        updater.device,
    )
    _load_optimizer_state(
        updater.community_critic_optimizer,
        checkpoint["community_critic_optimizer"],
        updater.device,
    )
    restore_random_states(checkpoint["random_states"])
