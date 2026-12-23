"""MAPPO training orchestration, logging, checkpointing, and evaluation."""

import csv
import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from ..config.parameters import CITY_CONFIG, REWARD_PARAMETERS
from ..core.observations import (
    BUILDING_OBSERVATION_DIM,
    COMMUNITY_OBSERVATION_DIM,
)
from .buffer import RolloutBuffer
from .checkpoint import (
    capture_random_states,
    load_checkpoint,
    load_training_state,
    restore_random_states,
    save_checkpoint,
    seed_everything,
)
from .data import (
    EVALUATION_HOURS,
    TRAINING_BOOTSTRAP_HOURS,
    MAPPODataSet,
)
from .device import resolve_training_device
from .models import (
    BUILDING_CONTINUOUS_HIGH,
    BUILDING_CONTINUOUS_LOW,
    COMMUNITY_CONTINUOUS_HIGH,
    COMMUNITY_CONTINUOUS_LOW,
    CentralizedCritic,
    ContinuousActor,
)
from .ppo import PPOConfig, PPOUpdater
from .rollout import (
    BUILDING_CRITIC_STATE_DIM,
    COMMUNITY_CRITIC_STATE_DIM,
    EPISODE_AGENT_COST_FIELDS,
    EPISODE_METRIC_FIELDS,
    CollectResult,
    _actions_by_agent_id,
    _observation_vector,
    _system_and_continuous_metrics,
    collect_episode,
    create_environment,
)

COST_FIELDS = (
    "grid_import_cost",
    "shared_cost",
    "dhw_unmet_cost",
    "dhw_excess_cost",
    "comfort_cost",
    "voltage_safety_cost",
)

EVALUATION_AGENT_FIELDS = (
    "run_id",
    "checkpoint_episode",
    "seed",
    "step_index",
    "interval_start",
    "interval_end",
    "agent_id",
    "scope",
    "community",
    "building",
    "total_cost",
    *COST_FIELDS,
    "electricity_cost",
    "controllable_electric_energy_kwh",
    "hvac_electric_power_kw_e",
    "thermal_storage_electric_power_kw_e",
    "indoor_temperature_deg_c",
    "comfort_below_deg_c",
    "comfort_above_deg_c",
    "comfort_below_flag",
    "comfort_above_flag",
    "dhw_demand_kwh_th",
    "dhw_local_supply_kwh_th",
    "dhw_community_supply_kwh_th",
    "dhw_total_supply_kwh_th",
    "dhw_unmet_kwh_th",
    "pv_generation_kw",
    "pv_generation_kwh",
    "battery_soc_fraction",
    "battery_energy_kwh",
    "battery_charge_power_kw",
    "battery_discharge_power_kw",
    "tank_energy_kwh_th",
    "tank_energy_ratio",
    "tank_temperature_deg_c",
    "tank_charge_power_kw_th",
    "tank_discharge_power_kw_th",
    "net_power_kw",
)

EVALUATION_CITY_FIELDS = (
    "run_id",
    "checkpoint_episode",
    "seed",
    "step_index",
    "interval_start",
    "interval_end",
    "grid_import_power_kw",
    "grid_import_energy_kwh",
    "grid_import_reference_power_kw",
    "grid_import_component_reference_power_kw",
    "grid_import_other_load_reference_power_kw",
    "grid_import_cost",
    "grid_import_cost_per_agent",
    "grid_export_power_kw",
    "curtailed_export_power_kw",
    "curtailed_energy_kwh",
    "voltage_minimum_pu",
    "voltage_maximum_pu",
    "voltage_violation_cost",
    "voltage_safety_cost",
    "voltage_safety_cost_per_agent",
    "shared_cost",
    "shared_cost_per_agent",
    "total_cost",
    "low_voltage_phase_count",
    "high_voltage_phase_count",
    "voltage_violation",
    "total_pv_generation_kw",
)

TRAINING_PROGRESS_EPISODE_INTERVAL = 10


@dataclass(frozen=True)
class TrainingConfig:
    data_path: str = ""
    seed: int = 0
    evaluation_seed: int = 10_000
    total_episodes: int = 2000
    batch_episodes: int = 8
    episode_hours: int = EVALUATION_HOURS
    gamma: float = 0.99
    gae_lambda: float = 0.95
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    clip_epsilon: float = 0.2
    update_epochs: int = 5
    minibatch_hours: int = 64
    continuous_entropy_coefficient: float = 0.01
    gradient_clip_norm: float = 0.5
    device: str = "auto"
    output_root: str = "outputs"

    def ppo_config(self) -> PPOConfig:
        return PPOConfig(
            actor_learning_rate=self.actor_learning_rate,
            critic_learning_rate=self.critic_learning_rate,
            clip_epsilon=self.clip_epsilon,
            update_epochs=self.update_epochs,
            minibatch_hours=self.minibatch_hours,
            continuous_entropy_coefficient=(self.continuous_entropy_coefficient),
            gradient_clip_norm=self.gradient_clip_norm,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "TrainingConfig":
        return cls(**values)


class CSVAppender:
    def __init__(self, path: Path, fieldnames: list[str]) -> None:
        self.path = path
        self.fieldnames = fieldnames
        self.file = path.open("a", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        if path.stat().st_size == 0:
            self.writer.writeheader()
            self.file.flush()

    def append(self, row: dict[str, Any]) -> None:
        self.writer.writerow(row)
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def _component_metric(
    components: dict[str, Any],
    component_name: str,
    field: str,
) -> float | None:
    component = components.get(component_name)
    if component is None or component.get(field) is None:
        return None
    return float(component[field])


def _cost_values(detail: dict[str, Any]) -> dict[str, float | None]:
    return {
        field: None if detail.get(field) is None else float(detail[field])
        for field in ("total_cost", *COST_FIELDS, "electricity_cost")
    }


def _sum_numeric(rows: list[dict[str, Any]], field: str) -> float:
    return float(
        sum(
            float(row[field])
            for row in rows
            if row[field] is not None and row[field] != ""
        )
    )


def _write_csv_rows(
    path: Path,
    fieldnames: tuple[str, ...],
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _evaluation_step_rows(
    env,
    *,
    run_id: str,
    checkpoint_episode: int,
    seed: int,
    step_index: int,
    interval_start: str,
    interval_end: str,
    city_state: dict[str, Any],
    rewards: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = {
        "run_id": run_id,
        "checkpoint_episode": checkpoint_episode,
        "seed": seed,
        "step_index": step_index,
        "interval_start": interval_start,
        "interval_end": interval_end,
    }
    agent_rows = []

    for agent_id in env.building_agent_ids:
        info = env.agent_info[agent_id]
        community_name = info["community_name"]
        building_name = info["building_name"]
        detail = rewards["buildings"][community_name][building_name]
        state = city_state["communities"][community_name]["buildings"][building_name]
        components = state["components"]
        violation = state.get("comfort_violation") or {}
        below = float(violation.get("below_deg_c") or 0.0)
        above = float(violation.get("above_deg_c") or 0.0)
        pv_power = _component_metric(components, "photovoltaic", "generation_power_kw")
        tank_energy = _component_metric(
            components,
            "thermal_storage",
            "energy_kwh_th",
        )
        tank_capacity = float(
            env.city.communities[community_name]
            .buildings[building_name]
            .parameters["components"]["thermal_storage"]["effective_capacity"]
        )
        agent_rows.append(
            {
                **base,
                "agent_id": agent_id,
                "scope": "building",
                "community": community_name,
                "building": building_name,
                **_cost_values(detail),
                "controllable_electric_energy_kwh": float(
                    detail["raw"]["controllable_electric_energy_kwh"]
                ),
                "hvac_electric_power_kw_e": _component_metric(
                    components,
                    "hvac",
                    "electric_power_kw_e",
                ),
                "thermal_storage_electric_power_kw_e": _component_metric(
                    components,
                    "thermal_storage",
                    "electric_power_kw_e",
                ),
                "indoor_temperature_deg_c": float(state["indoor_temperature_deg_c"]),
                "comfort_below_deg_c": below,
                "comfort_above_deg_c": above,
                "comfort_below_flag": int(below > 0.0),
                "comfort_above_flag": int(above > 0.0),
                "dhw_demand_kwh_th": float(state["dhw_demand_kwh_th"]),
                "dhw_local_supply_kwh_th": float(state["local_dhw_supplied_kwh_th"]),
                "dhw_community_supply_kwh_th": float(
                    state["community_dhw_supplied_kwh_th"]
                ),
                "dhw_total_supply_kwh_th": float(state["total_dhw_supplied_kwh_th"]),
                "dhw_unmet_kwh_th": float(state["unmet_dhw_demand_kwh_th"]),
                "pv_generation_kw": pv_power,
                "pv_generation_kwh": (
                    None if pv_power is None else pv_power * env.dt_hours
                ),
                "battery_soc_fraction": _component_metric(
                    components,
                    "battery",
                    "soc_fraction",
                ),
                "battery_energy_kwh": _component_metric(
                    components,
                    "battery",
                    "energy_kwh",
                ),
                "battery_charge_power_kw": _component_metric(
                    components,
                    "battery",
                    "charge_power_kw",
                ),
                "battery_discharge_power_kw": _component_metric(
                    components,
                    "battery",
                    "discharge_power_kw",
                ),
                "tank_energy_kwh_th": tank_energy,
                "tank_energy_ratio": (
                    None if tank_energy is None else tank_energy / tank_capacity
                ),
                "tank_temperature_deg_c": _component_metric(
                    components,
                    "thermal_storage",
                    "temperature_deg_c",
                ),
                "tank_charge_power_kw_th": _component_metric(
                    components,
                    "thermal_storage",
                    "actual_charge_power_kw_th",
                ),
                "tank_discharge_power_kw_th": _component_metric(
                    components,
                    "thermal_storage",
                    "actual_discharge_power_kw_th",
                ),
                "net_power_kw": float(state["net_power_kw"]),
            }
        )

    for agent_id in env.community_agent_ids:
        info = env.agent_info[agent_id]
        community_name = info["community_name"]
        detail = rewards["communities"][community_name]
        state = city_state["communities"][community_name]
        components = state["components"]
        pv_power = _component_metric(components, "photovoltaic", "generation_power_kw")
        tank_energy = _component_metric(
            components,
            "thermal_storage",
            "energy_kwh_th",
        )
        tank_capacity = float(
            env.city.communities[community_name]
            .components["thermal_storage"]
            .parameters["effective_capacity"]
        )
        local_supply = sum(
            float(building_state["local_dhw_supplied_kwh_th"])
            for building_state in state["buildings"].values()
        )
        community_supply = sum(
            float(building_state["community_dhw_supplied_kwh_th"])
            for building_state in state["buildings"].values()
        )
        agent_rows.append(
            {
                **base,
                "agent_id": agent_id,
                "scope": "community",
                "community": community_name,
                "building": "",
                **_cost_values(detail),
                "controllable_electric_energy_kwh": float(
                    detail["raw"]["controllable_electric_energy_kwh"]
                ),
                "hvac_electric_power_kw_e": None,
                "thermal_storage_electric_power_kw_e": _component_metric(
                    components,
                    "thermal_storage",
                    "electric_power_kw_e",
                ),
                "indoor_temperature_deg_c": None,
                "comfort_below_deg_c": None,
                "comfort_above_deg_c": None,
                "comfort_below_flag": None,
                "comfort_above_flag": None,
                "dhw_demand_kwh_th": float(state["dhw_total_demand_kwh_th"]),
                "dhw_local_supply_kwh_th": local_supply,
                "dhw_community_supply_kwh_th": community_supply,
                "dhw_total_supply_kwh_th": float(state["dhw_total_supply_kwh_th"]),
                "dhw_unmet_kwh_th": float(state["dhw_total_unmet_kwh_th"]),
                "pv_generation_kw": pv_power,
                "pv_generation_kwh": (
                    None if pv_power is None else pv_power * env.dt_hours
                ),
                "battery_soc_fraction": _component_metric(
                    components,
                    "battery",
                    "soc_fraction",
                ),
                "battery_energy_kwh": _component_metric(
                    components,
                    "battery",
                    "energy_kwh",
                ),
                "battery_charge_power_kw": _component_metric(
                    components,
                    "battery",
                    "charge_power_kw",
                ),
                "battery_discharge_power_kw": _component_metric(
                    components,
                    "battery",
                    "discharge_power_kw",
                ),
                "tank_energy_kwh_th": tank_energy,
                "tank_energy_ratio": (
                    None if tank_energy is None else tank_energy / tank_capacity
                ),
                "tank_temperature_deg_c": _component_metric(
                    components,
                    "thermal_storage",
                    "temperature_deg_c",
                ),
                "tank_charge_power_kw_th": _component_metric(
                    components,
                    "thermal_storage",
                    "actual_charge_power_kw_th",
                ),
                "tank_discharge_power_kw_th": _component_metric(
                    components,
                    "thermal_storage",
                    "actual_discharge_power_kw_th",
                ),
                "net_power_kw": float(state["net_power_kw"]),
            }
        )

    city_reward = rewards["city"]
    grid_import_power = float(city_state["grid_import_power_kw"])
    curtailed_export_power = float(city_state["curtailed_export_power_kw"])
    city_row = {
        **base,
        "grid_import_power_kw": grid_import_power,
        "grid_import_energy_kwh": grid_import_power * env.dt_hours,
        "grid_import_reference_power_kw": float(
            city_reward["grid_import_reference_power_kw"]
        ),
        "grid_import_component_reference_power_kw": float(
            city_reward["component_reference_power_kw"]
        ),
        "grid_import_other_load_reference_power_kw": float(
            city_reward["other_load_reference_power_kw"]
        ),
        "grid_import_cost": float(city_reward["grid_import_cost"]),
        "grid_import_cost_per_agent": float(
            city_reward["grid_import_cost_per_agent"]
        ),
        "grid_export_power_kw": float(city_state["grid_export_power_kw"]),
        "curtailed_export_power_kw": curtailed_export_power,
        "curtailed_energy_kwh": curtailed_export_power * env.dt_hours,
        "voltage_minimum_pu": float(city_reward["minimum_voltage_pu"]),
        "voltage_maximum_pu": float(city_reward["maximum_voltage_pu"]),
        "voltage_violation_cost": float(
            city_reward["voltage_violation_cost"]
        ),
        "voltage_safety_cost": float(city_reward["voltage_safety_cost"]),
        "voltage_safety_cost_per_agent": float(
            city_reward["voltage_safety_cost_per_agent"]
        ),
        "shared_cost": float(city_reward["shared_cost"]),
        "shared_cost_per_agent": float(city_reward["shared_cost_per_agent"]),
        "total_cost": float(rewards["total"]["all_agent_total_cost"]),
        "low_voltage_phase_count": int(
            city_reward["low_voltage_phase_count"]
        ),
        "high_voltage_phase_count": int(
            city_reward["high_voltage_phase_count"]
        ),
        "voltage_violation": int(city_reward["voltage_violation"]),
        "total_pv_generation_kw": float(
            sum(
                float(row["pv_generation_kw"])
                for row in agent_rows
                if row["pv_generation_kw"] is not None
            )
        ),
    }
    return agent_rows, city_row


class MAPPOTrainer:
    def __init__(
        self,
        dataset: MAPPODataSet,
        config: TrainingConfig,
        *,
        run_directory: str | Path | None = None,
        resume_checkpoint: str | Path | None = None,
    ) -> None:
        self.dataset = dataset
        self.config = config
        self.window_rng = np.random.default_rng(config.seed)
        self.device = (
            resolve_training_device()
            if config.device == "auto"
            else torch.device(config.device)
        )
        self.run_directory = (
            Path(run_directory)
            if run_directory is not None
            else Path(config.output_root) / f"mappo_{datetime.now():%Y%m%d_%H%M%S}"
        )
        self.log_directory = self.run_directory / "logs"
        self.checkpoint_directory = self.run_directory / "checkpoints"
        self.log_directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        checkpoint = (
            None if resume_checkpoint is None else load_checkpoint(resume_checkpoint)
        )
        if checkpoint is not None and "dataset_sha256" not in checkpoint:
            raise ValueError(
                "该检查点缺少数据集SHA-256摘要，无法验证训练数据一致性，"
                "不支持当前版本的安全断点续训。请使用新版检查点，"
                "或重新开始训练。"
            )
        if (
            checkpoint is not None
            and checkpoint["dataset_sha256"] != self.dataset.data_sha256
        ):
            raise ValueError(
                "Checkpoint dataset SHA-256 does not match the supplied "
                "dataset: "
                f"{checkpoint['dataset_sha256']} != "
                f"{self.dataset.data_sha256}"
            )
        config_path = self.run_directory / "config.json"
        config_path.write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        episode_fields = [
            "episode",
            "batch",
            "start_index",
            "start_timestamp",
            "end_timestamp",
            *EPISODE_METRIC_FIELDS,
        ]
        update_fields = [
            "update",
            "episode_count",
            "building_actor_loss",
            "community_actor_loss",
            "building_critic_mse",
            "community_critic_mse",
            "building_continuous_entropy",
            "community_continuous_entropy",
            "building_approximate_kl",
            "community_approximate_kl",
            "building_clip_fraction",
            "community_clip_fraction",
        ]
        self.episode_csv = CSVAppender(
            self.log_directory / "episodes.csv",
            episode_fields,
        )
        self.episode_agent_cost_csv = CSVAppender(
            self.log_directory / "episode_agent_costs.csv",
            ["episode", *EPISODE_AGENT_COST_FIELDS],
        )
        self.update_csv = CSVAppender(
            self.log_directory / "updates.csv",
            update_fields,
        )
        self.tensorboard = SummaryWriter(self.log_directory)

        if checkpoint is None:
            seed_everything(config.seed)

        self.building_actor = ContinuousActor(
            BUILDING_OBSERVATION_DIM,
            BUILDING_CONTINUOUS_LOW,
            BUILDING_CONTINUOUS_HIGH,
        ).to(self.device)
        self.community_actor = ContinuousActor(
            COMMUNITY_OBSERVATION_DIM,
            COMMUNITY_CONTINUOUS_LOW,
            COMMUNITY_CONTINUOUS_HIGH,
        ).to(self.device)
        self.building_critic = CentralizedCritic(
            BUILDING_CRITIC_STATE_DIM,
            len(CITY_CONFIG["communities"]) * 2,
        ).to(self.device)
        self.community_critic = CentralizedCritic(
            COMMUNITY_CRITIC_STATE_DIM,
            len(CITY_CONFIG["communities"]),
        ).to(self.device)
        self.updater = PPOUpdater(
            building_actor=self.building_actor,
            community_actor=self.community_actor,
            building_critic=self.building_critic,
            community_critic=self.community_critic,
            config=config.ppo_config(),
            device=self.device,
        )
        self.training_progress = {
            "episode_count": 0,
            "update_count": 0,
        }
        if checkpoint is not None:
            load_training_state(
                checkpoint,
                building_actor=self.building_actor,
                community_actor=self.community_actor,
                building_critic=self.building_critic,
                community_critic=self.community_critic,
                updater=self.updater,
            )
            self.training_progress = checkpoint["training_progress"]
            self.window_rng.bit_generator.state = checkpoint["window_rng_state"]

    def _collect_batch(
        self,
        batch_number: int,
    ) -> tuple[RolloutBuffer, list[CollectResult]]:
        starts = self.dataset.sample_training_starts(
            self.config.batch_episodes,
            self.window_rng,
        )
        buffer = RolloutBuffer()
        collected_episodes = []
        starting_episode = self.training_progress["episode_count"]
        self.building_actor.eval()
        self.community_actor.eval()
        self.building_critic.eval()
        self.community_critic.eval()
        for offset, start_index in enumerate(starts, start=1):
            episode_number = starting_episode + offset
            episode_started = time.perf_counter()
            window = self.dataset.window(
                int(start_index),
                self.config.episode_hours + TRAINING_BOOTSTRAP_HOURS,
            )
            result = collect_episode(
                window,
                building_actor=self.building_actor,
                community_actor=self.community_actor,
                building_critic=self.building_critic,
                community_critic=self.community_critic,
                device=self.device,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
            )
            episode_elapsed = time.perf_counter() - episode_started
            buffer.add_episode(
                result.building_episode,
                result.community_episode,
            )
            collected_episodes.append(result)
            if episode_number % TRAINING_PROGRESS_EPISODE_INTERVAL == 0:
                self._print_episode_progress(
                    episode_number=episode_number,
                    batch_number=batch_number,
                    start_index=result.start_index,
                    elapsed_seconds=episode_elapsed,
                    metrics=result.metrics,
                )
        return buffer, collected_episodes

    def _print_episode_progress(
        self,
        *,
        episode_number: int,
        batch_number: int,
        start_index: int,
        elapsed_seconds: float,
        metrics: dict[str, float],
    ) -> None:
        total_updates = (
            self.config.total_episodes + self.config.batch_episodes - 1
        ) // self.config.batch_episodes
        progress_percent = 100.0 * episode_number / self.config.total_episodes
        end_index = start_index + self.config.episode_hours
        print(
            f"Episode {episode_number}/{self.config.total_episodes} "
            f"({progress_percent:.1f}%) | Batch {batch_number}/{total_updates} | "
            f"数据索引 {start_index}→{end_index}",
            flush=True,
        )
        print(
            f"总Cost {metrics['all_agent_total_cost']:.2f} | "
            f"建筑组 {metrics['building_total_cost']:.2f} | "
            f"社区组 {metrics['community_total_cost']:.2f} | "
            f"耗时 {elapsed_seconds:.1f}s",
            flush=True,
        )

    def train(self) -> None:
        batch_number = self.training_progress["update_count"]
        while self.training_progress["episode_count"] < self.config.total_episodes:
            batch_number += 1
            buffer, collected_episodes = self._collect_batch(batch_number)
            for offset, result in enumerate(collected_episodes, start=1):
                episode_number = self.training_progress["episode_count"] + offset
                row = {
                    "episode": episode_number,
                    "batch": batch_number,
                    "start_index": result.start_index,
                    "start_timestamp": result.start_timestamp,
                    "end_timestamp": result.end_timestamp,
                    **{name: result.metrics[name] for name in EPISODE_METRIC_FIELDS},
                }
                self.episode_csv.append(row)
                for agent_cost in result.agent_costs:
                    self.episode_agent_cost_csv.append(
                        {
                            "episode": episode_number,
                            **agent_cost,
                        }
                    )
                for name in (
                    "building_reward_total",
                    "community_reward_total",
                    "all_agent_total_cost",
                    "total_cost",
                    "grid_import_reference_power_kw",
                    "grid_import_component_reference_power_kw",
                    "grid_import_other_load_reference_power_kw",
                    "grid_import_cost",
                    "grid_import_cost_per_agent",
                    "shared_cost",
                    "shared_cost_per_agent",
                    "building_electricity_cost",
                    "building_comfort_cost",
                    "dhw_unmet_kwh_th",
                    "grid_import_kwh",
                    "voltage_minimum_pu",
                    "voltage_maximum_pu",
                    "voltage_violation_cost",
                    "voltage_safety_cost",
                    "voltage_safety_cost_per_agent",
                    "voltage_violation_intervals",
                    "building_battery_action_mean",
                    "building_battery_action_std",
                    "community_battery_action_mean",
                    "community_battery_action_std",
                ):
                    self.tensorboard.add_scalar(
                        f"episode/{name}",
                        result.metrics[name],
                        episode_number,
                    )

            self.building_actor.train()
            self.community_actor.train()
            self.building_critic.train()
            self.community_critic.train()
            update_metrics = self.updater.update(
                buffer.building_batch(),
                buffer.community_batch(),
            )
            self.training_progress = {
                "episode_count": (
                    self.training_progress["episode_count"] + self.config.batch_episodes
                ),
                "update_count": batch_number,
            }
            update_row = {
                "update": batch_number,
                "episode_count": self.training_progress["episode_count"],
                **{name: update_metrics[name] for name in update_metrics},
            }
            self.update_csv.append(update_row)
            for name, value in update_metrics.items():
                self.tensorboard.add_scalar(
                    f"update/{name}",
                    value,
                    batch_number,
                )
            self._save_batch_checkpoint()

        self.evaluate()
        self.episode_csv.close()
        self.episode_agent_cost_csv.close()
        self.update_csv.close()
        self.tensorboard.close()

    def _save_batch_checkpoint(self) -> None:
        checkpoint_path = (
            self.checkpoint_directory
            / f"episode_{self.training_progress['episode_count']:04d}.pt"
        )
        save_checkpoint(
            checkpoint_path,
            building_actor=self.building_actor,
            community_actor=self.community_actor,
            building_critic=self.building_critic,
            community_critic=self.community_critic,
            updater=self.updater,
            data_sha256=self.dataset.data_sha256,
            training_progress=self.training_progress,
            training_config=self.config.to_dict(),
            window_rng_state=self.window_rng.bit_generator.state,
        )
        shutil.copyfile(
            checkpoint_path,
            self.checkpoint_directory / "latest.pt",
        )

    def evaluate(self) -> dict[str, Any]:
        training_random_states = capture_random_states()
        seed_everything(self.config.evaluation_seed)
        self.building_actor.eval()
        self.community_actor.eval()
        evaluation_window = self.dataset.evaluation_window()
        env = create_environment(evaluation_window)
        building_ids = env.building_agent_ids
        community_ids = env.community_agent_ids
        initial_city_state = env.get_state()["city"]
        final_city_state = initial_city_state
        raw_rewards = []
        building_actions_history = []
        community_actions_history = []
        evaluation_agent_rows = []
        evaluation_city_rows = []
        with torch.no_grad():
            for step_index in range(1, EVALUATION_HOURS + 1):
                observations = env.get_observations_by_agent_id()
                building_observations = _observation_vector(
                    observations,
                    building_ids,
                    self.device,
                )
                building_actions = self.building_actor.deterministic_actions(
                    building_observations
                )
                building_actions_history.append(building_actions.cpu())
                env.step_building_agents(
                    _actions_by_agent_id(
                        building_ids,
                        building_actions,
                    )
                )
                community_observations = env.get_community_observations_by_agent_id()
                community_observations_tensor = _observation_vector(
                    {
                        **{
                            agent_id: observations[agent_id]
                            for agent_id in building_ids
                        },
                        **community_observations,
                    },
                    community_ids,
                    self.device,
                )
                community_actions = self.community_actor.deterministic_actions(
                    community_observations_tensor
                )
                community_actions_history.append(community_actions.cpu())
                result = env.step_community_agents(
                    _actions_by_agent_id(
                        community_ids,
                        community_actions,
                    )
                )
                raw_rewards.append(result["rewards"])
                final_city_state = result["state"]["city"]
                step_agent_rows, city_row = _evaluation_step_rows(
                    env,
                    run_id=self.run_directory.name,
                    checkpoint_episode=self.training_progress["episode_count"],
                    seed=self.config.evaluation_seed,
                    step_index=step_index,
                    interval_start=(
                        evaluation_window.external_data.timestamps[
                            step_index - 1
                        ].isoformat()
                    ),
                    interval_end=(
                        evaluation_window.external_data.timestamps[
                            step_index
                        ].isoformat()
                    ),
                    city_state=final_city_state,
                    rewards=result["rewards"],
                )
                evaluation_agent_rows.extend(step_agent_rows)
                evaluation_city_rows.append(city_row)
        restore_random_states(training_random_states)

        building_rewards = [
            detail["reward"]
            for reward in raw_rewards
            for community in reward["buildings"].values()
            for detail in community.values()
        ]
        community_rewards = [
            detail["reward"]
            for reward in raw_rewards
            for detail in reward["communities"].values()
        ]
        detailed_metrics = _system_and_continuous_metrics(
            raw_rewards,
            building_actions=torch.stack(building_actions_history),
            community_actions=torch.stack(community_actions_history),
            dt_hours=env.dt_hours,
        )
        evaluation_summary = self._build_evaluation_summary(
            evaluation_window=evaluation_window,
            dt_hours=env.dt_hours,
            initial_city_state=initial_city_state,
            final_city_state=final_city_state,
            evaluation_agent_rows=evaluation_agent_rows,
            evaluation_city_rows=evaluation_city_rows,
            detailed_metrics=detailed_metrics,
            building_reward_total=float(sum(building_rewards)),
            community_reward_total=float(sum(community_rewards)),
        )
        self._write_evaluation_artifacts(
            evaluation_summary,
            evaluation_agent_rows,
            evaluation_city_rows,
        )
        return evaluation_summary

    def _build_evaluation_summary(
        self,
        *,
        evaluation_window,
        dt_hours: float,
        initial_city_state: dict[str, Any],
        final_city_state: dict[str, Any],
        evaluation_agent_rows: list[dict[str, Any]],
        evaluation_city_rows: list[dict[str, Any]],
        detailed_metrics: dict[str, float],
        building_reward_total: float,
        community_reward_total: float,
    ) -> dict[str, Any]:
        peak_row = max(
            evaluation_city_rows,
            key=lambda row: float(row["grid_import_power_kw"]),
        )

        building_cost_fields = {
            field: detailed_metrics[f"building_{field}"]
            for field in COST_FIELDS
            if f"building_{field}" in detailed_metrics
        }
        community_cost_fields = {
            field: detailed_metrics[f"community_{field}"]
            for field in COST_FIELDS
            if f"community_{field}" in detailed_metrics
        }
        total_cost_fields = {
            field: building_cost_fields.get(field, 0.0)
            + community_cost_fields.get(field, 0.0)
            for field in COST_FIELDS
        }

        comfort_by_building = {}
        for agent_id in self._evaluation_agent_ids(evaluation_agent_rows, "building"):
            rows = [row for row in evaluation_agent_rows if row["agent_id"] == agent_id]
            max_deviation = max(
                max(
                    float(row["comfort_below_deg_c"]),
                    float(row["comfort_above_deg_c"]),
                )
                for row in rows
            )
            comfort_by_building[agent_id] = {
                "community": rows[0]["community"],
                "building": rows[0]["building"],
                "below_exceedance_hours": (
                    sum(int(row["comfort_below_flag"]) for row in rows) * dt_hours
                ),
                "above_exceedance_hours": (
                    sum(int(row["comfort_above_flag"]) for row in rows) * dt_hours
                ),
                "below_deviation_deg_c_hours": (
                    _sum_numeric(rows, "comfort_below_deg_c") * dt_hours
                ),
                "above_deviation_deg_c_hours": (
                    _sum_numeric(rows, "comfort_above_deg_c") * dt_hours
                ),
                "max_deviation_deg_c": max_deviation,
            }

        dhw_by_building = {}
        for agent_id in self._evaluation_agent_ids(evaluation_agent_rows, "building"):
            rows = [row for row in evaluation_agent_rows if row["agent_id"] == agent_id]
            dhw_by_building[agent_id] = {
                "community": rows[0]["community"],
                "building": rows[0]["building"],
                **{
                    field: _sum_numeric(rows, field)
                    for field in (
                        "dhw_demand_kwh_th",
                        "dhw_local_supply_kwh_th",
                        "dhw_community_supply_kwh_th",
                        "dhw_total_supply_kwh_th",
                        "dhw_unmet_kwh_th",
                    )
                },
            }

        dhw_by_community = {}
        for agent_id in self._evaluation_agent_ids(
            evaluation_agent_rows,
            "community",
        ):
            rows = [row for row in evaluation_agent_rows if row["agent_id"] == agent_id]
            dhw_by_community[agent_id] = {
                "community": rows[0]["community"],
                **{
                    field: _sum_numeric(rows, field)
                    for field in (
                        "dhw_demand_kwh_th",
                        "dhw_local_supply_kwh_th",
                        "dhw_community_supply_kwh_th",
                        "dhw_total_supply_kwh_th",
                        "dhw_unmet_kwh_th",
                    )
                },
            }

        building_pv_by_agent = {
            agent_id: _sum_numeric(
                [row for row in evaluation_agent_rows if row["agent_id"] == agent_id],
                "pv_generation_kwh",
            )
            for agent_id in self._evaluation_agent_ids(
                evaluation_agent_rows,
                "building",
            )
        }
        community_pv_by_agent = {
            agent_id: _sum_numeric(
                [row for row in evaluation_agent_rows if row["agent_id"] == agent_id],
                "pv_generation_kwh",
            )
            for agent_id in self._evaluation_agent_ids(
                evaluation_agent_rows,
                "community",
            )
        }

        batteries = {}
        thermal_storages = {}
        for agent_id in dict.fromkeys(row["agent_id"] for row in evaluation_agent_rows):
            rows = [row for row in evaluation_agent_rows if row["agent_id"] == agent_id]
            first = rows[0]
            initial_components = self._evaluation_agent_components(
                initial_city_state,
                first,
            )
            final_components = self._evaluation_agent_components(
                final_city_state,
                first,
            )
            initial_battery = initial_components.get("battery", {})
            final_battery = final_components.get("battery", {})
            initial_tank = initial_components.get("thermal_storage", {})
            final_tank = final_components.get("thermal_storage", {})
            soc_values = [
                float(row["battery_soc_fraction"])
                for row in rows
                if row["battery_soc_fraction"] is not None
            ]
            if soc_values:
                batteries[agent_id] = {
                    "scope": first["scope"],
                    "community": first["community"],
                    "building": first["building"],
                    "soc_min": min(soc_values),
                    "soc_max": max(soc_values),
                    "soc_mean": float(np.mean(soc_values)),
                    "initial_energy_kwh": float(initial_battery["energy_kwh"]),
                    "final_energy_kwh": float(final_battery["energy_kwh"]),
                    "energy_change_kwh": (
                        float(final_battery["energy_kwh"])
                        - float(initial_battery["energy_kwh"])
                    ),
                }

            tank_ratios = [
                float(row["tank_energy_ratio"])
                for row in rows
                if row["tank_energy_ratio"] is not None
            ]
            if tank_ratios:
                thermal_storages[agent_id] = {
                    "scope": first["scope"],
                    "community": first["community"],
                    "building": first["building"],
                    "energy_ratio_min": min(tank_ratios),
                    "energy_ratio_max": max(tank_ratios),
                    "energy_ratio_mean": float(np.mean(tank_ratios)),
                    "initial_energy_kwh_th": float(initial_tank["energy_kwh_th"]),
                    "final_energy_kwh_th": float(final_tank["energy_kwh_th"]),
                    "energy_change_kwh_th": (
                        float(final_tank["energy_kwh_th"])
                        - float(initial_tank["energy_kwh_th"])
                    ),
                    "initial_temperature_deg_c": float(
                        initial_tank["temperature_deg_c"]
                    ),
                    "final_temperature_deg_c": float(final_tank["temperature_deg_c"]),
                    "temperature_change_deg_c": (
                        float(final_tank["temperature_deg_c"])
                        - float(initial_tank["temperature_deg_c"])
                    ),
                }

        grid_summary = {
            "grid_import_energy_kwh": _sum_numeric(
                evaluation_city_rows,
                "grid_import_energy_kwh",
            ),
            "grid_import_peak_power_kw": float(peak_row["grid_import_power_kw"]),
            "grid_import_peak_step": int(peak_row["step_index"]),
            "grid_import_peak_timestamp": peak_row["interval_end"],
            "grid_import_reference_power_kw": float(
                peak_row["grid_import_reference_power_kw"]
            ),
            "grid_import_component_reference_power_kw": float(
                peak_row["grid_import_component_reference_power_kw"]
            ),
            "grid_import_other_load_reference_power_kw": float(
                peak_row["grid_import_other_load_reference_power_kw"]
            ),
            "grid_export_energy_kwh": _sum_numeric(
                evaluation_city_rows,
                "grid_export_power_kw",
            )
            * dt_hours,
            "curtailed_energy_kwh": _sum_numeric(
                evaluation_city_rows,
                "curtailed_energy_kwh",
            ),
        }
        voltage_safety_summary = {
            "minimum_voltage_pu": detailed_metrics["voltage_minimum_pu"],
            "maximum_voltage_pu": detailed_metrics["voltage_maximum_pu"],
            "voltage_violation_cost": detailed_metrics[
                "voltage_violation_cost"
            ],
            "voltage_safety_cost": detailed_metrics["voltage_safety_cost"],
            "voltage_safety_cost_per_agent": detailed_metrics[
                "voltage_safety_cost_per_agent"
            ],
            "low_voltage_phase_observations": detailed_metrics[
                "low_voltage_phase_observations"
            ],
            "high_voltage_phase_observations": detailed_metrics[
                "high_voltage_phase_observations"
            ],
            "voltage_violation_intervals": detailed_metrics[
                "voltage_violation_intervals"
            ],
        }

        building_pv_total = sum(building_pv_by_agent.values())
        community_pv_total = sum(community_pv_by_agent.values())
        dataset_timestamps = self.dataset.external_data.timestamps
        episode_count = self.training_progress["episode_count"]
        return {
            "run": self.run_directory.name,
            "run_id": self.run_directory.name,
            "episode_count": episode_count,
            "checkpoint_episode": episode_count,
            "evaluation_seed": self.config.evaluation_seed,
            "evaluation_start_index": self.dataset.evaluation_start_index,
            "evaluation_hours": EVALUATION_HOURS,
            "evaluation_steps": EVALUATION_HOURS,
            "dt_hours": dt_hours,
            "deterministic": True,
            "dataset_start_timestamp": dataset_timestamps[0].isoformat(),
            "dataset_end_timestamp": dataset_timestamps[-1].isoformat(),
            "evaluation_start_timestamp": (
                evaluation_window.external_data.timestamps[0].isoformat()
            ),
            "evaluation_end_timestamp": (
                evaluation_window.external_data.timestamps[-1].isoformat()
            ),
            "dataset_sha256": self.dataset.data_sha256,
            "building_reward_total": building_reward_total,
            "community_reward_total": community_reward_total,
            **detailed_metrics,
            "grid_import_energy_kwh": grid_summary["grid_import_energy_kwh"],
            "grid_import_peak_power_kw": grid_summary["grid_import_peak_power_kw"],
            "grid_import_peak_step": grid_summary["grid_import_peak_step"],
            "grid_import_reference_power_kw": grid_summary[
                "grid_import_reference_power_kw"
            ],
            "grid_import_reference_components": REWARD_PARAMETERS[
                "grid_import_reference_components"
            ],
            "curtailed_energy_kwh": grid_summary["curtailed_energy_kwh"],
            "costs": {
                "all_agent_total_cost": detailed_metrics["all_agent_total_cost"],
                "total_cost": detailed_metrics["total_cost"],
                "building_total_cost": detailed_metrics["building_total_cost"],
                "community_total_cost": detailed_metrics["community_total_cost"],
                "grid_import_cost": detailed_metrics["grid_import_cost"],
                "grid_import_cost_per_agent": detailed_metrics[
                    "grid_import_cost_per_agent"
                ],
                "voltage_safety_cost": detailed_metrics["voltage_safety_cost"],
                "voltage_safety_cost_per_agent": detailed_metrics[
                    "voltage_safety_cost_per_agent"
                ],
                "shared_cost": detailed_metrics["shared_cost"],
                "shared_cost_per_agent": detailed_metrics[
                    "shared_cost_per_agent"
                ],
                "building": building_cost_fields,
                "community": community_cost_fields,
                "total_by_component": total_cost_fields,
            },
            "grid": grid_summary,
            "voltage_safety": voltage_safety_summary,
            "comfort": {
                "by_building": comfort_by_building,
            },
            "dhw": {
                "by_building": dhw_by_building,
                "by_community": dhw_by_community,
            },
            "pv": {
                "building_by_agent_kwh": building_pv_by_agent,
                "community_public_by_agent_kwh": community_pv_by_agent,
                "building_total_kwh": building_pv_total,
                "community_total_kwh": community_pv_total,
                "system_total_kwh": building_pv_total + community_pv_total,
            },
            "storage": {
                "batteries": batteries,
                "thermal_storages": thermal_storages,
            },
        }

    @staticmethod
    def _evaluation_agent_ids(
        rows: list[dict[str, Any]],
        scope: str,
    ) -> list[str]:
        return list(
            dict.fromkeys(row["agent_id"] for row in rows if row["scope"] == scope)
        )

    @staticmethod
    def _evaluation_agent_components(
        city_state: dict[str, Any],
        row: dict[str, Any],
    ) -> dict[str, Any]:
        community = city_state["communities"][row["community"]]
        if row["scope"] == "building":
            return community["buildings"][row["building"]]["components"]
        return community["components"]

    def _write_evaluation_artifacts(
        self,
        evaluation_summary: dict[str, Any],
        evaluation_agent_rows: list[dict[str, Any]],
        evaluation_city_rows: list[dict[str, Any]],
    ) -> None:
        evaluation_directory = self.run_directory / "evaluation"
        _write_csv_rows(
            evaluation_directory / "evaluation_agents.csv",
            EVALUATION_AGENT_FIELDS,
            evaluation_agent_rows,
        )
        _write_csv_rows(
            evaluation_directory / "evaluation_city.csv",
            EVALUATION_CITY_FIELDS,
            evaluation_city_rows,
        )
        summary_text = json.dumps(
            evaluation_summary,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        (evaluation_directory / "evaluation_summary.json").write_text(
            summary_text,
            encoding="utf-8",
        )

        global_evaluation_directory = Path(self.config.output_root) / "evaluation"
        global_evaluation_directory.mkdir(parents=True, exist_ok=True)
        (global_evaluation_directory / f"{self.run_directory.name}.json").write_text(
            summary_text,
            encoding="utf-8",
        )
