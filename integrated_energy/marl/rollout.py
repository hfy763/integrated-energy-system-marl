"""Environment adapters, state assembly, and two-stage episode collection."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..config.parameters import CITY_CONFIG
from ..core.environment import IntegratedEnergyEnv
from ..core.observations import (
    VOLTAGE_OBSERVATION_DIM,
    normalize_building_net_power,
    normalize_local_dhw_supply,
)
from ..hierarchy.city import City
from .buffer import PhaseEpisode, build_phase_episode
from .data import MAPPODataWindow
from .models import ContinuousActor, CentralizedCritic

BUILDING_CRITIC_STATE_DIM = 47 + VOLTAGE_OBSERVATION_DIM
COMMUNITY_CRITIC_STATE_DIM = 59 + VOLTAGE_OBSERVATION_DIM

EPISODE_METRIC_FIELDS = (
    "building_reward_total",
    "building_reward_average_per_hour",
    "building_reward_average_per_agent_hour",
    "community_reward_total",
    "community_reward_average_per_hour",
    "community_reward_average_per_agent_hour",
    "all_agent_total_cost",
    "total_cost",
    "building_total_cost",
    "community_total_cost",
    "grid_import_reference_power_kw",
    "grid_import_component_reference_power_kw",
    "grid_import_other_load_reference_power_kw",
    "grid_import_cost",
    "grid_import_cost_per_agent",
    "shared_cost",
    "shared_cost_per_agent",
    "building_grid_import_cost",
    "building_shared_cost",
    "building_electricity_cost",
    "building_dhw_unmet_cost",
    "building_dhw_excess_cost",
    "building_comfort_cost",
    "community_grid_import_cost",
    "community_shared_cost",
    "community_electricity_cost",
    "community_dhw_unmet_cost",
    "community_dhw_excess_cost",
    "comfort_below_degree_hours",
    "comfort_above_degree_hours",
    "voltage_minimum_pu",
    "voltage_maximum_pu",
    "voltage_violation_cost",
    "voltage_safety_cost",
    "voltage_safety_cost_per_agent",
    "low_voltage_phase_observations",
    "high_voltage_phase_observations",
    "voltage_violation_intervals",
    "building_voltage_safety_cost",
    "community_voltage_safety_cost",
    "dhw_demand_kwh_th",
    "dhw_supplied_kwh_th",
    "dhw_unmet_kwh_th",
    "dhw_excess_kwh_th",
    "grid_import_kwh",
    "building_battery_action_mean",
    "building_battery_action_std",
    "community_battery_action_mean",
    "community_battery_action_std",
    "building_hvac_action_mean",
    "building_hvac_action_std",
    "building_tank_charge_action_mean",
    "building_tank_charge_action_std",
    "building_tank_discharge_action_mean",
    "building_tank_discharge_action_std",
    "community_tank_charge_action_mean",
    "community_tank_charge_action_std",
    "community_allocation_1_action_mean",
    "community_allocation_1_action_std",
    "community_allocation_2_action_mean",
    "community_allocation_2_action_std",
)

EPISODE_AGENT_COST_FIELDS = (
    "agent_id",
    "scope",
    "community",
    "building",
    "total_cost",
    "electricity_cost",
    "grid_import_cost",
    "shared_cost",
    "dhw_unmet_cost",
    "dhw_excess_cost",
    "comfort_cost",
    "voltage_safety_cost",
    "reward",
)


@dataclass(frozen=True)
class CollectResult:
    building_episode: PhaseEpisode
    community_episode: PhaseEpisode
    metrics: dict[str, float]
    agent_costs: tuple[dict[str, Any], ...]
    start_index: int
    start_timestamp: str
    end_timestamp: str


def _observation_vector(
    observations: dict[str, tuple[float, ...]],
    agent_ids: tuple[str, ...],
    device: torch.device,
) -> torch.Tensor:
    return torch.tensor(
        [observations[agent_id] for agent_id in agent_ids],
        dtype=torch.float32,
        device=device,
    )


def building_critic_state(
    env: IntegratedEnergyEnv,
    device: torch.device,
) -> torch.Tensor:
    observations = env.get_observations_by_agent_id()
    values: list[float] = []
    for agent_id in env.building_agent_ids:
        observation = observations[agent_id]
        values.extend(
            (
                observation[0],
                observation[4],
                observation[5],
                observation[2],
                observation[3],
                observation[6],
            )
        )
    for agent_id in env.community_agent_ids:
        observation = observations[agent_id]
        values.extend(
            (
                observation[1],
                observation[4],
                observation[0],
            )
        )
    shared_observation = observations[env.building_agent_ids[0]]
    values.extend((shared_observation[1], shared_observation[7]))
    values.extend(env.get_voltage_observation())
    return torch.tensor(values, dtype=torch.float32, device=device)


def community_critic_state(
    env: IntegratedEnergyEnv,
    device: torch.device,
) -> torch.Tensor:
    observations = env.get_observations_by_agent_id()
    state = env.get_state()["city"]
    values: list[float] = []
    for agent_id in env.building_agent_ids:
        observation = observations[agent_id]
        info = env.agent_info[agent_id]
        building_state = state["communities"][info["community_name"]]["buildings"][
            info["building_name"]
        ]
        values.extend(
            (
                observation[0],
                observation[4],
                observation[5],
                normalize_building_net_power(building_state["net_power_kw"]),
                observation[2],
                observation[3],
                observation[6],
                normalize_local_dhw_supply(
                    building_state["local_dhw_supplied_kwh_th"],
                    env.dt_hours,
                ),
            )
        )
    for agent_id in env.community_agent_ids:
        observation = observations[agent_id]
        values.extend(
            (
                observation[1],
                observation[4],
                observation[0],
            )
        )
    shared_observation = observations[env.building_agent_ids[0]]
    values.extend((shared_observation[1], shared_observation[7]))
    values.extend(env.get_voltage_observation())
    return torch.tensor(values, dtype=torch.float32, device=device)


def initial_environment_state(
    env: IntegratedEnergyEnv,
    window: MAPPODataWindow,
) -> dict:
    initial_state: dict[str, dict] = {}
    for community_name, community in env.city.communities.items():
        building_states = {}
        for building_name, building in community.buildings.items():
            battery = building.components["battery"].parameters
            tank = building.components["thermal_storage"].parameters
            building_states[building_name] = {
                "indoor_temperature": window.indoor_temperature[building_name],
                "components": {
                    "battery": {
                        "soc": float(
                            np.random.uniform(
                                battery["soc_min"],
                                battery["soc_max"],
                            )
                        )
                    },
                    "thermal_storage": {
                        "temperature": float(
                            np.random.uniform(
                                tank["minimum_temperature"],
                                tank["maximum_temperature"],
                            )
                        )
                    },
                },
            }
        public_battery = community.components["battery"].parameters
        public_tank = community.components["thermal_storage"].parameters
        initial_state[community_name] = {
            "buildings": building_states,
            "components": {
                "battery": {
                    "soc": float(
                        np.random.uniform(
                            public_battery["soc_min"],
                            public_battery["soc_max"],
                        )
                    )
                },
                "thermal_storage": {
                    "temperature": float(
                        np.random.uniform(
                            public_tank["minimum_temperature"],
                            public_tank["maximum_temperature"],
                        )
                    )
                },
            },
        }
    return initial_state


def create_environment(
    window: MAPPODataWindow,
) -> IntegratedEnergyEnv:
    env = IntegratedEnergyEnv(
        City(deepcopy(CITY_CONFIG)),
        dt_hours=1.0,
        external_data=window.external_data,
        episode_hours=window.external_data.length - 1,
    )
    env.reset(initial_environment_state(env, window))
    env.prepare_step()
    return env


def _actions_by_agent_id(
    agent_ids: tuple[str, ...],
    actions: torch.Tensor,
) -> dict[str, tuple[float, ...]]:
    return {
        agent_id: tuple(float(value) for value in actions[index].tolist())
        for index, agent_id in enumerate(agent_ids)
    }


def _episode_metric(
    rewards: list[dict],
    *,
    agent_type: str,
) -> dict[str, float]:
    key = "buildings" if agent_type == "building" else "communities"
    step_totals = []
    for reward in rewards:
        if agent_type == "building":
            step_totals.append(
                sum(
                    detail["reward"]
                    for community in reward[key].values()
                    for detail in community.values()
                )
            )
        else:
            step_totals.append(sum(detail["reward"] for detail in reward[key].values()))
    return {
        "reward_total": float(sum(step_totals)),
        "reward_average_per_hour": float(np.mean(step_totals)),
        "reward_average_per_agent_hour": float(
            np.mean(step_totals)
            / (
                len(reward[key])
                if agent_type == "community"
                else sum(len(buildings) for buildings in reward[key].values())
            )
        ),
    }


def _system_and_continuous_metrics(
    rewards: list[dict],
    *,
    building_actions: torch.Tensor,
    community_actions: torch.Tensor,
    dt_hours: float,
) -> dict[str, float]:
    building_details = [
        detail
        for reward in rewards
        for community in reward["buildings"].values()
        for detail in community.values()
    ]
    community_details = [
        detail for reward in rewards for detail in reward["communities"].values()
    ]
    building_action_mean = building_actions.mean(dim=(0, 1))
    building_action_std = building_actions.std(
        dim=(0, 1),
        unbiased=False,
    )
    community_action_mean = community_actions.mean(dim=(0, 1))
    community_action_std = community_actions.std(
        dim=(0, 1),
        unbiased=False,
    )
    voltage_safety_cost_total = float(
        sum(reward["city"]["voltage_safety_cost"] for reward in rewards)
    )
    grid_import_cost_total = float(
        sum(reward["city"]["grid_import_cost"] for reward in rewards)
    )
    shared_cost_total = float(
        sum(reward["city"]["shared_cost_total"] for reward in rewards)
    )
    all_agent_total_cost = float(
        sum(reward["total"]["all_agent_total_cost"] for reward in rewards)
    )
    agent_hours = len(building_details) + len(community_details)
    return {
        "all_agent_total_cost": all_agent_total_cost,
        "total_cost": all_agent_total_cost,
        "building_total_cost": float(
            sum(detail["total_cost"] for detail in building_details)
        ),
        "community_total_cost": float(
            sum(detail["total_cost"] for detail in community_details)
        ),
        "grid_import_reference_power_kw": float(
            sum(reward["city"]["grid_import_reference_power_kw"] for reward in rewards)
            / len(rewards)
        ),
        "grid_import_component_reference_power_kw": float(
            sum(reward["city"]["component_reference_power_kw"] for reward in rewards)
            / len(rewards)
        ),
        "grid_import_other_load_reference_power_kw": float(
            sum(
                reward["city"]["other_load_reference_power_kw"]
                for reward in rewards
            )
            / len(rewards)
        ),
        "grid_import_cost": grid_import_cost_total,
        "grid_import_cost_per_agent": grid_import_cost_total / agent_hours,
        "shared_cost": shared_cost_total,
        "shared_cost_per_agent": shared_cost_total / agent_hours,
        "building_grid_import_cost": float(
            sum(detail["grid_import_cost"] for detail in building_details)
        ),
        "building_shared_cost": float(
            sum(detail["shared_cost"] for detail in building_details)
        ),
        "building_electricity_cost": float(
            sum(detail["electricity_cost"] for detail in building_details)
        ),
        "building_dhw_unmet_cost": float(
            sum(detail["dhw_unmet_cost"] for detail in building_details)
        ),
        "building_dhw_excess_cost": float(
            sum(detail["dhw_excess_cost"] for detail in building_details)
        ),
        "building_comfort_cost": float(
            sum(detail["comfort_cost"] for detail in building_details)
        ),
        "community_electricity_cost": float(
            sum(detail["electricity_cost"] for detail in community_details)
        ),
        "community_dhw_unmet_cost": float(
            sum(detail["dhw_unmet_cost"] for detail in community_details)
        ),
        "community_dhw_excess_cost": float(
            sum(detail["dhw_excess_cost"] for detail in community_details)
        ),
        "community_grid_import_cost": float(
            sum(detail["grid_import_cost"] for detail in community_details)
        ),
        "community_shared_cost": float(
            sum(detail["shared_cost"] for detail in community_details)
        ),
        "comfort_below_degree_hours": float(
            sum(
                detail["raw"]["comfort_below_deg_c"] * dt_hours
                for detail in building_details
            )
        ),
        "comfort_above_degree_hours": float(
            sum(
                detail["raw"]["comfort_above_deg_c"] * dt_hours
                for detail in building_details
            )
        ),
        "voltage_minimum_pu": float(
            min(reward["city"]["minimum_voltage_pu"] for reward in rewards)
        ),
        "voltage_maximum_pu": float(
            max(reward["city"]["maximum_voltage_pu"] for reward in rewards)
        ),
        "voltage_violation_cost": float(
            sum(reward["city"]["voltage_violation_cost"] for reward in rewards)
        ),
        "voltage_safety_cost": voltage_safety_cost_total,
        "voltage_safety_cost_per_agent": (
            voltage_safety_cost_total / agent_hours
        ),
        "low_voltage_phase_observations": float(
            sum(reward["city"]["low_voltage_phase_count"] for reward in rewards)
        ),
        "high_voltage_phase_observations": float(
            sum(reward["city"]["high_voltage_phase_count"] for reward in rewards)
        ),
        "voltage_violation_intervals": float(
            sum(reward["city"]["voltage_violation"] for reward in rewards)
        ),
        "building_voltage_safety_cost": float(
            sum(detail["voltage_safety_cost"] for detail in building_details)
        ),
        "community_voltage_safety_cost": float(
            sum(detail["voltage_safety_cost"] for detail in community_details)
        ),
        "dhw_demand_kwh_th": float(
            sum(detail["raw"]["demand_kwh_th"] for detail in building_details)
        ),
        "dhw_supplied_kwh_th": float(
            sum(detail["raw"]["supplied_kwh_th"] for detail in building_details)
        ),
        "dhw_unmet_kwh_th": float(
            sum(detail["raw"]["unmet_kwh_th"] for detail in building_details)
        ),
        "dhw_excess_kwh_th": float(
            sum(detail["raw"]["excess_kwh_th"] for detail in building_details)
        ),
        "grid_import_kwh": float(
            sum(reward["city"]["grid_import_power_kw"] * dt_hours for reward in rewards)
        ),
        "building_battery_action_mean": float(building_action_mean[1]),
        "building_battery_action_std": float(building_action_std[1]),
        "community_battery_action_mean": float(community_action_mean[0]),
        "community_battery_action_std": float(community_action_std[0]),
        "building_hvac_action_mean": float(building_action_mean[0]),
        "building_hvac_action_std": float(building_action_std[0]),
        "building_tank_charge_action_mean": float(building_action_mean[2]),
        "building_tank_charge_action_std": float(building_action_std[2]),
        "building_tank_discharge_action_mean": float(building_action_mean[3]),
        "building_tank_discharge_action_std": float(building_action_std[3]),
        "community_tank_charge_action_mean": float(community_action_mean[1]),
        "community_tank_charge_action_std": float(community_action_std[1]),
        "community_allocation_1_action_mean": float(community_action_mean[2]),
        "community_allocation_1_action_std": float(community_action_std[2]),
        "community_allocation_2_action_mean": float(community_action_mean[3]),
        "community_allocation_2_action_std": float(community_action_std[3]),
    }


def _episode_agent_costs(
    env: IntegratedEnergyEnv,
    rewards: list[dict],
) -> tuple[dict[str, Any], ...]:
    totals: dict[str, dict[str, Any]] = {}
    for agent_id in env.agent_ids:
        info = env.agent_info[agent_id]
        totals[agent_id] = {
            "agent_id": agent_id,
            "scope": info["agent_type"],
            "community": info["community_name"],
            "building": info.get("building_name", ""),
            "total_cost": 0.0,
            "electricity_cost": 0.0,
            "grid_import_cost": 0.0,
            "shared_cost": 0.0,
            "dhw_unmet_cost": 0.0,
            "dhw_excess_cost": 0.0,
            "comfort_cost": 0.0 if info["agent_type"] == "building" else None,
            "voltage_safety_cost": 0.0,
            "reward": 0.0,
        }

    for reward in rewards:
        for community_name, buildings in reward["buildings"].items():
            for building_name, detail in buildings.items():
                agent_id = f"building:{community_name}:{building_name}"
                _accumulate_agent_cost(totals[agent_id], detail)
        for community_name, detail in reward["communities"].items():
            _accumulate_agent_cost(totals[f"community:{community_name}"], detail)

    return tuple(totals[agent_id] for agent_id in env.agent_ids)


def _accumulate_agent_cost(
    totals: dict[str, Any],
    detail: dict[str, Any],
) -> None:
    totals["total_cost"] += float(detail["total_cost"])
    totals["reward"] += float(detail["reward"])
    for field in (
        "electricity_cost",
        "grid_import_cost",
        "shared_cost",
        "dhw_unmet_cost",
        "dhw_excess_cost",
        "comfort_cost",
        "voltage_safety_cost",
    ):
        if field in detail:
            totals[field] += float(detail[field])


def collect_episode(
    window: MAPPODataWindow,
    *,
    building_actor: ContinuousActor,
    community_actor: ContinuousActor,
    building_critic: CentralizedCritic,
    community_critic: CentralizedCritic,
    device: torch.device,
    gamma: float,
    gae_lambda: float,
) -> CollectResult:
    env = create_environment(window)
    building_ids = env.building_agent_ids
    community_ids = env.community_agent_ids

    building_observations = []
    building_states = []
    building_continuous = []
    building_raw = []
    building_log_probs = []
    building_values = []
    building_rewards = []

    community_observations = []
    community_states = []
    community_continuous = []
    community_raw = []
    community_log_probs = []
    community_values = []
    community_rewards = []

    raw_rewards = []
    with torch.no_grad():
        for _ in range(window.external_data.length - 1):
            observations = env.get_observations_by_agent_id()
            building_observation = _observation_vector(
                observations,
                building_ids,
                device,
            )
            global_building_state = building_critic_state(env, device)
            building_action = building_actor.sample_actions(building_observation)
            building_value = building_critic(global_building_state)

            building_observations.append(building_observation.cpu())
            building_states.append(global_building_state.cpu())
            building_continuous.append(building_action.continuous_actions.cpu())
            building_raw.append(building_action.raw_continuous.cpu())
            building_log_probs.append(building_action.log_prob.cpu())
            building_values.append(building_value.cpu())

            env.step_building_agents(
                _actions_by_agent_id(
                    building_ids,
                    building_action.continuous_actions,
                )
            )

            community_observations_at_decision = (
                env.get_community_observations_by_agent_id()
            )
            community_observation = _observation_vector(
                {
                    **{agent_id: observations[agent_id] for agent_id in building_ids},
                    **community_observations_at_decision,
                },
                community_ids,
                device,
            )
            global_community_state = community_critic_state(env, device)
            community_action = community_actor.sample_actions(community_observation)
            community_value = community_critic(global_community_state)

            community_observations.append(community_observation.cpu())
            community_states.append(global_community_state.cpu())
            community_continuous.append(community_action.continuous_actions.cpu())
            community_raw.append(community_action.raw_continuous.cpu())
            community_log_probs.append(community_action.log_prob.cpu())
            community_values.append(community_value.cpu())

            step_result = env.step_community_agents(
                _actions_by_agent_id(
                    community_ids,
                    community_action.continuous_actions,
                )
            )
            reward = step_result["rewards"]
            rewards_by_agent = env.get_rewards_by_agent_id(reward)
            building_rewards.append(
                torch.tensor([rewards_by_agent[agent_id] for agent_id in building_ids])
            )
            community_rewards.append(
                torch.tensor([rewards_by_agent[agent_id] for agent_id in community_ids])
            )
            raw_rewards.append(reward)

        next_observations = env.get_observations_by_agent_id()
        next_building_observation = _observation_vector(
            next_observations,
            building_ids,
            device,
        )
        next_building_state = building_critic_state(env, device)
        building_bootstrap_values = building_critic(next_building_state).cpu()
        bootstrap_building_action = building_actor.sample_actions(
            next_building_observation
        )
        env.step_building_agents(
            _actions_by_agent_id(
                building_ids,
                bootstrap_building_action.continuous_actions,
            )
        )
        community_bootstrap_values = community_critic(
            community_critic_state(env, device)
        ).cpu()

    building_observations_tensor = torch.stack(building_observations)
    building_states_tensor = torch.stack(building_states)
    building_continuous_tensor = torch.stack(building_continuous)
    building_raw_tensor = torch.stack(building_raw)
    community_observations_tensor = torch.stack(community_observations)
    community_states_tensor = torch.stack(community_states)
    community_continuous_tensor = torch.stack(community_continuous)
    community_raw_tensor = torch.stack(community_raw)

    building_episode = build_phase_episode(
        observations=building_observations_tensor,
        global_states=building_states_tensor,
        continuous_actions=building_continuous_tensor,
        raw_continuous_actions=building_raw_tensor,
        old_log_probs=torch.stack(building_log_probs),
        old_values=torch.stack(building_values),
        rewards=torch.stack(building_rewards),
        bootstrap_values=building_bootstrap_values,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    community_episode = build_phase_episode(
        observations=community_observations_tensor,
        global_states=community_states_tensor,
        continuous_actions=community_continuous_tensor,
        raw_continuous_actions=community_raw_tensor,
        old_log_probs=torch.stack(community_log_probs),
        old_values=torch.stack(community_values),
        rewards=torch.stack(community_rewards),
        bootstrap_values=community_bootstrap_values,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    building_metrics = _episode_metric(
        raw_rewards,
        agent_type="building",
    )
    community_metrics = _episode_metric(
        raw_rewards,
        agent_type="community",
    )
    metrics = {
        **{f"building_{name}": value for name, value in building_metrics.items()},
        **{f"community_{name}": value for name, value in community_metrics.items()},
        **_system_and_continuous_metrics(
            raw_rewards,
            building_actions=building_continuous_tensor,
            community_actions=community_continuous_tensor,
            dt_hours=env.dt_hours,
        ),
    }
    return CollectResult(
        building_episode=building_episode,
        community_episode=community_episode,
        metrics=metrics,
        agent_costs=_episode_agent_costs(env, raw_rewards),
        start_index=window.start_index,
        start_timestamp=window.external_data.timestamps[0].isoformat(),
        end_timestamp=window.external_data.timestamps[-1].isoformat(),
    )
