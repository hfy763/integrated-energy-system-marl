from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Mapping, Sequence

from ..components import PVInput
from ..hierarchy.building import BuildingInputs
from ..hierarchy.city import City
from ..hierarchy.community import CommunityInputs
from .action_spaces import (
    decode_building_action,
    decode_community_action,
)
from .observations import (
    BUILDING_OBSERVATION_DIM,
    COMMUNITY_OBSERVATION_DIM_BY_TYPE,
    building_observation,
    community_observation,
    voltage_observation,
)
from .rewards import calculate_rewards
from .time_series import ExternalTimeSeries


@dataclass(frozen=True)
class ObservationSpaceDescription:
    dimension: int


@dataclass(frozen=True)
class ActionDimensionDescription:
    name: str
    kind: Literal["continuous", "discrete"]
    lower_bound: float | None = None
    upper_bound: float | None = None
    discrete_values: tuple[float, ...] = ()


@dataclass(frozen=True)
class ActionSpaceDescription:
    dimensions: tuple[ActionDimensionDescription, ...]

    @property
    def dimension(self) -> int:
        return len(self.dimensions)


class IntegratedEnergyEnv:
    """Synchronous fixed-step physical container, deliberately independent of Gym and agents."""

    def __init__(
        self,
        city: City,
        dt_hours: float,
        external_data: ExternalTimeSeries,
        episode_hours: int | None = None,
    ) -> None:
        self.city, self.dt_hours, self.step_count = city, dt_hours, 0
        self.external_data = external_data
        self.episode_hours = (
            external_data.length - 1 if episode_hours is None else episode_hours
        )
        self.pending_step_inputs = None
        self.pending_building_commands = None
        self.last_rewards = None
        self.last_building_actions: dict[str, tuple[float, ...]] | None = None
        self.last_community_actions: dict[str, tuple[float, ...]] | None = None
        self.current_power_flow_state: dict | None = None
        self.current_voltage_observation: tuple[float, ...] | None = None
        self.agent_ids: list[str] = []
        self.agent_info: dict[str, dict[str, str]] = {}
        for community_name, community in self.city.communities.items():
            for building_name in community.buildings:
                agent_id = f"building:{community_name}:{building_name}"
                self.agent_ids.append(agent_id)
                self.agent_info[agent_id] = {
                    "agent_id": agent_id,
                    "agent_type": "building",
                    "community_name": community_name,
                    "building_name": building_name,
                }
        for community_name in self.city.communities:
            agent_id = f"community:{community_name}"
            self.agent_ids.append(agent_id)
            self.agent_info[agent_id] = {
                "agent_id": agent_id,
                "agent_type": "community",
                "community_name": community_name,
            }

    @property
    def building_agent_ids(self) -> tuple[str, ...]:
        return tuple(
            agent_id
            for agent_id in self.agent_ids
            if self.agent_info[agent_id]["agent_type"] == "building"
        )

    @property
    def community_agent_ids(self) -> tuple[str, ...]:
        return tuple(
            agent_id
            for agent_id in self.agent_ids
            if self.agent_info[agent_id]["agent_type"] == "community"
        )

    @property
    def observation_spaces(self) -> dict[str, ObservationSpaceDescription]:
        return {
            agent_id: self.get_observation_space(agent_id)
            for agent_id in self.agent_ids
        }

    @property
    def action_spaces(self) -> dict[str, ActionSpaceDescription]:
        return {
            agent_id: self.get_action_space(agent_id) for agent_id in self.agent_ids
        }

    def get_observation_space(
        self,
        agent_id: str,
    ) -> ObservationSpaceDescription:
        info = self.agent_info[agent_id]
        if info["agent_type"] == "building":
            dimension = BUILDING_OBSERVATION_DIM
        else:
            community = self.city.communities[info["community_name"]]
            dimension = COMMUNITY_OBSERVATION_DIM_BY_TYPE[
                community.parameters["community_type"]
            ]
        return ObservationSpaceDescription(dimension=dimension)

    def get_action_space(
        self,
        agent_id: str,
    ) -> ActionSpaceDescription:
        info = self.agent_info[agent_id]
        if info["agent_type"] == "building":
            dimensions = (
                ActionDimensionDescription(
                    "hvac",
                    "continuous",
                    lower_bound=-1.0,
                    upper_bound=1.0,
                ),
                ActionDimensionDescription(
                    "battery",
                    "continuous",
                    lower_bound=-1.0,
                    upper_bound=1.0,
                ),
                ActionDimensionDescription(
                    "tank_charge",
                    "continuous",
                    lower_bound=0.0,
                    upper_bound=1.0,
                ),
                ActionDimensionDescription(
                    "tank_discharge",
                    "continuous",
                    lower_bound=0.0,
                    upper_bound=1.0,
                ),
            )
        else:
            community = self.city.communities[info["community_name"]]
            dimensions = (
                ActionDimensionDescription(
                    "battery",
                    "continuous",
                    lower_bound=-1.0,
                    upper_bound=1.0,
                ),
                ActionDimensionDescription(
                    "tank_charge",
                    "continuous",
                    lower_bound=0.0,
                    upper_bound=1.0,
                ),
                *(
                    ActionDimensionDescription(
                        f"dhw_allocation:{building_name}",
                        "continuous",
                        lower_bound=0.0,
                        upper_bound=1.0,
                    )
                    for building_name in community.buildings
                ),
            )
        return ActionSpaceDescription(dimensions=dimensions)

    def reset(self, initial_states: dict | None = None) -> dict:
        self.step_count = 0
        self.pending_step_inputs = None
        self.pending_building_commands = None
        self.last_rewards = None
        self.last_building_actions = None
        self.last_community_actions = None
        self.city.reset(initial_states)
        self.current_power_flow_state = self.city.initialize_power_flow(
            self.get_step_inputs(0)
        )
        self.current_voltage_observation = voltage_observation(
            self.current_power_flow_state
        )
        observations = self.get_observations_by_agent_id()
        return {
            agent_id: observations[agent_id] for agent_id in self.building_agent_ids
        }

    def prepare_step(self) -> dict:
        self.pending_step_inputs = self.get_step_inputs()
        self.pending_building_commands = None
        self.last_rewards = None
        return {
            "inputs": self.pending_step_inputs,
            "building_observations": self.get_building_observations(),
        }

    def step_building_agents(
        self,
        building_actions: (
            Mapping[str, Mapping[str, Sequence[float]]] | Mapping[str, Sequence[float]]
        ),
    ) -> dict:
        if next(iter(building_actions)) in self.agent_info:
            building_actions_by_agent = {
                agent_id: tuple(building_actions[agent_id])
                for agent_id in self.building_agent_ids
            }
            nested_building_actions = {}
            for agent_id in self.building_agent_ids:
                info = self.agent_info[agent_id]
                nested_building_actions.setdefault(
                    info["community_name"],
                    {},
                )[info["building_name"]] = building_actions[agent_id]
        else:
            nested_building_actions = building_actions
            building_actions_by_agent = {
                agent_id: tuple(
                    nested_building_actions[
                        self.agent_info[agent_id]["community_name"]
                    ][self.agent_info[agent_id]["building_name"]]
                )
                for agent_id in self.building_agent_ids
            }
        self.last_building_actions = building_actions_by_agent
        self.last_community_actions = None
        self.pending_building_commands = {
            community_name: {
                building_name: decode_building_action(
                    nested_building_actions[community_name][building_name],
                    building,
                )
                for building_name, building in community.buildings.items()
            }
            for community_name, community in self.city.communities.items()
        }
        self.city.step_buildings(
            self.pending_step_inputs,
            self.pending_building_commands,
            self.dt_hours,
        )
        return {
            "state": self.get_state(),
            "commands": self.pending_building_commands,
        }

    def step_community_agents(
        self,
        community_actions: Mapping[str, Sequence[float]],
    ) -> dict:
        if next(iter(community_actions)) in self.agent_info:
            community_actions_by_agent = {
                agent_id: tuple(community_actions[agent_id])
                for agent_id in self.community_agent_ids
            }
            nested_community_actions = {
                self.agent_info[agent_id]["community_name"]: (
                    community_actions[agent_id]
                )
                for agent_id in self.community_agent_ids
            }
        else:
            nested_community_actions = community_actions
            community_actions_by_agent = {
                agent_id: tuple(
                    nested_community_actions[
                        self.agent_info[agent_id]["community_name"]
                    ]
                )
                for agent_id in self.community_agent_ids
            }
        self.last_community_actions = community_actions_by_agent
        community_commands = {
            community_name: decode_community_action(
                nested_community_actions[community_name],
                community,
                self.pending_building_commands[community_name],
                self.dt_hours,
            )
            for community_name, community in self.city.communities.items()
        }
        city_state = self.city.step_communities(
            self.pending_step_inputs,
            community_commands,
            self.dt_hours,
        )
        self.current_power_flow_state = city_state["electricity_network"][
            "ieee13_power_flow"
        ]
        self.current_voltage_observation = voltage_observation(
            self.current_power_flow_state
        )
        self.step_count += 1
        state = self.get_state()
        self.last_rewards = calculate_rewards(
            self.city,
            state["city"],
            self.dt_hours,
        )
        done = self.step_count >= self.episode_hours
        self.pending_step_inputs = self.get_step_inputs()
        observations = self._observations(self.pending_step_inputs)
        return {
            "state": state,
            "observations": observations,
            "commands": community_commands,
            "rewards": self.last_rewards,
            "done": done,
        }

    def step(
        self,
        building_actions: Mapping[str, Mapping[str, Sequence[float]]],
        community_actions: Mapping[str, Sequence[float]],
    ) -> dict:
        self.prepare_step()
        self.step_building_agents(building_actions)
        self.get_community_observations()
        return self.step_community_agents(community_actions)

    def get_building_observations(self) -> dict:
        timestamp = self._current_timestamp()
        voltage_state = self.get_voltage_observation()
        return {
            community_name: {
                building_name: building_observation(
                    building,
                    self.pending_step_inputs[community_name].building_inputs[
                        building_name
                    ],
                    timestamp,
                    community=community,
                    dt_hours=self.dt_hours,
                    voltage_state=voltage_state,
                )
                for building_name, building in community.buildings.items()
            }
            for community_name, community in self.city.communities.items()
        }

    def get_community_observations(self) -> dict:
        timestamp = self._current_timestamp()
        voltage_state = self.get_voltage_observation()
        return {
            community_name: community_observation(
                community,
                self.pending_step_inputs[community_name],
                timestamp,
                dt_hours=self.dt_hours,
                voltage_state=voltage_state,
            )
            for community_name, community in self.city.communities.items()
        }

    def _current_timestamp(self) -> datetime:
        return self.external_data.at(self.step_count)["timestamp"]

    def get_voltage_observation(self) -> tuple[float, ...]:
        return self.current_voltage_observation

    def _observations(
        self,
        inputs: Mapping[str, CommunityInputs],
        *,
        timestamp: datetime | None = None,
    ) -> dict:
        observation_timestamp = (
            self._current_timestamp() if timestamp is None else timestamp
        )
        voltage_state = self.get_voltage_observation()
        buildings = {
            community_name: {
                building_name: building_observation(
                    building,
                    inputs[community_name].building_inputs[building_name],
                    observation_timestamp,
                    community=community,
                    dt_hours=self.dt_hours,
                    voltage_state=voltage_state,
                )
                for building_name, building in community.buildings.items()
            }
            for community_name, community in self.city.communities.items()
        }
        communities = {
            community_name: community_observation(
                community,
                inputs[community_name],
                observation_timestamp,
                dt_hours=self.dt_hours,
                voltage_state=voltage_state,
            )
            for community_name, community in self.city.communities.items()
        }
        return {
            "buildings": buildings,
            "communities": communities,
        }

    def get_step_inputs(
        self,
        step_index: int | None = None,
    ) -> Mapping[str, CommunityInputs]:
        step_index = self.step_count if step_index is None else step_index
        external_step = self.external_data.at(step_index)
        outdoor_temperature = external_step["outdoor_temperature"]
        diffuse_solar_irradiance = external_step["diffuse_solar_irradiance"]
        direct_solar_irradiance = external_step["direct_solar_irradiance"]

        inputs: dict[str, CommunityInputs] = {}
        for community_name, community in self.city.communities.items():
            building_inputs: dict[str, BuildingInputs] = {}
            for building_name, building in community.buildings.items():
                component_inputs = {}
                if "photovoltaic" in building.components:
                    component_inputs["photovoltaic"] = PVInput(
                        diffuse_solar_irradiance=diffuse_solar_irradiance,
                        direct_solar_irradiance=direct_solar_irradiance,
                    )
                building_inputs[building_name] = BuildingInputs(
                    outdoor_temperature=outdoor_temperature,
                    other_electric_load_power=external_step[
                        "building_other_electric_load_power_kw"
                    ][building_name],
                    dhw_demand_kwh_th=external_step["building_dhw_demand_kwh_th"][
                        building_name
                    ],
                    component_inputs=component_inputs,
                )

            component_inputs = {}
            if "photovoltaic" in community.components:
                component_inputs["photovoltaic"] = PVInput(
                    diffuse_solar_irradiance=diffuse_solar_irradiance,
                    direct_solar_irradiance=direct_solar_irradiance,
                )
            inputs[community_name] = CommunityInputs(
                building_inputs=building_inputs,
                component_inputs=component_inputs,
            )
        return inputs

    def get_observations(self) -> dict:
        return self._observations(self.get_step_inputs())

    def get_observations_by_agent_id(
        self,
        observations: Mapping | None = None,
    ) -> dict[str, tuple[float, ...]]:
        observations = self.get_observations() if observations is None else observations
        return {
            **{
                agent_id: observations["buildings"][
                    self.agent_info[agent_id]["community_name"]
                ][self.agent_info[agent_id]["building_name"]]
                for agent_id in self.building_agent_ids
            },
            **{
                agent_id: observations["communities"][
                    self.agent_info[agent_id]["community_name"]
                ]
                for agent_id in self.community_agent_ids
            },
        }

    def get_community_observations_by_agent_id(
        self,
    ) -> dict[str, tuple[float, ...]]:
        observations = self.get_community_observations()
        return {
            agent_id: observations[self.agent_info[agent_id]["community_name"]]
            for agent_id in self.community_agent_ids
        }

    def get_rewards_by_agent_id(
        self,
        rewards: Mapping | None = None,
    ) -> dict[str, float]:
        rewards = self.last_rewards if rewards is None else rewards
        return {
            **{
                agent_id: rewards["buildings"][
                    self.agent_info[agent_id]["community_name"]
                ][self.agent_info[agent_id]["building_name"]]["reward"]
                for agent_id in self.building_agent_ids
            },
            **{
                agent_id: rewards["communities"][
                    self.agent_info[agent_id]["community_name"]
                ]["reward"]
                for agent_id in self.community_agent_ids
            },
        }

    def get_state(self) -> dict:
        return {
            "step_count": self.step_count,
            "dt_hours": self.dt_hours,
            "city": self.city.get_state(),
        }
