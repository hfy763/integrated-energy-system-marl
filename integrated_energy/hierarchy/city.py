from copy import deepcopy
from math import acos, tan
from typing import Any, Mapping

from ..network import ElectricityNetwork, ResourcePort, ResourceRegistry
from ..network.electricity import estimate_reactive_power_kvar
from ..network.ieee13 import CommunityPower, IEEE13CommunityPowerFlow
from .building import BuildingCommand
from .community import Community, CommunityCommand, CommunityInputs


class City:
    def __init__(
        self,
        parameters: Mapping[str, Any],
    ) -> None:
        self.parameters = deepcopy(dict(parameters))
        self.default_power_factor = float(
            self.parameters["electricity_network"]["default_power_factor"]
        )
        self.communities = {
            name: Community(
                name,
                config,
                default_power_factor=self.default_power_factor,
            )
            for name, config in self.parameters["communities"].items()
        }
        self.ieee13_power_flow = IEEE13CommunityPowerFlow()
        self.electricity_network = ElectricityNetwork(self.ieee13_power_flow)
        self.resources = ResourceRegistry("city")
        self.net_power = 0.0
        self.net_reactive_power_kvar = 0.0
        self.grid_import_power = 0.0
        self.grid_export_power = 0.0
        self.unserved_power = 0.0
        self.curtailed_export_power = 0.0
        self.network_state = None

    def reset(self, initial_state: dict | None = None) -> dict:
        initial_state = initial_state or {}
        for name, community in self.communities.items():
            community.reset(initial_state.get(name))
        self.net_power = 0.0
        self.net_reactive_power_kvar = 0.0
        self.grid_import_power = 0.0
        self.grid_export_power = 0.0
        self.unserved_power = 0.0
        self.curtailed_export_power = 0.0
        self.network_state = None
        return self.get_state()

    def initialize_power_flow(
        self,
        inputs: Mapping[str, CommunityInputs],
    ) -> dict:
        community_powers = {}
        for name, community in self.communities.items():
            building_active_net_kw = 0.0
            building_load_active_kw = 0.0
            building_reactive_power_kvar = 0.0
            for building_name, building in community.buildings.items():
                building_input = inputs[name].building_inputs[building_name]
                other_load = (
                    building_input.other_electric_load_power
                    if building.other_electric_load_enabled
                    else 0.0
                )
                pv_input = building_input.component_inputs["photovoltaic"]
                pv_power = building.components["photovoltaic"].available_power_kw(
                    pv_input.diffuse_solar_irradiance,
                    pv_input.direct_solar_irradiance,
                )
                building_active_net_kw += other_load - pv_power
                building_load_active_kw += other_load
                building_reactive_power_kvar += estimate_reactive_power_kvar(
                    other_load,
                    self.default_power_factor,
                )
            public_pv_input = inputs[name].component_inputs["photovoltaic"]
            public_pv_power = community.components[
                "photovoltaic"
            ].available_power_kw(
                public_pv_input.diffuse_solar_irradiance,
                public_pv_input.direct_solar_irradiance,
            )
            community_powers[name] = CommunityPower(
                community=name,
                net_active_kw=building_active_net_kw - public_pv_power,
                load_active_kw=building_load_active_kw,
                reactive_power_kvar=building_reactive_power_kvar,
            )
        power_flow = self.electricity_network.evaluate_power_flow(community_powers)
        self.network_state = {
            "city_net_injection_kw_e": 0.0,
            "city_net_reactive_injection_kvar": 0.0,
            "grid_import_kw_e": 0.0,
            "grid_export_kw_e": 0.0,
            "supply_gap_kw_e": 0.0,
            "curtailed_export_kw_e": 0.0,
            "ieee13_power_flow": power_flow,
        }
        return power_flow

    def step_buildings(
        self,
        inputs: Mapping[str, CommunityInputs],
        commands: Mapping[str, Mapping[str, BuildingCommand]],
        dt_hours: float,
    ) -> None:
        for name, community in self.communities.items():
            community.step_buildings(inputs[name], commands[name], dt_hours)

    def step_communities(
        self,
        inputs: Mapping[str, CommunityInputs],
        commands: Mapping[str, CommunityCommand],
        dt_hours: float,
    ) -> dict:
        for name, community in self.communities.items():
            community.step_public_system(inputs[name], commands[name], dt_hours)
        self._evaluate_grid()
        return self.get_state()

    def _current_community_powers(self) -> dict[str, CommunityPower]:
        reactive_to_load_kw = 1.0 / tan(acos(self.default_power_factor))
        return {
            name: CommunityPower(
                community=name,
                net_active_kw=community.net_power,
                load_active_kw=community.net_reactive_power_kvar
                * reactive_to_load_kw,
                reactive_power_kvar=community.net_reactive_power_kvar,
            )
            for name, community in self.communities.items()
        }

    def _evaluate_grid(self) -> None:
        community_powers = self._current_community_powers()
        self.network_state = None
        self.network_state = self.electricity_network.evaluate(
            community_powers=community_powers,
        )
        self.net_power = -self.network_state["city_net_injection_kw_e"]
        self.net_reactive_power_kvar = -self.network_state[
            "city_net_reactive_injection_kvar"
        ]
        self.grid_import_power = self.network_state["grid_import_kw_e"]
        self.grid_export_power = self.network_state["grid_export_kw_e"]
        self.unserved_power = self.network_state["supply_gap_kw_e"]
        self.curtailed_export_power = self.network_state["curtailed_export_kw_e"]

    def step(
        self,
        inputs: Mapping[str, CommunityInputs],
        commands: Mapping[str, CommunityCommand],
        dt_hours: float,
    ) -> dict:
        self.step_buildings(
            inputs,
            {name: command.building_commands for name, command in commands.items()},
            dt_hours,
        )
        return self.step_communities(inputs, commands, dt_hours)

    def register_resource(self, resource: ResourcePort) -> ResourcePort:
        return self.resources.register(resource)

    def get_state(self) -> dict:
        return {
            "net_power_kw": self.net_power,
            "net_reactive_power_kvar": self.net_reactive_power_kvar,
            "grid_import_power_kw": self.grid_import_power,
            "grid_export_power_kw": self.grid_export_power,
            "unserved_power_kw": self.unserved_power,
            "curtailed_export_power_kw": self.curtailed_export_power,
            "communities": {
                name: community.get_state()
                for name, community in self.communities.items()
            },
            "electricity_network": self.network_state,
            "resources": self.resources.aggregate(),
        }
