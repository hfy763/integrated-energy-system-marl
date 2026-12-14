from copy import deepcopy
from typing import Mapping, Any

from ..network import (
    ElectricBus,
    ElectricLine,
    ElectricityNetwork,
    ElectricTransformer,
    ResourcePort,
    ResourceRegistry,
)
from .building import BuildingCommand
from .community import Community, CommunityCommand, CommunityInputs


class City:
    def __init__(
        self,
        parameters: Mapping[str, Any],
    ) -> None:
        self.parameters = deepcopy(dict(parameters))
        self.electricity_parameters = deepcopy(
            dict(self.parameters["electricity_network"])
        )
        default_power_factor = float(
            self.electricity_parameters["default_power_factor"]
        )
        self.communities = {
            name: Community(
                name,
                config,
                default_power_factor=default_power_factor,
            )
            for name, config in self.parameters["communities"].items()
        }

        voltage_levels = self.electricity_parameters["voltage_levels"]
        self.medium_voltage_kv = float(voltage_levels["medium_voltage_kv"])
        self.low_voltage_kv = float(voltage_levels["low_voltage_kv"])
        self.electricity_bus_id = "city"
        self.electricity_network = ElectricityNetwork(self.electricity_bus_id)
        self.electricity_network.add_bus(
            ElectricBus(
                self.electricity_bus_id,
                "city",
                self.medium_voltage_kv,
            )
        )

        line_parameters = self.electricity_parameters["lines"]
        transformer_parameters = self.electricity_parameters["transformers"]
        for community_name, community in self.communities.items():
            community.high_voltage_bus_id = f"community:{community_name}:hv"
            self.electricity_network.add_bus(
                ElectricBus(
                    community.high_voltage_bus_id,
                    "community_hv",
                    self.medium_voltage_kv,
                )
            )
            self.electricity_network.add_bus(
                ElectricBus(
                    community.electricity_bus_id,
                    "community_lv",
                    self.low_voltage_kv,
                )
            )

            medium_line_id = f"line:city:{community_name}"
            medium_line_config = line_parameters[medium_line_id]
            self.electricity_network.add_line(
                ElectricLine(
                    medium_line_id,
                    self.electricity_bus_id,
                    community.high_voltage_bus_id,
                    r_ohm=medium_line_config["r_ohm"],
                    x_ohm=medium_line_config["x_ohm"],
                )
            )

            transformer_id = f"transformer:{community_name}"
            transformer_config = transformer_parameters[transformer_id]
            high_voltage_bus_id = transformer_config["high_voltage_bus_id"]
            low_voltage_bus_id = transformer_config["low_voltage_bus_id"]
            self.electricity_network.add_transformer(
                ElectricTransformer(
                    transformer_id,
                    high_voltage_bus_id,
                    low_voltage_bus_id,
                    float(transformer_config["high_voltage_kv"]),
                    float(transformer_config["low_voltage_kv"]),
                    ideal=transformer_config["ideal"],
                )
            )

            for building_name, building in community.buildings.items():
                building.electricity_bus_id = (
                    f"building:{community_name}:{building_name}"
                )
                self.electricity_network.add_bus(
                    ElectricBus(
                        building.electricity_bus_id,
                        "building",
                        self.low_voltage_kv,
                    )
                )
                low_line_id = f"line:{community_name}:{building_name}"
                low_line_config = line_parameters[low_line_id]
                self.electricity_network.add_line(
                    ElectricLine(
                        low_line_id,
                        community.electricity_bus_id,
                        building.electricity_bus_id,
                        r_ohm=low_line_config["r_ohm"],
                        x_ohm=low_line_config["x_ohm"],
                    )
                )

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
        self.electricity_network.reset()
        return self.get_state()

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
        self._update_network_inputs()
        self._evaluate_grid()
        return self.get_state()

    def _update_network_inputs(self) -> None:
        for community_name, community in self.communities.items():
            for _, building in community.buildings.items():
                self.electricity_network.buses[
                    building.electricity_bus_id
                ].set_local_net(
                    -building.net_power,
                    -building.net_reactive_power_kvar,
                )
            public_net_demand = community.net_power - sum(
                building.net_power for building in community.buildings.values()
            )
            public_reactive_net_demand = community.net_reactive_power_kvar - sum(
                building.net_reactive_power_kvar
                for building in community.buildings.values()
            )
            self.electricity_network.buses[community.electricity_bus_id].set_local_net(
                -public_net_demand,
                -public_reactive_net_demand,
            )
        self.electricity_network.buses[self.electricity_bus_id].set_local_net(
            0.0,
            0.0,
        )

    def _evaluate_grid(self) -> None:
        grid = self.parameters["grid_boundary"]
        self.network_state = self.electricity_network.evaluate(
            max_grid_export_power=grid["max_grid_export_power"],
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
