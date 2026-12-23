from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..components import (
    Battery,
    BatteryCommand,
    ElectricityBalanceInput,
    Photovoltaic,
    ThermalStorage,
    ThermalStorageCommand,
)
from ..network import CommunityDHWBus, ResourcePort, ResourceRegistry
from ..network.electricity import (
    aggregate_electric_net_power_kw,
    estimate_reactive_power_kvar,
)
from .building import Building, BuildingCommand, BuildingInputs


COMPONENT_CLASSES = {
    "photovoltaic": Photovoltaic,
    "battery": Battery,
    "thermal_storage": ThermalStorage,
}


@dataclass(frozen=True)
class CommunityInputs:
    building_inputs: Mapping[str, BuildingInputs]
    component_inputs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CommunityCommand:
    building_commands: Mapping[str, BuildingCommand]
    public_battery: BatteryCommand
    public_thermal_storage: ThermalStorageCommand
    community_dhw_allocations: Mapping[str, float]
    component_commands: Mapping[str, Any] = field(default_factory=dict)

    def for_component(self, name: str) -> Any:
        if name in self.component_commands:
            return self.component_commands[name]
        return getattr(self, f"public_{name}", None)


class Community:
    def __init__(
        self,
        name: str,
        parameters: Mapping[str, Any],
        *,
        default_power_factor: float,
    ) -> None:
        self.name = name
        self.parameters = deepcopy(dict(parameters))
        self.default_power_factor = float(default_power_factor)
        estimate_reactive_power_kvar(0.0, self.default_power_factor)
        self.buildings = {
            building_name: Building(
                building_name,
                building_parameters,
                default_power_factor=self.default_power_factor,
            )
            for building_name, building_parameters in self.parameters[
                "buildings"
            ].items()
        }

        public_config = self.parameters["public_components"]
        self.components: dict[str, Any] = {}
        for component_name, component_parameters in public_config.items():
            parameters_for_component = deepcopy(dict(component_parameters))
            component_class = COMPONENT_CLASSES[component_name]
            self.components[component_name] = component_class(parameters_for_component)

        self.dhw_bus = CommunityDHWBus(name, list(self.buildings))
        self.resources = ResourceRegistry("community")
        self.net_power = 0.0
        self.net_reactive_power_kvar = 0.0
        self.last_dhw_allocation = None
        self.dhw_balance_residual_kwh_th = 0.0

    def _reset_components(self, initial_state: Mapping[str, Any]) -> None:
        component_states = initial_state.get("components", {})
        for name, component in self.components.items():
            component.reset(component_states.get(name))

    def reset(self, initial_state: dict | None = None) -> dict:
        initial_state = initial_state or {}
        building_states = initial_state.get("buildings", {})
        for name, building in self.buildings.items():
            building.reset(building_states.get(name))
        self._reset_components(initial_state)
        self.net_power = 0.0
        self.net_reactive_power_kvar = 0.0
        self.last_dhw_allocation = None
        self.dhw_balance_residual_kwh_th = 0.0
        return self.get_state()

    def _execute_public_components(
        self,
        inputs: CommunityInputs,
        commands: CommunityCommand,
        dt_hours: float,
        command_overrides: Mapping[str, Any],
    ) -> dict[str, dict]:
        component_states: dict[str, dict] = {}
        for name, component in self.components.items():
            command = command_overrides.get(name)
            if command is None:
                command = commands.for_component(name)
            component_input = inputs.component_inputs.get(
                name,
                ElectricityBalanceInput(
                    aggregate_electric_net_power_kw(
                        component_states,
                        external_load_kw=sum(
                            building.net_power for building in self.buildings.values()
                        ),
                    )
                ),
            )
            component_states[name] = component.step(
                command,
                component_input,
                dt_hours,
            )
        return component_states

    def step_buildings(
        self,
        inputs: CommunityInputs,
        building_commands: Mapping[str, BuildingCommand],
        dt_hours: float,
    ) -> dict:
        for name, building in self.buildings.items():
            building.step(
                inputs.building_inputs[name],
                building_commands[name],
                dt_hours,
            )
        return self.get_state()

    def step_public_system(
        self,
        inputs: CommunityInputs,
        commands: CommunityCommand,
        dt_hours: float,
    ) -> dict:
        remaining_demands = {
            name: building.dhw_shortage_after_local_kwh_th
            for name, building in self.buildings.items()
        }
        agent_tank_command = commands.for_component("thermal_storage")
        requested_discharge_power = (
            sum(commands.community_dhw_allocations[name] for name in self.buildings)
            / dt_hours
        )
        tank_command = ThermalStorageCommand(
            charge_power_kw_th=agent_tank_command.charge_power_kw_th,
            discharge_power_kw_th=requested_discharge_power,
        )

        component_states = self._execute_public_components(
            inputs,
            commands,
            dt_hours,
            command_overrides={"thermal_storage": tank_command},
        )
        tank_state = component_states["thermal_storage"]
        available = tank_state["actual_discharge_power_kw_th"] * dt_hours

        allocation = self.dhw_bus.allocate(
            commands.community_dhw_allocations,
            remaining_demand_kwh_th=remaining_demands,
            available_energy_kwh_th=available,
        )
        for name, building in self.buildings.items():
            building.apply_community_dhw_supply(
                allocation.actual_kwh_th[name],
                allocation.requested_kwh_th[name],
            )
        actual_tank_discharge = tank_state["actual_discharge_power_kw_th"] * dt_hours
        self.dhw_balance_residual_kwh_th = (
            actual_tank_discharge - allocation.total_actual_kwh_th
        )
        self.last_dhw_allocation = allocation

        self.net_power = sum(building.net_power for building in self.buildings.values())
        self.net_power = aggregate_electric_net_power_kw(
            component_states,
            external_load_kw=self.net_power,
        )
        actual_public_electric_load_kw = sum(
            float(state.get("electric_power_kw_e", 0.0))
            for state in component_states.values()
        )
        self.net_reactive_power_kvar = sum(
            building.net_reactive_power_kvar for building in self.buildings.values()
        ) + estimate_reactive_power_kvar(
            actual_public_electric_load_kw,
            self.default_power_factor,
        )
        return self.get_state()

    def step(
        self,
        inputs: CommunityInputs,
        commands: CommunityCommand,
        dt_hours: float,
    ) -> dict:
        self.step_buildings(inputs, commands.building_commands, dt_hours)
        return self.step_public_system(inputs, commands, dt_hours)

    def register_resource(self, resource: ResourcePort) -> ResourcePort:
        return self.resources.register(resource)

    def get_state(self) -> dict:
        allocation = self.last_dhw_allocation
        return {
            "net_power_kw": self.net_power,
            "net_reactive_power_kvar": self.net_reactive_power_kvar,
            "dhw_bus_id": self.name,
            "buildings": {
                name: building.get_state() for name, building in self.buildings.items()
            },
            "components": {
                name: component.get_state()
                for name, component in self.components.items()
            },
            "community_thermal_storage_requested_charge_power_kw_th": (
                self.components["thermal_storage"].get_state()[
                    "requested_charge_power_kw_th"
                ]
            ),
            "community_thermal_storage_actual_charge_power_kw_th": (
                self.components["thermal_storage"].get_state()[
                    "actual_charge_power_kw_th"
                ]
            ),
            "community_thermal_storage_actual_discharge_power_kw_th": (
                self.components["thermal_storage"].get_state()[
                    "actual_discharge_power_kw_th"
                ]
            ),
            "dhw_total_demand_kwh_th": sum(
                building.dhw_demand_kwh_th for building in self.buildings.values()
            ),
            "dhw_total_supply_kwh_th": sum(
                building.total_dhw_supplied_kwh_th
                for building in self.buildings.values()
            ),
            "dhw_total_unmet_kwh_th": sum(
                building.unmet_dhw_demand_kwh_th for building in self.buildings.values()
            ),
            "dhw_allocation": allocation.__dict__.copy() if allocation else None,
            "dhw_balance_residual_kwh_th": self.dhw_balance_residual_kwh_th,
            "resources": self.resources.aggregate(),
        }
