"""Config-driven building composite and its one-zone thermal model."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from ..components import (
    Battery,
    BatteryCommand,
    ElectricityBalanceInput,
    HVAC,
    HVACCommand,
    Photovoltaic,
    ThermalStorage,
    ThermalStorageCommand,
)
from ..models.building_thermal import BuildingThermalModel
from ..network.electricity import (
    aggregate_electric_net_power_kw,
    estimate_reactive_power_kvar,
)
from ..network.thermal import (
    apply_community_dhw_supply as apply_dhw_supply,
    match_building_dhw,
)


COMPONENT_CLASSES = {
    "photovoltaic": Photovoltaic,
    "battery": Battery,
    "hvac": HVAC,
    "thermal_storage": ThermalStorage,
}


@dataclass(frozen=True)
class BuildingInputs:
    outdoor_temperature: float
    other_electric_load_power: float
    comfort_season: Literal["winter", "summer"] | None = None
    dhw_demand_kwh_th: float = 0.0
    solar_heat_gain: float = 0.0
    component_inputs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BuildingCommand:
    hvac: HVACCommand
    battery: BatteryCommand
    thermal_storage: ThermalStorageCommand
    component_commands: Mapping[str, Any] = field(default_factory=dict)

    def for_component(self, name: str) -> Any:
        if name in self.component_commands:
            return self.component_commands[name]
        return getattr(self, name, None)


class Building:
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
        component_config = self.parameters["components"]
        self.components: dict[str, Any] = {}
        for component_name, component_parameters in component_config.items():
            parameters_for_component = deepcopy(dict(component_parameters))
            component_class = COMPONENT_CLASSES[component_name]
            self.components[component_name] = component_class(
                parameters_for_component
            )  # 创建组件实例

        self.thermal_model = BuildingThermalModel(self.parameters)
        self.other_electric_load_enabled = self.parameters["other_electric_load"][
            "enabled"
        ]
        self.electricity_bus_id = None
        self.indoor_temperature = self.parameters["initial_indoor_temperature"]
        self.other_electric_load_power_kw = 0.0
        self.net_power = 0.0
        self.net_reactive_power_kvar = 0.0
        self.comfort_violation = {
            "season": None,
            "below_deg_c": None,
            "above_deg_c": None,
        }
        self._reset_dhw_state()

    def _reset_dhw_state(self) -> None:
        self.dhw_demand_kwh_th = 0.0
        self.thermal_storage_requested_charge_power_kw_th = 0.0
        self.thermal_storage_requested_discharge_power_kw_th = 0.0
        self.thermal_storage_actual_charge_power_kw_th = 0.0
        self.thermal_storage_actual_discharge_power_kw_th = 0.0
        self.discharge_thermal_power_kw_th = 0.0
        self.local_dhw_supplied_kwh_th = 0.0
        self.dhw_shortage_after_local_kwh_th = 0.0
        self.community_dhw_requested_kwh_th = 0.0
        self.community_dhw_supplied_kwh_th = 0.0
        self.total_dhw_supplied_kwh_th = 0.0
        self.unmet_dhw_demand_kwh_th = 0.0

    def _reset_components(self, initial_state: Mapping[str, Any]) -> None:
        component_states = initial_state.get("components", {})
        for name, component in self.components.items():
            component.reset(component_states.get(name))

    def reset(self, initial_state: dict | None = None) -> dict:
        initial_state = initial_state or {}
        self.indoor_temperature = float(
            initial_state.get(
                "indoor_temperature",
                self.parameters["initial_indoor_temperature"],
            )
        )
        self.other_electric_load_power_kw = 0.0
        self.net_power = 0.0
        self.net_reactive_power_kvar = 0.0
        self.comfort_violation = {
            "season": None,
            "below_deg_c": None,
            "above_deg_c": None,
        }
        self._reset_dhw_state()
        self._reset_components(initial_state)
        return self.get_state()

    def advance_thermal_state(
        self,
        *,
        outdoor_temperature: float,
        heating_power: float,
        cooling_power: float,
        dt_hours: float,
        solar_heat_gain: float = 0.0,
        comfort_season: Literal["winter", "summer"] | None = None,
    ) -> float:
        next_temperature, comfort_violation = self.thermal_model.advance(
            indoor_temperature=self.indoor_temperature,
            outdoor_temperature=outdoor_temperature,
            solar_heat_gain=solar_heat_gain,
            heating_power=heating_power,
            cooling_power=cooling_power,
            dt_hours=dt_hours,
        )
        self.indoor_temperature = next_temperature
        self.comfort_violation = comfort_violation
        return self.indoor_temperature

    def step(
        self, inputs: BuildingInputs, commands: BuildingCommand, dt_hours: float
    ) -> dict:
        other_load_power = (
            inputs.other_electric_load_power
            if self.other_electric_load_enabled
            else 0.0
        )
        component_states: dict[str, dict] = {}
        for name, component in self.components.items():
            command = commands.for_component(name)
            component_input = inputs.component_inputs.get(
                name,
                ElectricityBalanceInput(
                    aggregate_electric_net_power_kw(
                        component_states,
                        external_load_kw=other_load_power,
                    )
                ),
            )
            component_states[name] = component.step(
                command,
                component_input,
                dt_hours,
            )
        tank_state = component_states["thermal_storage"]
        self.thermal_storage_requested_charge_power_kw_th = tank_state[
            "requested_charge_power_kw_th"
        ]
        self.thermal_storage_requested_discharge_power_kw_th = tank_state[
            "requested_discharge_power_kw_th"
        ]
        self.thermal_storage_actual_charge_power_kw_th = tank_state[
            "actual_charge_power_kw_th"
        ]
        self.thermal_storage_actual_discharge_power_kw_th = tank_state[
            "actual_discharge_power_kw_th"
        ]
        dhw_result = match_building_dhw(
            demand_kwh_th=inputs.dhw_demand_kwh_th,
            tank_state=tank_state,
            dt_hours=dt_hours,
        )
        self.dhw_demand_kwh_th = dhw_result.demand_kwh_th
        self.discharge_thermal_power_kw_th = dhw_result.discharge_power_kw_th
        self.local_dhw_supplied_kwh_th = dhw_result.local_supply_kwh_th
        self.dhw_shortage_after_local_kwh_th = dhw_result.remaining_kwh_th
        self.community_dhw_requested_kwh_th = 0.0
        self.community_dhw_supplied_kwh_th = 0.0
        self.total_dhw_supplied_kwh_th = dhw_result.total_supply_kwh_th
        self.unmet_dhw_demand_kwh_th = dhw_result.unmet_kwh_th

        hvac_state = component_states["hvac"]
        self.advance_thermal_state(
            outdoor_temperature=inputs.outdoor_temperature,
            heating_power=hvac_state["heating_power_kw_th"],
            cooling_power=hvac_state["cooling_power_kw_th"],
            solar_heat_gain=inputs.solar_heat_gain,
            dt_hours=dt_hours,
            comfort_season=inputs.comfort_season,
        )

        self.other_electric_load_power_kw = other_load_power
        self.net_power = aggregate_electric_net_power_kw(
            component_states,
            external_load_kw=other_load_power,
        )
        actual_electric_load_kw = other_load_power + sum(
            float(state.get("electric_power_kw_e", 0.0))
            for state in component_states.values()
        )
        self.net_reactive_power_kvar = estimate_reactive_power_kvar(
            actual_electric_load_kw,
            self.default_power_factor,
        )
        return self.get_state()

    def apply_community_dhw_supply(
        self,
        supplied_kwh_th: float,
        requested_kwh_th: float = 0.0,
    ) -> None:
        result = apply_dhw_supply(
            remaining_kwh_th=self.dhw_shortage_after_local_kwh_th,
            supplied_kwh_th=supplied_kwh_th,
        )
        self.community_dhw_requested_kwh_th = float(requested_kwh_th)
        self.community_dhw_supplied_kwh_th = result.supplied_kwh_th
        self.total_dhw_supplied_kwh_th = (
            self.local_dhw_supplied_kwh_th + result.supplied_kwh_th
        )
        self.unmet_dhw_demand_kwh_th = result.unmet_kwh_th

    def get_state(self) -> dict:
        return {
            "indoor_temperature_deg_c": self.indoor_temperature,
            "comfort_violation": self.comfort_violation.copy(),
            "other_electric_load_power_kw": self.other_electric_load_power_kw,
            "other_electric_load_enabled": self.other_electric_load_enabled,
            "net_power_kw": self.net_power,
            "net_reactive_power_kvar": self.net_reactive_power_kvar,
            "electricity_bus_id": self.electricity_bus_id,
            "dhw_demand_kwh_th": self.dhw_demand_kwh_th,
            "thermal_storage_requested_charge_power_kw_th": self.thermal_storage_requested_charge_power_kw_th,
            "thermal_storage_requested_discharge_power_kw_th": self.thermal_storage_requested_discharge_power_kw_th,
            "thermal_storage_actual_charge_power_kw_th": self.thermal_storage_actual_charge_power_kw_th,
            "thermal_storage_actual_discharge_power_kw_th": self.thermal_storage_actual_discharge_power_kw_th,
            "local_dhw_supplied_kwh_th": self.local_dhw_supplied_kwh_th,
            "dhw_shortage_after_local_kwh_th": self.dhw_shortage_after_local_kwh_th,
            "community_dhw_requested_kwh_th": self.community_dhw_requested_kwh_th,
            "community_dhw_supplied_kwh_th": self.community_dhw_supplied_kwh_th,
            "total_dhw_supplied_kwh_th": self.total_dhw_supplied_kwh_th,
            "unmet_dhw_demand_kwh_th": self.unmet_dhw_demand_kwh_th,
            "components": {
                name: component.get_state()
                for name, component in self.components.items()
            },
        }
