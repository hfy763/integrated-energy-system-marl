"""Decode normalized agent actions into existing physical commands."""

from math import isfinite
from typing import Mapping, Sequence

from ..components import (
    BatteryCommand,
    ElectricityBalanceInput,
    HVACCommand,
    ThermalStorageCommand,
)
from ..exceptions import ParameterValidationError
from ..hierarchy.building import Building, BuildingCommand
from ..hierarchy.community import Community, CommunityCommand
from ..network.electricity import estimate_reactive_power_kvar


BUILDING_ACTION_DIM = 4
BUILDING_BATTERY_ACTION_INDEX = 1
COMMUNITY_BATTERY_ACTION_INDEX = 0


def _validated_action(
    action: Sequence[float],
    expected_dim: int,
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
) -> tuple[float, ...]:
    values = tuple(float(value) for value in action)
    if len(values) != expected_dim:
        raise ParameterValidationError(
            f"Action dimension {len(values)} does not match {expected_dim}."
        )
    if not all(isfinite(value) for value in values):
        raise ParameterValidationError("Action contains NaN or Inf.")
    for value, lower, upper in zip(values, lower_bounds, upper_bounds):
        if not lower <= value <= upper:
            raise ParameterValidationError(
                f"Action value {value} is outside [{lower}, {upper}]."
            )
    return values


def decode_building_action(
    action: Sequence[float],
    building: Building,
) -> BuildingCommand:
    values = _validated_action(
        action,
        BUILDING_ACTION_DIM,
        (-1.0, -1.0, 0.0, 0.0),
        (1.0, 1.0, 1.0, 1.0),
    )
    hvac_action, battery_action, charge_action, discharge_action = values
    hvac_mode = (
        "heating" if hvac_action > 0 else "cooling" if hvac_action < 0 else "off"
    )
    hvac = HVACCommand(hvac_mode, abs(hvac_action))

    battery_command = BatteryCommand(battery_action)
    tank = building.components["thermal_storage"]
    thermal_storage = ThermalStorageCommand(
        charge_power_kw_th=(charge_action * tank.parameters["max_charge_power"]),
        discharge_power_kw_th=(
            discharge_action * tank.parameters["max_discharge_power"]
        ),
    )
    return BuildingCommand(
        hvac=hvac,
        battery=battery_command,
        thermal_storage=thermal_storage,
    )


def decode_community_action(
    action: Sequence[float],
    community: Community,
    building_commands: Mapping[str, BuildingCommand],
    dt_hours: float,
) -> CommunityCommand:
    building_names = list(community.buildings)
    expected_dim = 2 + len(building_names)
    values = _validated_action(
        action,
        expected_dim,
        (-1.0, 0.0, *(0.0 for _ in building_names)),
        (1.0, 1.0, *(1.0 for _ in building_names)),
    )
    battery_action, charge_action = values[:2]
    public_battery_command = BatteryCommand(battery_action)
    public_tank = community.components["thermal_storage"]
    public_thermal_storage = ThermalStorageCommand(
        charge_power_kw_th=(charge_action * public_tank.parameters["max_charge_power"])
    )

    allocation_reference_kwh_th = (
        public_tank.parameters["max_discharge_power"] * dt_hours
    )
    allocations = {}
    for building_name, normalized_action in zip(
        building_names,
        values[2:],
    ):
        allocations[building_name] = normalized_action * allocation_reference_kwh_th

    return CommunityCommand(
        building_commands=building_commands,
        public_battery=public_battery_command,
        public_thermal_storage=public_thermal_storage,
        community_dhw_allocations=allocations,
    )


def building_candidate_power(
    building: Building,
    inputs,
    command: BuildingCommand,
    dt_hours: float,
) -> tuple[float, float]:
    hvac = building.components["hvac"]
    hvac_electric_power = (
        0.0
        if command.hvac.mode == "off"
        else hvac.parameters[
            "rated_heating_input_power"
            if command.hvac.mode == "heating"
            else "rated_cooling_input_power"
        ]
        * command.hvac.operating_fraction
    )
    tank = building.components["thermal_storage"]
    tank_charge = min(
        command.thermal_storage.charge_power_kw_th,
        tank.available_charge_kw_th(dt_hours),
    )
    tank_electric_power = tank_charge / tank.parameters["conversion_efficiency"]
    other_load = (
        inputs.other_electric_load_power
        if building.other_electric_load_enabled
        else 0.0
    )
    pv_available = building.components["photovoltaic"].available_power_kw(
        inputs.component_inputs["photovoltaic"].diffuse_solar_irradiance,
        inputs.component_inputs["photovoltaic"].direct_solar_irradiance,
    )
    local_net_power = (
        other_load + hvac_electric_power + tank_electric_power - pv_available
    )
    battery = building.components["battery"]
    battery_charge, battery_discharge = battery.calculate_power(
        command.battery,
        ElectricityBalanceInput(local_net_power),
        dt_hours,
    )
    net_power = local_net_power + battery_charge - battery_discharge
    reactive_power = estimate_reactive_power_kvar(
        other_load + hvac_electric_power + tank_electric_power,
        building.default_power_factor,
    )
    return net_power, reactive_power


def community_candidate_power(
    community: Community,
    inputs,
    command: CommunityCommand,
    dt_hours: float,
) -> tuple[float, float]:
    building_powers = [
        building_candidate_power(
            building,
            inputs.building_inputs[building_name],
            command.building_commands[building_name],
            dt_hours,
        )
        for building_name, building in community.buildings.items()
    ]

    public_tank = community.components["thermal_storage"]
    public_tank_charge = min(
        command.public_thermal_storage.charge_power_kw_th,
        public_tank.available_charge_kw_th(dt_hours),
    )
    public_tank_electric_power = (
        public_tank_charge / public_tank.parameters["conversion_efficiency"]
    )
    public_pv_available = community.components["photovoltaic"].available_power_kw(
        inputs.component_inputs["photovoltaic"].diffuse_solar_irradiance,
        inputs.component_inputs["photovoltaic"].direct_solar_irradiance,
    )
    local_net_power = (
        sum(power for power, _ in building_powers)
        + public_tank_electric_power
        - public_pv_available
    )
    public_battery = community.components["battery"]
    public_battery_charge, public_battery_discharge = public_battery.calculate_power(
        command.public_battery,
        ElectricityBalanceInput(local_net_power),
        dt_hours,
    )
    public_net_power = (
        public_tank_electric_power
        + public_battery_charge
        - public_battery_discharge
        - public_pv_available
    )
    public_reactive_power = estimate_reactive_power_kvar(
        public_tank_electric_power,
        community.default_power_factor,
    )
    return (
        sum(power for power, _ in building_powers) + public_net_power,
        sum(power for _, power in building_powers) + public_reactive_power,
    )
