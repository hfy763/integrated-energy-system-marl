"""Normalized observation vectors for building and community agents."""

from datetime import datetime
from typing import Any, Mapping, Sequence

from ..config.parameters import (
    BUILDING_PARAMETERS,
    COMMUNITY_TYPE_ORDER,
)
from ..hierarchy.building import Building, BuildingInputs
from ..hierarchy.community import Community, CommunityInputs
from ..network.ieee13 import COMMUNITY_CONNECTIONS


VOLTAGE_OBSERVATION_REFERENCE_PU = 1.0
VOLTAGE_OBSERVATION_SCALE_PU = 0.05
VOLTAGE_OBSERVATION_DIM = 2 + 2 * len(COMMUNITY_CONNECTIONS)
ACTOR_VOLTAGE_OBSERVATION_DIM = VOLTAGE_OBSERVATION_DIM

BUILDING_OBSERVATION_DIM = 20 + ACTOR_VOLTAGE_OBSERVATION_DIM
COMMUNITY_OBSERVATION_DIM = 12 + 3 * 2 + ACTOR_VOLTAGE_OBSERVATION_DIM
COMMUNITY_OBSERVATION_DIM_BY_TYPE = {
    "residential": COMMUNITY_OBSERVATION_DIM,
    "commercial": COMMUNITY_OBSERVATION_DIM,
    "office": COMMUNITY_OBSERVATION_DIM,
}
_COMMUNITY_VOLTAGE_INDICES = {
    connection.community: (2 + 2 * index, 3 + 2 * index)
    for index, connection in enumerate(COMMUNITY_CONNECTIONS)
}

INDOOR_TEMPERATURE_MIN = 24.0
INDOOR_TEMPERATURE_MAX = 27.0
OUTDOOR_TEMPERATURE_MIN = -4.2
OUTDOOR_TEMPERATURE_MAX = 37.3
OTHER_ELECTRIC_LOAD_REFERENCE_KW = 50.0
DHW_DEMAND_REFERENCE_KWH_TH = 8.0
COMMUNITY_NET_POWER_POSITIVE_REFERENCE_KW = 90.0
COMMUNITY_NET_POWER_NEGATIVE_REFERENCE_KW = 15.0

_HVAC_HEATING_INPUT_POWER_MAX = max(
    parameters["components"]["hvac"]["rated_heating_input_power"]
    for parameters in BUILDING_PARAMETERS.values()
)
_HVAC_COOLING_INPUT_POWER_MAX = max(
    parameters["components"]["hvac"]["rated_cooling_input_power"]
    for parameters in BUILDING_PARAMETERS.values()
)
_HVAC_HEATING_CAPACITY_MAX = max(
    parameters["components"]["hvac"]["rated_heating_capacity"]
    for parameters in BUILDING_PARAMETERS.values()
)
_HVAC_COOLING_CAPACITY_MAX = max(
    parameters["components"]["hvac"]["rated_cooling_capacity"]
    for parameters in BUILDING_PARAMETERS.values()
)
_PV_AC_OUTPUT_LIMIT_MAX = max(
    parameters["components"]["photovoltaic"]["ac_output_limit"]
    for parameters in BUILDING_PARAMETERS.values()
)
_BATTERY_CHARGE_POWER_MAX = max(
    parameters["components"]["battery"]["max_charge_power"]
    for parameters in BUILDING_PARAMETERS.values()
)
_BATTERY_DISCHARGE_POWER_MAX = max(
    parameters["components"]["battery"]["max_discharge_power"]
    for parameters in BUILDING_PARAMETERS.values()
)
_TANK_CHARGE_POWER_MAX = max(
    parameters["components"]["thermal_storage"]["max_charge_power"]
    for parameters in BUILDING_PARAMETERS.values()
)
_TANK_DISCHARGE_POWER_MAX = max(
    parameters["components"]["thermal_storage"]["max_discharge_power"]
    for parameters in BUILDING_PARAMETERS.values()
)


def _time_fraction(timestamp: datetime) -> float:
    seconds = (
        timestamp.hour * 3600
        + timestamp.minute * 60
        + timestamp.second
        + timestamp.microsecond / 1_000_000
    )
    return seconds / 86400


def _indoor_temperature_observation(indoor_temperature: float) -> float:
    return (indoor_temperature - INDOOR_TEMPERATURE_MIN) / (
        INDOOR_TEMPERATURE_MAX - INDOOR_TEMPERATURE_MIN
    )


def _building_type_observation(community: Community) -> float:
    community_type_code = COMMUNITY_TYPE_ORDER.index(
        community.parameters["community_type"]
    )
    return community_type_code / (len(COMMUNITY_TYPE_ORDER) - 1)


def normalize_voltage_pu(voltage_pu: float) -> float:
    return (
        float(voltage_pu) - VOLTAGE_OBSERVATION_REFERENCE_PU
    ) / VOLTAGE_OBSERVATION_SCALE_PU


def voltage_observation(power_flow: Mapping[str, Any]) -> tuple[float, ...]:
    bus_voltages = power_flow["bus_voltages"]
    all_voltages = [
        float(voltage)
        for bus_voltage in bus_voltages.values()
        for voltage in bus_voltage["magnitude_pu"]
    ]
    values = [
        normalize_voltage_pu(min(all_voltages)),
        normalize_voltage_pu(max(all_voltages)),
    ]
    for connection in COMMUNITY_CONNECTIONS:
        interface_voltages = bus_voltages[connection.bus]["magnitude_pu"]
        values.extend(
            (
                normalize_voltage_pu(min(interface_voltages)),
                normalize_voltage_pu(max(interface_voltages)),
            )
        )
    return tuple(values)


def _actor_voltage_observation(
    voltage_state: Sequence[float],
    community: Community,
) -> tuple[float, ...]:
    minimum_index, maximum_index = _COMMUNITY_VOLTAGE_INDICES[community.name]
    values = [
        float(voltage_state[0]),
        float(voltage_state[1]),
        float(voltage_state[minimum_index]),
        float(voltage_state[maximum_index]),
    ]
    for name, (other_minimum_index, other_maximum_index) in (
        _COMMUNITY_VOLTAGE_INDICES.items()
    ):
        if name == community.name:
            continue
        values.extend(
            (
                float(voltage_state[other_minimum_index]),
                float(voltage_state[other_maximum_index]),
            )
        )
    return tuple(values)


def normalize_building_net_power(building_net_power_kw: float) -> float:
    reference = (
        COMMUNITY_NET_POWER_POSITIVE_REFERENCE_KW
        if building_net_power_kw >= 0.0
        else COMMUNITY_NET_POWER_NEGATIVE_REFERENCE_KW
    )
    return building_net_power_kw / reference


def normalize_local_dhw_supply(
    local_dhw_supplied_kwh_th: float,
    dt_hours: float,
) -> float:
    reference = _TANK_DISCHARGE_POWER_MAX * dt_hours
    return local_dhw_supplied_kwh_th / reference


def building_observation(
    building: Building,
    inputs: BuildingInputs,
    timestamp: datetime,
    *,
    community: Community,
    dt_hours: float,
    voltage_state: Sequence[float],
) -> tuple[float, ...]:
    hvac = building.components["hvac"]
    battery = building.components["battery"]
    tank = building.components["thermal_storage"]
    photovoltaic = building.components["photovoltaic"]
    community_battery = community.components["battery"]
    community_tank = community.components["thermal_storage"]
    pv_available = photovoltaic.available_power_kw(
        inputs.component_inputs["photovoltaic"].diffuse_solar_irradiance,
        inputs.component_inputs["photovoltaic"].direct_solar_irradiance,
    )

    return tuple(
        float(value)
        for value in (
            _indoor_temperature_observation(building.indoor_temperature),
            (inputs.outdoor_temperature - OUTDOOR_TEMPERATURE_MIN)
            / (OUTDOOR_TEMPERATURE_MAX - OUTDOOR_TEMPERATURE_MIN),
            inputs.other_electric_load_power / OTHER_ELECTRIC_LOAD_REFERENCE_KW,
            pv_available / photovoltaic.parameters["ac_output_limit"],
            battery.energy / battery.parameters["capacity"],
            tank.energy / tank.parameters["effective_capacity"],
            inputs.dhw_demand_kwh_th / DHW_DEMAND_REFERENCE_KWH_TH,
            _time_fraction(timestamp),
            _building_type_observation(community),
            hvac.parameters["rated_heating_input_power"]
            / _HVAC_HEATING_INPUT_POWER_MAX,
            hvac.parameters["rated_cooling_input_power"]
            / _HVAC_COOLING_INPUT_POWER_MAX,
            hvac.parameters["rated_heating_capacity"] / _HVAC_HEATING_CAPACITY_MAX,
            hvac.parameters["rated_cooling_capacity"] / _HVAC_COOLING_CAPACITY_MAX,
            photovoltaic.parameters["ac_output_limit"] / _PV_AC_OUTPUT_LIMIT_MAX,
            battery.available_charge_power_kw(dt_hours)
            / _BATTERY_CHARGE_POWER_MAX,
            battery.available_discharge_power_kw(dt_hours)
            / _BATTERY_DISCHARGE_POWER_MAX,
            tank.available_charge_kw_th(dt_hours) / _TANK_CHARGE_POWER_MAX,
            tank.available_discharge_kw_th(dt_hours) / _TANK_DISCHARGE_POWER_MAX,
            community_battery.energy / community_battery.parameters["capacity"],
            community_tank.energy / community_tank.parameters["effective_capacity"],
            *_actor_voltage_observation(voltage_state, community),
        )
    )


def community_observation(
    community: Community,
    inputs: CommunityInputs,
    timestamp: datetime,
    *,
    dt_hours: float,
    voltage_state: Sequence[float],
) -> tuple[float, ...]:
    public_battery = community.components["battery"]
    public_tank = community.components["thermal_storage"]
    public_pv = community.components["photovoltaic"]
    pv_input = inputs.component_inputs["photovoltaic"]
    public_pv_available = public_pv.available_power_kw(
        pv_input.diffuse_solar_irradiance,
        pv_input.direct_solar_irradiance,
    )

    building_batteries = [
        building.components["battery"] for building in community.buildings.values()
    ]
    building_battery_energy_sum = sum(battery.energy for battery in building_batteries)
    building_battery_available_charge_power_sum = sum(
        battery.available_charge_power_kw(dt_hours) for battery in building_batteries
    )
    building_battery_available_discharge_power_sum = sum(
        battery.available_discharge_power_kw(dt_hours) for battery in building_batteries
    )
    building_battery_capacity_sum = sum(
        battery.parameters["capacity"] for battery in building_batteries
    )
    building_battery_charge_capacity_sum = sum(
        battery.parameters["max_charge_power"] for battery in building_batteries
    )
    building_battery_discharge_capacity_sum = sum(
        battery.parameters["max_discharge_power"] for battery in building_batteries
    )
    building_net_power_sum = sum(
        building.net_power for building in community.buildings.values()
    )
    values = [
        public_pv_available / public_pv.parameters["ac_output_limit"],
        public_battery.energy / public_battery.parameters["capacity"],
        public_battery.available_charge_power_kw(dt_hours)
        / public_battery.parameters["max_charge_power"],
        public_battery.available_discharge_power_kw(dt_hours)
        / public_battery.parameters["max_discharge_power"],
        public_tank.energy / public_tank.parameters["effective_capacity"],
        public_tank.available_charge_kw_th(dt_hours)
        / public_tank.parameters["max_charge_power"],
        public_tank.available_discharge_kw_th(dt_hours)
        / public_tank.parameters["max_discharge_power"],
        normalize_building_net_power(building_net_power_sum),
        _time_fraction(timestamp),
        building_battery_energy_sum / building_battery_capacity_sum,
        building_battery_available_charge_power_sum
        / building_battery_charge_capacity_sum,
        building_battery_available_discharge_power_sum
        / building_battery_discharge_capacity_sum,
    ]
    for building in community.buildings.values():
        values.extend(
            (
                _indoor_temperature_observation(building.indoor_temperature),
                building.dhw_demand_kwh_th / DHW_DEMAND_REFERENCE_KWH_TH,
                normalize_local_dhw_supply(
                    building.local_dhw_supplied_kwh_th,
                    dt_hours,
                ),
            )
        )
    values.extend(_actor_voltage_observation(voltage_state, community))

    return tuple(float(value) for value in values)
