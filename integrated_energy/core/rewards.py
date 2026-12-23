"""Building and community multi-agent reward calculation."""

from typing import Any, Mapping

from ..config.parameters import REWARD_PARAMETERS
from ..hierarchy.city import City


def _reward_agent_count(city: City) -> int:
    return sum(len(community.buildings) for community in city.communities.values()) + len(
        city.communities
    )


def _grid_import_cost(
    city_state: Mapping[str, Any],
    dt_hours: float,
) -> dict[str, float]:
    grid_import_power_kw = float(city_state["grid_import_power_kw"])
    grid_import_energy_kwh = grid_import_power_kw * dt_hours
    reference_power_kw = float(REWARD_PARAMETERS["grid_import_reference_power_kw"])
    reference_energy_kwh = reference_power_kw * dt_hours
    normalized_grid_import = grid_import_energy_kwh / reference_energy_kwh
    weighted_cost = (
        REWARD_PARAMETERS["weights"]["grid_import"] * normalized_grid_import
    )
    return {
        "grid_import_power_kw": grid_import_power_kw,
        "grid_import_energy_kwh": grid_import_energy_kwh,
        "grid_import_reference_power_kw": reference_power_kw,
        "grid_import_reference_energy_kwh": reference_energy_kwh,
        "normalized_grid_import": normalized_grid_import,
        "grid_import_cost": weighted_cost,
    }


def _voltage_safety_cost(
    city_state: Mapping[str, Any],
    agent_count: int,
) -> dict[str, float | int | bool]:
    power_flow = city_state["electricity_network"]["ieee13_power_flow"]
    values = [
        float(value)
        for bus_voltage in power_flow["bus_voltages"].values()
        for value in bus_voltage["magnitude_pu"]
    ]
    minimum = float(REWARD_PARAMETERS["voltage_safety_min_pu"])
    maximum = float(REWARD_PARAMETERS["voltage_safety_max_pu"])
    weight = float(REWARD_PARAMETERS["voltage_safety_weight"])
    cost_multiplier = float(
        REWARD_PARAMETERS["voltage_safety_cost_multiplier"]
    )
    low_count = sum(value < minimum for value in values)
    high_count = sum(value > maximum for value in values)
    violation_cost = sum(
        max(0.0, minimum - value) ** 2 + max(0.0, value - maximum) ** 2
        for value in values
    )
    weighted_cost = weight * cost_multiplier * violation_cost
    return {
        "minimum_voltage_pu": min(values),
        "maximum_voltage_pu": max(values),
        "voltage_violation_cost": violation_cost,
        "low_voltage_phase_count": low_count,
        "high_voltage_phase_count": high_count,
        "voltage_violation": bool(low_count or high_count),
        "voltage_safety_weight": weight,
        "voltage_safety_cost_multiplier": cost_multiplier,
        "voltage_safety_cost": weighted_cost,
        "voltage_safety_cost_per_agent": weighted_cost / agent_count,
    }


def _dhw_components(
    building_state: Mapping[str, Any],
) -> dict[str, float]:
    demand_kwh_th = float(building_state["dhw_demand_kwh_th"])
    supplied_kwh_th = float(building_state["total_dhw_supplied_kwh_th"])
    unmet_kwh_th = float(building_state["unmet_dhw_demand_kwh_th"])
    tolerance_ratio = float(REWARD_PARAMETERS["dhw_over_supply_tolerance_ratio"])
    tolerance_kwh_th = tolerance_ratio * demand_kwh_th
    excess_kwh_th = max(
        0.0,
        supplied_kwh_th - demand_kwh_th - tolerance_kwh_th,
    )

    if demand_kwh_th > 0.0:
        normalized_unmet = unmet_kwh_th / demand_kwh_th
        normalized_excess = excess_kwh_th / demand_kwh_th
    elif supplied_kwh_th > 0.0:
        zero_demand_reference_kwh_th = float(
            REWARD_PARAMETERS["dhw_zero_demand_reference_kwh_th"]
        )
        zero_demand_excess_multiplier = float(
            REWARD_PARAMETERS["dhw_zero_demand_excess_multiplier"]
        )
        normalized_unmet = 0.0
        normalized_excess = (
            zero_demand_excess_multiplier
            * supplied_kwh_th
            / zero_demand_reference_kwh_th
        )
    else:
        normalized_unmet = 0.0
        normalized_excess = 0.0

    return {
        "demand_kwh_th": demand_kwh_th,
        "supplied_kwh_th": supplied_kwh_th,
        "unmet_kwh_th": unmet_kwh_th,
        "tolerance_kwh_th": tolerance_kwh_th,
        "excess_kwh_th": excess_kwh_th,
        "normalized_unmet": normalized_unmet,
        "normalized_excess": normalized_excess,
    }


def calculate_rewards(
    city: City,
    city_state: Mapping[str, Any],
    dt_hours: float,
) -> dict[str, Any]:
    """Calculate all rewards from the final state of one completed step."""
    weights = REWARD_PARAMETERS["weights"]
    agent_count = _reward_agent_count(city)
    shared_cost_ratio = 1.0 / agent_count
    grid_import = _grid_import_cost(city_state, dt_hours)
    voltage_safety = _voltage_safety_cost(city_state, agent_count)
    normalized_grid_import_total = grid_import["normalized_grid_import"]
    normalized_grid_import_per_agent = (
        normalized_grid_import_total * shared_cost_ratio
    )
    grid_import_cost_total = grid_import["grid_import_cost"]
    grid_import_cost_per_agent = grid_import_cost_total * shared_cost_ratio
    voltage_normalized_total = float(
        voltage_safety["voltage_violation_cost"]
    )
    voltage_normalized_per_agent = (
        voltage_normalized_total * shared_cost_ratio
    )
    voltage_safety_cost = float(voltage_safety["voltage_safety_cost"])
    voltage_safety_per_agent = voltage_safety_cost * shared_cost_ratio
    normalized_shared_total = (
        normalized_grid_import_total + voltage_normalized_total
    )
    normalized_shared_per_agent = (
        normalized_shared_total * shared_cost_ratio
    )
    shared_cost_total = grid_import_cost_total + voltage_safety_cost
    shared_cost_per_agent = grid_import_cost_per_agent + voltage_safety_per_agent
    dhw_building_ratio = float(REWARD_PARAMETERS["dhw_building_sharing_ratio"])
    dhw_community_ratio = float(REWARD_PARAMETERS["dhw_community_sharing_ratio"])
    raw_grid_import = {
        "grid_import_power_kw": grid_import["grid_import_power_kw"],
        "grid_import_energy_kwh": grid_import["grid_import_energy_kwh"],
        "grid_import_reference_power_kw": grid_import[
            "grid_import_reference_power_kw"
        ],
        "grid_import_reference_energy_kwh": grid_import[
            "grid_import_reference_energy_kwh"
        ],
        "normalized_grid_import": normalized_grid_import_total,
    }

    building_rewards = {}
    community_rewards = {}
    for community_name, community_state in city_state["communities"].items():
        building_rewards[community_name] = {}
        community_dhw_normalized_unmet = 0.0
        community_dhw_normalized_excess = 0.0
        community_dhw_demand = 0.0
        community_dhw_supplied = 0.0
        community_dhw_unmet = 0.0
        community_dhw_tolerance = 0.0
        community_dhw_excess = 0.0

        for building_name, building_state in community_state["buildings"].items():
            hvac_power_kw_e = float(
                building_state["components"]["hvac"]["electric_power_kw_e"]
            )
            tank_power_kw_e = float(
                building_state["components"]["thermal_storage"]["electric_power_kw_e"]
            )
            controllable_power_kw = hvac_power_kw_e + tank_power_kw_e
            controllable_energy_kwh = controllable_power_kw * dt_hours

            dhw = _dhw_components(building_state)
            dhw_unmet_before_sharing = weights["dhw_unmet"] * dhw["normalized_unmet"]
            dhw_excess_before_sharing = weights["dhw_excess"] * dhw["normalized_excess"]
            normalized_dhw_unmet = dhw["normalized_unmet"] * dhw_building_ratio
            normalized_dhw_excess = dhw["normalized_excess"] * dhw_building_ratio
            dhw_unmet_cost = weights["dhw_unmet"] * normalized_dhw_unmet
            dhw_excess_cost = weights["dhw_excess"] * normalized_dhw_excess

            temperature_min = float(
                city.communities[community_name]
                .buildings[building_name]
                .parameters["temperature_min"]
            )
            temperature_max = float(
                city.communities[community_name]
                .buildings[building_name]
                .parameters["temperature_max"]
            )
            below_deg_c = max(
                0.0,
                float(building_state["comfort_violation"]["below_deg_c"]),
            )
            above_deg_c = max(
                0.0,
                float(building_state["comfort_violation"]["above_deg_c"]),
            )
            comfort_deviation_energy = (below_deg_c + above_deg_c) * dt_hours
            normalized_comfort = comfort_deviation_energy / (
                (temperature_max - temperature_min) * dt_hours
            )
            comfort_cost = weights["comfort"] * normalized_comfort

            total_cost = (
                shared_cost_per_agent
                + dhw_unmet_cost
                + dhw_excess_cost
                + comfort_cost
            )
            building_rewards[community_name][building_name] = {
                "electricity_cost": grid_import_cost_per_agent,
                "grid_import_cost": grid_import_cost_per_agent,
                "shared_cost": shared_cost_per_agent,
                "voltage_safety_cost": voltage_safety_per_agent,
                "dhw_unmet_cost": dhw_unmet_cost,
                "dhw_excess_cost": dhw_excess_cost,
                "comfort_cost": comfort_cost,
                "total_cost": total_cost,
                "reward": -total_cost,
                "raw": {
                    "hvac_electric_power_kw_e": hvac_power_kw_e,
                    "thermal_storage_electric_power_kw_e": tank_power_kw_e,
                    "controllable_electric_power_kw": controllable_power_kw,
                    "controllable_electric_energy_kwh": controllable_energy_kwh,
                    **dhw,
                    "indoor_temperature_deg_c": float(
                        building_state["indoor_temperature_deg_c"]
                    ),
                    "comfort_below_deg_c": below_deg_c,
                    "comfort_above_deg_c": above_deg_c,
                    "comfort_deviation_energy_deg_c_hour": (comfort_deviation_energy),
                    **raw_grid_import,
                },
                "normalized": {
                    "grid_import_total": normalized_grid_import_total,
                    "grid_import": normalized_grid_import_per_agent,
                    "voltage_safety_total": voltage_normalized_total,
                    "voltage_safety": voltage_normalized_per_agent,
                    "shared_total": normalized_shared_total,
                    "shared": normalized_shared_per_agent,
                    "dhw_unmet_total": dhw["normalized_unmet"],
                    "dhw_unmet": normalized_dhw_unmet,
                    "dhw_excess_total": dhw["normalized_excess"],
                    "dhw_excess": normalized_dhw_excess,
                    "comfort": normalized_comfort,
                },
                "weighted": {
                    "grid_import_total": grid_import_cost_total,
                    "grid_import": grid_import_cost_per_agent,
                    "voltage_safety_total": voltage_safety_cost,
                    "voltage_safety": voltage_safety_per_agent,
                    "shared_total": shared_cost_total,
                    "shared": shared_cost_per_agent,
                    "dhw_unmet_before_sharing": (dhw_unmet_before_sharing),
                    "dhw_unmet": dhw_unmet_cost,
                    "dhw_excess_before_sharing": (dhw_excess_before_sharing),
                    "dhw_excess": dhw_excess_cost,
                    "comfort": comfort_cost,
                },
                "sharing": {
                    "shared_cost_ratio": shared_cost_ratio,
                    "dhw_building_ratio": dhw_building_ratio,
                },
            }

            community_dhw_normalized_unmet += dhw["normalized_unmet"]
            community_dhw_normalized_excess += dhw["normalized_excess"]
            community_dhw_demand += dhw["demand_kwh_th"]
            community_dhw_supplied += dhw["supplied_kwh_th"]
            community_dhw_unmet += dhw["unmet_kwh_th"]
            community_dhw_tolerance += dhw["tolerance_kwh_th"]
            community_dhw_excess += dhw["excess_kwh_th"]

        public_tank_power_kw_e = float(
            community_state["components"]["thermal_storage"]["electric_power_kw_e"]
        )
        public_controllable_energy_kwh = public_tank_power_kw_e * dt_hours
        community_dhw_normalized_unmet_share = (
            community_dhw_normalized_unmet * dhw_community_ratio
        )
        community_dhw_normalized_excess_share = (
            community_dhw_normalized_excess * dhw_community_ratio
        )
        community_dhw_unmet_cost = (
            weights["dhw_unmet"] * community_dhw_normalized_unmet_share
        )
        community_dhw_excess_cost = (
            weights["dhw_excess"] * community_dhw_normalized_excess_share
        )
        community_total_cost = (
            shared_cost_per_agent
            + community_dhw_unmet_cost
            + community_dhw_excess_cost
        )
        community_rewards[community_name] = {
            "electricity_cost": grid_import_cost_per_agent,
            "grid_import_cost": grid_import_cost_per_agent,
            "shared_cost": shared_cost_per_agent,
            "voltage_safety_cost": voltage_safety_per_agent,
            "dhw_unmet_cost": community_dhw_unmet_cost,
            "dhw_excess_cost": community_dhw_excess_cost,
            "total_cost": community_total_cost,
            "reward": -community_total_cost,
            "raw": {
                "controllable_electric_power_kw": public_tank_power_kw_e,
                "controllable_electric_energy_kwh": (public_controllable_energy_kwh),
                "dhw_demand_kwh_th": community_dhw_demand,
                "dhw_supplied_kwh_th": community_dhw_supplied,
                "dhw_unmet_kwh_th": community_dhw_unmet,
                "dhw_tolerance_kwh_th": community_dhw_tolerance,
                "dhw_excess_kwh_th": community_dhw_excess,
                **raw_grid_import,
            },
            "normalized": {
                "grid_import_total": normalized_grid_import_total,
                "grid_import": normalized_grid_import_per_agent,
                "voltage_safety_total": voltage_normalized_total,
                "voltage_safety": voltage_normalized_per_agent,
                "shared_total": normalized_shared_total,
                "shared": normalized_shared_per_agent,
                "dhw_unmet_total": community_dhw_normalized_unmet,
                "dhw_unmet": community_dhw_normalized_unmet_share,
                "dhw_excess_total": community_dhw_normalized_excess,
                "dhw_excess": community_dhw_normalized_excess_share,
            },
            "weighted": {
                "grid_import_total": grid_import_cost_total,
                "grid_import": grid_import_cost_per_agent,
                "voltage_safety_total": voltage_safety_cost,
                "voltage_safety": voltage_safety_per_agent,
                "shared_total": shared_cost_total,
                "shared": shared_cost_per_agent,
                "dhw_unmet_before_sharing": (
                    weights["dhw_unmet"] * community_dhw_normalized_unmet
                ),
                "dhw_unmet": community_dhw_unmet_cost,
                "dhw_excess_before_sharing": (
                    weights["dhw_excess"] * community_dhw_normalized_excess
                ),
                "dhw_excess": community_dhw_excess_cost,
            },
            "sharing": {
                "shared_cost_ratio": shared_cost_ratio,
                "dhw_community_ratio": dhw_community_ratio,
            },
        }

    building_total_cost = sum(
        reward["total_cost"]
        for community in building_rewards.values()
        for reward in community.values()
    )
    community_total_cost = sum(
        reward["total_cost"] for reward in community_rewards.values()
    )
    all_agent_total_cost = building_total_cost + community_total_cost
    local_total_cost = sum(
        reward["dhw_unmet_cost"]
        + reward["dhw_excess_cost"]
        + reward.get("comfort_cost", 0.0)
        for community in building_rewards.values()
        for reward in community.values()
    ) + sum(
        reward["dhw_unmet_cost"] + reward["dhw_excess_cost"]
        for reward in community_rewards.values()
    )
    return {
        "buildings": building_rewards,
        "communities": community_rewards,
        "city": {
            **grid_import,
            **voltage_safety,
            "unserved_power_kw": float(city_state["unserved_power_kw"]),
            "agent_count": agent_count,
            "shared_cost_ratio": shared_cost_ratio,
            "grid_import_cost": grid_import_cost_total,
            "grid_import_cost_per_agent": grid_import_cost_per_agent,
            "grid_import_normalized_cost": normalized_grid_import_total,
            "grid_import_weighted_cost": grid_import_cost_total,
            "voltage_safety_normalized_cost": voltage_normalized_total,
            "voltage_safety_weighted_cost": voltage_safety_cost,
            "shared_cost": shared_cost_total,
            "shared_cost_total": shared_cost_total,
            "shared_cost_per_agent": shared_cost_per_agent,
            "total_cost": all_agent_total_cost,
            "grid_import_reference_components": REWARD_PARAMETERS[
                "grid_import_reference_components"
            ],
            "component_reference_power_kw": REWARD_PARAMETERS[
                "grid_import_reference_components"
            ]["component_reference_power_kw"],
            "other_load_reference_power_kw": REWARD_PARAMETERS[
                "grid_import_reference_components"
            ]["other_load_reference_power_kw"],
        },
        "total": {
            "building_total_cost": building_total_cost,
            "community_total_cost": community_total_cost,
            "local_total_cost": local_total_cost,
            "grid_import_cost": grid_import_cost_total,
            "grid_import_total_cost": grid_import_cost_total,
            "grid_import_cost_per_agent": grid_import_cost_per_agent,
            "voltage_safety_cost": voltage_safety_cost,
            "voltage_safety_cost_per_agent": voltage_safety_per_agent,
            "shared_cost": shared_cost_total,
            "shared_total_cost": shared_cost_total,
            "shared_cost_per_agent": shared_cost_per_agent,
            "total_cost": all_agent_total_cost,
            "all_agent_total_cost": all_agent_total_cost,
            "all_agent_total_reward": -all_agent_total_cost,
            "agent_count": agent_count,
        },
    }
