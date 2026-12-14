"""Standalone fixed-action physical-component test for the integrated city."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .marl.data import BUILDING_ORDER, MAPPODataSet
from .marl.rollout import create_environment
from .physics_test_cases import (
    STAGES,
    TEST_BUILDINGS,
    TEST_COMMUNITY,
    stage_for_step,
)

DEFAULT_DATA_DIRECTORY = "data"
DEFAULT_OUTPUT_DIRECTORY = "outputs/physics_test"
DEFAULT_START_INDEX = 5179
DEFAULT_STEPS = 24
DEFAULT_SEED = 0
TOLERANCE = 1e-8
STATUS_LABELS = {
    "pass": "通过",
    "fail": "未通过",
    "unable": "无法检查",
}


def _fixed_actions(env, step: int):
    stage = stage_for_step(step)
    building_actions = {
        agent_id: (0.0, 0.0, 0.0, 0.0) for agent_id in env.building_agent_ids
    }
    community_actions = {
        agent_id: (0.0, 0.0, 0.0, 0.0) for agent_id in env.community_agent_ids
    }
    for agent_id in env.building_agent_ids:
        info = env.agent_info[agent_id]
        if (
            info["community_name"] == TEST_COMMUNITY
            and info["building_name"] in TEST_BUILDINGS
        ):
            building_actions[agent_id] = stage["building_action"]
    office_community_agent_id = f"community:{TEST_COMMUNITY}"
    community_actions[office_community_agent_id] = stage["community_action"]
    return building_actions, community_actions, stage


def _capture_snapshot(
    env,
    time_step: int,
    timestamp: str,
    inputs,
) -> dict[str, Any]:
    city_state = env.get_state()["city"]
    buildings = {}
    for community_name, community in env.city.communities.items():
        for building_name, building in community.buildings.items():
            state = city_state["communities"][community_name]["buildings"][
                building_name
            ]
            components = state["components"]
            battery = components["battery"]
            hvac = components["hvac"]
            photovoltaic = components["photovoltaic"]
            tank = components["thermal_storage"]
            pv_input = (
                inputs[community_name]
                .building_inputs[building_name]
                .component_inputs["photovoltaic"]
            )
            pv_available = building.components["photovoltaic"].available_power_kw(
                pv_input.diffuse_solar_irradiance,
                pv_input.direct_solar_irradiance,
            )
            buildings[building_name] = {
                "community": community_name,
                "indoor_temperature_deg_c": state["indoor_temperature_deg_c"],
                "net_power_kw": state["net_power_kw"],
                "other_electric_load_power_kw": state["other_electric_load_power_kw"],
                "hvac_mode": hvac["mode"],
                "hvac_cooling_power_kw_th": hvac["cooling_power_kw_th"],
                "hvac_heating_power_kw_th": hvac["heating_power_kw_th"],
                "hvac_electric_power_kw_e": hvac["electric_power_kw_e"],
                "pv_available_power_kw": pv_available,
                "pv_generation_power_kw": photovoltaic["generation_power_kw"],
                "battery_soc_fraction": battery["soc_fraction"],
                "battery_energy_kwh": battery["energy_kwh"],
                "battery_charge_power_kw": battery["charge_power_kw"],
                "battery_discharge_power_kw": battery["discharge_power_kw"],
                "battery_available_charge_power_kw": building.components[
                    "battery"
                ].available_charge_power_kw(env.dt_hours),
                "tank_temperature_deg_c": tank["temperature_deg_c"],
                "tank_energy_kwh_th": tank["energy_kwh_th"],
                "tank_charge_power_kw_th": tank["actual_charge_power_kw_th"],
                "tank_discharge_power_kw_th": tank["actual_discharge_power_kw_th"],
                "tank_electric_power_kw_e": tank["electric_power_kw_e"],
                "tank_heat_loss_power_kw_th": tank["heat_loss_power_kw_th"],
                "dhw_demand_kwh_th": state["dhw_demand_kwh_th"],
                "local_dhw_supplied_kwh_th": state["local_dhw_supplied_kwh_th"],
                "community_dhw_requested_kwh_th": state[
                    "community_dhw_requested_kwh_th"
                ],
                "community_dhw_supplied_kwh_th": state["community_dhw_supplied_kwh_th"],
                "total_dhw_supplied_kwh_th": state["total_dhw_supplied_kwh_th"],
                "unmet_dhw_demand_kwh_th": state["unmet_dhw_demand_kwh_th"],
            }

    communities = {}
    for community_name, community in env.city.communities.items():
        state = city_state["communities"][community_name]
        components = state["components"]
        public_battery = components["battery"]
        public_pv = components["photovoltaic"]
        public_tank = components["thermal_storage"]
        pv_input = inputs[community_name].component_inputs["photovoltaic"]
        pv_available = community.components["photovoltaic"].available_power_kw(
            pv_input.diffuse_solar_irradiance,
            pv_input.direct_solar_irradiance,
        )
        allocation = state["dhw_allocation"]
        allocation_requested = (
            0.0 if allocation is None else allocation["total_requested_kwh_th"]
        )
        allocation_actual = (
            0.0 if allocation is None else allocation["total_actual_kwh_th"]
        )
        communities[community_name] = {
            "building_net_power_sum_kw": sum(
                building["net_power_kw"] for building in state["buildings"].values()
            ),
            "net_power_kw": state["net_power_kw"],
            "public_pv_available_power_kw": pv_available,
            "public_pv_generation_power_kw": public_pv["generation_power_kw"],
            "public_battery_soc_fraction": public_battery["soc_fraction"],
            "public_battery_energy_kwh": public_battery["energy_kwh"],
            "public_battery_charge_power_kw": public_battery["charge_power_kw"],
            "public_battery_discharge_power_kw": public_battery["discharge_power_kw"],
            "public_battery_available_charge_power_kw": community.components[
                "battery"
            ].available_charge_power_kw(env.dt_hours),
            "public_tank_temperature_deg_c": public_tank["temperature_deg_c"],
            "public_tank_energy_kwh_th": public_tank["energy_kwh_th"],
            "public_tank_charge_power_kw_th": public_tank["actual_charge_power_kw_th"],
            "public_tank_discharge_power_kw_th": public_tank[
                "actual_discharge_power_kw_th"
            ],
            "public_tank_electric_power_kw_e": public_tank["electric_power_kw_e"],
            "public_tank_heat_loss_power_kw_th": public_tank["heat_loss_power_kw_th"],
            "dhw_demand_kwh_th": state["dhw_total_demand_kwh_th"],
            "dhw_supply_kwh_th": state["dhw_total_supply_kwh_th"],
            "dhw_unmet_kwh_th": state["dhw_total_unmet_kwh_th"],
            "dhw_allocation_requested_kwh_th": allocation_requested,
            "dhw_allocation_actual_kwh_th": allocation_actual,
            "dhw_balance_residual_kwh_th": state["dhw_balance_residual_kwh_th"],
        }

    return {
        "time_step": time_step,
        "timestamp": timestamp,
        "buildings": buildings,
        "communities": communities,
        "city": {
            "net_power_kw": city_state["net_power_kw"],
            "grid_import_power_kw": city_state["grid_import_power_kw"],
            "grid_export_power_kw": city_state["grid_export_power_kw"],
            "curtailed_export_power_kw": city_state["curtailed_export_power_kw"],
            "unserved_power_kw": city_state["unserved_power_kw"],
        },
    }


def _run_component_simulation(
    dataset: MAPPODataSet,
    *,
    start_index: int,
    steps: int,
    seed: int,
):
    np.random.seed(seed)
    window = dataset.window(start_index, steps + 1)
    env = create_environment(window)
    step_inputs = env.pending_step_inputs
    records = [
        _capture_snapshot(
            env,
            0,
            window.external_data.timestamps[0].isoformat(),
            step_inputs,
        )
    ]
    transitions = []
    action_records = []
    final_result = None
    for step in range(steps):
        step_inputs = env.pending_step_inputs
        building_actions, community_actions, stage = _fixed_actions(env, step + 1)
        action_records.append(
            {
                "time_step": step + 1,
                "timestamp": window.external_data.timestamps[step].isoformat(),
                "stage": stage,
                "building_actions": building_actions,
                "community_actions": community_actions,
            }
        )
        env.step_building_agents(building_actions)
        final_result = env.step_community_agents(community_actions)
        transitions.append(
            {
                "step": step + 1,
                "inputs": step_inputs,
                "stage": stage,
                "building_actions": building_actions,
                "community_actions": community_actions,
            }
        )
        records.append(
            _capture_snapshot(
                env,
                step + 1,
                window.external_data.timestamps[step + 1].isoformat(),
                step_inputs,
            )
        )
    return env, records, transitions, action_records, final_result


def _field_unit(field: str) -> str:
    suffixes = (
        ("_fraction", "fraction"),
        ("_power_kw_th", "kW_th"),
        ("_power_kw_e", "kW_e"),
        ("_energy_kwh_th", "kWh_th"),
        ("_energy_kwh", "kWh"),
        ("_kwh_th", "kWh_th"),
        ("_kwh", "kWh"),
        ("_power_kw", "kW"),
        ("_temperature_deg_c", "degC"),
    )
    for suffix, unit in suffixes:
        if field.endswith(suffix):
            return unit
    return ""


def _device_for_field(scope: str, field: str) -> str:
    if scope == "city":
        return "city"
    if field.startswith("hvac"):
        return "hvac"
    if field.startswith("pv") or field.startswith("public_pv"):
        return "photovoltaic"
    if field.startswith("battery") or field.startswith("public_battery"):
        return "battery"
    if field.startswith("tank") or field.startswith("public_tank"):
        return "thermal_storage"
    if field.startswith("public_") and "dhw" not in field:
        return "public_system"
    return "building" if scope == "building" else "community"


def _write_trajectory_csv(records: list[dict[str, Any]], path: Path) -> None:
    columns = [
        "time_step",
        "timestamp",
        "scope",
        "community",
        "building",
        "agent_id",
        "device",
        "field",
        "value",
        "unit",
    ]
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for record in records:
            for building_name, values in record["buildings"].items():
                community_name = values["community"]
                for field, value in values.items():
                    if field == "community":
                        continue
                    writer.writerow(
                        {
                            "time_step": record["time_step"],
                            "timestamp": record["timestamp"],
                            "scope": "building",
                            "community": community_name,
                            "building": building_name,
                            "agent_id": f"building:{community_name}:{building_name}",
                            "device": _device_for_field("building", field),
                            "field": field,
                            "value": value,
                            "unit": _field_unit(field),
                        }
                    )
            for community_name, values in record["communities"].items():
                for field, value in values.items():
                    writer.writerow(
                        {
                            "time_step": record["time_step"],
                            "timestamp": record["timestamp"],
                            "scope": "community",
                            "community": community_name,
                            "building": "",
                            "agent_id": f"community:{community_name}",
                            "device": _device_for_field("community", field),
                            "field": field,
                            "value": value,
                            "unit": _field_unit(field),
                        }
                    )
            for field, value in record["city"].items():
                writer.writerow(
                    {
                        "time_step": record["time_step"],
                        "timestamp": record["timestamp"],
                        "scope": "city",
                        "community": "",
                        "building": "",
                        "agent_id": "city",
                        "device": "city",
                        "field": field,
                        "value": value,
                        "unit": _field_unit(field),
                    }
                )


def _write_action_csv(
    action_records: list[dict[str, Any]],
    env,
    path: Path,
) -> None:
    columns = [
        "time_step",
        "timestamp",
        "stage",
        "stage_object",
        "test_action",
        "agent_type",
        "community",
        "building",
        "agent_id",
        "action_0",
        "action_1",
        "action_2",
        "action_3",
    ]
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for record in action_records:
            stage = record["stage"]
            for agent_id in env.building_agent_ids:
                info = env.agent_info[agent_id]
                action = record["building_actions"][agent_id]
                writer.writerow(
                    {
                        "time_step": record["time_step"],
                        "timestamp": record["timestamp"],
                        "stage": stage["id"],
                        "stage_object": stage["object"],
                        "test_action": stage["action"],
                        "agent_type": "building",
                        "community": info["community_name"],
                        "building": info["building_name"],
                        "agent_id": agent_id,
                        "action_0": action[0],
                        "action_1": action[1],
                        "action_2": action[2],
                        "action_3": action[3],
                    }
                )
            for agent_id in env.community_agent_ids:
                info = env.agent_info[agent_id]
                action = record["community_actions"][agent_id]
                writer.writerow(
                    {
                        "time_step": record["time_step"],
                        "timestamp": record["timestamp"],
                        "stage": stage["id"],
                        "stage_object": stage["object"],
                        "test_action": stage["action"],
                        "agent_type": "community",
                        "community": info["community_name"],
                        "building": "",
                        "agent_id": agent_id,
                        "action_0": action[0],
                        "action_1": action[1],
                        "action_2": action[2],
                        "action_3": action[3],
                    }
                )


def _aggregate_values(
    records: list[dict[str, Any]],
    section: str,
    fields: tuple[str, ...],
    entity_names: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    values = {field: [] for field in fields}
    for record in records:
        for entity_name in entity_names:
            entity = record[section][entity_name]
            for field in fields:
                values[field].append(float(entity[field]))
    return {
        field: {
            "min": min(field_values),
            "mean": sum(field_values) / len(field_values),
            "max": max(field_values),
        }
        for field, field_values in values.items()
    }


def _stage_summaries(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    building_fields_by_stage = {
        1: ("hvac_cooling_power_kw_th", "hvac_electric_power_kw_e"),
        2: ("hvac_heating_power_kw_th", "hvac_electric_power_kw_e"),
        3: (
            "battery_charge_power_kw",
            "battery_available_charge_power_kw",
            "battery_soc_fraction",
            "battery_energy_kwh",
        ),
        4: (
            "battery_discharge_power_kw",
            "battery_soc_fraction",
            "battery_energy_kwh",
        ),
        5: (
            "tank_charge_power_kw_th",
            "tank_temperature_deg_c",
            "tank_energy_kwh_th",
            "tank_electric_power_kw_e",
        ),
        6: (
            "tank_discharge_power_kw_th",
            "tank_temperature_deg_c",
            "tank_energy_kwh_th",
        ),
        11: (
            "hvac_cooling_power_kw_th",
            "battery_charge_power_kw",
            "tank_charge_power_kw_th",
            "tank_electric_power_kw_e",
            "net_power_kw",
        ),
    }
    community_fields_by_stage = {
        7: (
            "public_battery_charge_power_kw",
            "public_battery_available_charge_power_kw",
            "public_battery_soc_fraction",
            "public_battery_energy_kwh",
        ),
        8: (
            "public_battery_discharge_power_kw",
            "public_battery_soc_fraction",
            "public_battery_energy_kwh",
        ),
        9: (
            "public_tank_charge_power_kw_th",
            "public_tank_temperature_deg_c",
            "public_tank_energy_kwh_th",
        ),
        10: (
            "dhw_allocation_requested_kwh_th",
            "dhw_allocation_actual_kwh_th",
            "dhw_supply_kwh_th",
            "dhw_unmet_kwh_th",
        ),
        11: (
            "public_battery_charge_power_kw",
            "public_tank_charge_power_kw_th",
            "dhw_supply_kwh_th",
            "net_power_kw",
        ),
    }
    summaries = []
    for stage in STAGES:
        stage_records = [
            record
            for record in records
            if stage["start_step"] <= record["time_step"] <= stage["end_step"]
        ]
        summary = {
            "id": stage["id"],
            "start_step": stage["start_step"],
            "end_step": stage["end_step"],
            "object": stage["object"],
            "action": stage["action"],
            "building": _aggregate_values(
                stage_records,
                "buildings",
                building_fields_by_stage.get(stage["id"], ()),
                TEST_BUILDINGS,
            ),
            "community": _aggregate_values(
                stage_records,
                "communities",
                community_fields_by_stage.get(stage["id"], ()),
                (TEST_COMMUNITY,),
            ),
        }
        summaries.append(summary)
    return summaries


def _action_scope_violations(transitions: list[dict], env) -> list[dict[str, Any]]:
    violations = []
    for transition in transitions:
        for agent_id, action in (
            *transition["building_actions"].items(),
            *transition["community_actions"].items(),
        ):
            info = env.agent_info[agent_id]
            if info["community_name"] == TEST_COMMUNITY:
                continue
            if any(abs(value) > TOLERANCE for value in action):
                violations.append(
                    _violation(
                        transition["step"],
                        agent_id,
                        "action",
                        sum(abs(value) for value in action),
                        "all non-office agents must receive zero actions",
                    )
                )
    return violations


def _field_range(
    records: list[dict[str, Any]],
    section: str,
    entity: str,
    field: str,
) -> list[float]:
    values = [float(record[section][entity][field]) for record in records]
    return [min(values), max(values)]


def _battery_notes(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    medium_charge_records = records[5:7]
    office_public_charge_records = records[21:25]
    return [
        {
            "entity": f"{TEST_COMMUNITY}/{TEST_BUILDINGS[1]}",
            "steps": [5, 6],
            "actual_charge_power_kw": _field_range(
                medium_charge_records,
                "buildings",
                TEST_BUILDINGS[1],
                "battery_charge_power_kw",
            ),
            "available_charge_power_kw": _field_range(
                medium_charge_records,
                "buildings",
                TEST_BUILDINGS[1],
                "battery_available_charge_power_kw",
            ),
            "soc_fraction": _field_range(
                medium_charge_records,
                "buildings",
                TEST_BUILDINGS[1],
                "battery_soc_fraction",
            ),
            "net_power_kw": _field_range(
                medium_charge_records,
                "buildings",
                TEST_BUILDINGS[1],
                "net_power_kw",
            ),
            "conclusion": (
                "Continuous charging uses the configured maximum charge-power "
                "fraction. Local net power remains positive during the charge stage, "
                "and the battery can still charge because any power deficit is "
                "supplied through the city power balance."
            ),
        },
        {
            "entity": f"{TEST_COMMUNITY}/public_battery",
            "steps": [21, 22, 23, 24],
            "actual_charge_power_kw": _field_range(
                office_public_charge_records,
                "communities",
                TEST_COMMUNITY,
                "public_battery_charge_power_kw",
            ),
            "available_charge_power_kw": _field_range(
                office_public_charge_records,
                "communities",
                TEST_COMMUNITY,
                "public_battery_available_charge_power_kw",
            ),
            "soc_fraction": _field_range(
                office_public_charge_records,
                "communities",
                TEST_COMMUNITY,
                "public_battery_soc_fraction",
            ),
            "net_power_kw": _field_range(
                office_public_charge_records,
                "communities",
                TEST_COMMUNITY,
                "net_power_kw",
            ),
            "public_pv_generation_power_kw": _field_range(
                office_public_charge_records,
                "communities",
                TEST_COMMUNITY,
                "public_pv_generation_power_kw",
            ),
            "conclusion": (
                "Continuous charging is independent of local PV surplus. During "
                "the combined-action stage the public battery charges according to "
                "its command while public PV continues to reduce the community's "
                "overall grid demand."
            ),
        },
    ]


def _check_result(
    check_id: str,
    name: str,
    source: str,
    violations: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "id": check_id,
        "name": name,
        "status": "fail" if violations else "pass",
        "source": source,
        "violation_count": len(violations),
        "violations": violations,
    }


def _violation(
    step: int,
    entity: str,
    field: str,
    actual: float,
    constraint: str,
    expected: float | None = None,
    difference: float | None = None,
) -> dict[str, Any]:
    return {
        "time_step": step,
        "entity": entity,
        "field": field,
        "actual": float(actual),
        "constraint": constraint,
        "expected": None if expected is None else float(expected),
        "difference": None if difference is None else float(difference),
    }


def _battery_limits(parameters: dict[str, Any]) -> tuple[float, float]:
    divisor = 100.0 if parameters["soc_unit"] == "percent" else 1.0
    return parameters["soc_min"] / divisor, parameters["soc_max"] / divisor


def _run_checks(
    env, records: list[dict[str, Any]], transitions: list[dict]
) -> list[dict]:
    checks = []
    action_scope_violations = _action_scope_violations(transitions, env)
    battery_violations = []
    battery_power_violations = []
    battery_energy_violations = []
    tank_temperature_violations = []
    tank_energy_violations = []
    tank_power_violations = []
    pv_violations = []
    power_balance_violations = []
    hvac_violations = []
    dhw_violations = []
    dt_hours = env.dt_hours

    battery_entities = []
    tank_entities = []
    for community_name, community in env.city.communities.items():
        for building_name, building in community.buildings.items():
            entity = f"{community_name}/{building_name}"
            battery_entities.append(
                (
                    entity,
                    building.components["battery"].parameters,
                    "buildings",
                    building_name,
                )
            )
            tank_entities.append(
                (
                    entity,
                    building.components["thermal_storage"].parameters,
                    "buildings",
                    building_name,
                )
            )
        battery_entities.append(
            (
                f"{community_name}/public",
                community.components["battery"].parameters,
                "communities",
                community_name,
            )
        )
        tank_entities.append(
            (
                f"{community_name}/public",
                community.components["thermal_storage"].parameters,
                "communities",
                community_name,
            )
        )

    for record in records:
        for entity, parameters, section, name in battery_entities:
            if section == "buildings":
                state = record["buildings"][name]
                soc = state["battery_soc_fraction"]
                charge = state["battery_charge_power_kw"]
                discharge = state["battery_discharge_power_kw"]
            else:
                state = record["communities"][name]
                soc = state["public_battery_soc_fraction"]
                charge = state["public_battery_charge_power_kw"]
                discharge = state["public_battery_discharge_power_kw"]
            soc_min, soc_max = _battery_limits(parameters)
            if soc < soc_min - TOLERANCE or soc > soc_max + TOLERANCE:
                battery_violations.append(
                    _violation(
                        record["time_step"],
                        entity,
                        "soc_fraction",
                        soc,
                        f"SOC in [{soc_min}, {soc_max}]",
                    )
                )
            if (
                charge < -TOLERANCE
                or charge > parameters["max_charge_power"] + TOLERANCE
            ):
                battery_power_violations.append(
                    _violation(
                        record["time_step"],
                        entity,
                        "charge_power_kw",
                        charge,
                        f"0 <= charge <= {parameters['max_charge_power']}",
                    )
                )
            if (
                discharge < -TOLERANCE
                or discharge > parameters["max_discharge_power"] + TOLERANCE
            ):
                battery_power_violations.append(
                    _violation(
                        record["time_step"],
                        entity,
                        "discharge_power_kw",
                        discharge,
                        f"0 <= discharge <= {parameters['max_discharge_power']}",
                    )
                )

    for record in records:
        for entity, parameters, section, name in tank_entities:
            if section == "buildings":
                state = record["buildings"][name]
                temperature = state["tank_temperature_deg_c"]
                charge = state["tank_charge_power_kw_th"]
                discharge = state["tank_discharge_power_kw_th"]
            else:
                state = record["communities"][name]
                temperature = state["public_tank_temperature_deg_c"]
                charge = state["public_tank_charge_power_kw_th"]
                discharge = state["public_tank_discharge_power_kw_th"]
            if (
                temperature < parameters["minimum_temperature"] - TOLERANCE
                or temperature > parameters["maximum_temperature"] + TOLERANCE
            ):
                tank_temperature_violations.append(
                    _violation(
                        record["time_step"],
                        entity,
                        "temperature_deg_c",
                        temperature,
                        (
                            "temperature in "
                            f"[{parameters['minimum_temperature']}, "
                            f"{parameters['maximum_temperature']}]"
                        ),
                    )
                )
            if (
                charge < -TOLERANCE
                or charge > parameters["max_charge_power"] + TOLERANCE
            ):
                tank_power_violations.append(
                    _violation(
                        record["time_step"],
                        entity,
                        "charge_power_kw_th",
                        charge,
                        f"0 <= charge <= {parameters['max_charge_power']}",
                    )
                )
            if (
                discharge < -TOLERANCE
                or discharge > parameters["max_discharge_power"] + TOLERANCE
            ):
                tank_power_violations.append(
                    _violation(
                        record["time_step"],
                        entity,
                        "discharge_power_kw_th",
                        discharge,
                        f"0 <= discharge <= {parameters['max_discharge_power']}",
                    )
                )

    for step in range(1, len(records)):
        previous = records[step - 1]
        current = records[step]
        for entity, parameters, section, name in battery_entities:
            if section == "buildings":
                previous_state = previous["buildings"][name]
                current_state = current["buildings"][name]
                previous_energy = previous_state["battery_energy_kwh"]
                current_energy = current_state["battery_energy_kwh"]
                charge = current_state["battery_charge_power_kw"]
                discharge = current_state["battery_discharge_power_kw"]
            else:
                previous_state = previous["communities"][name]
                current_state = current["communities"][name]
                previous_energy = previous_state["public_battery_energy_kwh"]
                current_energy = current_state["public_battery_energy_kwh"]
                charge = current_state["public_battery_charge_power_kw"]
                discharge = current_state["public_battery_discharge_power_kw"]
            proposed = (
                previous_energy * (1.0 - parameters["self_discharge_rate"] * dt_hours)
                + parameters["charge_efficiency"] * charge * dt_hours
                - discharge * dt_hours / parameters["discharge_efficiency"]
            )
            soc_min, soc_max = _battery_limits(parameters)
            expected = min(
                max(proposed, soc_min * parameters["capacity"]),
                soc_max * parameters["capacity"],
            )
            if abs(current_energy - expected) > TOLERANCE:
                battery_energy_violations.append(
                    _violation(
                        current["time_step"],
                        entity,
                        "energy_kwh",
                        current_energy,
                        "battery energy update with efficiency and self-discharge",
                        expected,
                        current_energy - expected,
                    )
                )
            if charge > TOLERANCE and current_energy < previous_energy:
                battery_energy_violations.append(
                    _violation(
                        current["time_step"],
                        entity,
                        "charge_direction",
                        current_energy - previous_energy,
                        "positive charge power increases stored energy",
                    )
                )
            if discharge > TOLERANCE and current_energy > previous_energy:
                battery_energy_violations.append(
                    _violation(
                        current["time_step"],
                        entity,
                        "discharge_direction",
                        current_energy - previous_energy,
                        "positive discharge power decreases stored energy",
                    )
                )

        for entity, parameters, section, name in tank_entities:
            if section == "buildings":
                previous_state = previous["buildings"][name]
                current_state = current["buildings"][name]
                previous_energy = previous_state["tank_energy_kwh_th"]
                previous_temperature = previous_state["tank_temperature_deg_c"]
                current_energy = current_state["tank_energy_kwh_th"]
                charge = current_state["tank_charge_power_kw_th"]
                discharge = current_state["tank_discharge_power_kw_th"]
                heat_loss = current_state["tank_heat_loss_power_kw_th"]
            else:
                previous_state = previous["communities"][name]
                current_state = current["communities"][name]
                previous_energy = previous_state["public_tank_energy_kwh_th"]
                previous_temperature = previous_state["public_tank_temperature_deg_c"]
                current_energy = current_state["public_tank_energy_kwh_th"]
                charge = current_state["public_tank_charge_power_kw_th"]
                discharge = current_state["public_tank_discharge_power_kw_th"]
                heat_loss = current_state["public_tank_heat_loss_power_kw_th"]
            requested_loss = max(
                parameters["tank_ua"]
                * (previous_temperature - parameters["ambient_temperature"])
                / 1000.0,
                0.0,
            )
            expected_loss = min(requested_loss, previous_energy / dt_hours)
            expected = (
                previous_energy
                - expected_loss * dt_hours
                + parameters["charge_efficiency"] * charge * dt_hours
                - discharge * dt_hours / parameters["discharge_efficiency"]
            )
            if (
                abs(current_energy - expected) > TOLERANCE
                or abs(heat_loss - expected_loss) > TOLERANCE
            ):
                tank_energy_violations.append(
                    _violation(
                        current["time_step"],
                        entity,
                        "energy_kwh_th",
                        current_energy,
                        "tank energy update with heat loss and charge/discharge efficiency",
                        expected,
                        current_energy - expected,
                    )
                )

        step_inputs = transitions[step - 1]["inputs"]
        building_actions = transitions[step - 1]["building_actions"]
        for community_name, community in env.city.communities.items():
            for building_name, building in community.buildings.items():
                current_state = current["buildings"][building_name]
                previous_state = previous["buildings"][building_name]
                hvac = current_state
                agent_id = f"building:{community_name}:{building_name}"
                hvac_action = building_actions[agent_id][0]
                if hvac_action < 0.0:
                    expected_mode = "cooling"
                    expected_cooling = building.parameters["components"]["hvac"][
                        "rated_cooling_capacity"
                    ] * abs(hvac_action)
                    expected_heating = 0.0
                    expected_electric = building.parameters["components"]["hvac"][
                        "rated_cooling_input_power"
                    ] * abs(hvac_action)
                elif hvac_action > 0.0:
                    expected_mode = "heating"
                    expected_cooling = 0.0
                    expected_heating = (
                        building.parameters["components"]["hvac"][
                            "rated_heating_capacity"
                        ]
                        * hvac_action
                    )
                    expected_electric = (
                        building.parameters["components"]["hvac"][
                            "rated_heating_input_power"
                        ]
                        * hvac_action
                    )
                else:
                    expected_mode = "off"
                    expected_cooling = 0.0
                    expected_heating = 0.0
                    expected_electric = 0.0
                if (
                    hvac["hvac_mode"] != expected_mode
                    or abs(hvac["hvac_cooling_power_kw_th"] - expected_cooling)
                    > TOLERANCE
                    or abs(hvac["hvac_heating_power_kw_th"] - expected_heating)
                    > TOLERANCE
                    or abs(hvac["hvac_electric_power_kw_e"] - expected_electric)
                    > TOLERANCE
                ):
                    hvac_violations.append(
                        _violation(
                            current["time_step"],
                            f"{community_name}/{building_name}",
                            "hvac_state",
                            hvac["hvac_electric_power_kw_e"],
                            (
                                f"HVAC action {hvac_action} maps to mode "
                                f"{expected_mode} and configured powers"
                            ),
                            expected_electric,
                            hvac["hvac_electric_power_kw_e"] - expected_electric,
                        )
                    )
                outdoor_temperature = (
                    step_inputs[community_name]
                    .building_inputs[building_name]
                    .outdoor_temperature
                )
                expected_temperature = previous_state[
                    "indoor_temperature_deg_c"
                ] + dt_hours / building.parameters["equivalent_heat_capacity"] * (
                    hvac["hvac_heating_power_kw_th"]
                    - hvac["hvac_cooling_power_kw_th"]
                    - building.parameters["ua"]
                    * (previous_state["indoor_temperature_deg_c"] - outdoor_temperature)
                )
                actual_temperature = current_state["indoor_temperature_deg_c"]
                if abs(actual_temperature - expected_temperature) > TOLERANCE:
                    hvac_violations.append(
                        _violation(
                            current["time_step"],
                            f"{community_name}/{building_name}",
                            "indoor_temperature_deg_c",
                            actual_temperature,
                            "building thermal balance with HVAC heat/cooling",
                            expected_temperature,
                            actual_temperature - expected_temperature,
                        )
                    )

    for record in records:
        for building_name in BUILDING_ORDER:
            state = record["buildings"][building_name]
            actual = state["pv_generation_power_kw"]
            available = state["pv_available_power_kw"]
            building = next(
                building
                for community in env.city.communities.values()
                for name, building in community.buildings.items()
                if name == building_name
            )
            ac_limit = building.components["photovoltaic"].parameters["ac_output_limit"]
            if actual < -TOLERANCE or actual > available + TOLERANCE:
                pv_violations.append(
                    _violation(
                        record["time_step"],
                        building_name,
                        "pv_generation_power_kw",
                        actual,
                        f"0 <= actual <= available ({available})",
                    )
                )
            if actual > ac_limit + TOLERANCE:
                pv_violations.append(
                    _violation(
                        record["time_step"],
                        building_name,
                        "pv_generation_power_kw",
                        actual,
                        f"actual <= AC limit ({ac_limit})",
                    )
                )
        for community_name, community in env.city.communities.items():
            state = record["communities"][community_name]
            actual = state["public_pv_generation_power_kw"]
            available = state["public_pv_available_power_kw"]
            ac_limit = community.components["photovoltaic"].parameters[
                "ac_output_limit"
            ]
            if actual < -TOLERANCE or actual > available + TOLERANCE:
                pv_violations.append(
                    _violation(
                        record["time_step"],
                        f"{community_name}/public",
                        "public_pv_generation_power_kw",
                        actual,
                        f"0 <= actual <= available ({available})",
                    )
                )
            if actual > ac_limit + TOLERANCE:
                pv_violations.append(
                    _violation(
                        record["time_step"],
                        f"{community_name}/public",
                        "public_pv_generation_power_kw",
                        actual,
                        f"actual <= AC limit ({ac_limit})",
                    )
                )

    for record in records:
        community_net_sum = 0.0
        for community_name, community in env.city.communities.items():
            building_net_sum = 0.0
            for building_name in community.buildings:
                state = record["buildings"][building_name]
                expected_building_net = (
                    state["other_electric_load_power_kw"]
                    + state["hvac_electric_power_kw_e"]
                    + state["tank_electric_power_kw_e"]
                    + state["battery_charge_power_kw"]
                    - state["battery_discharge_power_kw"]
                    - state["pv_generation_power_kw"]
                )
                if abs(state["net_power_kw"] - expected_building_net) > TOLERANCE:
                    power_balance_violations.append(
                        _violation(
                            record["time_step"],
                            building_name,
                            "net_power_kw",
                            state["net_power_kw"],
                            "building component power balance",
                            expected_building_net,
                            state["net_power_kw"] - expected_building_net,
                        )
                    )
                building_net_sum += state["net_power_kw"]

            community_state = record["communities"][community_name]
            expected_community_net = (
                building_net_sum
                + community_state["public_battery_charge_power_kw"]
                - community_state["public_battery_discharge_power_kw"]
                - community_state["public_pv_generation_power_kw"]
                + community_state["public_tank_electric_power_kw_e"]
            )
            if (
                abs(community_state["net_power_kw"] - expected_community_net)
                > TOLERANCE
            ):
                power_balance_violations.append(
                    _violation(
                        record["time_step"],
                        community_name,
                        "net_power_kw",
                        community_state["net_power_kw"],
                        "community component power balance",
                        expected_community_net,
                        community_state["net_power_kw"] - expected_community_net,
                    )
                )
            community_net_sum += community_state["net_power_kw"]

        city_state = record["city"]
        if abs(city_state["net_power_kw"] - community_net_sum) > TOLERANCE:
            power_balance_violations.append(
                _violation(
                    record["time_step"],
                    "city",
                    "net_power_kw",
                    city_state["net_power_kw"],
                    "city net power equals sum of community net power",
                    community_net_sum,
                    city_state["net_power_kw"] - community_net_sum,
                )
            )
        expected_import = max(city_state["net_power_kw"], 0.0)
        expected_curtailment = max(-city_state["net_power_kw"], 0.0)
        if abs(city_state["grid_import_power_kw"] - expected_import) > TOLERANCE:
            power_balance_violations.append(
                _violation(
                    record["time_step"],
                    "city",
                    "grid_import_power_kw",
                    city_state["grid_import_power_kw"],
                    "grid import equals positive city net power",
                    expected_import,
                    city_state["grid_import_power_kw"] - expected_import,
                )
            )
        if (
            abs(city_state["curtailed_export_power_kw"] - expected_curtailment)
            > TOLERANCE
        ):
            power_balance_violations.append(
                _violation(
                    record["time_step"],
                    "city",
                    "curtailed_export_power_kw",
                    city_state["curtailed_export_power_kw"],
                    "curtailment equals negative city net power",
                    expected_curtailment,
                    city_state["curtailed_export_power_kw"] - expected_curtailment,
                )
            )

    for record in records:
        for building_name in BUILDING_ORDER:
            state = record["buildings"][building_name]
            expected_local_supply = state["tank_discharge_power_kw_th"] * dt_hours
            expected_total_supply = (
                state["local_dhw_supplied_kwh_th"]
                + state["community_dhw_supplied_kwh_th"]
            )
            expected_unmet = max(
                state["dhw_demand_kwh_th"] - expected_total_supply,
                0.0,
            )
            for field, actual, expected in (
                (
                    "local_dhw_supplied_kwh_th",
                    state["local_dhw_supplied_kwh_th"],
                    expected_local_supply,
                ),
                (
                    "total_dhw_supplied_kwh_th",
                    state["total_dhw_supplied_kwh_th"],
                    expected_total_supply,
                ),
                (
                    "unmet_dhw_demand_kwh_th",
                    state["unmet_dhw_demand_kwh_th"],
                    expected_unmet,
                ),
            ):
                if abs(actual - expected) > TOLERANCE:
                    dhw_violations.append(
                        _violation(
                            record["time_step"],
                            building_name,
                            field,
                            actual,
                            "DHW supply and unmet-demand accounting",
                            expected,
                            actual - expected,
                        )
                    )
        for community_name, community in env.city.communities.items():
            state = record["communities"][community_name]
            expected_demand = sum(
                record["buildings"][building_name]["dhw_demand_kwh_th"]
                for building_name in community.buildings
            )
            expected_supply = sum(
                record["buildings"][building_name]["total_dhw_supplied_kwh_th"]
                for building_name in community.buildings
            )
            expected_unmet = sum(
                record["buildings"][building_name]["unmet_dhw_demand_kwh_th"]
                for building_name in community.buildings
            )
            for field, actual, expected in (
                ("dhw_demand_kwh_th", state["dhw_demand_kwh_th"], expected_demand),
                ("dhw_supply_kwh_th", state["dhw_supply_kwh_th"], expected_supply),
                ("dhw_unmet_kwh_th", state["dhw_unmet_kwh_th"], expected_unmet),
            ):
                if abs(actual - expected) > TOLERANCE:
                    dhw_violations.append(
                        _violation(
                            record["time_step"],
                            community_name,
                            field,
                            actual,
                            "community DHW aggregation",
                            expected,
                            actual - expected,
                        )
                    )

    checks.extend(
        [
            _check_result(
                "action_scope",
                "测试动作仅施加于办公社区",
                "physics_test.py: fixed action construction",
                action_scope_violations,
            ),
            _check_result(
                "battery_soc_bounds",
                "建筑及社区公共电池 SOC 范围",
                "battery.py: calculate SOC state; parameters soc_min/soc_max",
                battery_violations,
            ),
            _check_result(
                "battery_power_limits",
                "建筑及社区公共电池充放电功率限制",
                "battery.py: calculate_power()",
                battery_power_violations,
            ),
            _check_result(
                "battery_energy_dynamics",
                "电池储能量动态一致性",
                "battery.py: step() energy update",
                battery_energy_violations,
            ),
            _check_result(
                "tank_temperature_bounds",
                "水箱温度范围",
                "thermal_storage.py and configured minimum/maximum temperature",
                tank_temperature_violations,
            ),
            _check_result(
                "tank_energy_dynamics",
                "水箱储热量动态一致性",
                "thermal_storage.py: step() heat loss and charge/discharge update",
                tank_energy_violations,
            ),
            _check_result(
                "tank_power_limits",
                "水箱充放热功率限制",
                "thermal_storage.py: available_charge/discharge and step()",
                tank_power_violations,
            ),
            _check_result(
                "pv_power_limits",
                "光伏实际输出不超过可用功率和 AC 上限",
                "photovoltaic.py: available_power_kw() and step()",
                pv_violations,
            ),
            _check_result(
                "power_balance",
                "建筑、社区和城市电力平衡",
                "building.py, community.py, city.py",
                power_balance_violations,
            ),
            _check_result(
                "hvac_action_response",
                "HVAC 动作执行及室内温度热平衡",
                "hvac.py and building_thermal.py",
                hvac_violations,
            ),
            _check_result(
                "dhw_accounting",
                "生活热水供给与未满足量记账",
                "building.py and network/thermal.py",
                dhw_violations,
            ),
        ]
    )
    return checks


def _write_report(
    *,
    metadata: dict[str, Any],
    checks: list[dict[str, Any]],
    stage_summaries: list[dict[str, Any]],
    battery_notes: list[dict[str, Any]],
    output_directory: Path,
) -> dict[str, Any]:
    payload = {
        "metadata": metadata,
        "summary": {
            status: sum(check["status"] == status for check in checks)
            for status in ("pass", "fail", "unable")
        },
        "checks": checks,
        "stage_summaries": stage_summaries,
        "battery_charge_notes": battery_notes,
        "state_fields_note": {
            "pv_available_power_kw": (
                "Photovoltaic.get_state() does not store available power; "
                "it is read through the existing available_power_kw() method."
            ),
            "building_net_power_sum_kw": (
                "Aggregated from the existing building get_state() net_power_kw values."
            ),
        },
    }
    (output_directory / "physics_checks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    lines = [
        "# 24 小时固定动作物理组件测试报告",
        "",
        f"- 起始索引：{metadata['start_index']}",
        f"- 仿真时间：{metadata['start_timestamp']} 至 {metadata['end_timestamp']}",
        f"- 时间步：{metadata['steps']}，时间步长：{metadata['dt_hours']} h",
        f"- 随机种子：{metadata['seed']}",
        f"- 状态记录点：{metadata['state_record_count']}",
        "",
        "## 检查结果",
        "",
        "| 检查项 | 状态 | 违规数 | 依据 |",
        "|---|---|---:|---|",
    ]
    for check in checks:
        lines.append(
            f"| {check['name']} | {STATUS_LABELS[check['status']]} | "
            f"{check['violation_count']} | {check['source']} |"
        )
    lines.extend(
        [
            "",
            "## 阶段执行摘要",
            "",
            "| 阶段 | 时间步 | 测试对象与动作 | 实际状态极值/均值 |",
            "|---:|---|---|---|",
        ]
    )
    for summary in stage_summaries:
        observations = []
        for scope, values in (
            ("building", summary["building"]),
            ("community", summary["community"]),
        ):
            for field, metrics in values.items():
                observations.append(
                    f"{scope}.{field}: "
                    f"mean={metrics['mean']:.6g}, max={metrics['max']:.6g}"
                )
        lines.append(
            f"| {summary['id']} | {summary['start_step']}–{summary['end_step']} | "
            f"{summary['object']}：{summary['action']} | "
            f"{'; '.join(observations) if observations else '无主动设备状态'} |"
        )
    lines.extend(
        [
            "",
            "## 电池零充电原因",
            "",
        ]
    )
    for note in battery_notes:
        lines.append(
            f"- {note['entity']}，时间步 {note['steps']}："
            f"实际充电功率范围 {note['actual_charge_power_kw']}，"
            f"可用充电功率范围 {note['available_charge_power_kw']}，"
            f"净功率范围 {note['net_power_kw']}。{note['conclusion']}"
        )
    lines.extend(
        [
            "",
            "## 违规详情",
            "",
        ]
    )
    violations = [
        (check["name"], violation)
        for check in checks
        for violation in check["violations"]
    ]
    if violations:
        for check_name, violation in violations:
            lines.append(
                f"- {check_name}：t={violation['time_step']}，"
                f"{violation['entity']}，{violation['field']}，"
                f"实际值={violation['actual']}，约束={violation['constraint']}"
            )
    else:
        lines.append("未发现物理规则违规。")
    lines.extend(
        [
            "",
            "## 状态字段说明",
            "",
            "- 光伏可用功率未直接保存在 `get_state()` 中，使用现有组件方法读取。",
            "- 社区建筑净功率之和由现有建筑状态聚合得到。",
            "- 所有状态和计算均来自现有环境、层级和组件接口。",
            "",
            "## 输出文件",
            "",
            "- `component_trajectory.csv`",
            "- `action_trajectory.csv`",
            "- `physics_checks.json`",
            "- `physics_checks.md`",
            "",
        ]
    )
    (output_directory / "physics_checks.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    return payload


def run_physics_test(
    *,
    data_directory: str | Path = DEFAULT_DATA_DIRECTORY,
    output_directory: str | Path = DEFAULT_OUTPUT_DIRECTORY,
    start_index: int = DEFAULT_START_INDEX,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    dataset = MAPPODataSet.from_csv_directory(data_directory)
    env, records, transitions, action_records, final_result = _run_component_simulation(
        dataset,
        start_index=start_index,
        steps=DEFAULT_STEPS,
        seed=seed,
    )
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_path / "component_trajectory.csv"
    _write_trajectory_csv(records, trajectory_path)
    _write_action_csv(
        action_records,
        env,
        output_path / "action_trajectory.csv",
    )
    checks = _run_checks(env, records, transitions)
    battery_notes = _battery_notes(records)
    stage_summaries = _stage_summaries(records)
    metadata = {
        "start_index": start_index,
        "start_timestamp": records[0]["timestamp"],
        "end_timestamp": records[-1]["timestamp"],
        "steps": DEFAULT_STEPS,
        "dt_hours": env.dt_hours,
        "seed": seed,
        "state_record_count": len(records),
        "action_record_count": len(action_records),
        "stage_count": len(STAGES),
        "agent_count": len(env.agent_ids),
        "done": bool(final_result["done"]),
        "data_sha256": dataset.data_sha256,
    }
    payload = _write_report(
        metadata=metadata,
        checks=checks,
        stage_summaries=stage_summaries,
        battery_notes=battery_notes,
        output_directory=output_path,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Run a fixed-action physical-component test with 24 hourly steps.")
    )
    parser.add_argument("--data", default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--start-index", type=int, default=DEFAULT_START_INDEX)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    result = run_physics_test(
        data_directory=arguments.data,
        output_directory=arguments.output,
        start_index=arguments.start_index,
        seed=arguments.seed,
    )
    print(json.dumps(result["summary"], ensure_ascii=False))
    print(f"Physics test output: {Path(arguments.output).resolve()}")


if __name__ == "__main__":
    main()
