from __future__ import annotations

from dataclasses import asdict
from math import acos, tan
from typing import TYPE_CHECKING, Mapping

from ..config.parameters import ELECTRICITY_NETWORK_PARAMETERS

if TYPE_CHECKING:
    from .ieee13 import CommunityPower, IEEE13CommunityPowerFlow


def estimate_reactive_power_kvar(
    active_load_kw: float,
    power_factor: float = ELECTRICITY_NETWORK_PARAMETERS["default_power_factor"],
) -> float:
    """Estimate positive inductive reactive demand from an actual electric load."""
    active_load_kw = float(active_load_kw)
    power_factor = float(power_factor)
    if active_load_kw <= 0.0:
        return 0.0
    return active_load_kw * tan(acos(power_factor))


def component_electric_net_power_kw(state: Mapping[str, float]) -> float:
    return (
        float(state.get("electric_power_kw_e", 0.0))
        + float(state.get("charge_power_kw", 0.0))
        - float(state.get("discharge_power_kw", 0.0))
        - float(state.get("generation_power_kw", 0.0))
    )


def aggregate_electric_net_power_kw(
    component_states: Mapping[str, Mapping[str, float]],
    *,
    external_load_kw: float = 0.0,
) -> float:
    return external_load_kw + sum(
        component_electric_net_power_kw(state) for state in component_states.values()
    )


class ElectricityNetwork:
    """Community power settlement followed by the IEEE 13-node power flow."""

    def __init__(
        self,
        power_flow_solver: IEEE13CommunityPowerFlow,
    ) -> None:
        self.power_flow_solver = power_flow_solver

    def evaluate(
        self,
        *,
        community_powers: Mapping[str, CommunityPower],
    ) -> dict:
        city_active_net = -sum(
            power.net_active_kw for power in community_powers.values()
        )
        city_reactive_net = -sum(
            power.reactive_power_kvar for power in community_powers.values()
        )
        grid_import = max(-city_active_net, 0.0)
        grid_export = max(city_active_net, 0.0)
        return {
            "city_net_injection_kw_e": city_active_net,
            "city_net_reactive_injection_kvar": city_reactive_net,
            "grid_import_kw_e": grid_import,
            "grid_export_kw_e": grid_export,
            "supply_gap_kw_e": 0.0,
            "curtailed_export_kw_e": 0.0,
            "ieee13_power_flow": self.evaluate_power_flow(community_powers),
        }

    def evaluate_power_flow(
        self,
        community_powers: Mapping[str, CommunityPower],
    ) -> dict:
        return asdict(self.power_flow_solver.solve(community_powers))
