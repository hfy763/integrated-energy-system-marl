"""Community-local DHW allocation interface (no cross-community network)."""

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class BuildingDHWResult:
    demand_kwh_th: float
    discharge_power_kw_th: float
    local_supply_kwh_th: float
    total_supply_kwh_th: float
    remaining_kwh_th: float
    unmet_kwh_th: float


@dataclass(frozen=True)
class CommunityDHWSupplyResult:
    supplied_kwh_th: float
    unmet_kwh_th: float


def match_building_dhw(
    *,
    demand_kwh_th: float,
    tank_state: Mapping[str, float] | None,
    dt_hours: float,
) -> BuildingDHWResult:
    demand = float(demand_kwh_th)
    discharge_power = float(tank_state["actual_discharge_power_kw_th"])
    local_supply = discharge_power * dt_hours
    remaining = max(demand - local_supply, 0.0)
    return BuildingDHWResult(
        demand_kwh_th=demand,
        discharge_power_kw_th=discharge_power,
        local_supply_kwh_th=local_supply,
        total_supply_kwh_th=local_supply,
        remaining_kwh_th=remaining,
        unmet_kwh_th=remaining,
    )


def apply_community_dhw_supply(
    *,
    remaining_kwh_th: float,
    supplied_kwh_th: float,
) -> CommunityDHWSupplyResult:
    remaining = float(remaining_kwh_th)
    supplied = float(supplied_kwh_th)
    return CommunityDHWSupplyResult(
        supplied_kwh_th=supplied,
        unmet_kwh_th=max(remaining - supplied, 0.0),
    )


@dataclass(frozen=True)
class DHWAllocation:
    requested_kwh_th: dict[str, float]
    actual_kwh_th: dict[str, float]
    unmet_kwh_th: dict[str, float]
    total_requested_kwh_th: float
    total_actual_kwh_th: float
    constraint_events: tuple[str, ...]


class CommunityDHWBus:
    """Check agent-specified community allocations against physical limits."""

    def __init__(
        self, community_id: str, building_ids, energy_limit_kwh_th: float | None = None
    ) -> None:
        self.community_id = community_id
        self.building_ids = tuple(dict.fromkeys(building_ids))
        self.energy_limit_kwh_th = energy_limit_kwh_th

    def allocate(
        self,
        requested_kwh_th: Mapping[str, float],
        *,
        remaining_demand_kwh_th: Mapping[str, float],
        available_energy_kwh_th: float,
    ) -> DHWAllocation:
        requested = {name: float(requested_kwh_th[name]) for name in self.building_ids}
        available = float(available_energy_kwh_th)
        limit = (
            available
            if self.energy_limit_kwh_th is None
            else min(available, self.energy_limit_kwh_th)
        )
        total = sum(requested.values())
        events: list[str] = []
        if total <= limit + 1e-9:
            actual = requested
        else:
            scale = limit / total if total > 0.0 else 0.0
            actual = {name: requested[name] * scale for name in self.building_ids}
            events.append("community_dhw_proportional_limit")
        unmet = {
            name: max(
                float(remaining_demand_kwh_th[name]) - actual[name],
                0.0,
            )
            for name in self.building_ids
        }
        return DHWAllocation(
            requested,
            actual,
            unmet,
            total,
            sum(actual.values()),
            tuple(events),
        )
