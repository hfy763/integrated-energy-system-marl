from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass
class ResourcePort:
    resource_id: str
    name: str
    level: str  # community or city
    resource_type: str
    energy_carrier: str  # electricity, heat, or other
    role: str  # supply, demand, storage, conversion, external_supply
    rated_power_kw: float | None = None
    available_power_kw: float | None = None
    energy_capacity_kwh: float | None = None
    current_state: Any = None
    availability: bool | None = None
    constraints: Mapping[str, Any] = field(default_factory=dict)
    reserve: float | None = None
    connected_port: str | None = None
    connected: bool = False
    last_allocation: float | None = None


class ResourceRegistry:
    def __init__(self, level: str) -> None:
        self.level, self._resources = level, {}

    def register(self, resource: ResourcePort) -> ResourcePort:
        self._resources[resource.resource_id] = resource
        return resource

    def get(self, resource_id: str) -> ResourcePort:
        return self._resources[resource_id]

    def query(
        self, *, resource_type: str | None = None, energy_carrier: str | None = None
    ) -> list[ResourcePort]:
        return [
            resource
            for resource in self._resources.values()
            if (resource_type is None or resource.resource_type == resource_type)
            and (energy_carrier is None or resource.energy_carrier == energy_carrier)
        ]

    def aggregate(self) -> dict:
        carriers = {resource.energy_carrier for resource in self._resources.values()}
        return {
            "count": len(self._resources),
            "by_carrier": {
                carrier: sum(
                    resource.energy_carrier == carrier
                    for resource in self._resources.values()
                )
                for carrier in carriers
            },
            "resources": [
                resource.__dict__.copy() for resource in self._resources.values()
            ],
        }


@dataclass(frozen=True)
class AllocationResult:
    requested: dict[str, float]
    actual: dict[str, float]
    unmet: dict[str, float]
    constraint_events: tuple[str, ...]


class ResourceAllocator:
    """Constraint checker only; it never invents a priority or allocation strategy."""

    @staticmethod
    def allocate(
        requested: Mapping[str, float],
        *,
        resource_capacity: float,
        member_ids: set[str],
        resource_id: str,
    ) -> AllocationResult:
        requested = {name: float(value) for name, value in requested.items()}
        if sum(requested.values()) <= resource_capacity + 1e-9:
            actual = requested.copy()
            events: tuple[str, ...] = ()
        else:
            actual = {name: 0.0 for name in requested}
            events = (f"resource_capacity_exceeded:{resource_id}",)
        return AllocationResult(
            requested,
            actual,
            {name: requested[name] - actual[name] for name in requested},
            events,
        )

    @staticmethod
    def allocate_heat(
        requested: Mapping[str, float],
        *,
        available_power_kw_th: float,
        member_ids: set[str],
        resource_id: str,
    ) -> AllocationResult:
        return ResourceAllocator.allocate(
            requested,
            resource_capacity=available_power_kw_th,
            member_ids=member_ids,
            resource_id=resource_id,
        )

    @staticmethod
    def allocate_power(
        requested: Mapping[str, float],
        *,
        available_power_kw_e: float,
        member_ids: set[str],
        resource_id: str,
        reserve_kw_e: float = 0.0,
    ) -> AllocationResult:
        return ResourceAllocator.allocate(
            requested,
            resource_capacity=available_power_kw_e - reserve_kw_e,
            member_ids=member_ids,
            resource_id=resource_id,
        )
