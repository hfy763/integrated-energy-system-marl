from dataclasses import dataclass
from math import acos, tan
from typing import Mapping

from ..config.parameters import ELECTRICITY_NETWORK_PARAMETERS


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


class ElectricBus:
    """A network bus; net power is positive when injected into the bus."""

    def __init__(
        self,
        bus_id: str,
        level: str,
        nominal_voltage_kv: float | None = None,
    ) -> None:
        self.bus_id = bus_id
        self.level = level
        self.nominal_voltage_kv = nominal_voltage_kv  # 额定电压
        self.local_net_kw = 0.0
        self.local_net_kvar = 0.0

    def set_local_net(
        self,
        net_injection_kw: float,
        net_reactive_injection_kvar: float = 0.0,
    ) -> None:
        self.local_net_kw = float(net_injection_kw)
        self.local_net_kvar = float(net_reactive_injection_kvar)

    def get_state(self) -> dict:
        return {
            "bus_id": self.bus_id,
            "level": self.level,
            "nominal_voltage_kv": self.nominal_voltage_kv,
            "local_net_kw_e": self.local_net_kw,
            "local_net_kvar": self.local_net_kvar,
        }


@dataclass
class ElectricLine:
    line_id: str
    source_bus_id: str
    target_bus_id: str
    r_ohm: float | None = None
    x_ohm: float | None = None
    power_kw: float = 0.0
    reactive_power_kvar: float = 0.0

    def get_state(self) -> dict:
        return {
            "line_id": self.line_id,
            "source_bus_id": self.source_bus_id,
            "target_bus_id": self.target_bus_id,
            "r_ohm": self.r_ohm,
            "x_ohm": self.x_ohm,
            "power_kw_e": self.power_kw,
            "reactive_power_kvar": self.reactive_power_kvar,
        }


@dataclass
class ElectricTransformer:
    """An ideal transformer; positive power transfers from HV to LV."""

    transformer_id: str
    high_voltage_bus_id: str
    low_voltage_bus_id: str
    high_voltage_kv: float
    low_voltage_kv: float
    ideal: bool = True
    active_power_kw: float = 0.0
    reactive_power_kvar: float = 0.0

    def get_state(self) -> dict:
        return {
            "transformer_id": self.transformer_id,
            "high_voltage_bus_id": self.high_voltage_bus_id,
            "low_voltage_bus_id": self.low_voltage_bus_id,
            "high_voltage_kv": self.high_voltage_kv,
            "low_voltage_kv": self.low_voltage_kv,
            "ideal": self.ideal,
            "active_power_kw": self.active_power_kw,
            "reactive_power_kvar": self.reactive_power_kvar,
        }


class ElectricityNetwork:
    """A radial network used for active and reactive power aggregation."""

    def __init__(self, city_bus_id: str = "city") -> None:
        self.city_bus_id = city_bus_id
        self.buses: dict[str, ElectricBus] = {}
        self.lines: dict[str, ElectricLine] = {}
        self.transformers: dict[str, ElectricTransformer] = {}

    def add_bus(self, bus: ElectricBus) -> None:
        self.buses[bus.bus_id] = bus

    def add_line(self, line: ElectricLine) -> None:
        self.lines[line.line_id] = line

    def add_transformer(self, transformer: ElectricTransformer) -> None:
        self.transformers[transformer.transformer_id] = transformer

    def reset(self) -> None:
        for bus in self.buses.values():
            bus.set_local_net(0.0, 0.0)
        for line in self.lines.values():
            line.power_kw = 0.0
            line.reactive_power_kvar = 0.0
        for transformer in self.transformers.values():
            transformer.active_power_kw = 0.0
            transformer.reactive_power_kvar = 0.0

    def evaluate(
        self,
        *,
        max_grid_export_power: float,
    ) -> dict:
        """Evaluate the radial network with unconstrained grid import."""
        children: dict[str, list[ElectricLine | ElectricTransformer]] = {
            bus_id: [] for bus_id in self.buses
        }
        for line in self.lines.values():
            children[line.source_bus_id].append(line)
        for transformer in self.transformers.values():
            children[transformer.high_voltage_bus_id].append(transformer)

        def subtree(bus_id: str) -> tuple[float, float]:
            bus = self.buses[bus_id]
            active_net = bus.local_net_kw
            reactive_net = bus.local_net_kvar
            for branch in children[bus_id]:
                if isinstance(branch, ElectricLine):
                    target_bus_id = branch.target_bus_id
                else:
                    target_bus_id = branch.low_voltage_bus_id
                child_active_net, child_reactive_net = subtree(target_bus_id)
                active_power = -child_active_net
                reactive_power = -child_reactive_net
                if isinstance(branch, ElectricLine):
                    branch.power_kw = active_power
                    branch.reactive_power_kvar = reactive_power
                else:
                    branch.active_power_kw = active_power
                    branch.reactive_power_kvar = reactive_power
                active_net += child_active_net
                reactive_net += child_reactive_net
            return active_net, reactive_net

        city_active_net, city_reactive_net = subtree(self.city_bus_id)
        grid_import = max(-city_active_net, 0.0)
        grid_export = min(max(city_active_net, 0.0), max_grid_export_power)
        supply_gap = 0.0
        curtailed = max(city_active_net - max_grid_export_power, 0.0)
        return {
            "buses": {bus_id: bus.get_state() for bus_id, bus in self.buses.items()},
            "lines": {
                line_id: line.get_state() for line_id, line in self.lines.items()
            },
            "transformers": {
                transformer_id: transformer.get_state()
                for transformer_id, transformer in self.transformers.items()
            },
            "city_net_injection_kw_e": city_active_net,
            "city_net_reactive_injection_kvar": city_reactive_net,
            "grid_import_kw_e": grid_import,
            "grid_export_kw_e": grid_export,
            "supply_gap_kw_e": supply_gap,
            "curtailed_export_kw_e": curtailed,
        }
