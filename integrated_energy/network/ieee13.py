"""IEEE 13-node power-flow solver used by the city electricity network."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Any, Literal, Mapping

import opendssdirect as dss

from ..exceptions import PowerFlowNotConvergedError
from .electricity import estimate_reactive_power_kvar


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "data" / "opendss" / "IEEE13Nodeckt.dss"
)
DEFAULT_EVALUATION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "2000_episode"
    / "evaluation"
    / "evaluation_agents.csv"
)
REACTIVE_ESTIMATION_POWER_FACTOR = 0.95
LINE_RATING_SOURCE = (
    "OpenDSS default: IEEE13Nodeckt.dss and IEEELineCodes.dss do not "
    "specify NormAmps or EmergAmps"
)


@dataclass(frozen=True)
class CommunityConnection:
    community: str
    bus: str
    load_name: str
    generator_name: str


COMMUNITY_CONNECTIONS = (
    CommunityConnection(
        "residential_community",
        "632_LV",
        "community_residential_import",
        "community_residential_export",
    ),
    CommunityConnection(
        "office_community",
        "671_LV",
        "community_office_import",
        "community_office_export",
    ),
    CommunityConnection(
        "commercial_community",
        "675_LV",
        "community_commercial_import",
        "community_commercial_export",
    ),
)


@dataclass(frozen=True)
class CommunityPower:
    """Aggregated grid-interface power with the integrated-energy sign convention.

    net_active_kw is positive for import and negative for export. load_active_kw
    contains only the original electricity-consuming equipment used to estimate
    reactive demand; it excludes PV and battery converters. Both reactive fields
    are positive when the community absorbs reactive power.
    """

    community: str
    net_active_kw: float
    load_active_kw: float
    reactive_power_kvar: float

    @property
    def direction(self) -> Literal["import", "export"]:
        return "import" if self.net_active_kw >= 0.0 else "export"


@dataclass(frozen=True)
class EvaluationPowerInterval:
    step_index: int
    interval_start: str
    communities: Mapping[str, CommunityPower]


@dataclass(frozen=True)
class BusVoltage:
    nodes: tuple[int, ...]
    base_kv_line_neutral: float
    magnitude_kv_line_neutral: tuple[float, ...]
    magnitude_pu: tuple[float, ...]
    angle_deg: tuple[float, ...]


@dataclass(frozen=True)
class LineCurrent:
    line: str
    maximum_current_a: float
    normal_amps: float
    emergency_amps: float
    loading_percent: float
    rating_source: str


@dataclass(frozen=True)
class TransformerLoading:
    transformer: str
    winding_active_power_kw: tuple[float, ...]
    winding_reactive_power_kvar: tuple[float, ...]
    winding_apparent_power_kva: tuple[float, ...]
    winding_rated_kva: tuple[float, ...]
    winding_line_voltage_kv: tuple[float, ...]
    reference_winding: int
    reference_active_power_kw: float
    reference_reactive_power_kvar: float
    reference_apparent_power_kva: float
    reference_rated_kva: float
    loading_percent: float


@dataclass(frozen=True)
class CommunityInterfaceResult:
    community: str
    bus: str
    direction: Literal["import", "export"]
    load_enabled: bool
    generator_enabled: bool
    commanded_net_active_kw: float
    commanded_reactive_power_kvar: float
    measured_net_active_kw: float
    measured_reactive_power_kvar: float


@dataclass(frozen=True)
class PowerFlowResult:
    converged: bool
    iterations: int
    interfaces: tuple[CommunityInterfaceResult, ...]
    bus_voltages: Mapping[str, BusVoltage]
    lines: tuple[LineCurrent, ...]
    transformers: tuple[TransformerLoading, ...]
    minimum_voltage_pu: float
    minimum_voltage_bus: str
    minimum_voltage_node: int
    maximum_voltage_pu: float
    maximum_voltage_bus: str
    maximum_voltage_node: int


def calculate_transformer_loading_percent(
    active_power_kw: float,
    reactive_power_kvar: float,
    rated_kva: float,
) -> float:
    """Three-phase apparent power divided by three-phase transformer rating."""
    return hypot(active_power_kw, reactive_power_kvar) / rated_kva * 100.0


def _winding_power_components(
    powers: list[float],
    number_of_conductors: int,
    number_of_terminals: int,
) -> tuple[tuple[float, float, float], ...]:
    """Sum OpenDSS terminal-major conductor powers into winding P, Q and S."""
    windings = []
    for terminal in range(number_of_terminals):
        start = terminal * number_of_conductors * 2
        stop = start + number_of_conductors * 2
        active = sum(powers[start:stop:2])
        reactive = sum(powers[start + 1 : stop : 2])
        windings.append((active, reactive, hypot(active, reactive)))
    return tuple(windings)


def reconstruct_evaluation_powers(
    evaluation_csv: Path = DEFAULT_EVALUATION_PATH,
) -> list[EvaluationPowerInterval]:
    """Reconstruct hourly community P and load-based Q from evaluation logs.

    Building logs contain the building's complete net active power. A community
    log's net_power_kw is the whole-community net, while its component columns
    describe only the community-owned public equipment. Consequently, public
    net active power is first isolated by subtracting both building nets.

    For each building or the public system:

        load_active = net_active - battery_charge + battery_discharge + PV

    Only load_active is passed through the PF=0.95 reactive estimator. Battery
    charging/discharging and both PV systems remain excluded as unity-PF
    converters. The grid-interface net_active remains unchanged.
    """

    grouped: dict[int, dict[str, Any]] = {}
    with Path(evaluation_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            scope = row["scope"].strip()
            community = row["community"].strip()
            step_index = int(row["step_index"])
            group = grouped.setdefault(step_index, {}).setdefault(
                community,
                {
                    "interval_start": row["interval_start"].strip(),
                    "community_row": None,
                    "building_rows": [],
                },
            )
            if scope == "community":
                group["community_row"] = row
            else:
                group["building_rows"].append(row)

    intervals: list[EvaluationPowerInterval] = []
    for step_index, step_group in sorted(grouped.items()):
        powers: dict[str, CommunityPower] = {}
        for connection in COMMUNITY_CONNECTIONS:
            group = step_group[connection.community]
            community_row = group["community_row"]
            building_rows = group["building_rows"]
            building_net_total = 0.0
            building_load_total = 0.0
            for building_row in building_rows:
                net = float(building_row["net_power_kw"])
                charge = float(building_row["battery_charge_power_kw"])
                discharge = float(building_row["battery_discharge_power_kw"])
                pv = float(building_row["pv_generation_kw"])
                building_net_total += net
                building_load_total += net - charge + discharge + pv

            community_net = float(community_row["net_power_kw"])
            public_net = community_net - building_net_total
            public_charge = float(community_row["battery_charge_power_kw"])
            public_discharge = float(
                community_row["battery_discharge_power_kw"]
            )
            public_pv = float(community_row["pv_generation_kw"])
            public_load = (
                public_net - public_charge + public_discharge + public_pv
            )
            load_active = building_load_total + public_load
            reactive = estimate_reactive_power_kvar(
                load_active,
                REACTIVE_ESTIMATION_POWER_FACTOR,
            )
            powers[connection.community] = CommunityPower(
                community=connection.community,
                net_active_kw=community_net,
                load_active_kw=load_active,
                reactive_power_kvar=reactive,
            )

        first_connection = COMMUNITY_CONNECTIONS[0].community
        interval_start = str(
            step_group[first_connection]["community_row"]["interval_start"]
        )
        intervals.append(
            EvaluationPowerInterval(
                step_index=step_index,
                interval_start=interval_start,
                communities=powers,
            )
        )
    return intervals


class IEEE13CommunityPowerFlow:
    """Stateful OpenDSS session with one separate import/export pair per community."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self._connections = {
            connection.community: connection
            for connection in COMMUNITY_CONNECTIONS
        }
        self._compile()

    def _compile(self) -> None:
        dss.Basic.ClearAll()
        path = self.model_path.resolve().as_posix()
        dss.Text.Command(f'Redirect "{path}"')

    def solve(self, powers: Mapping[str, CommunityPower]) -> PowerFlowResult:
        for community, connection in self._connections.items():
            power = powers[community]
            load_element = f"Load.{connection.load_name}"
            generator_element = f"Generator.{connection.generator_name}"
            dss.Text.Command(f"Edit {load_element} Enabled=no")
            dss.Text.Command(f"Edit {generator_element} Enabled=no")
            if power.net_active_kw >= 0.0:
                dss.Text.Command(
                    f"Edit {load_element} kW={power.net_active_kw:.17g} "
                    f"kvar={power.reactive_power_kvar:.17g} Enabled=yes"
                )
            else:
                dss.Text.Command(
                    f"Edit {generator_element} kW={-power.net_active_kw:.17g} "
                    f"kvar={-power.reactive_power_kvar:.17g} Enabled=yes"
                )

        dss.Solution.Solve()
        iterations = int(dss.Solution.Iterations())
        if not dss.Solution.Converged():
            raise PowerFlowNotConvergedError(
                f"IEEE 13-node power flow did not converge after "
                f"{iterations} iterations"
            )

        interfaces = tuple(
            self._read_interface(connection, powers[connection.community])
            for connection in COMMUNITY_CONNECTIONS
        )
        bus_voltages = self._read_bus_voltages()
        minimum = min(
            (voltage, bus, node)
            for bus, reading in bus_voltages.items()
            for node, voltage in zip(
                reading.nodes, reading.magnitude_pu, strict=True
            )
        )
        maximum = max(
            (voltage, bus, node)
            for bus, reading in bus_voltages.items()
            for node, voltage in zip(
                reading.nodes, reading.magnitude_pu, strict=True
            )
        )
        return PowerFlowResult(
            converged=True,
            iterations=iterations,
            interfaces=interfaces,
            bus_voltages=bus_voltages,
            lines=self._read_line_currents(),
            transformers=self._read_transformer_loading(),
            minimum_voltage_pu=minimum[0],
            minimum_voltage_bus=minimum[1],
            minimum_voltage_node=minimum[2],
            maximum_voltage_pu=maximum[0],
            maximum_voltage_bus=maximum[1],
            maximum_voltage_node=maximum[2],
        )

    def _read_interface(
        self,
        connection: CommunityConnection,
        power: CommunityPower,
    ) -> CommunityInterfaceResult:
        dss.Circuit.SetActiveElement(f"Load.{connection.load_name}")
        load_enabled = bool(dss.CktElement.Enabled())
        dss.Circuit.SetActiveElement(
            f"Generator.{connection.generator_name}"
        )
        generator_enabled = bool(dss.CktElement.Enabled())

        if power.net_active_kw >= 0.0:
            active_element = f"Load.{connection.load_name}"
        else:
            active_element = f"Generator.{connection.generator_name}"
        dss.Circuit.SetActiveElement(active_element)
        powers = dss.CktElement.Powers()
        measured_active = sum(powers[0::2])
        measured_reactive = sum(powers[1::2])
        return CommunityInterfaceResult(
            community=connection.community,
            bus=connection.bus,
            direction=power.direction,
            load_enabled=load_enabled,
            generator_enabled=generator_enabled,
            commanded_net_active_kw=power.net_active_kw,
            commanded_reactive_power_kvar=power.reactive_power_kvar,
            measured_net_active_kw=measured_active,
            measured_reactive_power_kvar=measured_reactive,
        )

    @staticmethod
    def _read_bus_voltages() -> dict[str, BusVoltage]:
        voltages: dict[str, BusVoltage] = {}
        for bus_name in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(bus_name)
            nodes = tuple(int(node) for node in dss.Bus.Nodes())
            base_kv_line_neutral = float(dss.Bus.kVBase())
            values = dss.Bus.puVmagAngle()
            magnitude = tuple(float(value) for value in values[0::2])
            angle = tuple(float(value) for value in values[1::2])
            voltages[bus_name.upper()] = BusVoltage(
                nodes=nodes,
                base_kv_line_neutral=base_kv_line_neutral,
                magnitude_kv_line_neutral=tuple(
                    value * base_kv_line_neutral for value in magnitude
                ),
                magnitude_pu=magnitude,
                angle_deg=angle,
            )
        return voltages

    @staticmethod
    def _read_line_currents() -> tuple[LineCurrent, ...]:
        readings: list[LineCurrent] = []
        for line_name in dss.Lines.AllNames():
            dss.Circuit.SetActiveElement(f"Line.{line_name}")
            magnitudes = dss.CktElement.CurrentsMagAng()[0::2]
            maximum = max(float(value) for value in magnitudes)
            normal_amps = float(dss.CktElement.NormalAmps())
            emergency_amps = float(dss.CktElement.EmergAmps())
            readings.append(
                LineCurrent(
                    line=line_name,
                    maximum_current_a=maximum,
                    normal_amps=normal_amps,
                    emergency_amps=emergency_amps,
                    loading_percent=100.0 * maximum / normal_amps,
                    rating_source=LINE_RATING_SOURCE,
                )
            )
        return tuple(readings)

    @staticmethod
    def _read_transformer_loading() -> tuple[TransformerLoading, ...]:
        readings: list[TransformerLoading] = []
        for transformer_name in dss.Transformers.AllNames():
            dss.Transformers.Name(transformer_name)
            number_of_conductors = int(dss.CktElement.NumConductors())
            number_of_terminals = int(dss.CktElement.NumTerminals())
            powers = dss.CktElement.Powers()
            winding_powers = _winding_power_components(
                powers,
                number_of_conductors,
                number_of_terminals,
            )
            ratings: list[float] = []
            voltages: list[float] = []
            number_of_windings = int(dss.Transformers.NumWindings())
            for winding in range(1, number_of_windings + 1):
                dss.Transformers.Wdg(winding)
                ratings.append(float(dss.Transformers.kVA()))
                voltages.append(float(dss.Transformers.kV()))
            reference_index = min(
                range(number_of_windings),
                key=lambda index: voltages[index],
            )
            reference_active, reference_reactive, reference_apparent = (
                winding_powers[reference_index]
            )
            reference_rated = ratings[reference_index]
            readings.append(
                TransformerLoading(
                    transformer=transformer_name,
                    winding_active_power_kw=tuple(
                        values[0] for values in winding_powers
                    ),
                    winding_reactive_power_kvar=tuple(
                        values[1] for values in winding_powers
                    ),
                    winding_apparent_power_kva=tuple(
                        values[2] for values in winding_powers
                    ),
                    winding_rated_kva=tuple(ratings),
                    winding_line_voltage_kv=tuple(voltages),
                    reference_winding=reference_index + 1,
                    reference_active_power_kw=reference_active,
                    reference_reactive_power_kvar=reference_reactive,
                    reference_apparent_power_kva=reference_apparent,
                    reference_rated_kva=reference_rated,
                    loading_percent=calculate_transformer_loading_percent(
                        reference_active,
                        reference_reactive,
                        reference_rated,
                    ),
                )
            )
        return tuple(readings)
