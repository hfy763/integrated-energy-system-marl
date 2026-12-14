from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

from ..core.base_component import PhysicalComponent


@dataclass(frozen=True)
class BatteryCommand:
    power_fraction: float


@dataclass(frozen=True)
class ElectricityBalanceInput:
    # Positive is local demand; negative is local surplus before battery operation.
    local_net_power_kw: float


class Battery(PhysicalComponent):
    def __init__(self, parameters: Mapping[str, Any]) -> None:
        self.parameters = deepcopy(dict(parameters))
        parameters = self.parameters
        divisor = 100 if parameters["soc_unit"] == "percent" else 1
        self.energy = parameters["capacity"] * parameters["initial_soc"] / divisor
        self.charge_power = self.discharge_power = 0.0
        self.power_fraction = 0.0

    def reset(self, initial_state=None) -> dict:
        divisor = 100 if self.parameters["soc_unit"] == "percent" else 1
        soc = (
            self.parameters["initial_soc"] / divisor
            if initial_state is None
            else float(initial_state["soc"])
        )
        self.energy = self.parameters["capacity"] * soc
        self.charge_power = self.discharge_power = 0.0
        self.power_fraction = 0.0
        return self.get_state()

    def calculate_power(
        self,
        command: BatteryCommand,
        inputs: ElectricityBalanceInput,
        dt_hours: float,
    ) -> tuple[float, float]:
        local_net_power = float(inputs.local_net_power_kw)
        charge_power = 0.0
        discharge_power = 0.0
        if command.power_fraction > 0.0:
            charge_power = min(
                command.power_fraction * self.parameters["max_charge_power"],
                self.available_charge_power_kw(dt_hours),
            )
        elif command.power_fraction < 0.0 and local_net_power > 0.0:
            discharge_power = min(
                -command.power_fraction * self.parameters["max_discharge_power"],
                local_net_power,
                self.available_discharge_power_kw(dt_hours),
            )
        return charge_power, discharge_power

    def step(
        self,
        command: BatteryCommand,
        inputs: ElectricityBalanceInput,
        dt_hours: float = 0.0,
    ) -> dict:
        charge_power, discharge_power = self.calculate_power(
            command,
            inputs,
            dt_hours,
        )
        divisor = 100 if self.parameters["soc_unit"] == "percent" else 1
        lower, upper = (
            self.parameters["soc_min"] / divisor,
            self.parameters["soc_max"] / divisor,
        )
        proposed = (
            self.energy * (1 - self.parameters["self_discharge_rate"] * dt_hours)
            + self.parameters["charge_efficiency"] * charge_power * dt_hours
            - discharge_power * dt_hours / self.parameters["discharge_efficiency"]
        )
        self.energy = min(
            max(proposed, lower * self.parameters["capacity"]),
            upper * self.parameters["capacity"],
        )
        self.charge_power, self.discharge_power = charge_power, discharge_power
        self.power_fraction = command.power_fraction
        return self.get_state()

    def get_state(self) -> dict:
        return {
            "energy_kwh": self.energy,
            "soc_fraction": self.energy / self.parameters["capacity"],
            "power_fraction": self.power_fraction,
            "charge_power_kw": self.charge_power,
            "discharge_power_kw": self.discharge_power,
        }

    def available_charge_power_kw(self, dt_hours: float) -> float:
        upper = self.parameters["soc_max"] / (
            100 if self.parameters["soc_unit"] == "percent" else 1
        )
        if self.energy >= upper * self.parameters["capacity"]:
            return 0.0
        return min(
            self.parameters["max_charge_power"],
            max(
                (
                    upper * self.parameters["capacity"]
                    - self.energy
                    * (1 - self.parameters["self_discharge_rate"] * dt_hours)
                )
                / (self.parameters["charge_efficiency"] * dt_hours),
                0.0,
            ),
        )

    def available_discharge_power_kw(self, dt_hours: float) -> float:
        lower = self.parameters["soc_min"] / (
            100 if self.parameters["soc_unit"] == "percent" else 1
        )
        if self.energy <= lower * self.parameters["capacity"]:
            return 0.0
        return min(
            self.parameters["max_discharge_power"],
            max(
                (
                    self.energy
                    * (1 - self.parameters["self_discharge_rate"] * dt_hours)
                    - lower * self.parameters["capacity"]
                )
                * self.parameters["discharge_efficiency"]
                / dt_hours,
                0.0,
            ),
        )
