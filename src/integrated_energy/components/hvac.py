from dataclasses import dataclass
from typing import Literal, Mapping, Any
from copy import deepcopy

from ..core.base_component import PhysicalComponent


@dataclass(frozen=True)
class HVACCommand:
    mode: Literal["off", "cooling", "heating"]
    operating_fraction: float  # unitless, [0, 1]


class HVAC(PhysicalComponent):
    """Externally commanded heat pump; it selects no operating point itself."""

    def __init__(self, parameters: Mapping[str, Any]) -> None:
        self.parameters = deepcopy(dict(parameters))
        self.mode = "off"
        self.cooling_power = self.heating_power = self.electric_power = 0.0

    def reset(self, initial_state=None) -> dict:
        self.mode = "off"
        self.cooling_power = self.heating_power = self.electric_power = 0.0
        return self.get_state()

    def step(
        self, command: HVACCommand, inputs: object = None, dt_hours: float = 0.0
    ) -> dict:
        if command.mode == "off":
            return self.reset()
        self.mode = command.mode
        if command.mode == "cooling":
            self.cooling_power = (
                self.parameters["rated_cooling_capacity"] * command.operating_fraction
            )
            self.heating_power = 0.0
            self.electric_power = (
                self.parameters["rated_cooling_input_power"]
                * command.operating_fraction
            )
        else:
            self.cooling_power = 0.0
            self.heating_power = (
                self.parameters["rated_heating_capacity"] * command.operating_fraction
            )
            self.electric_power = (
                self.parameters["rated_heating_input_power"]
                * command.operating_fraction
            )
        return self.get_state()

    def get_state(self) -> dict:
        return {
            "mode": self.mode,
            "cooling_power_kw_th": self.cooling_power,
            "heating_power_kw_th": self.heating_power,
            "electric_power_kw_e": self.electric_power,
        }
