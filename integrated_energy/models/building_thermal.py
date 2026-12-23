"""Single-zone building thermal model."""

from typing import Any, Mapping


class BuildingThermalModel:
    def __init__(self, parameters: Mapping[str, Any]) -> None:
        self.ua = parameters["ua"]  # kW/K
        self.equivalent_heat_capacity = parameters["equivalent_heat_capacity"]  # kWh/K
        self.temperature_min = parameters["temperature_min"]
        self.temperature_max = parameters["temperature_max"]

    def advance(
        self,
        *,
        indoor_temperature: float,
        outdoor_temperature: float,
        solar_heat_gain: float,
        heating_power: float,
        cooling_power: float,
        dt_hours: float,
    ) -> tuple[float, dict]:
        heat_balance = (
            heating_power
            - cooling_power
            + solar_heat_gain
            - self.ua * (indoor_temperature - outdoor_temperature)
        )
        next_temperature = (
            indoor_temperature + dt_hours / self.equivalent_heat_capacity * heat_balance
        )
        comfort_violation = {
            "season": None,
            "below_deg_c": max(self.temperature_min - next_temperature, 0.0),
            "above_deg_c": max(next_temperature - self.temperature_max, 0.0),
        }
        return next_temperature, comfort_violation
