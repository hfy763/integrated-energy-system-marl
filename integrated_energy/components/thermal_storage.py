from dataclasses import dataclass

from typing import Mapping, Any
from copy import deepcopy
from ..core.base_component import PhysicalComponent


@dataclass(frozen=True)
class ThermalStorageCommand:
    charge_power_kw_th: float
    discharge_power_kw_th: float = 0.0


class ThermalStorage(PhysicalComponent):
    """DHW tank state model; space heating and room temperature are out of scope."""

    def __init__(self, parameters: Mapping[str, Any]) -> None:
        self.parameters = deepcopy(dict(parameters))
        parameters = self.parameters
        self.energy = self._energy_from_temperature(parameters["initial_temperature"])
        self._reset_step_outputs()

    def _reset_step_outputs(self) -> None:
        self.heat_loss_power_kw_th = 0.0
        self.requested_charge_power_kw_th = 0.0
        self.actual_charge_power_kw_th = 0.0
        self.electric_power_kw_e = 0.0
        self.rejected_charge_power_kw_th = 0.0
        self.requested_discharge_power_kw_th = 0.0
        self.actual_discharge_power_kw_th = 0.0
        self.rejected_discharge_power_kw_th = 0.0
        self.constraint_events: tuple[str, ...] = ()

    def reset(self, initial_state=None) -> dict:
        temperature = (
            self.parameters["initial_temperature"]
            if initial_state is None
            else float(initial_state["temperature"])
        )
        self.energy = self._energy_from_temperature(temperature)
        self._reset_step_outputs()
        return self.get_state()

    def step(
        self,
        command: ThermalStorageCommand,
        inputs: object = None,
        dt_hours: float = 0.0,
    ) -> dict:
        self.requested_charge_power_kw_th = command.charge_power_kw_th
        self.requested_discharge_power_kw_th = command.discharge_power_kw_th
        temperature = self._temperature_from_energy(self.energy)
        requested_loss = max(
            self.parameters["tank_ua"]
            * (temperature - self.parameters["ambient_temperature"])
            / 1000,
            0.0,
        )
        actual_loss = min(requested_loss, self.energy / dt_hours)
        base_energy = self.energy - actual_loss * dt_hours
        events: list[str] = []

        actual_charge = min(
            command.charge_power_kw_th, self.available_charge_kw_th(dt_hours)
        )
        if actual_charge < command.charge_power_kw_th:
            events.append("thermal_storage_capacity_limit")
        stored_energy_before_discharge = (
            base_energy
            + self.parameters["charge_efficiency"] * actual_charge * dt_hours
        )
        self.energy = stored_energy_before_discharge
        actual_discharge = min(
            command.discharge_power_kw_th, self.available_discharge_kw_th(dt_hours)
        )
        if actual_discharge < command.discharge_power_kw_th:
            events.append("thermal_discharge_capacity_limit")
        next_energy = (
            self.energy
            - actual_discharge / self.parameters["discharge_efficiency"] * dt_hours
        )

        self.energy = next_energy
        self.heat_loss_power_kw_th = actual_loss
        self.actual_charge_power_kw_th = actual_charge
        self.electric_power_kw_e = (
            self.actual_charge_power_kw_th / self.parameters["conversion_efficiency"]
        )
        self.rejected_charge_power_kw_th = command.charge_power_kw_th - actual_charge
        self.actual_discharge_power_kw_th = actual_discharge
        self.rejected_discharge_power_kw_th = (
            command.discharge_power_kw_th - actual_discharge
        )
        self.constraint_events = tuple(events)
        return self.get_state()

    def available_charge_kw_th(self, dt_hours: float) -> float:
        charge_power = min(
            self.parameters["max_charge_power"],
            max(
                (self.parameters["effective_capacity"] - self.energy)
                / (self.parameters["charge_efficiency"] * dt_hours),
                0.0,
            ),
        )
        return min(self.parameters["max_charge_power"], charge_power)

    def available_discharge_kw_th(self, dt_hours: float) -> float:
        discharge_power = min(
            self.parameters["max_discharge_power"],
            max(self.energy * self.parameters["discharge_efficiency"] / dt_hours, 0.0),
        )
        return min(self.parameters["max_discharge_power"], discharge_power)

    def _energy_from_temperature(self, temperature: float) -> float:
        return (
            self.parameters["water_volumetric_heat_capacity"]
            * self.parameters["water_volume"]
            * (temperature - self.parameters["minimum_temperature"])
        )

    def _temperature_from_energy(self, energy: float) -> float:
        return self.parameters["minimum_temperature"] + energy / (
            self.parameters["water_volumetric_heat_capacity"]
            * self.parameters["water_volume"]
        )

    def get_state(self) -> dict:
        return {
            "energy_kwh_th": self.energy,
            "temperature_deg_c": self._temperature_from_energy(self.energy),
            "requested_charge_power_kw_th": self.requested_charge_power_kw_th,
            "actual_charge_power_kw_th": self.actual_charge_power_kw_th,
            "electric_power_kw_e": self.electric_power_kw_e,
            "rejected_charge_power_kw_th": self.rejected_charge_power_kw_th,
            "requested_discharge_power_kw_th": self.requested_discharge_power_kw_th,
            "actual_discharge_power_kw_th": self.actual_discharge_power_kw_th,
            "rejected_discharge_power_kw_th": self.rejected_discharge_power_kw_th,
            "heat_loss_power_kw_th": self.heat_loss_power_kw_th,
            "constraint_events": self.constraint_events,
        }
