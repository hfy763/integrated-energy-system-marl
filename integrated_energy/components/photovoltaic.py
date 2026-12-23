from dataclasses import dataclass

from typing import Mapping, Any
from copy import deepcopy
from ..core.base_component import PhysicalComponent
from ..exceptions import ParameterValidationError


@dataclass(frozen=True)
class PVInput:
    diffuse_solar_irradiance: float  # W/m2
    direct_solar_irradiance: float  # W/m2, horizontal plane


class Photovoltaic(PhysicalComponent):
    def __init__(self, parameters: Mapping[str, Any]) -> None:
        self.parameters = deepcopy(dict(parameters))
        self.generation_power = 0.0

    def reset(self, initial_state=None) -> dict:
        self.generation_power = 0.0
        return self.get_state()

    def available_power_kw(
        self,
        diffuse_solar_irradiance: float,
        direct_solar_irradiance: float,
    ) -> float:
        total_horizontal_irradiance = (
            diffuse_solar_irradiance + direct_solar_irradiance
        )
        if total_horizontal_irradiance < 0:
            raise ParameterValidationError(
                "PV total horizontal irradiance must be non-negative."
            )
        return min(
            float(self.parameters["inverter_efficiency"])
            * float(self.parameters["rated_dc_power"])
            * total_horizontal_irradiance
            / float(self.parameters["reference_irradiance_w_m2"]),
            float(self.parameters["ac_output_limit"]),
        )

    def step(self, command: object, inputs: PVInput, dt_hours: float) -> dict:
        self.generation_power = self.available_power_kw(
            inputs.diffuse_solar_irradiance,
            inputs.direct_solar_irradiance,
        )
        return self.get_state()

    def get_state(self) -> dict:
        return {"generation_power_kw": self.generation_power}
