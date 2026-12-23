"""External time-series data used to drive the physical simulation."""

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ExternalTimeSeries:
    timestamps: Sequence[datetime]
    outdoor_temperature: Sequence[float]
    diffuse_solar_irradiance: Sequence[float]
    direct_solar_irradiance: Sequence[float]
    building_other_electric_load_power_kw: Mapping[str, Sequence[float]]
    building_dhw_demand_kwh_th: Mapping[str, Sequence[float]]

    @property
    def length(self) -> int:
        return len(self.timestamps)

    def at(self, step_index: int) -> dict[str, object]:
        return {
            "step_index": step_index,
            "timestamp": self.timestamps[step_index],
            "outdoor_temperature": self.outdoor_temperature[step_index],
            "diffuse_solar_irradiance": self.diffuse_solar_irradiance[step_index],
            "direct_solar_irradiance": self.direct_solar_irradiance[step_index],
            "building_other_electric_load_power_kw": {
                name: series[step_index]
                for name, series in (self.building_other_electric_load_power_kw.items())
            },
            "building_dhw_demand_kwh_th": {
                name: series[step_index]
                for name, series in (self.building_dhw_demand_kwh_th.items())
            },
        }

    def next(self, step_index: int) -> dict[str, object]:
        return self.at(step_index + 1)
