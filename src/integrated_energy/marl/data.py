"""Preprocessed MAPPO data interface and synchronized time-window slicing."""

import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..config.parameters import CITY_CONFIG
from ..core.time_series import ExternalTimeSeries


TRAIN_RATIO = 0.8
EVALUATION_HOURS = 168
TRAINING_BOOTSTRAP_HOURS = 1
SHANGHAI_TIMEZONE = timezone(timedelta(hours=8), name="Asia/Shanghai")
UNIX_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)


BUILDING_ORDER = tuple(
    building_name
    for community_config in CITY_CONFIG["communities"].values()
    for building_name in community_config["buildings"]
)
COMMUNITY_ORDER = tuple(CITY_CONFIG["communities"])
BUILDING_CSV_FILES = {
    "residential_building_1": "residential_1.csv",
    "residential_building_2": "residential_2.csv",
    "independent_commercial": "independent_commercial.csv",
    "street_commercial": "street_commercial.csv",
    "small_office_building": "small_office_building.csv",
    "medium_office_building": "medium_office_building.csv",
}


@dataclass(frozen=True)
class MAPPODataWindow:
    external_data: ExternalTimeSeries
    indoor_temperature: Mapping[str, float]
    start_index: int


@dataclass(frozen=True)
class MAPPODataSet:
    external_data: ExternalTimeSeries
    indoor_dry_bulb_temperature: Mapping[str, Sequence[float]]
    occupant_count: Mapping[str, Sequence[float]]
    data_sha256: str

    @property
    def length(self) -> int:
        return self.external_data.length

    @property
    def training_end_index(self) -> int:
        return int(self.length * TRAIN_RATIO)

    @property
    def training_window_count(self) -> int:
        hours = EVALUATION_HOURS + TRAINING_BOOTSTRAP_HOURS
        return self.training_end_index - hours + 1

    @property
    def evaluation_start_index(self) -> int:
        return self.training_end_index

    def sample_training_starts(
        self,
        count: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        return rng.choice(
            self.training_window_count,
            size=count,
            replace=False,
        )

    def window(self, start_index: int, length: int) -> MAPPODataWindow:
        stop_index = start_index + length
        external = self.external_data
        return MAPPODataWindow(
            external_data=ExternalTimeSeries(
                outdoor_temperature=external.outdoor_temperature[
                    start_index:stop_index
                ],
                diffuse_solar_irradiance=external.diffuse_solar_irradiance[
                    start_index:stop_index
                ],
                direct_solar_irradiance=external.direct_solar_irradiance[
                    start_index:stop_index
                ],
                building_other_electric_load_power_kw={
                    name: values[start_index:stop_index]
                    for name, values in external.building_other_electric_load_power_kw.items()
                },
                building_dhw_demand_kwh_th={
                    name: values[start_index:stop_index]
                    for name, values in external.building_dhw_demand_kwh_th.items()
                },
                timestamps=external.timestamps[start_index:stop_index],
            ),
            indoor_temperature={
                name: float(values[start_index])
                for name, values in self.indoor_dry_bulb_temperature.items()
            },
            start_index=start_index,
        )

    def evaluation_window(self) -> MAPPODataWindow:
        return self.window(
            self.evaluation_start_index,
            EVALUATION_HOURS + TRAINING_BOOTSTRAP_HOURS,
        )

    @classmethod
    def from_components(
        cls,
        *,
        timestamps: Sequence[datetime],
        outdoor_temperature: Sequence[float],
        diffuse_solar_irradiance: Sequence[float],
        direct_solar_irradiance: Sequence[float],
        building_other_electric_load_power_kw: Mapping[str, Sequence[float]],
        building_dhw_demand_kwh_th: Mapping[str, Sequence[float]],
        indoor_dry_bulb_temperature: Mapping[str, Sequence[float]],
        occupant_count: Mapping[str, Sequence[float]],
    ) -> "MAPPODataSet":
        normalized_timestamps = [
            _as_shanghai_time(timestamp) for timestamp in timestamps
        ]
        outdoor_temperature = np.asarray(outdoor_temperature, dtype=float)
        diffuse_solar_irradiance = np.asarray(
            diffuse_solar_irradiance,
            dtype=float,
        )
        direct_solar_irradiance = np.asarray(
            direct_solar_irradiance,
            dtype=float,
        )
        building_other_electric_load_power_kw = {
            name: np.asarray(values, dtype=float)
            for name, values in building_other_electric_load_power_kw.items()
        }
        building_dhw_demand_kwh_th = {
            name: np.asarray(values, dtype=float)
            for name, values in building_dhw_demand_kwh_th.items()
        }
        indoor_dry_bulb_temperature = {
            name: np.asarray(values, dtype=float)
            for name, values in indoor_dry_bulb_temperature.items()
        }
        occupant_count = {
            name: np.asarray(values, dtype=float)
            for name, values in occupant_count.items()
        }
        return cls(
            external_data=ExternalTimeSeries(
                timestamps=normalized_timestamps,
                outdoor_temperature=outdoor_temperature,
                diffuse_solar_irradiance=diffuse_solar_irradiance,
                direct_solar_irradiance=direct_solar_irradiance,
                building_other_electric_load_power_kw=(
                    building_other_electric_load_power_kw
                ),
                building_dhw_demand_kwh_th=building_dhw_demand_kwh_th,
            ),
            indoor_dry_bulb_temperature=(indoor_dry_bulb_temperature),
            occupant_count=occupant_count,
            data_sha256=compute_data_sha256(
                _dataset_hash_fields(
                    timestamps=normalized_timestamps,
                    outdoor_temperature=outdoor_temperature,
                    diffuse_solar_irradiance=diffuse_solar_irradiance,
                    direct_solar_irradiance=direct_solar_irradiance,
                    building_other_electric_load_power_kw=(
                        building_other_electric_load_power_kw
                    ),
                    building_dhw_demand_kwh_th=(building_dhw_demand_kwh_th),
                    indoor_dry_bulb_temperature=(indoor_dry_bulb_temperature),
                    occupant_count=occupant_count,
                )
            ),
        )

    @classmethod
    def from_csv_directory(
        cls,
        path: str | Path = "data",
    ) -> "MAPPODataSet":
        data_directory = Path(path)
        building_rows = {}
        for building_name in BUILDING_ORDER:
            csv_path = (
                data_directory
                / "building_data"
                / BUILDING_CSV_FILES[building_name]
            )
            with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
                building_rows[building_name] = list(csv.DictReader(csv_file))

        weather_path = data_directory / "weather" / "weather.csv"
        with weather_path.open(encoding="utf-8-sig", newline="") as csv_file:
            weather_rows = list(csv.DictReader(csv_file))

        reference_rows = building_rows[BUILDING_ORDER[0]]
        timestamps = [
            datetime(
                int(row["year"]),
                int(row["month"]),
                int(row["day"]),
                hour=int(row["hour_ending"]) - 1,
                tzinfo=SHANGHAI_TIMEZONE,
            )
            for row in reference_rows
        ]
        return cls.from_components(
            timestamps=timestamps,
            outdoor_temperature=[
                float(row["outdoor_dry_bulb_temperature"]) for row in weather_rows
            ],
            diffuse_solar_irradiance=[
                float(row["diffuse_solar_irradiance"]) for row in weather_rows
            ],
            direct_solar_irradiance=[
                float(row["direct_solar_irradiance"]) for row in weather_rows
            ],
            building_other_electric_load_power_kw={
                name: [float(row["non_shiftable_load"]) for row in rows]
                for name, rows in building_rows.items()
            },
            building_dhw_demand_kwh_th={
                name: [float(row["dhw_demand"]) for row in rows]
                for name, rows in building_rows.items()
            },
            indoor_dry_bulb_temperature={
                name: [
                    float(row["indoor_dry_bulb_temperature"]) for row in rows
                ]
                for name, rows in building_rows.items()
            },
            occupant_count={
                name: [float(row["occupant_count"]) for row in rows]
                for name, rows in building_rows.items()
            },
        )


def _as_shanghai_time(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=SHANGHAI_TIMEZONE)
    return timestamp.astimezone(SHANGHAI_TIMEZONE)


def _dataset_hash_fields(
    *,
    timestamps: Sequence[datetime],
    outdoor_temperature: Sequence[float],
    diffuse_solar_irradiance: Sequence[float],
    direct_solar_irradiance: Sequence[float],
    building_other_electric_load_power_kw: Mapping[str, Sequence[float]],
    building_dhw_demand_kwh_th: Mapping[str, Sequence[float]],
    indoor_dry_bulb_temperature: Mapping[str, Sequence[float]],
    occupant_count: Mapping[str, Sequence[float]],
) -> dict[str, Sequence]:
    fields: dict[str, Sequence] = {
        "timestamps": np.asarray(
            [_datetime_to_unix_nanoseconds(timestamp) for timestamp in timestamps],
            dtype=np.int64,
        ),
        "outdoor_temperature": outdoor_temperature,
        "diffuse_solar_irradiance": diffuse_solar_irradiance,
        "direct_solar_irradiance": direct_solar_irradiance,
        "building_other_electric_load_power_kw": (
            building_other_electric_load_power_kw
        ),
        "building_dhw_demand_kwh_th": building_dhw_demand_kwh_th,
        "indoor_dry_bulb_temperature": (indoor_dry_bulb_temperature),
        "occupant_count": occupant_count,
    }
    flattened_fields: dict[str, Sequence] = {}
    for field_name, values in fields.items():
        if isinstance(values, Mapping):
            for member_name, member_values in values.items():
                flattened_fields[f"{field_name}.{member_name}"] = member_values
        else:
            flattened_fields[field_name] = values
    return flattened_fields


def _datetime_to_unix_nanoseconds(timestamp: datetime) -> int:
    elapsed = timestamp.astimezone(timezone.utc) - UNIX_EPOCH_UTC
    return (
        elapsed.days * 86_400 + elapsed.seconds
    ) * 1_000_000_000 + elapsed.microseconds * 1_000


def _canonical_array(values: Sequence) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind in "biufc":
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
    return np.ascontiguousarray(array)


def _hash_frame(digest: Any, payload: bytes) -> None:
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def compute_data_sha256(
    fields: Mapping[str, Sequence],
) -> str:
    """Hash loaded field content with stable names, dtype, shape, and bytes."""
    digest = hashlib.sha256()
    for name in sorted(fields):
        array = _canonical_array(fields[name])
        shape = b"".join(int(dimension).to_bytes(8, "big") for dimension in array.shape)
        _hash_frame(digest, name.encode("utf-8"))
        _hash_frame(digest, array.dtype.str.encode("ascii"))
        _hash_frame(digest, shape)
        _hash_frame(digest, array.tobytes(order="C"))
    return digest.hexdigest()
