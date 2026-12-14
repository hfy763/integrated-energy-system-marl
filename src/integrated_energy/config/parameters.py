"""Physical values and the complete configured city composition.

The dictionaries below are the composition source of truth.  Runtime hierarchy
objects are created by walking ``CITY_CONFIG``; no community/building/device
list is embedded in hierarchy classes.
"""

from copy import deepcopy

_HVAC = {
    "rated_cooling_capacity": 9.0,
    "rated_heating_capacity": 14.4,
    "rated_cooling_input_power": 3.0,
    "rated_heating_input_power": 4.8,
    "cooling_cop": 3.0,
    "heating_cop": 3.0,
}
# rated_dc_power is DC kWp; ac_output_limit is the inverter AC-side limit in kW.
_PHOTOVOLTAIC = {
    "rated_dc_power": 6.125,
    "inverter_efficiency": 0.98,
    "ac_output_limit": 6.0,
    "reference_irradiance_w_m2": 1000.0,
}
_BATTERY = {
    "capacity": 8.0,
    "max_charge_power": 3.32,
    "max_discharge_power": 3.32,
    "initial_soc": 0.5,
    "self_discharge_rate": 0.0001,
    "soc_unit": "fraction",
    "charge_efficiency": 0.97,
    "discharge_efficiency": 0.97,
    "soc_min": 0.1,
    "soc_max": 0.9,
}
_TANK = {
    "effective_capacity": 20.35,
    "water_volume": 0.5,
    "minimum_temperature": 20.0,
    "maximum_temperature": 55.0,
    "initial_temperature": 45.0,
    "tank_ua": 2.0,
    "max_charge_power": 3.0,
    "max_discharge_power": 3.0,
    "ambient_temperature": 20.0,
    "charge_efficiency": 1.0,
    "discharge_efficiency": 1.0,
    "water_volumetric_heat_capacity": 1.163,
    "conversion_efficiency": 3,
}

_BASE_BUILDING = {
    "ua": 0.2621,  # kW/K
    "equivalent_heat_capacity": 3.0,  # kWh/K
    "temperature_min": 24.0,
    "temperature_max": 27.0,
    "initial_indoor_temperature": 25.0,
    "other_electric_load": {"enabled": True},
    "components": {
        "hvac": _HVAC,
        "photovoltaic": _PHOTOVOLTAIC,
        "thermal_storage": _TANK,
        "battery": _BATTERY,
    },
}


def _scaled(base: dict) -> dict:
    result = deepcopy(base)
    # UA and equivalent heat capacity remain identical for all building types.
    for key in (
        "rated_cooling_capacity",
        "rated_heating_capacity",
        "rated_cooling_input_power",
        "rated_heating_input_power",
        "rated_dc_power",
        "ac_output_limit",
        "capacity",
        "max_charge_power",
        "max_discharge_power",
        "effective_capacity",
        "water_volume",
    ):
        for group in ("hvac", "photovoltaic", "battery", "thermal_storage"):
            if key in result["components"][group]:
                result["components"][group][key] *= 2
    return result


BUILDING_PARAMETERS = {
    "residential": deepcopy(_BASE_BUILDING),
    "independent_commercial": _scaled(_BASE_BUILDING),  # 独立商业
    "street_commercial": _scaled(_BASE_BUILDING),  # 临街商业
    "small_office_building": deepcopy(_BASE_BUILDING),  # 小型办公楼
    "medium_office_building": _scaled(_BASE_BUILDING),  # 中型办公楼
}
for building_type, parameters in BUILDING_PARAMETERS.items():
    parameters["building_type"] = building_type

BUILDING_TYPE_ORDER = (
    "residential",
    "independent_commercial",
    "street_commercial",
    "small_office_building",
    "medium_office_building",
)

_PUBLIC = {
    "photovoltaic": {
        "rated_dc_power": 6.0,
        "inverter_efficiency": 0.98,
        "ac_output_limit": 6.0,
        "reference_irradiance_w_m2": 1000.0,
    },
    "thermal_storage": {
        "effective_capacity": 61.06,
        "water_volume": 1.5,
        "minimum_temperature": 20.0,
        "maximum_temperature": 55.0,
        "initial_temperature": 45.0,
        "tank_ua": 4.0,
        "max_charge_power": 9.0,
        "max_discharge_power": 9.0,
        "ambient_temperature": 20.0,
        "charge_efficiency": 1.0,
        "discharge_efficiency": 1.0,
        "water_volumetric_heat_capacity": 1.163,
        "conversion_efficiency": 3,
    },
    "battery": {
        "capacity": 24.0,
        "max_charge_power": 6.0,
        "max_discharge_power": 6.0,
        "initial_soc": 0.5,
        "self_discharge_rate": 0.0001,
        "soc_unit": "fraction",
        "charge_efficiency": 0.97,
        "discharge_efficiency": 0.97,
        "soc_min": 0.1,
        "soc_max": 0.9,
    },
}
COMMUNITY_TYPE_ORDER = ("residential", "commercial", "office")
COMMUNITY_PARAMETERS = {
    name: {
        "community_type": name,
        "public_components": deepcopy(_PUBLIC),
    }
    for name in COMMUNITY_TYPE_ORDER
}
CITY_PARAMETERS = {"max_grid_export_power": 0.0}

REWARD_PARAMETERS = {
    "grid_import_reference_power_kw": 252.1606015,
    "grid_import_reference_components": {
        "component_reference_power_kw": 109.08,
        "other_load_reference_power_kw": 143.0806015,
        "buildings": {
            "residential_building_1": {
                "hvac_max_input_power_kw": 4.8,
                "thermal_storage_max_electric_power_kw": 1.0,
                "battery_max_charge_power_kw": 3.32,
                "total_reference_power_kw": 9.12,
            },
            "residential_building_2": {
                "hvac_max_input_power_kw": 4.8,
                "thermal_storage_max_electric_power_kw": 1.0,
                "battery_max_charge_power_kw": 3.32,
                "total_reference_power_kw": 9.12,
            },
            "independent_commercial": {
                "hvac_max_input_power_kw": 9.6,
                "thermal_storage_max_electric_power_kw": 2.0,
                "battery_max_charge_power_kw": 6.64,
                "total_reference_power_kw": 18.24,
            },
            "street_commercial": {
                "hvac_max_input_power_kw": 9.6,
                "thermal_storage_max_electric_power_kw": 2.0,
                "battery_max_charge_power_kw": 6.64,
                "total_reference_power_kw": 18.24,
            },
            "small_office_building": {
                "hvac_max_input_power_kw": 4.8,
                "thermal_storage_max_electric_power_kw": 1.0,
                "battery_max_charge_power_kw": 3.32,
                "total_reference_power_kw": 9.12,
            },
            "medium_office_building": {
                "hvac_max_input_power_kw": 9.6,
                "thermal_storage_max_electric_power_kw": 2.0,
                "battery_max_charge_power_kw": 6.64,
                "total_reference_power_kw": 18.24,
            },
        },
        "communities": {
            "residential_community": {
                "thermal_storage_max_electric_power_kw": 3.0,
                "battery_max_charge_power_kw": 6.0,
                "total_reference_power_kw": 9.0,
            },
            "commercial_community": {
                "thermal_storage_max_electric_power_kw": 3.0,
                "battery_max_charge_power_kw": 6.0,
                "total_reference_power_kw": 9.0,
            },
            "office_community": {
                "thermal_storage_max_electric_power_kw": 3.0,
                "battery_max_charge_power_kw": 6.0,
                "total_reference_power_kw": 9.0,
            },
        },
        "building_other_load_max_power_kw": {
            "residential_building_1": 9.70014413,
            "residential_building_2": 8.77577567,
            "independent_commercial": 40.53528799,
            "street_commercial": 23.70606485,
            "small_office_building": 10.40786038,
            "medium_office_building": 49.95546848,
        },
        "community_other_load_max_power_kw": {},
    },
    "weights": {
        "grid_import": 1.0,
        "dhw_unmet": 5.0,
        "dhw_excess": 0.5,
        "comfort": 3.0,
    },
    "dhw_over_supply_tolerance_ratio": 0.05,
    "dhw_zero_demand_reference_kwh_th": 1.0,
    "dhw_zero_demand_excess_multiplier": 2.0,
    "dhw_building_sharing_ratio": 0.5,
    "dhw_community_sharing_ratio": 0.5,
}

ACTION_PARAMETERS = {}

TRAINING_PARAMETERS = {
    "dt_hours": 1.0,
    "reward": REWARD_PARAMETERS,
    "action": ACTION_PARAMETERS,
}

ELECTRICITY_NETWORK_PARAMETERS = {
    "voltage_levels": {
        "medium_voltage_kv": 10.0,
        "low_voltage_kv": 0.4,
    },
    "default_power_factor": 0.95,
    "lines": {
        "line:city:residential_community": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:city:commercial_community": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:city:office_community": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:residential_community:residential_building_1": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:residential_community:residential_building_2": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:commercial_community:independent_commercial": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:commercial_community:street_commercial": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:office_community:small_office_building": {
            "r_ohm": None,
            "x_ohm": None,
        },
        "line:office_community:medium_office_building": {
            "r_ohm": None,
            "x_ohm": None,
        },
    },
    "transformers": {
        "transformer:residential_community": {
            "high_voltage_bus_id": "community:residential_community:hv",
            "low_voltage_bus_id": "community:residential_community",
            "high_voltage_kv": 10.0,
            "low_voltage_kv": 0.4,
            "ideal": True,
        },
        "transformer:commercial_community": {
            "high_voltage_bus_id": "community:commercial_community:hv",
            "low_voltage_bus_id": "community:commercial_community",
            "high_voltage_kv": 10.0,
            "low_voltage_kv": 0.4,
            "ideal": True,
        },
        "transformer:office_community": {
            "high_voltage_bus_id": "community:office_community:hv",
            "low_voltage_bus_id": "community:office_community",
            "high_voltage_kv": 10.0,
            "low_voltage_kv": 0.4,
            "ideal": True,
        },
    },
}

CITY_CONFIG = {
    "grid_boundary": deepcopy(CITY_PARAMETERS),
    "electricity_network": deepcopy(ELECTRICITY_NETWORK_PARAMETERS),
    "communities": {
        "residential_community": {
            "community_type": "residential",
            "buildings": {
                "residential_building_1": deepcopy(BUILDING_PARAMETERS["residential"]),
                "residential_building_2": deepcopy(BUILDING_PARAMETERS["residential"]),
            },
            "public_components": deepcopy(_PUBLIC),
        },
        "commercial_community": {
            "community_type": "commercial",
            "buildings": {
                "independent_commercial": deepcopy(
                    BUILDING_PARAMETERS["independent_commercial"]
                ),
                "street_commercial": deepcopy(
                    BUILDING_PARAMETERS["street_commercial"]
                ),
            },
            "public_components": deepcopy(_PUBLIC),
        },
        "office_community": {
            "community_type": "office",
            "buildings": {
                "small_office_building": deepcopy(
                    BUILDING_PARAMETERS["small_office_building"]
                ),
                "medium_office_building": deepcopy(
                    BUILDING_PARAMETERS["medium_office_building"]
                ),
            },
            "public_components": deepcopy(_PUBLIC),
        },
    },
}

PARAMETERS = {
    "building": BUILDING_PARAMETERS,
    "community": COMMUNITY_PARAMETERS,
    "city": CITY_PARAMETERS,
    "electricity_network": ELECTRICITY_NETWORK_PARAMETERS,
    "city_config": CITY_CONFIG,
    "training": TRAINING_PARAMETERS,
}
