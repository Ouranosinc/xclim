"""Temperature indicator definitions."""

from __future__ import annotations

from typing import Any

from xarray import DataArray

from xclim import compute
from xclim.compute import generic
from xclim.core import InputKind, cfchecks
from xclim.core.indicator import (
    Daily,
    Hourly,
    Indicator,
    ResamplingIndicatorWithIndexing,
)

__all__ = [
    "australian_hardiness_zones",
    "biologically_effective_degree_days",
    "chill_portions",
    "chill_units",
    "cold_spell_days",
    "cold_spell_duration_index",
    "cold_spell_frequency",
    "cold_spell_max_length",
    "cold_spell_total_length",
    "consecutive_frost_days",
    "cool_night_index",
    "cooling_degree_days",
    "cooling_degree_days_approximation",
    "corn_heat_units",
    "daily_freezethaw_cycles",
    "daily_temperature_range",
    "daily_temperature_range_variability",
    "day_to_day_temperature_variability",
    "degree_days_exceedance_date",
    "effective_growing_degree_days",
    "extreme_temperature_range",
    "fire_season",
    "first_day_tg_above",
    "first_day_tg_below",
    "first_day_tn_above",
    "first_day_tn_below",
    "first_day_tx_above",
    "first_day_tx_below",
    "freezethaw_spell_frequency",
    "freezethaw_spell_max_length",
    "freezethaw_spell_mean_length",
    "freezing_degree_days",
    "freshet_start",
    "frost_days",
    "frost_free_season_end",
    "frost_free_season_length",
    "frost_free_season_start",
    "frost_free_spell_max_length",
    "frost_season_length",
    "growing_degree_days",
    "growing_season_end",
    "growing_season_length",
    "growing_season_start",
    "heat_spell_frequency",
    "heat_spell_max_length",
    "heat_spell_total_length",
    "heat_wave_frequency",
    "heat_wave_index",
    "heat_wave_max_length",
    "heat_wave_total_length",
    "heating_degree_days",
    "heating_degree_days_approximation",
    "hot_days",
    "hot_spell_frequency",
    "hot_spell_max_length",
    "hot_spell_max_magnitude",
    "hot_spell_total_length",
    "huglin_index",
    "ice_days",
    "last_spring_frost",
    "late_frost_days",
    "latitude_temperature_index",
    "max_daily_temperature_range",
    "maximum_consecutive_frost_free_days",
    "maximum_consecutive_warm_days",
    "tg10p",
    "tg90p",
    "tg_days_above",
    "tg_days_below",
    "tg_max",
    "tg_mean",
    "tg_min",
    "thawing_degree_days",
    "tn10p",
    "tn90p",
    "tn_days_above",
    "tn_days_below",
    "tn_max",
    "tn_mean",
    "tn_min",
    "tropical_nights",
    "tx10p",
    "tx90p",
    "tx_days_above",
    "tx_days_below",
    "tx_max",
    "tx_mean",
    "tx_min",
    "tx_tn_days_above",
    "usda_hardiness_zones",
    "warm_spell_duration_index",
]


# We need to declare the class here so that the `atmos` realm is automatically detected.
class TempDailyNoResampling(Indicator):
    """Indicators involving daily temperature without resampling."""

    src_freq = "D"


class Temp(Daily):
    """Indicators involving daily temperature."""

    keywords = ["temperature"]


class TempHourly(Hourly):
    """Temperature indicators involving hourly temperature."""

    keywords = ["temperature"]


class TempWithIndexing(ResamplingIndicatorWithIndexing):
    """Indicators involving daily temperature and adding an indexing possibility."""

    src_freq = "D"
    keywords = ["temperature"]


class TempHourlyWithIndexing(ResamplingIndicatorWithIndexing):
    """Indicators involving hourly temperature and adding an indexing possibility."""

    src_freq = "h"
    keywords = ["temperature"]


tn_days_above = Temp(
    title="Number of days with minimum temperature above a given threshold",
    identifier="tn_days_above",
    units="days",
    standard_name="number_of_days_with_air_temperature_above_threshold",
    long_name="The number of days with minimum temperature above {thresh}",
    description="{freq} number of days where daily minimum temperature exceeds {thresh}.",
    abstract="The number of days with minimum temperature above a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmin"},
    parameters={
        "condition": {"default": ">"},
        "thresh": {"default": "20 °C"},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

tn_days_below = Temp(
    title="Number of days with minimum temperature below a given threshold",
    identifier="tn_days_below",
    units="days",
    standard_name="number_of_days_with_air_temperature_below_threshold",
    long_name="The number of days with minimum temperature below {thresh}",
    description="{freq} number of days where daily minimum temperature is below {thresh}.",
    abstract="The number of days with minimum temperature below a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmin"},
    parameters={
        "condition": {"default": "<"},
        "thresh": {"default": "-10 °C"},
        "constrain": ("<", "<="),
        "freq": {"default": "YS"},
    },
)

tg_days_above = Temp(
    title="Number of days with mean temperature above a given threshold",
    identifier="tg_days_above",
    units="days",
    standard_name="number_of_days_with_air_temperature_above_threshold",
    long_name="The number of days with mean temperature above {thresh}",
    description="{freq} number of days where daily mean temperature exceeds {thresh}.",
    abstract="The number of days with mean temperature above a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tas"},
    parameters={
        "condition": {"default": ">"},
        "thresh": {"default": "10 °C"},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

tg_days_below = Temp(
    title="Number of days with mean temperature below a given threshold",
    identifier="tg_days_below",
    units="days",
    standard_name="number_of_days_with_air_temperature_below_threshold",
    long_name="The number of days with mean temperature below {thresh}",
    description="{freq} number of days where daily mean temperature is below {thresh}.",
    abstract="The number of days with mean temperature below a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tas"},
    parameters={
        "condition": {"default": "<"},
        "thresh": {"default": "10 °C"},
        "constrain": ("<", "<="),
        "freq": {"default": "YS"},
    },
)

tx_days_above = Temp(
    title="Number of days with maximum temperature above a given threshold",
    identifier="tx_days_above",
    units="days",
    standard_name="number_of_days_with_air_temperature_above_threshold",
    long_name="The number of days with maximum temperature above {thresh}",
    description="{freq} number of days where daily maximum temperature exceeds {thresh}.",
    abstract="The number of days with maximum temperature above a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmax"},
    parameters={
        "condition": {"default": ">"},
        "thresh": {"default": "25 °C"},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

tx_days_below = Temp(
    title="Number of days with maximum temperature below a given threshold",
    identifier="tx_days_below",
    units="days",
    standard_name="number_of_days_with_air_temperature_below_threshold",
    long_name="The number of days with maximum temperature below {thresh}",
    description="{freq} number of days where daily max temperature is below {thresh}.",
    abstract="The number of days with maximum temperature below a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmax"},
    parameters={
        "condition": {"default": "<"},
        "thresh": {"default": "25 °C"},
        "constrain": ("<", "<="),
        "freq": {"default": "YS"},
    },
)

tx_tn_days_above = Temp(
    title="Number of days with daily minimum and maximum temperatures exceeding thresholds",
    identifier="tx_tn_days_above",
    units="days",
    standard_name="number_of_days_with_air_temperature_above_threshold",
    long_name="Number of days with daily minimum above {thresh_tasmin} "
    "and daily maximum temperatures above {thresh_tasmax}",
    description="{freq} number of days where daily maximum temperature exceeds {thresh_tasmax} and minimum "
    "temperature exceeds {thresh_tasmin}.",
    abstract="Number of days with daily maximum and minimum temperatures above given thresholds.",
    cell_methods="",
    compute=generic.bivariate_count_occurrences,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={
        "condition1": {"name": "condition", "default": ">"},
        "condition2": None,
        "thresh1": {"name": "thresh_tasmin", "default": "22 °C"},
        "thresh2": {"name": "thresh_tasmax", "default": "30 °C"},
        "var_reducer": "all",
        "constrain1": (">", ">="),
        "constrain2": None,
        "freq": {"default": "YS"},
    },
)


hot_days = Temp(
    title="Hot days",
    identifier="hot_days",
    units="days",
    standard_name="days_with_air_temperature_above_threshold",
    long_name="Number of days where the daily maximum temperature is above {thresh}",
    description="{freq} number of days where the daily maximum temperature is above {thresh}.",
    abstract="Number of days where the daily maximum temperature is above a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmax"},
    parameters={"condition": ">", "thresh": {"default": "25 °C"}, "constrain": (">"), "freq": {"default": "YS"}},
)


heat_wave_frequency = Temp(
    title="Heat wave frequency",
    identifier="heat_wave_frequency",
    units="",
    long_name="Total number of series of at least {window} consecutive days with daily minimum temperature above "
    "{thresh_tasmin} and daily maximum temperature above {thresh_tasmax}",
    description="{freq} number of heat wave events within a given period. A heat wave occurs when daily minimum and "
    "maximum temperatures exceed {thresh_tasmin} and {thresh_tasmax}, respectively, over at least {window} days.",
    abstract="Number of heat waves. A heat wave occurs when daily minimum and maximum temperatures exceed given "
    "thresholds for a number of days.",
    cell_methods="",
    keywords=["health"],
    input={"data1": "tasmin", "data2": "tasmax"},
    compute=generic.bivariate_spell_length_statistics,
    parameters={
        "window": {"default": 3},
        "window_statistic": "min",
        "condition": {"default": ">"},
        "thresh1": {"default": "22 °C", "name": "thresh_tasmin"},
        "thresh2": {"default": "30 °C", "name": "thresh_tasmax"},
        "statistic": "count",
        "freq": {"default": "YS"},
        "min_gap": 1,
        "constrain": (">", ">="),
    },
)

hot_spell_max_magnitude = Temp(
    title="Hot spell maximum magnitude",
    identifier="hot_spell_max_magnitude",
    units="K d",
    long_name="Maximum cumulative difference between daily maximum temperature and {thresh} for days within "
    "a heat wave. A heat wave is defined as a series of at least {window} consecutive days with daily maximum "
    "temperature above {thresh}.",
    description="Magnitude of the most intensive heat wave per {freq}. The magnitude is the cumulative "
    "exceedance of daily maximum temperature over {thresh}. A heat wave is defined as a series of at least "
    "{window} consecutive days with daily maximum temperature above {thresh}",
    abstract="Magnitude of the most intensive heat wave per {freq}. A heat wave occurs when daily maximum "
    "temperatures exceed given thresholds for a number of days.",
    cell_methods="",
    compute=compute.hot_spell_max_magnitude,
)

heat_wave_max_length = Temp(
    title="Heat wave maximum length",
    identifier="heat_wave_max_length",
    units="days",
    standard_name="spell_length_of_days_with_air_temperature_above_threshold",
    long_name="Longest series of at least {window} consecutive days with daily minimum temperature above "
    "{thresh_tasmin} and daily maximum temperature above {thresh_tasmax}",
    description="{freq} maximum length of heat wave events occurring within a given period. "
    "A heat wave occurs when daily minimum and maximum temperatures exceed {thresh_tasmin} and {thresh_tasmax}, "
    "respectively, over at least {window} days.",
    abstract="Maximal duration of heat waves. A heat wave occurs when daily minimum and maximum temperatures exceed "
    "given thresholds for a number of days.",
    cell_methods="",
    keywords=["health"],
    input={"data1": "tasmin", "data2": "tasmax"},
    compute=generic.bivariate_spell_length_statistics,
    parameters={
        "window": {"default": 3},
        "window_statistic": "min",
        "condition": {"default": ">"},
        "thresh1": {"default": "22 °C", "name": "thresh_tasmin"},
        "thresh2": {"default": "30 °C", "name": "thresh_tasmax"},
        "statistic": "max",
        "freq": {"default": "YS"},
        "min_gap": 1,
        "constrain": (">", ">="),
    },
)

heat_wave_total_length = Temp(
    title="Heat wave total length",
    identifier="heat_wave_total_length",
    units="days",
    standard_name="spell_length_of_days_with_air_temperature_above_threshold",
    long_name="Total length of events of at least {window} consecutive days with daily minimum temperature above "
    "{thresh_tasmin} and daily maximum temperature above {thresh_tasmax}",
    description="{freq} total length of heat wave events occurring within a given period. "
    "A heat wave occurs when daily minimum and maximum temperatures exceed {thresh_tasmin} and {thresh_tasmax}, "
    "respectively, over at least {window} days.",
    abstract="Total length of heat waves. A heat wave occurs when daily minimum and maximum temperatures exceed "
    "given thresholds for a number of days.",
    cell_methods="",
    keywords=["health"],
    input={"data1": "tasmin", "data2": "tasmax"},
    compute=generic.bivariate_spell_length_statistics,
    parameters={
        "window": {"default": 3},
        "window_statistic": "min",
        "condition": {"default": ">"},
        "thresh1": {"default": "22 °C", "name": "thresh_tasmin"},
        "thresh2": {"default": "30 °C", "name": "thresh_tasmax"},
        "statistic": "sum",
        "freq": {"default": "YS"},
        "min_gap": 1,
        "constrain": (">", ">="),
    },
)


heat_wave_index = Temp(
    title="Heat wave index",
    identifier="heat_wave_index",
    units="days",
    long_name="Total number of days constituting events of at least {window} consecutive days "
    "with daily maximum temperature above {thresh}",
    description="{freq} total number of days that are part of a heatwave within a given period. "
    "A heat wave occurs when daily maximum temperatures exceed {thresh} over at least {window} days.",
    abstract="Number of days that constitute heatwave events. A heat wave occurs when daily minimum and maximum "
    "temperatures exceed given thresholds for a number of days.",
    cell_methods="",
    compute=compute.hot_spell_total_length,
    parameters={
        "window": {"default": 5},
        "thresh": {"default": "25 degC"},
    },
    version_deprecated=("1.0", "hot_spell_total_length"),
)

heat_spell_frequency = Temp(
    title="Heat spell frequency",
    identifier="heat_spell_frequency",
    units="",
    long_name="Number of heat spells",
    description="{freq} number of heat spells events. A heat spell occurs when the {window}-day "
    "averages of daily minimum and maximum temperatures each exceed {thresh_tasmin} and {thresh_tasmax}. "
    "All days of the {window}-day period are considered part of the spell. Gaps of fewer than {min_gap} day(s) "
    "are allowed within a spell.",
    abstract="Number of heat spells. A heat spell occurs when rolling averages of daily minimum and maximum"
    "temperatures exceed given thresholds for a number of days.",
    cell_methods="",
    keywords=["health"],
    compute=generic.bivariate_spell_length_statistics,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={
        "statistic": "count",
        "condition": ">=",
        "window": {"default": 3},
        "window_statistic": {"default": "mean", "name": "win_reducer"},
        "freq": {"default": "YS"},
        "constrain": None,
        "thresh1": {
            "description": "Threshold for tasmin",
            "default": "20 °C",
            "name": "thresh_tasmin",
        },
        "thresh2": {
            "description": "Threshold for tasmax",
            "default": "33 °C",
            "name": "thresh_tasmax",
        },
    },
)

heat_spell_max_length = Temp(
    title="Heat spell maximum length",
    identifier="heat_spell_max_length",
    units="days",
    standard_name="spell_length_of_days_with_air_temperature_above_threshold",
    long_name="Longest heat spell",
    description="{freq} maximum length of heat spells. A heat spell occurs when the {window}-day "
    "averages of daily minimum and maximum temperatures each exceed {thresh_tasmin} and {thresh_tasmax}. "
    "All days of the {window}-day period are considered part of the spell. "
    "Gaps of fewer than {min_gap} day(s) are allowed within a spell.",
    abstract="The longest heat spell of a period. A heat spell occurs when rolling averages of daily minimum "
    "and maximum temperatures exceed given thresholds for a number of days.",
    compute=generic.bivariate_spell_length_statistics,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={
        "statistic": "max",
        "condition": ">=",
        "window": {"default": 3},
        "window_statistic": {"default": "mean", "name": "win_reducer"},
        "freq": {"default": "YS"},
        "constrain": None,
        "thresh1": {
            "description": "Threshold for tasmin",
            "default": "20 °C",
            "name": "thresh_tasmin",
        },
        "thresh2": {
            "description": "Threshold for tasmax",
            "default": "33 °C",
            "name": "thresh_tasmax",
        },
    },
)

heat_spell_total_length = Temp(
    title="Heat spell total length",
    identifier="heat_spell_total_length",
    units="days",
    standard_name="spell_length_of_days_with_air_temperature_above_threshold",
    long_name="Total length of heat spells.",
    description="{freq} total length of heat spell events. "
    "A heat spell occurs when the {window}-day  averages of daily minimum and maximum temperatures "
    "each exceed {thresh_tasmin} and {thresh_tasmax}.  All days of the {window}-day period are considered part "
    "of the spell. Gaps of fewer than {min_gap} day(s) are allowed within a spell.",
    abstract="Total length of heat spells. A heat spell occurs when rolling averages of daily minimum and "
    "maximum temperatures exceed given thresholds for a number of days.",
    compute=generic.bivariate_spell_length_statistics,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={
        "statistic": "sum",
        "condition": ">=",
        "window": {"default": 3},
        "window_statistic": {"default": "mean", "name": "win_reducer"},
        "freq": {"default": "YS"},
        "constrain": None,
        "thresh1": {
            "description": "Threshold for tasmin",
            "default": "20 °C",
            "name": "thresh_tasmin",
        },
        "thresh2": {
            "description": "Threshold for tasmax",
            "default": "33 °C",
            "name": "thresh_tasmax",
        },
    },
)

hot_spell_frequency = Temp(
    title="Hot spell frequency",
    identifier="hot_spell_frequency",
    long_name="Number of hot periods of {window} day(s) or more, during which the temperature on a "
    "window of {window} day(s) is above {thresh}.",
    description="The {freq} number of hot periods of {window} day(s) or more, during which the temperature on a "
    "window of {window} day(s) is above {thresh}.",
    abstract="The frequency of hot periods of `N` days or more, during which the temperature "
    "over a given time window of days is above a given threshold.",
    units="",
    cell_methods="",
    input={"data": "tasmax"},
    compute=generic.spell_length_statistics,
    parameters={
        "window": {"default": 3},
        "window_statistic": "min",
        "condition": {"default": ">"},
        "thresh": {"default": "30 °C"},
        "statistic": "count",
        "min_gap": 1,
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

hot_spell_max_length = Temp(
    title="Hot spell maximum length",
    identifier="hot_spell_max_length",
    long_name="Maximum consecutive number of days in a hot period of {window} day(s) or more, during which the "
    "temperature within windows of {window} day(s) is above {thresh}.",
    description="The maximum {freq} number of consecutive days in a hot period of {window} day(s) or more"
    ", during which the temperature within windows of {window} day(s) is above {thresh}.",
    abstract="The maximum length of a hot period of `N` days or more, during which the "
    "temperature over a given time window of days is above a given threshold.",
    units="days",
    cell_methods="",
    input={"data": "tasmax"},
    compute=generic.spell_length_statistics,
    parameters={
        "window": {"default": 1},
        "window_statistic": "min",
        "condition": {"default": ">"},
        "thresh": {"default": "30 °C"},
        "statistic": "max",
        "min_gap": 1,
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

hot_spell_total_length = Temp(
    title="Hot spell total length",
    identifier="hot_spell_total_length",
    long_name="Number of days in hot periods of {window} day(s) or more, during which the"
    "temperature within windows of {window} day(s) is above {thresh}.",
    description="The {freq} number of days in hot periods of {window} day(s) or more, during which the "
    "temperature within windows of {window} day(s) is above {thresh}.",
    abstract="The total length of hot periods of `N` days or more, during which the "
    "temperature over a given time window of days is above a given threshold.",
    units="days",
    cell_methods="",
    input={"data": "tasmax"},
    compute=generic.spell_length_statistics,
    parameters={
        "window": {"default": 3},
        "window_statistic": "min",
        "condition": {"default": ">"},
        "thresh": {"default": "30 °C"},
        "statistic": "sum",
        "min_gap": 1,
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

tg_mean = Temp(
    title="Mean temperature",
    identifier="tg_mean",
    units="K",
    standard_name="air_temperature",
    long_name="Mean daily mean temperature",
    description="{freq} mean of daily mean temperature.",
    abstract="Mean of daily mean temperature.",
    cell_methods="time: mean over days",
    compute=generic.statistics,
    input={"data": "tas"},
    parameters={"statistic": "mean", "out_units": None, "freq": {"default": "YS"}},
)

tg_max = Temp(
    title="Maximum of mean temperature",
    identifier="tg_max",
    units="K",
    standard_name="air_temperature",
    long_name="Maximum daily mean temperature",
    description="{freq} maximum of daily mean temperature.",
    abstract="Maximum of daily mean temperature.",
    cell_methods="time: maximum over days",
    compute=generic.statistics,
    input={"data": "tas"},
    parameters={"statistic": "max", "out_units": None, "freq": {"default": "YS"}},
)

tg_min = Temp(
    title="Minimum of mean temperature",
    identifier="tg_min",
    units="K",
    standard_name="air_temperature",
    long_name="Minimum daily mean temperature",
    description="{freq} minimum of daily mean temperature.",
    abstract="Minimum of daily mean temperature.",
    cell_methods="time: minimum over days",
    compute=generic.statistics,
    input={"data": "tas"},
    parameters={"statistic": "min", "out_units": None, "freq": {"default": "YS"}},
)

tx_mean = Temp(
    title="Mean of maximum temperature",
    identifier="tx_mean",
    units="K",
    standard_name="air_temperature",
    long_name="Mean daily maximum temperature",
    description="{freq} mean of daily maximum temperature.",
    abstract="Mean of daily maximum temperature.",
    cell_methods="time: mean over days",
    compute=generic.statistics,
    input={"data": "tasmax"},
    parameters={"statistic": "mean", "out_units": None, "freq": {"default": "YS"}},
)

tx_max = Temp(
    title="Maximum temperature",
    identifier="tx_max",
    units="K",
    standard_name="air_temperature",
    long_name="Maximum daily maximum temperature",
    description="{freq} maximum of daily maximum temperature.",
    abstract="Maximum of daily maximum temperature.",
    cell_methods="time: maximum over days",
    compute=generic.statistics,
    input={"data": "tasmax"},
    parameters={"statistic": "max", "out_units": None, "freq": {"default": "YS"}},
)

tx_min = Temp(
    title="Minimum of maximum temperature",
    identifier="tx_min",
    units="K",
    standard_name="air_temperature",
    long_name="Minimum daily maximum temperature",
    description="{freq} minimum of daily maximum temperature.",
    abstract="Minimum of daily maximum temperature.",
    cell_methods="time: minimum over days",
    compute=generic.statistics,
    input={"data": "tasmax"},
    parameters={"statistic": "min", "out_units": None, "freq": {"default": "YS"}},
)

tn_mean = Temp(
    title="Mean of minimum temperature",
    identifier="tn_mean",
    units="K",
    standard_name="air_temperature",
    long_name="Mean daily minimum temperature",
    description="{freq} mean of daily minimum temperature.",
    abstract="Mean of daily minimum temperature.",
    cell_methods="time: mean over days",
    compute=generic.statistics,
    input={"data": "tasmin"},
    parameters={"statistic": "mean", "out_units": None, "freq": {"default": "YS"}},
)

tn_max = Temp(
    title="Maximum of minimum temperature",
    identifier="tn_max",
    units="K",
    standard_name="air_temperature",
    long_name="Maximum daily minimum temperature",
    description="{freq} maximum of daily minimum temperature.",
    abstract="Maximum of daily minimum temperature.",
    cell_methods="time: maximum over days",
    compute=generic.statistics,
    input={"data": "tasmin"},
    parameters={"statistic": "max", "out_units": None, "freq": {"default": "YS"}},
)

tn_min = Temp(
    title="Minimum temperature",
    identifier="tn_min",
    units="K",
    standard_name="air_temperature",
    long_name="Minimum daily minimum temperature",
    description="{freq} minimum of daily minimum temperature.",
    abstract="Minimum of daily minimum temperature.",
    cell_methods="time: minimum over days",
    compute=generic.statistics,
    input={"data": "tasmin"},
    parameters={"statistic": "min", "out_units": None, "freq": {"default": "YS"}},
)

daily_temperature_range = Temp(
    title="Mean of daily temperature range",
    identifier="dtr",
    units="K",
    standard_name="air_temperature",
    long_name="Mean diurnal temperature range",
    description="{freq} mean diurnal temperature range.",
    cell_methods="time range within days time: mean over days",
    abstract="The average difference between the daily maximum and minimum temperatures.",
    compute=generic.difference_statistics,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={"statistic": {"default": "mean"}, "absolute": False, "freq": {"default": "YS"}},
)

max_daily_temperature_range = Temp(
    title="Maximum of daily temperature range",
    identifier="dtrmax",
    units="K",
    standard_name="air_temperature",
    long_name="Maximum diurnal temperature range",
    description="{freq} maximum diurnal temperature range.",
    cell_methods="time range within days time: max over days",
    abstract="The maximum difference between the daily maximum and minimum temperatures.",
    compute=generic.difference_statistics,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={"statistic": {"default": "max"}, "absolute": False, "freq": {"default": "YS"}},
)

daily_temperature_range_variability = Temp(
    title="Variability of daily temperature range",
    identifier="dtrvar",
    units="K",
    standard_name="air_temperature",
    long_name="Mean diurnal temperature range variability",
    description="{freq} mean diurnal temperature range variability, defined as the average day-to-day variation "
    "in daily temperature range for the given time period.",
    abstract="The average day-to-day variation in daily temperature range.",
    cell_methods="time range within days time: difference over days time: mean over days",
    compute=generic.interday_difference_statistics,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={"statistic": "mean", "absolute": False, "freq": {"default": "YS"}},
)

extreme_temperature_range = Temp(
    title="Extreme temperature range",
    identifier="etr",
    units="K",
    standard_name="air_temperature",
    long_name="Intra-period extreme temperature range",
    description="{freq} range between the maximum of daily maximum temperature and the minimum of daily"
    "minimum temperature.",
    abstract="The maximum of the maximum temperature minus the minimum of the minimum temperature.",
    compute=generic.extreme_range,
    input={"data1": "tasmin", "data2": "tasmax"},
    parameters={"freq": {"default": "YS"}},
)

cold_spell_duration_index = Temp(
    title="Cold Spell Duration Index (CSDI)",
    identifier="cold_spell_duration_index",
    var_name="csdi_{window}",
    units="days",
    standard_name="cold_spell_duration_index",
    long_name="Total number of days constituting events of at least {window} consecutive days "
    "where the daily minimum temperature is below the {tasmin_per_thresh}th percentile",
    description="{freq} number of days with at least {window} consecutive days where the daily minimum temperature "
    "is below the {tasmin_per_thresh}th percentile. A {tasmin_per_window} day(s) window, centred on each calendar day "
    "in the {tasmin_per_period} period, is used to compute the {tasmin_per_thresh}th percentile(s).",
    abstract="Number of days part of a percentile-defined cold spell. A cold spell occurs when the daily minimum "
    "temperature is below a given percentile for a given number of consecutive days.",
    cell_methods="",
    compute=compute.cold_spell_duration_index,
)

cold_spell_days = Temp(
    title="Cold spell days",
    identifier="cold_spell_days",
    units="days",
    standard_name="cold_spell_days",
    long_name="Total number of days constituting events of at least {window} consecutive days "
    "where the mean daily temperature is below {thresh}",
    description="{freq} number of days that are part of a cold spell. A cold spell is defined as {window} or more "
    "consecutive days with mean daily temperature below {thresh}.",
    abstract="The number of days that are part of a cold spell. A cold spell is defined as a minimum number of "
    "consecutive days with mean daily temperature below a given threshold.",
    cell_methods="",
    input={"data": "tas"},
    compute=generic.spell_length_statistics,
    parameters={
        "window": {"default": 5},
        "window_statistic": "max",
        "condition": {"default": "<"},
        "statistic": "sum",
        "constrain": ("<", "<="),
        "min_gap": 1,
        "freq": {"default": "YS-JUL"},
    },
    version_deprecated=("1.0", "cold_spell_total_length"),
)

cold_spell_frequency = Temp(
    title="Cold spell frequency",
    identifier="cold_spell_frequency",
    long_name="Number of cold periods of {window} day(s) or more, during which the temperature on a "
    "window of {window} day(s) is below {thresh}.",
    description="The {freq} number of cold periods of {window} day(s) or more, during which the temperature on a "
    "window of {window} day(s) is below {thresh}.",
    abstract="The frequency of cold periods of `N` days or more, during which the temperature "
    "over a given time window of days is below a given threshold.",
    units="",
    cell_methods="",
    input={"data": "tas"},
    compute=generic.spell_length_statistics,
    parameters={
        "thresh": {"default": "-10 °C"},
        "window": {"default": 5},
        "window_statistic": "max",
        "condition": {"default": "<"},
        "statistic": "count",
        "constrain": ("<", "<="),
        "min_gap": 1,
        "freq": {"default": "YS-JUL"},
    },
)

cold_spell_max_length = Temp(
    title="Cold spell maximum length",
    identifier="cold_spell_max_length",
    long_name="Maximum consecutive number of days in a cold period of {window} day(s) or more, during which the "
    "temperature within windows of {window} day(s) is under {thresh}.",
    description="The maximum {freq} number of consecutive days in a cold period of {window} day(s) or more"
    ", during which the temperature within windows of {window} day(s) is under {thresh}.",
    abstract="The maximum length of a cold period of `N` days or more, during which the "
    "temperature over a given time window of days is below a given threshold.",
    units="days",
    cell_methods="",
    input={"data": "tas"},
    compute=generic.spell_length_statistics,
    parameters={
        "thresh": {"default": "-10 °C"},
        "window": {"default": 1},
        "window_statistic": "max",
        "condition": {"default": "<"},
        "statistic": "max",
        "constrain": ("<", "<="),
        "min_gap": 1,
        "freq": {"default": "YS-JUL"},
    },
)

cold_spell_total_length = Temp(
    title="Cold spell total length",
    identifier="cold_spell_total_length",
    long_name="Number of days in cold periods of {window} day(s) or more, during which the"
    "temperature within windows of {window} day(s) is under {thresh}.",
    description="The {freq} number of days in cold periods of {window} day(s) or more, during which the "
    "temperature within windows of {window} day(s) is under {thresh}.",
    abstract="The total length of cold periods of `N` days or more, during which the "
    "temperature over a given time window of days is below a given threshold.",
    units="days",
    cell_methods="",
    input={"data": "tas"},
    compute=generic.spell_length_statistics,
    parameters={
        "thresh": {"default": "-10 °C"},
        "window": {"default": 3},
        "window_statistic": "max",
        "condition": {"default": "<"},
        "statistic": "sum",
        "constrain": ("<", "<="),
        "min_gap": 1,
        "freq": {"default": "YS-JUL"},
    },
)

cool_night_index = Temp(
    title="Cool night index",
    identifier="cool_night_index",
    units="degC",
    long_name="Mean minimum temperature in late summer",
    description="Mean minimum temperature for September (Northern hemisphere) or March (Southern hemisphere).",
    abstract="A night coolness variable which takes into account the mean minimum night temperatures during the "
    "month when ripening usually occurs beyond the ripening period.",
    cell_methods="time: mean over days",
    src_freq=["D", "M"],
    compute=compute.cool_night_index,
)

daily_freezethaw_cycles = Temp(
    title="Daily freeze-thaw cycles",
    identifier="dlyfrzthw",
    units="days",
    long_name="Number of days where maximum daily temperatures are above {thresh_tasmax} "
    "and minimum daily temperatures are at or below {thresh_tasmin}",
    description="{freq} number of days with a diurnal freeze-thaw cycle, where maximum daily temperatures "
    "are above {thresh_tasmax} and minimum daily temperatures are at or below {thresh_tasmin}.",
    abstract="The number of days with a freeze-thaw cycle. A freeze-thaw cycle is defined as a day where "
    "maximum daily temperature is above a given threshold and minimum daily temperature is at or below a "
    "given threshold, usually 0°C for both.",
    cell_methods="",
    compute=compute.multiday_temperature_swing,
    parameters={
        "statistic": "sum",
        "window": 1,
        "thresh_tasmax": {"default": "0 degC"},
        "thresh_tasmin": {"default": "0 degC"},
        "condition_tasmax": {"default": ">"},
        "condition_tasmin": {"default": "<="},
    },
)


freezethaw_spell_frequency = Temp(
    title="Freeze-thaw spell frequency",
    identifier="freezethaw_spell_frequency",
    units="",
    long_name="Frequency of events where maximum daily temperatures are above {thresh_tasmax} "
    "and minimum daily temperatures are at or below {thresh_tasmin} for at least {window} consecutive day(s).",
    description="{freq} number of freeze-thaw spells, where maximum daily temperatures are above {thresh_tasmax} "
    "and minimum daily temperatures are at or below {thresh_tasmin} for at least {window} consecutive day(s).",
    abstract="Frequency of daily freeze-thaw spells. A freeze-thaw spell is defined as a number of consecutive days "
    "where maximum daily temperatures are above a given threshold and minimum daily temperatures are at or below a "
    "given threshold, usually 0°C for both.",
    cell_methods="",
    compute=compute.multiday_temperature_swing,
    parameters={
        "statistic": "count",
        "thresh_tasmax": {"default": "0 degC"},
        "thresh_tasmin": {"default": "0 degC"},
        "condition_tasmax": {"default": ">"},
        "condition_tasmin": {"default": "<="},
    },
)


freezethaw_spell_mean_length = Temp(
    title="Freeze-thaw spell mean length",
    identifier="freezethaw_spell_mean_length",
    units="days",
    long_name="Average length of events where maximum daily temperatures are above {thresh_tasmax} "
    "and minimum daily temperatures are at or below {thresh_tasmin} for at least {window} consecutive day(s).",
    description="{freq} average length of freeze-thaw spells, where maximum daily temperatures are above "
    "{thresh_tasmax} and minimum daily temperatures are at or below {thresh_tasmin} for at least {window} "
    "consecutive day(s).",
    abstract="Average length of daily freeze-thaw spells. A freeze-thaw spell is defined as a number of "
    "consecutive days where maximum daily temperatures are above a given threshold and minimum daily temperatures "
    "are at or below a given threshold, usually 0°C for both.",
    cell_methods="",
    compute=compute.multiday_temperature_swing,
    parameters={
        "statistic": "mean",
        "thresh_tasmax": {"default": "0 degC"},
        "thresh_tasmin": {"default": "0 degC"},
        "condition_tasmax": ">",
        "condition_tasmin": "<=",
    },
)


freezethaw_spell_max_length = Temp(
    title="Maximal length of freeze-thaw spells",
    identifier="freezethaw_spell_max_length",
    units="days",
    long_name="Maximal length of events where maximum daily temperatures are above {thresh_tasmax} "
    "and minimum daily temperatures are at or below {thresh_tasmin} for at least {window} consecutive day(s).",
    description="{freq} maximal length of freeze-thaw spells, where maximum daily temperatures are above "
    "{thresh_tasmax} and minimum daily temperatures are at or below {thresh_tasmin} for at least {window} "
    "consecutive day(s).",
    abstract="Maximal length of daily freeze-thaw spells. A freeze-thaw spell is defined as a number of "
    "consecutive days where maximum daily temperatures are above a given threshold and minimum daily "
    "temperatures are at or below a threshold, usually 0°C for both.",
    cell_methods="",
    compute=compute.multiday_temperature_swing,
    parameters={"statistic": "max"},
)


cooling_degree_days = Temp(
    title="Cooling degree days",
    identifier="cooling_degree_days",
    units="K days",
    standard_name="integral_of_air_temperature_excess_wrt_time",
    long_name="Cumulative sum of temperature degrees for mean daily temperature above {thresh}",
    description="{freq} cumulative cooling degree days (mean temperature above {thresh}).",
    abstract="The cumulative degree days for days when the mean daily temperature is above a given threshold and "
    "buildings must be air conditioned.",
    cell_methods="time: sum over days",
    compute=generic.integrated_difference,
    input={"data": "tas"},
    parameters={"thresh": {"default": "18.0 degC"}, "condition": ">", "freq": {"default": "YS"}},
)

cooling_degree_days_approximation = TempWithIndexing(
    title="Cooling degree days approximation",
    identifier="cooling_degree_days_approximation",
    units="K days",
    standard_name="integral_of_air_temperature_excess_wrt_time",
    long_name="Cumulative sum of temperature degrees for daily temperatures above {thresh}",
    description="{freq} cumulative cooling degree days (temperature above {thresh}) using a combination of minimum, "
    "maximum, and mean daily temperatures.",
    abstract="The cumulative degree days for days when temperatures are above a given threshold and buildings must "
    "be air conditioned. This method integrates mean, minimum, and maximum temperatures, accounting for asymmetry "
    "in the distributions of temperatures throughout the diurnal cycle.",
    cell_methods="time: sum over days",
    var_name="cooling_degree_days",
    compute=compute.degree_days_above_approximation,
    parameters={"thresh": {"default": "18.0 degC"}, "freq": {"default": "YS"}},
)
day_to_day_temperature_variability = TempWithIndexing(
    title="Day-to-day temperature variability",
    identifier="dtdt",
    units="K",
    long_name="Mean of the day-to-day temperature variability",
    description="{freq} mean of the day-to-day variability computed as the {subfreq} standard deviation",
    compute=generic.day_to_day_variability,
    input={"data": "tas"},
    parameters={"subfreq": "MS"},
    cell_methods="time: standard_deviation within months time: mean over months",
)


heating_degree_days = Temp(
    title="Heating degree days",
    identifier="heating_degree_days",
    units="K days",
    standard_name="integral_of_air_temperature_deficit_wrt_time",
    long_name="Cumulative sum of temperature degrees for mean daily temperature below {thresh}",
    description="{freq} cumulative heating degree days (mean temperature below {thresh}).",
    abstract="The cumulative degree days for days when the mean daily temperature is below a given threshold and "
    "buildings must be heated.",
    cell_methods="time: sum over days",
    compute=generic.integrated_difference,
    input={"data": "tas"},
    parameters={"thresh": {"default": "17.0 degC"}, "condition": "<", "freq": {"default": "YS"}},
)

heating_degree_days_approximation = TempWithIndexing(
    title="Heating degree days approximation",
    identifier="heating_degree_days_approximation",
    units="K days",
    standard_name="integral_of_air_temperature_deficit_wrt_time",
    long_name="Cumulative sum of temperature degrees for daily temperatures below {thresh}",
    description="{freq} cumulative heating degree days (temperature below {thresh}) using a combination of minimum, "
    "maximum, and mean daily temperatures.",
    abstract="The cumulative degree days for days where temperatures are below a given threshold and buildings "
    "must be heated. This method integrates mean, minimum, and maximum temperatures, accounting for asymmetry "
    "in the distributions of temperatures throughout the diurnal cycle.",
    cell_methods="time: sum over days",
    var_name="heating_degree_days",
    compute=compute.degree_days_below_approximation,
    parameters={"thresh": {"default": "17.0 degC"}, "freq": {"default": "YS"}},
)

growing_degree_days = Temp(
    title="Growing degree days",
    identifier="growing_degree_days",
    units="K days",
    standard_name="integral_of_air_temperature_excess_wrt_time",
    long_name="Cumulative sum of temperature degrees for mean daily temperature above {thresh}",
    description="{freq} growing degree days (mean temperature above {thresh}).",
    abstract="The cumulative degree days for days when the average temperature is above a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.integrated_difference,
    input={"data": "tas"},
    parameters={"thresh": {"default": "4.0 degC"}, "condition": ">", "freq": {"default": "YS"}},
)

freezing_degree_days = Temp(
    title="Freezing degree days",
    identifier="freezing_degree_days",
    units="K days",
    standard_name="integral_of_air_temperature_deficit_wrt_time",
    long_name="Cumulative sum of temperature degrees for mean daily temperature below {thresh}",
    description="{freq} freezing degree days (mean temperature below {thresh}).",
    abstract="The cumulative degree days for days when the average temperature is below a given threshold, "
    "typically 0°C.",
    cell_methods="time: sum over days",
    compute=generic.integrated_difference,
    input={"data": "tas"},
    parameters={"thresh": {"default": "0 degC"}, "condition": "<", "freq": {"default": "YS"}},
)

thawing_degree_days = Temp(
    title="Thawing degree days",
    identifier="thawing_degree_days",
    units="K days",
    standard_name="integral_of_air_temperature_excess_wrt_time",
    long_name="Cumulative sum of temperature degrees for mean daily temperature above {thresh}",
    description="{freq} thawing degree days (mean temperature above {thresh}).",
    abstract="The cumulative degree days for days when the average temperature is above a given threshold, "
    "typically 0°C.",
    cell_methods="time: sum over days",
    compute=generic.integrated_difference,
    input={"data": "tas"},
    parameters={"thresh": {"default": "0 degC"}, "condition": ">", "freq": {"default": "YS"}},
)

freshet_start = Temp(
    title="Day of year of spring freshet start",
    identifier="freshet_start",
    units="",
    standard_name="day_of_year",
    long_name="First day where temperature threshold of {thresh} is exceeded for at least {window} days",
    description="Day of year of the spring freshet start, defined as the first day a temperature threshold "
    "of {thresh} is exceeded for at least {window} days.",
    abstract="Day of year of the spring freshet start, defined as the first day when the temperature exceeds "
    "a certain threshold for a given number of consecutive days.",
    compute=generic.day_threshold_reached,
    input={"data": "tas"},
    parameters={
        "thresh": {"default": "0 degC"},
        "window": {"default": 5},
        "condition": {"default": ">"},
        "date": {"default": "01-01", "name": "after_date"},
        "constrain": (">", ">="),
        "which": "first",
        "freq": {"default": "YS"},
    },
)

frost_days = Temp(
    title="Frost days",
    identifier="frost_days",
    units="days",
    standard_name="days_with_air_temperature_below_threshold",
    long_name="Number of days where the daily minimum temperature is below {thresh}",
    description="{freq} number of days where the daily minimum temperature is below {thresh}.",
    abstract="Number of days where the daily minimum temperature is below a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmin"},
    parameters={"thresh": {"default": "0 °C"}, "condition": "<", "constrain": None, "freq": {"default": "YS"}},
)

frost_season_length = Temp(
    title="Frost season length",
    identifier="frost_season_length",
    units="days",
    standard_name="days_with_air_temperature_below_threshold",
    long_name="Number of days between the first occurrence of at least {window} consecutive days with "
    "minimum daily temperature below {thresh} and the first occurrence of at least {window} consecutive days with "
    "minimum daily temperature at or above {thresh} after {mid_date}",
    description="{freq} number of days between the first occurrence of at least {window} consecutive days with "
    "minimum daily temperature below {thresh} and the first occurrence of at least {window} consecutive days with "
    "minimum daily temperature at or above {thresh} after {mid_date}.",
    abstract="Duration of the freezing season, defined as the period when the daily minimum temperature is below 0°C "
    "without a thawing window of days, with the thaw occurring after a median calendar date.",
    cell_methods="time: sum over days",
    compute=generic.season,
    input={"data": "tasmin"},
    parameters={
        "window": {"default": 5},
        "mid_date": {"default": "01-01"},
        "thresh": {"default": "0 degC"},
        "condition": {"default": "<"},
        "aspect": "length",
        "constrain": ("<", "<="),
        "freq": {"default": "YS-JUL"},
    },
)

last_spring_frost = Temp(
    title="Last spring frost",
    identifier="last_spring_frost",
    units="",
    standard_name="day_of_year",
    long_name="Last day of minimum daily temperature below a threshold of {thresh} "
    "for at least {window} days before a given date ({before_date})",
    description="Day of year of last spring frost, defined as the last day a minimum temperature "
    "remains below a threshold of {thresh} for at least {window} days before a given date ({before_date}).",
    abstract="The last day when minimum temperature is below a given threshold for a certain number of days, "
    "limited by a final calendar date.",
    cell_methods="",
    input={"data": "tasmin"},
    compute=generic.day_threshold_reached,
    parameters={
        "condition": {"default": "<"},
        "thresh": {"default": "0 degC"},
        "date": {"name": "before_date", "default": "07-01"},
        "which": "last",
        "constrain": ("<", "<="),
        "freq": {"default": "YS"},
    },
)

first_day_tn_below = Temp(
    identifier="first_day_tn_below",
    units="",
    standard_name="day_of_year",
    long_name="First day of year with a period of at least {window} days of minimum temperature below {thresh}",
    description="First day of year with minimum temperature below {thresh} for at least {window} days.",
    compute=generic.day_threshold_reached,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "0 degC"},
        "condition": {"default": "<"},
        "date": {"default": "07-01", "name": "after_date"},
        "which": "first",
        "window": {"default": 1},
        "constrain": ("<", "<="),
        "freq": {"default": "YS"},
    },
)

first_day_tg_below = Temp(
    identifier="first_day_tg_below",
    units="",
    standard_name="day_of_year",
    long_name="First day of year with a period of at least {window} days of mean temperature below {thresh}",
    description="First day of year with mean temperature below {thresh} for at least {window} days.",
    compute=generic.day_threshold_reached,
    input={"data": "tas"},
    parameters={
        "thresh": {"default": "0 degC"},
        "condition": {"default": "<"},
        "date": {"default": "07-01", "name": "after_date"},
        "which": "first",
        "window": {"default": 1},
        "constrain": ("<", "<="),
        "freq": {"default": "YS"},
    },
)


first_day_tx_below = Temp(
    identifier="first_day_tx_below",
    units="",
    standard_name="day_of_year",
    long_name="First day of year with a period of at least {window} days of maximum temperature below {thresh}",
    description="First day of year with maximum temperature below {thresh} for at least {window} days.",
    compute=generic.day_threshold_reached,
    input={"data": "tasmax"},
    parameters={
        "thresh": {"default": "0 degC"},
        "condition": {"default": "<"},
        "date": {"default": "07-01", "name": "after_date"},
        "which": "first",
        "window": {"default": 1},
        "constrain": ("<", "<="),
        "freq": {"default": "YS"},
    },
)


first_day_tn_above = Temp(
    identifier="first_day_tn_above",
    units="",
    standard_name="day_of_year",
    long_name="First day of year with a period of at least {window} days of minimum temperature above {thresh}",
    description="First day of year with minimum temperature above {thresh} for at least {window} days.",
    compute=generic.day_threshold_reached,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "0 degC"},
        "condition": {"default": ">"},
        "date": {"default": "01-01", "name": "after_date"},
        "which": "first",
        "window": {"default": 1},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

first_day_tg_above = Temp(
    identifier="first_day_tg_above",
    units="",
    standard_name="day_of_year",
    long_name="First day of year with a period of at least {window} days of mean temperature above {thresh}",
    description="First day of year with mean temperature above {thresh} for at least {window} days.",
    compute=generic.day_threshold_reached,
    input={"data": "tas"},
    parameters={
        "thresh": {"default": "0 degC"},
        "condition": {"default": ">"},
        "date": {"default": "01-01", "name": "after_date"},
        "which": "first",
        "window": {"default": 1},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

first_day_tx_above = Temp(
    identifier="first_day_tx_above",
    units="",
    standard_name="day_of_year",
    long_name="First day of year with a period of at least {window} days of maximum temperature above {thresh}",
    description="First day of year with maximum temperature above {thresh} for at least {window} days.",
    compute=generic.day_threshold_reached,
    input={"data": "tasmax"},
    parameters={
        "thresh": {"default": "0 degC"},
        "condition": {"default": ">"},
        "date": {"default": "01-01", "name": "after_date"},
        "which": "first",
        "window": {"default": 1},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

ice_days = Temp(
    title="Ice days",
    identifier="ice_days",
    standard_name="days_with_air_temperature_below_threshold",
    units="days",
    long_name="Number of days with maximum daily temperature below {thresh}",
    description="{freq} number of days where the maximum daily temperature is below {thresh}.",
    abstract="Number of days where the daily maximum temperature is below 0°C",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmax"},
    parameters={"condition": "<", "thresh": {"default": "0 °C"}, "freq": {"default": "YS"}, "constrain": None},
)

consecutive_frost_days = Temp(
    title="Consecutive frost days",
    identifier="consecutive_frost_days",
    units="days",
    standard_name="spell_length_of_days_with_air_temperature_below_threshold",
    long_name="Maximum number of consecutive days where minimum daily temperature is {condition} {thresh}",
    description="{freq} maximum number of consecutive days where minimum daily temperature is {condition} {thresh}.",
    abstract="Maximum number of consecutive days where the daily minimum temperature is below a given threshold",
    cell_methods="time: maximum over days",
    compute=generic.spell_length_statistics,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "0 degC"},
        "window": 1,
        "window_statistic": "max",
        "condition": {"default": "<"},
        "statistic": "max",
        "constrain": ("<", "<="),
        "min_gap": 1,
        "freq": {"default": "YS-JUL"},
    },
)

frost_free_season_length = Temp(
    title="Frost free season length",
    identifier="frost_free_season_length",
    units="days",
    standard_name="days_with_air_temperature_above_threshold",
    long_name="Number of days between the first occurrence of at least {window} consecutive days "
    "with minimum daily temperature at or above {thresh} and the first occurrence of at least "
    "{window} consecutive days with minimum daily temperature below {thresh} after {mid_date}",
    description="{freq} number of days between the first occurrence of at least {window} consecutive days "
    "with minimum daily temperature at or above {thresh} and the first occurrence of at least "
    "{window} consecutive days with minimum daily temperature below {thresh} after {mid_date}.",
    abstract="Duration of the frost free season, defined as the period when the minimum daily temperature "
    "is above 0°C without a freezing window of `N` days, with freezing occurring after a median calendar date.",
    cell_methods="time: sum over days",
    compute=generic.season,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "0 degC"},
        "window": {"default": 5},
        "mid_date": {"default": "07-01"},
        "condition": {"default": ">="},
        "aspect": "length",
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

frost_free_season_start = Temp(
    title="Frost free season start",
    identifier="frost_free_season_start",
    units="",
    standard_name="day_of_year",
    long_name="First day following a period of {window} days with minimum daily temperature at or above {thresh}",
    description="Day of the year of the beginning of the frost-free season, defined as the {window}th consecutive "
    "day when minimum daily temperature exceeds {thresh}.",
    abstract="First day when minimum daily temperature exceeds a given threshold for a given number of "
    "consecutive days",
    compute=generic.season,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "0 degC"},
        "window": {"default": 5},
        "mid_date": {"default": "07-01"},
        "condition": {"default": ">="},
        "aspect": "start",
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

frost_free_season_end = Temp(
    title="Frost free season end",
    identifier="frost_free_season_end",
    units="",
    standard_name="day_of_year",
    long_name="First day, after {mid_date}, following a period of {window} days "
    "with minimum daily temperature below {thresh}",
    description="Day of the year of the end of the frost-free season, defined as the interval between the first set of "
    "{window} days when the minimum daily temperature is at or above {thresh} "
    "and the first set (after {mid_date}) of {window} days when it is below {thresh}.",
    abstract="First day when the temperature is below a given threshold for a given number of consecutive days after "
    "a median calendar date.",
    cell_methods="",
    compute=generic.season,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "0 degC"},
        "window": {"default": 5},
        "mid_date": {"default": "07-01"},
        "condition": {"default": ">="},
        "aspect": "end",
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

frost_free_spell_max_length = Temp(
    title="Frost free spell maximum length",
    identifier="frost_free_spell_max_length",
    long_name="Maximum consecutive number of days in a frost free period of {window} day(s) or more, during which the "
    "minimum temperature within windows of {window} day(s) is above {thresh}.",
    description="The maximum {freq} number of consecutive days in a frost free period of {window} day(s) or more"
    ", during which the minimum temperature within windows of {window} day(s) is above {thresh}.",
    abstract="The maximum length of a frost free period of `N` days or more, during which the "
    "minimum temperature over a given time window of days is above a given threshold.",
    units="days",
    cell_methods="",
    input={"data": "tasmin"},
    compute=generic.spell_length_statistics,
    parameters={
        "window": {"default": 1},
        "window_statistic": "max",
        "condition": {"default": ">="},
        "thresh": {"default": "0 °C"},
        "statistic": "max",
        "min_gap": 1,
        "constrain": (">", ">="),
        "freq": {"default": "YS-JUL"},
    },
)

maximum_consecutive_frost_free_days = Temp(
    title="Maximum consecutive frost free days",
    identifier="maximum_consecutive_frost_free_days",
    units="days",
    standard_name="spell_length_of_days_with_air_temperature_above_threshold",
    long_name="Maximum number of consecutive days with minimum temperature {condition} {thresh}",
    description="{freq} maximum number of consecutive days with minimum daily temperature {condition} {thresh}.",
    abstract="Maximum number of consecutive frost-free days: where the daily minimum temperature is above "
    "or equal to given threshold.",
    cell_methods="time: maximum over days",
    compute=generic.spell_length_statistics,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "0 degC"},
        "window": 1,
        "window_statistic": "min",
        "condition": {"default": ">"},
        "statistic": "max",
        "freq": {"default": "YS"},
        "constrain": (">", ">="),
        "min_gap": 1,
    },
)

growing_season_start = Temp(
    title="Growing season start",
    identifier="growing_season_start",
    units="",
    standard_name="day_of_year",
    long_name="First day of the first series of {window} days with mean daily temperature {condition} {thresh}",
    description="Day of the year marking the beginning of the growing season, defined as the first day of the first "
    "series of {window} days with mean daily temperature {condition} {thresh}.",
    abstract="The first day when the temperature exceeds a certain threshold for a given number of consecutive days.",
    cell_methods="",
    compute=generic.season,
    input={"data": "tas"},
    parameters={
        "condition": {"default": ">="},
        "thresh": {"default": "5.0 degC"},
        "window": {"default": 5},
        "aspect": "start",
        "mid_date": {"default": "07-01"},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

growing_season_length = Temp(
    title="Growing season length",
    identifier="growing_season_length",
    units="days",
    standard_name="growing_season_length",
    long_name="Number of days between the first occurrence of at least {window} consecutive days with mean "
    "daily temperature over {thresh} and the first occurrence of at least {window} consecutive days with "
    "mean daily temperature below {thresh}, occurring after {mid_date}",
    description="{freq} number of days between the first occurrence of at least {window} consecutive days "
    "with mean daily temperature over {thresh} and the first occurrence of at least {window} consecutive days with "
    "mean daily temperature below {thresh}, occurring after {mid_date}.",
    abstract="Number of days between the first occurrence of a series of days with a daily average temperature above a "
    "threshold and the first occurrence of a series of days with a daily average temperature below that same "
    "threshold, occurring after a given calendar date.",
    cell_methods="",
    compute=generic.season,
    input={"data": "tas"},
    parameters={
        "thresh": {"default": "5.0 degC"},
        "mid_date": {"default": "07-01"},
        "window": {"default": 5},
        "condition": {"default": ">="},
        "constrain": (">", ">="),
        "aspect": "length",
        "freq": {"default": "YS"},
    },
)

growing_season_end = Temp(
    title="Growing season end",
    identifier="growing_season_end",
    units="",
    standard_name="day_of_year",
    long_name="First day of the first series of {window} days with mean daily temperature {condition} {thresh}, "
    "occurring after {mid_date}",
    description="Day of year of end of growing season, defined as the first day of consistent inferior threshold "
    "temperature of {thresh} after a run of {window} days superior to threshold temperature, occurring after "
    "{mid_date}.",
    abstract="The first day when the temperature is below a certain threshold for a certain number of consecutive days "
    "after a given calendar date.",
    cell_methods="",
    compute=generic.season,
    input={"data": "tas"},
    parameters={
        "thresh": {"default": "5.0 degC"},
        "mid_date": {"default": "07-01"},
        "window": {"default": 5},
        "condition": {"default": ">="},
        "constrain": (">", ">="),
        "aspect": "end",
        "freq": {"default": "YS"},
    },
)

tropical_nights = Temp(
    title="Tropical nights",
    identifier="tropical_nights",
    units="days",
    standard_name="number_of_days_with_air_temperature_above_threshold",
    long_name="Number of days with minimum daily temperature above {thresh}",
    description="{freq} number of Tropical Nights, defined as days with minimum daily temperature above {thresh}.",
    abstract="Number of days where minimum temperature is above a given threshold.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmin"},
    parameters={
        "thresh": {"default": "20.0 degC"},
        "condition": {"default": ">"},
        "constrain": (">", ">="),
        "freq": {"default": "YS"},
    },
)

tg90p = TempWithIndexing(
    title="Days with mean temperature above the 90th percentile",
    identifier="tg90p",
    units="days",
    standard_name="days_with_air_temperature_above_threshold",
    long_name="Number of days with mean temperature above the 90th percentile",
    description="{freq} number of days with mean temperature above the 90th percentile. "
    "A {tas_per_window} day(s) window, centered on each calendar day in the {tas_per_period} period, "
    "is used to compute the 90th percentile.",
    abstract="Number of days with mean temperature above the 90th percentile.",
    cell_methods="time: sum over days",
    compute=compute.tg90p,
)

tg10p = TempWithIndexing(
    title="Days with mean temperature below the 10th percentile",
    identifier="tg10p",
    units="days",
    standard_name="days_with_air_temperature_below_threshold",
    long_name="Number of days with mean temperature below the 10th percentile",
    description="{freq} number of days with mean temperature below the 10th percentile. "
    "A {tas_per_window} day(s) window, centered on each calendar day in the {tas_per_period} period, "
    "is used to compute the 10th percentile.",
    abstract="Number of days with mean temperature below the 10th percentile.",
    cell_methods="time: sum over days",
    compute=compute.tg10p,
)

tx90p = TempWithIndexing(
    title="Days with maximum temperature above the 90th percentile",
    identifier="tx90p",
    units="days",
    standard_name="days_with_air_temperature_above_threshold",
    long_name="Number of days with maximum temperature above the 90th percentile",
    description="{freq} number of days with maximum temperature above the 90th percentile. "
    "A {tasmax_per_window} day(s) window, centered on each calendar day in the {tasmax_per_period} period, "
    "is used to compute the 90th percentile.",
    abstract="Number of days with maximum temperature above the 90th percentile.",
    cell_methods="time: sum over days",
    compute=compute.tx90p,
)

tx10p = TempWithIndexing(
    title="Days with maximum temperature below the 10th percentile",
    identifier="tx10p",
    units="days",
    standard_name="days_with_air_temperature_below_threshold",
    long_name="Number of days with maximum temperature below the 10th percentile",
    description="{freq} number of days with maximum temperature below the 10th percentile. "
    "A {tasmax_per_window} day(s) window, centered on each calendar day in the {tasmax_per_period} period, "
    "is used to compute the 10th percentile.",
    abstract="Number of days with maximum temperature below the 10th percentile.",
    cell_methods="time: sum over days",
    compute=compute.tx10p,
)

tn90p = TempWithIndexing(
    title="Days with minimum temperature above the 90th percentile",
    identifier="tn90p",
    units="days",
    standard_name="days_with_air_temperature_above_threshold",
    long_name="Number of days with minimum temperature above the 90th percentile",
    description="{freq} number of days with minimum temperature above the 90th percentile. "
    "A {tasmin_per_window} day(s) window, centered on each calendar day in the {tasmin_per_period} period, "
    "is used to compute the 90th percentile.",
    abstract="Number of days with minimum temperature above the 90th percentile.",
    cell_methods="time: sum over days",
    compute=compute.tn90p,
)

tn10p = TempWithIndexing(
    title="Days with minimum temperature below the 10th percentile",
    identifier="tn10p",
    units="days",
    standard_name="days_with_air_temperature_below_threshold",
    long_name="Number of days with minimum temperature below the 10th percentile",
    description="{freq} number of days with minimum temperature below the 10th percentile. "
    "A {tasmin_per_window} day(s) window, centered on each calendar day in the {tasmin_per_period} period, "
    "is used to compute the 10th percentile.",
    abstract="Number of days with minimum temperature below the 10th percentile.",
    cell_methods="time: sum over days",
    compute=compute.tn10p,
)


def _degree_days_exceedance_date_description(**kws: Any) -> str:
    """Return formatted description template for degree_days_exceedance_date."""
    return (
        "Day of year when the integral of degree days (mean daily temperature {condition} {thresh}) "
        "exceeds {sum_thresh}"
        + (", with the cumulative sum starting from {after_date}." if kws["after_date"] is not None else ".")
    )


degree_days_exceedance_date = Temp(
    title="Degree day exceedance date",
    identifier="degree_days_exceedance_date",
    units="",
    standard_name="day_of_year",
    long_name="Day of year when the integral of mean daily temperature {condition} {thresh} exceeds {sum_thresh}",
    description=_degree_days_exceedance_date_description,
    abstract="The day of the year when the sum of degree days exceeds a threshold, occurring after a given date. "
    "Degree days are calculated above or below a given temperature threshold.",
    cell_methods="",
    compute=compute.degree_days_exceedance_date,
)


warm_spell_duration_index = Temp(
    title="Warm spell duration index",
    identifier="warm_spell_duration_index",
    units="days",
    standard_name="number_of_days_with_air_temperature_above_threshold",
    long_name="Number of days with at least {window} consecutive days where the maximum daily temperature is above "
    "the {tasmax_per_thresh}th percentile(s)",
    description="{freq} number of days with at least {window} consecutive days where the maximum daily temperature is "
    "above the {tasmax_per_thresh}th percentile(s). A {tasmax_per_window} day(s) window, centred on each calendar day "
    "in the {tasmax_per_period} period, is used to compute the {tasmax_per_thresh}th percentile(s).",
    abstract="Number of days part of a percentile-defined warm spell. A warm spell occurs when the maximum daily "
    "temperature is above a given percentile for a given number of consecutive days.",
    cell_methods="time: sum over days",
    compute=compute.warm_spell_duration_index,
)


maximum_consecutive_warm_days = Temp(
    title="Maximum consecutive warm days",
    identifier="maximum_consecutive_warm_days",
    units="days",
    standard_name="spell_length_of_days_with_air_temperature_above_threshold",
    long_name="Maximum number of consecutive days with #maximum daily temperature {op} {thresh}",
    description="{freq} longest spell of consecutive days with maximum daily temperature {op} {thresh}.",
    abstract="Maximum number of consecutive days where the maximum daily temperature exceeds a certain threshold.",
    cell_methods="time: maximum over days",
    compute=compute.hot_spell_max_length,
    parameters={"thresh": {"default": "25 °C"}, "window": 1},
    version_deprecated=("1.0", "hot_spell_max_length"),
)


class FireSeasonBase(Indicator):
    """Special Indicator class for FireSeason that accepts any tas[min/max] and optional snd and is not resampling."""

    keywords = ["fire"]

    def cfcheck(self, **das: Any) -> None:
        r"""
        Compare metadata attributes to CF-Convention standards.

        Default cfchecks use the specifications in `xclim.core.VARIABLES`,
        assuming the indicator's inputs are using the CMIP6/xclim variable names correctly.
        Variables absent from these default specs are silently ignored.

        When subclassing this method, use functions decorated using `xclim.core.options.cfcheck`.

        Parameters
        ----------
        **das : dict
            A dictionary of DataArrays to check.
        """
        self._cfcheck_impl(**das)

    def _cfcheck_impl(self, tas: DataArray | None = None, snd: DataArray | None = None) -> None:
        """
        Verify the CF-compliance of the input data.

        Parameters
        ----------
        tas : xr.DataArray
            Near-surface air temperature.
        snd : xr.DataArray, optional
            Snow depth.
        """
        cfchecks.check_valid(tas, "standard_name", "air_temperature")
        cfchecks.cfcheck_from_name("snd", snd)


fire_season = FireSeasonBase(
    identifier="fire_season",
    description="Fire season mask, computed with method {method}.",
    units="",
    compute=compute.fire_season,
)


huglin_index = Temp(
    title="Huglin heliothermal index",
    identifier="huglin_index",
    units="",
    long_name="Integral of mean daily temperature above {thresh} multiplied by day-length coefficient with {method} "
    "method for days between {start_date} and {end_date}",
    description="Heat-summation index for agroclimatic suitability estimation, developed specifically for viticulture, "
    "computed with {method} formula (Summation of ((Tn + Tx)/2 - {thresh}) * k), where coefficient `k` is a "
    "latitude-based day-length for days between {start_date} and {end_date}.",
    abstract="Heat-summation index for agroclimatic suitability estimation, developed specifically for viticulture. "
    "Considers daily minimum and maximum temperature with a given base threshold, typically between 1 April and 30"
    "September, and integrates a day-length coefficient calculation for higher latitudes. "
    "Metric originally published in Huglin (1978). Day-length coefficient based on Hall & Jones (2010).",
    cell_methods="",
    var_name="hi",
    compute=compute.huglin_index,
    parameters={
        "lat": {"kind": InputKind.VARIABLE},
        "method": {"default": "jones"},
        "start_date": {"default": "04-01"},
        "end_date": {"default": "10-01"},
    },
)


biologically_effective_degree_days = Temp(
    title="Biologically effective degree days",
    identifier="biologically_effective_degree_days",
    units="K days",
    long_name="Integral of mean daily temperature above {thresh_tasmin}, with maximum value of "
    "{max_daily_degree_days}, multiplied by day-length coefficient and temperature range modifier based on {method} "
    "method for days between {start_date} and {end_date}",
    description="Heat-summation index for agroclimatic suitability estimation, developed specifically for viticulture. "
    "Computed with {method} formula (Summation of min((max((Tn + Tx)/2 - {thresh_tasmin}, 0) * k) + TR_adj, Dmax), "
    "where coefficient `k` is a latitude-based day-length for days between {start_date} and {end_date}), "
    "coefficient `TR_adj` is a modifier accounting for large temperature swings, and `Dmax` is the maximum possible"
    "amount of degree days that can be gained within a day ({max_daily_degree_days}).",
    abstract="Considers daily minimum and maximum temperature with a given base threshold between 1 April and 31 "
    "October, with a maximum daily value for cumulative degree days (typically 9°C), and integrates modification "
    "coefficients for latitudes between 40°N and 50°N as well as for swings in daily temperature range. "
    "Metric originally published in Gladstones (1992).",
    cell_methods="",
    var_name="bedd",
    compute=compute.biologically_effective_degree_days,
    parameters={
        "lat": {"kind": InputKind.VARIABLE},
        "method": {"default": "gladstones"},
        "start_date": {"default": "04-01"},
        "end_date": {"default": "11-01"},
    },
)


corn_heat_units = TempDailyNoResampling(
    title="Corn heat units",
    identifier="corn_heat_units",
    units="",
    long_name="Corn heat units (Tmin > {thresh_tasmin} and Tmax > {thresh_tasmax})",
    description="Temperature-based index used to estimate the development of corn crops. "
    "Corn growth occurs when the minimum and maximum daily temperatures both exceed "
    "{thresh_tasmin} and {thresh_tasmax}, respectively.",
    abstract="A temperature-based index used to estimate the development of corn crops. "
    "Corn growth occurs when the daily minimum and maximum temperatures exceed given thresholds.",
    var_name="chu",
    cell_methods="",
    missing="skip",
    compute=compute.corn_heat_units,
)


effective_growing_degree_days = Temp(
    title="Effective growing degree days",
    identifier="effective_growing_degree_days",
    units="K days",
    long_name="Integral of mean daily temperature above {thresh} for days between start and end dates "
    "dynamically determined using {method} method",
    description="Heat-summation index for agroclimatic suitability estimation."
    "Computed with {method} formula (Summation of max((Tn + Tx)/2 - {thresh}, 0) between dynamically-determined "
    "growing season start and end dates. The `bootsma` method uses a 10-day average temperature above {thresh} to "
    "identify a start date, while the `qian` method uses a weighted mean average above {thresh} over 5 days to "
    "determine the start date. The end date of the growing season is the date of first fall frost (Tn < 0°C) occurring"
    "after {after_date}.",
    abstract="Considers daily minimum and maximum temperature with a given base threshold between "
    "dynamically-determined growing season start and end dates. The `bootsma` method uses a 10-day mean temperature "
    "above a given threshold to identify a start date, while the `qian` method uses a weighted mean temperature above "
    "a given threshold over 5 days to determine the start date. The end date of the growing season is the date of "
    "first fall frost (Tn < 0°C) occurring after a given date (typically, July 1). "
    "Metric originally published in Bootsma et al. (2005).",
    cell_methods="",
    var_name="egdd",
    compute=compute.effective_growing_degree_days,
    parameters={
        "method": {"default": "bootsma"},
        "thresh": {"default": "5 degC"},
        "after_date": {"default": "07-01"},
    },
)


latitude_temperature_index = Temp(
    title="Latitude temperature index",
    identifier="latitude_temperature_index",
    units="",
    long_name="Mean temperature of warmest month multiplied by the difference of {lat_factor} minus latitude",
    description="A climate indice based on mean temperature of the warmest month and a latitude-based coefficient to "
    "account for longer day-length favouring growing conditions. Developed specifically for viticulture. "
    "Mean temperature of warmest month multiplied by the difference of {lat_factor} minus latitude.",
    abstract="A climate indice based on mean temperature of the warmest month and a latitude-based coefficient to "
    "account for longer day-length favouring growing conditions. Developed specifically for viticulture. "
    "Mean temperature of warmest month multiplied by the difference of latitude factor coefficient minus latitude. "
    "Metric originally published in Jackson, D. I., & Cherry, N. J. (1988).",
    cell_methods="",
    allowed_periods=["Y"],
    var_name="lti",
    compute=compute.latitude_temperature_index,
    parameters={"lat": {"kind": InputKind.VARIABLE}, "lat_factor": 60},
)


late_frost_days = Temp(
    title="Late frost days",
    identifier="late_frost_days",
    units="days",
    standard_name="days_with_air_temperature_below_threshold",
    long_name="Number of days where the daily minimum temperature is below {thresh}",
    description="{freq} number of days where the daily minimum temperature is below {thresh}over the period {indexer}.",
    abstract="Number of days where the daily minimum temperature is below a given threshold between a given"
    "start date and a given end date.",
    cell_methods="time: sum over days",
    compute=generic.count_occurrences,
    input={"data": "tasmin"},
    parameters={"condition": "<", "thresh": {"default": "0 °C"}, "constrain": None, "freq": {"default": "YS"}},
)


australian_hardiness_zones = Temp(
    title="Australian hardiness zones",
    identifier="australian_hardiness_zones",
    units="",
    long_name="Hardiness zones",
    description="A climate indice based on a {window}-year rolling average of the annual minimum temperature. "
    "Developed specifically to aid in determining plant suitability of geographic regions. The Australian National "
    "Botanical Gardens (ANBG) classification scheme divides categories into 5-degree Celsius zones, starting from -15 "
    "degrees Celsius and ending at 20 degrees Celsius.",
    abstract="A climate indice based on a multi-year rolling average of the annual minimum temperature. "
    "Developed specifically to aid in determining plant suitability of geographic regions. The Australian National "
    "Botanical Gardens (ANBG) classification scheme divides categories into 5-degree Celsius zones, starting from -15 "
    "degrees Celsius and ending at 20 degrees Celsius.",
    cell_methods="",
    allowed_periods=["Y"],
    var_name="hz",
    compute=compute.hardiness_zones,
    parameters={"method": "anbg"},
)


usda_hardiness_zones = Temp(
    title="USDA hardiness zones",
    identifier="usda_hardiness_zones",
    units="",
    long_name="Hardiness zones",
    description="A climate indice based on a {window}-year rolling average of the annual minimum temperature. "
    "Developed specifically to aid in determining plant suitability of geographic regions. The USDA classification"
    "scheme divides categories into 10 degree Fahrenheit zones, with 5-degree Fahrenheit half-zones, "
    "starting from -65 degrees Fahrenheit and ending at 65 degrees Fahrenheit.",
    abstract="A climate indice based on a multi-year rolling average of the annual minimum temperature. "
    "Developed specifically to aid in determining plant suitability of geographic regions. The USDA classification"
    "scheme divides categories into 10 degree Fahrenheit zones, with 5-degree Fahrenheit half-zones, "
    "starting from -65 degrees Fahrenheit and ending at 65 degrees Fahrenheit.",
    cell_methods="",
    allowed_periods=["Y"],
    var_name="hz",
    compute=compute.hardiness_zones,
    parameters={"method": "usda"},
)

chill_portions = TempHourly(
    title="Chill portions",
    identifier="cp",
    units="",
    cell_methods="time: sum",
    description="Chill portions are a measure to estimate the bud breaking potential of different crops. "
    "The constants and functions are taken from Luedeling et al. (2009) which formalises "
    "the method described in Fishman et al. (1987).",
    abstract="Chill portions are a measure to estimate the bud breaking potential of different crops. "
    "The constants and functions are taken from Luedeling et al. (2009) which formalises "
    "the method described in Fishman et al. (1987). "
    "The model computes the accumulation of cold temperatures in a two-step process. "
    "First, cold temperatures contribute to an intermediate product that is transformed to a chill portion "
    "once it exceeds a certain concentration. The intermediate product can be broken down at higher temperatures "
    "but the final product is stable even at higher temperature. "
    "Thus the dynamic model is more accurate than other chill models like the Chilling hours or Utah model, "
    "especially in moderate climates like Israel, California or Spain.",
    long_name="Chill portions after the Dynamic Model",
    allowed_periods=["Y"],
    compute=compute.chill_portions,
)

chill_units = TempHourlyWithIndexing(
    title="Chill units",
    identifier="cu",
    units="",
    cell_methods="time: sum",
    description="Chill units are a measure to estimate the bud breaking potential of different crops based on the "
    "Utah model developed in Richardson et al. (1974). The Utah model assigns a weight to each hour depending on "
    "the temperature recognising that high temperatures can actually decrease the potential for bud breaking.",
    long_name="Chill units after the Utah Model",
    allowed_periods=["Y"],
    compute=compute.chill_units,
)
