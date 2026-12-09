"""Agroclimatic index function definitions."""

from __future__ import annotations

import warnings
from typing import Literal, cast

import numpy as np
import xarray as xr
from scipy.stats import rv_continuous

import xclim.compute.run_length as rl
from xclim.compute.classify import get_zones
from xclim.compute.generic import day_threshold_reached, season, statistics, statistics_between_dates
from xclim.compute.helpers import (
    _gather_lat,
    gladstones_day_length_latitude_coefficient,
    huglin_day_length_latitude_coefficient,
    jones_day_length_latitude_coefficient,
    resample_map,
)
from xclim.compute.stats import standardized_index
from xclim.core import DateStr, DayOfYearStr, Freq, Quantified
from xclim.core.calendar import parse_offset, select_time
from xclim.core.units import (
    amount2lwethickness,
    convert_units_to,
    declare_units,
    rate2amount,
)
from xclim.core.utils import uses_dask

# Frequencies: YS: year start, QS-DEC: seasons starting in december, MS: month start
# See https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html

# -------------------------------------------------- #
# ATTENTION: ASSUME ALL INDICES WRONG UNTIL TESTED ! #
# -------------------------------------------------- #

__all__ = [
    "biologically_effective_degree_days",
    "canadian_hardiness_zones",
    "chill_portions",
    "chill_units",
    "cool_night_index",
    "corn_heat_units",
    "dryness_index",
    "effective_growing_degree_days",
    "hardiness_zones",
    "huglin_index",
    "latitude_temperature_index",
    "precipitation_concentration_index",
    "qian_weighted_mean_average",
    "rain_season",
    "standardized_precipitation_evapotranspiration_index",
    "standardized_precipitation_index",
]


@declare_units(
    tasmin="[temperature]",
    tasmax="[temperature]",
    thresh_tasmin="[temperature]",
    thresh_tasmax="[temperature]",
)
def corn_heat_units(
    tasmin: xr.DataArray,
    tasmax: xr.DataArray,
    thresh_tasmin: Quantified = "4.44 degC",
    thresh_tasmax: Quantified = "10 degC",
) -> xr.DataArray:
    r"""
    Corn heat units.

    Temperature-based index used to estimate the development of corn crops.
    Formula adapted from :cite:t:`bootsma_risk_1999`.

    Parameters
    ----------
    tasmin : xr.DataArray
        Minimum daily temperature.
    tasmax : xr.DataArray
        Maximum daily temperature.
    thresh_tasmin : Quantified
        The minimum temperature threshold needed for corn growth. Default: "4.44 degC".
    thresh_tasmax : Quantified
        The maximum temperature threshold needed for corn growth. Default: "10 degC".

    Returns
    -------
    xr.DataArray, [unitless]
        Daily corn heat units.

    Notes
    -----
    Formula used in calculating the Corn Heat Units for the Agroclimatic Atlas of Quebec :cite:p:`audet_atlas_2012`.

    The thresholds of 4.44°C for minimum temperatures and 10°C for maximum temperatures were selected following
    the assumption that no growth occurs below these values.

    Let :math:`TX_{i}` and :math:`TN_{i}` be the daily maximum and minimum temperature at day :math:`i`. Then the daily
    corn heat unit is:

    .. math::

       CHU_i = \frac{YX_{i} + YN_{i}}{2}

    with

    .. math::

       \begin{aligned}
       YX_i &= 3.33(TX_i - 10) - 0.084(TX_i - 10)^2,
       &\text{if } TX_i > 10^\circ\mathrm{C} \\
       YN_i &= 1.8(TN_i - 4.44),
       &\text{if } TN_i > 4.44^\circ\mathrm{C}
       \end{aligned}

    Where :math:`YX_{i}` and :math:`YN_{i}` is 0 when :math:`TX_i \leq 10°C` and :math:`TN_i \leq 4.44°C`, respectively.

    References
    ----------
    :cite:cts:`audet_atlas_2012,bootsma_risk_1999`
    """
    tasmin = convert_units_to(tasmin, "degC")
    tasmax = convert_units_to(tasmax, "degC")
    _thresh_tasmin = convert_units_to(thresh_tasmin, "degC")
    _thresh_tasmax = convert_units_to(thresh_tasmax, "degC")

    mask_tasmin = tasmin > _thresh_tasmin
    mask_tasmax = tasmax > _thresh_tasmax

    chu = (
        xr.where(mask_tasmin, 1.8 * (tasmin - _thresh_tasmin), 0)
        + xr.where(
            mask_tasmax,
            (3.33 * (tasmax - _thresh_tasmax) - 0.084 * (tasmax - _thresh_tasmax) ** 2),
            0,
        )
    ) / 2

    chu = chu.assign_attrs(units="")
    return chu


@declare_units(
    tas="[temperature]",
    tasmax="[temperature]",
    lat="[]",
    thresh="[temperature]",
)
def huglin_index(
    tas: xr.DataArray,
    tasmax: xr.DataArray,
    lat: xr.DataArray | None = None,
    thresh: Quantified = "10 degC",
    method: Literal["huglin", "interpolated", "jones"] = "huglin",
    cap_value: float = 1.0,
    start_date: DayOfYearStr = "04-01",
    end_date: DayOfYearStr = "10-01",
    freq: Literal["YS", "YS-JAN", "YS-JUL"] = "YS",
) -> xr.DataArray:
    r"""
    Heliothermal Index of Huglin.

    Growing-degree days with a base of 10°C and adjusted for latitudes between 40°N and 50°N for April-September
    (Northern Hemisphere; October-March in Southern Hemisphere). Originally proposed in :cite:t:`huglin_nouveau_1978`.
    Used as a heat-summation metric in viticulture agroclimatology.

    Parameters
    ----------
    tas : xr.DataArray
        Mean daily temperature.
    tasmax : xr.DataArray
        Maximum daily temperature.
    lat : xr.DataArray
        Latitude coordinate.
        If None, a CF-conformant "latitude" field must be available within the passed DataArray.
    thresh : Quantified
        The temperature threshold. Default: "10 degC".
    method : {"huglin", "interpolated", "jones"}
        The formula to use for the latitude coefficient calculation.
        The "huglin" method uses a stepwise latitude coefficient for values
        between 40° and 50° based on :cite:t:`huglin_nouveau_1978`.
        The "interpolated" method uses a smoothed curve latitude coefficient for values
        based on the intervals set in :cite:t:`huglin_nouveau_1978`.
        The "jones" method uses a temperature range adjustment and integrates axial tilt, latitude, and day-of-year
        based on :cite:t:`hall_spatial_2010`.
        Default: "huglin".
    cap_value : float
        The value to use for the latitude coefficient when latitude is above 50°N or below 50°S.
        Only applicable for methods "huglin" and "interpolated".
        Default: 1.0.
    start_date : DayOfYearStr
        The hemisphere-based start date to consider (north = April, south = October).
        Default: "04-01".
    end_date : DayOfYearStr
        The hemisphere-based start date to consider (north = October, south = April). This date is non-inclusive.
        Default: "10-01".
    freq : {"YS", "YS-JAN", "YS-JUL"}
        Resampling frequency (For Southern Hemisphere, should be "YS-JUL").
        Default: "YS".

    Returns
    -------
    xr.DataArray, [unitless]
        Heliothermal index of Huglin (HI).

    Notes
    -----
    Let :math:`TX_{i}` and :math:`TG_{i}` be the daily maximum and mean temperature at day :math:`i` and
    :math:`T_{thresh}` the base threshold needed for heat summation (typically, 10 degC). A day-length multiplication,
    :math:`k`, based on latitude, :math:`lat`, is also considered. Then the heliothermal index for dates between
    1 April and 30 September is:

    .. math::

       HI = \sum_{i=\text{April 1}}^{\text{September 30}} \left(\frac{TX_i + TG_i}{2} - T_{thresh} \right) * k

    There are a few methods provided for calculating the day-length multiplication factor (:math:`k`) based on latitude:

    - For the "huglin" and "interpolated" methods, values for k increase from `1.0` at 40°N or 40°S to `1.06` at 50°N or 50°S,
      where the `interpolated` method uses a smoothed curve and the `huglin` method uses a stepwise function.
      Values above 50°N or below 50°S are set via the `cap_value` variable, with `1.0` set as default.
      See: :py:func:`xclim.compute.helpers.huglin_day_length_latitude_coefficient` for more information.
    - For the `"jones"` method, A more robust day-length calculation based on latitude, calendar, day-of-year,
      and obliquity is used. The current implementation requires an annual frequency for consistent results.
      See: :py:func:`xclim.compute.generic.jones_day_length_coefficient` or :cite:t:`hall_spatial_2010` for more information.

    For compatibility with the original ICCLIM implementation :cite:p:`project_team_eca&d_algorithm_2013`,
    `end_date` should be set to `11-01` with `method="huglin"`.

    References
    ----------
    :cite:cts:`huglin_nouveau_1978,hall_spatial_2010`
    """
    if not isinstance(freq, str):
        raise TypeError("Freq must be a string.")

    tas = convert_units_to(tas, "degC")
    tasmax = convert_units_to(tasmax, "degC")
    _thresh = convert_units_to(thresh, "degC")

    if lat is None:
        lat = _gather_lat(tas)

    k: int | xr.DataArray = 1
    k_aggregated: xr.DataArray | None = None

    method = method.lower()  # type: ignore[assignment]

    if method not in {"huglin", "interpolated", "jones"}:
        raise NotImplementedError(
            "Method is not implemented. Only 'huglin', 'interpolated', and 'jones' are supported."
        )

    if method == "huglin" or method == "interpolated":
        k = huglin_day_length_latitude_coefficient(lat, method=method, cap_value=cap_value)
    elif method == "jones":
        k_aggregated = jones_day_length_latitude_coefficient(
            dates=tas.time,
            lat=lat,
            method=method,
            start_date=start_date,
            end_date=end_date,
            freq=freq,
        )

    hi = (((tas + tasmax) / 2) - _thresh).clip(min=0) * k
    hi = select_time(hi, date_bounds=(start_date, end_date), include_bounds=(True, False)).resample(time=freq).sum()
    if k_aggregated is not None:
        hi = hi * k_aggregated
    hi = hi.assign_attrs(units="")

    return hi


@declare_units(
    tasmin="[temperature]",
    tasmax="[temperature]",
    lat="[]",
    thresh_tasmin="[temperature]",
    low_dtr="[temperature]",
    high_dtr="[temperature]",
    max_daily_degree_days="[temperature]",
)
def biologically_effective_degree_days(
    tasmin: xr.DataArray,
    tasmax: xr.DataArray,
    lat: xr.DataArray | None = None,
    thresh_tasmin: Quantified = "10 degC",
    method: Literal["gladstones", "huglin", "icclim", "interpolated", "jones"] = "gladstones",
    cap_value: float = 1.0,
    low_dtr: Quantified = "10 degC",
    high_dtr: Quantified = "13 degC",
    max_daily_degree_days: Quantified = "9 degC",
    start_date: DayOfYearStr = "04-01",
    end_date: DayOfYearStr = "11-01",
    freq: Literal["YS", "YS-JAN", "YS-JUL"] = "YS",
) -> xr.DataArray:
    r"""
    Biologically effective growing degree days.

    Growing-degree days with a base of 10°C and an upper limit of 19°C and adjusted for latitudes between 40°N and 50°N
    for April to October (Northern Hemisphere; October to April in Southern Hemisphere). A temperature range adjustment
    also promotes small and large swings in daily temperature range. Used as a heat-summation metric in viticulture
    agroclimatology.

    Parameters
    ----------
    tasmin : xr.DataArray
        Minimum daily temperature.
    tasmax : xr.DataArray
        Maximum daily temperature.
    lat : xr.DataArray, optional
        Latitude coordinate.
        If None and method is not "icclim", a CF-conformant "latitude" field must be available within the passed DataArray.
    thresh_tasmin : Quantified
        The minimum temperature threshold. Default: "10 degC".
    method : {"gladstones", "huglin", "icclim", "interpolated", "jones"}
        The formula to use for the daily temperature range and latitude coefficient.
        The "gladstones" method uses a temperature range adjustment and a latitude coefficient
        based on :cite:t:`gladstones_wine_2011`.
        End_date should be "11-01" for the Northern Hemisphere.
        The "huglin" method uses a temperature range adjustment and a stepwise latitude coefficient for values
        between 40° and 50° based on :cite:t:`huglin_nouveau_1978`.
        End_date should be "11-01" for the Northern Hemisphere.
        The "icclim" method does not implement daily temperature range and nor a latitude coefficient
        based on :cite:t:`project_team_eca&d_algorithm_2013`.
        End date should be "10-01" for the Northern Hemisphere.
        The "interpolated" method uses a temperature range adjustment and a smoothed curve latitude
        coefficient for values between 40° and 50° based on :cite:t:`huglin_nouveau_1978`.
        The "jones" method uses a temperature range adjustment and integrates axial tilt, latitude,
        and day-of-year based on :cite:t:`hall_spatial_2010`.
        End_date should be "11-01" for the Northern Hemisphere.
        Default: "gladstones".
    cap_value : float
        The value to use for the latitude coefficient for latitudes north of 50°N or south of 50°S.
        Only applicable for methods "huglin" and "interpolated".
        Default: 1.0.
    low_dtr : Quantified
        The lower bound for daily temperature range adjustment.
        Default: "10 degC".
    high_dtr : Quantified
        The higher bound for daily temperature range adjustment.
        Default: "13 degC".
    max_daily_degree_days : Quantified
        The maximum number of biologically effective degrees days that can be summed daily.
        Default: "9 degC".
    start_date : DayOfYearStr
        The hemisphere-based start date to consider (north = April, south = October).
        Default: "04-01".
    end_date : DayOfYearStr
        The hemisphere-based start date to consider (north = October, south = April). This date is non-inclusive.
        Default: "11-01".
    freq : {"YS", "YS-JAN", "YS-JUL"}
        Resampling frequency (For Southern Hemisphere, should be "YS-JUL").
        Default: "YS".

    Returns
    -------
    xr.DataArray, [K days]
        Biologically effective growing degree days (BEDD).

    Warnings
    --------
    UserWarning
        Emitted if latitude is supplied for the "icclim" method, as it is not used in the calculation.

    Notes
    -----
    Lat coordinate must be provided if method is "gladstones", "gladstones_simple", or "huglin"; The "icclim" method for BEDD
    here differs from the approach detailed in the Heliothermal Index of Huglin (HI) by not considering the latitude coefficient.

    The tasmax ceiling of 19°C is assumed to be the maximum temperature beyond which no further gains from warmer daily
    temperatures occur. Index originally published in :cite:t:`gladstones_viticulture_1992`.

    Let :math:`TX_{i}` and :math:`TN_{i}` be the daily maximum and minimum temperature at day :math:`i`, :math:`lat` the latitude
    of the point of interest, :math:`degdays_{max}` the maximum amount of degrees that can be summed per day (typically, 9).
    Then the sum of daily biologically effective growing degree day (BEDD) units between 1 April and 31 October is:

    .. math::

       BEDD_i = \sum_{i=\text{April 1}}^{\text{October 31}} min\left( \left( max\left( \frac{TX_i + TN_i)}{2} - 10, 0 \right) * k \right) + TR_{adj}, degdays_{max} \right)

    .. math::

       TR_{adj} = f(TX_{i}, TN_{i}) = \begin{cases}
       0.25(TX_{i} - TN_{i} - 13), & \text{if } (TX_{i} - TN_{i}) > 13 \\
       0, & \text{if } 10 < (TX_{i} - TN_{i}) < 13\\
       0.25(TX_{i} - TN_{i} - 10), & \text{if } (TX_{i} - TN_{i}) < 10 \\
       \end{cases}

    .. math::

       k = f(lat) = 1 + \left( \frac{\left| lat \right|}{50} * 0.06, \text{if }40 < |lat| <50, \text{else } 0\right)

    An alternative version of the BEDD (`method="icclim"`) does not consider :math:`TR_{adj}` and :math:`k` and employs a
    different end date (30 September) :cite:p:`project_team_eca&d_algorithm_2013`. The simplified formula is as follows:

    .. math::

       BEDD_i = \sum_{i=\text{April 1}}^{ \text{September 30} } min\left( max\left( \frac{TX_i + TN_i)}{2} - 10, 0 \right), degdays_{max} \right)

    References
    ----------
    :cite:cts:`gladstones_viticulture_1992,huglin_biologie_1998,project_team_eca&d_algorithm_2013,hall_spatial_2010`
    """
    if not isinstance(freq, str):
        raise TypeError("Freq must be a string.")

    tasmin = convert_units_to(tasmin, "degC")
    tasmax = convert_units_to(tasmax, "degC")
    _thresh_tasmin = convert_units_to(thresh_tasmin, "degC")
    _max_daily_degree_days = convert_units_to(max_daily_degree_days, "degC")

    k: int | xr.DataArray = 1
    k_aggregated: xr.DataArray | None = None
    if method.lower() == "icclim":
        if lat is not None:
            warnings.warn(
                "Lat coordinate is not used for method 'icclim' in 'biologically_effective_degree_days' calculation.",
                UserWarning,
            )
        tr_adj = 0
    elif method in ["gladstones", "huglin", "interpolated", "jones"]:
        # Temperature range adjustment
        _low_dtr = convert_units_to(low_dtr, "degC")
        _high_dtr = convert_units_to(high_dtr, "degC")
        dtr = tasmax - tasmin
        tr_adj = 0.25 * xr.where(
            dtr > _high_dtr,
            dtr - _high_dtr,
            xr.where(dtr < _low_dtr, dtr - _low_dtr, 0),
        )

        if lat is None:
            lat = _gather_lat(tasmin)

        if method == "huglin" or method == "interpolated":
            k = huglin_day_length_latitude_coefficient(lat, method=method, cap_value=cap_value)
        elif method == "gladstones":
            k = gladstones_day_length_latitude_coefficient(dates=tasmin.time, lat=lat)
        elif method == "jones":
            k_aggregated = jones_day_length_latitude_coefficient(
                dates=tasmin.time,
                lat=lat,
                method=method,
                start_date=start_date,
                end_date=end_date,
                freq=freq,
            )

    else:
        raise NotImplementedError(
            "Method is not implemented. Only 'gladstones', 'huglin', 'icclim', 'interpolated', and 'jones' are supported."
        )

    bedd = ((((tasmin + tasmax) / 2) - _thresh_tasmin).clip(min=0) * k + tr_adj).clip(max=_max_daily_degree_days)
    bedd = select_time(bedd, date_bounds=(start_date, end_date), include_bounds=(True, False)).resample(time=freq).sum()
    if k_aggregated is not None:
        bedd = bedd * k_aggregated
    bedd = bedd.assign_attrs(units="K days")

    return bedd


@declare_units(tasmin="[temperature]")
def cool_night_index(
    tasmin: xr.DataArray,
    lat: xr.DataArray | Literal["north", "south"] | None = None,
    freq: Literal["YS", "YS-JAN"] = "YS",
) -> xr.DataArray:
    """
    Cool Night Index.

    Mean minimum temperature for September (northern hemisphere) or March (Southern hemisphere).
    Used in calculating the Géoviticulture Multicriteria Classification System (:cite:t:`tonietto_multicriteria_2004`).

    Parameters
    ----------
    tasmin : xr.DataArray
        Minimum daily temperature.
    lat : xr.DataArray or {"north", "south"}, optional
        Latitude coordinate as an array, float or string.
        If None, a CF-conformant "latitude" field must be available within the passed DataArray.
    freq : {"YS", "YS-JAN"}
        Resampling frequency. Default: "YS".

    Returns
    -------
    xr.DataArray, [degC]
        Mean of daily minimum temperature for month of interest.

    Warnings
    --------
    This index is calculated using minimum temperature resampled to monthly average, and therefore will accept monthly
    averaged data as inputs.

    Notes
    -----
    Given that this index only examines September and March months, it is possible to send in DataArrays containing
    only these timesteps. Users should be aware that due to the missing values checks in wrapped Indicators, datasets
    that are missing several months will be flagged as invalid. This check can be ignored by setting the following
    context:

    .. code-block:: python

        with xclim.set_options(check_missing="skip"):
            cni = cool_night_index(tasmin)

    References
    ----------
    :cite:cts:`tonietto_multicriteria_2004`

    Examples
    --------
    >>> from xclim.compute import cool_night_index
    >>> tasmin = xr.open_dataset(path_to_tasmin_file).tasmin
    >>> cni = cool_night_index(tasmin)
    """
    if parse_offset(freq) != (1, "Y", True, "JAN"):
        raise ValueError(f"Freq not allowed: {freq}. Must be `YS` or `YS-JAN`")

    tasmin = convert_units_to(tasmin, "degC")

    # Use September in northern hemisphere, March in southern hemisphere.
    months = tasmin.time.dt.month

    if lat is None:
        lat = _gather_lat(tasmin)
    if isinstance(lat, xr.DataArray):
        month = xr.where(lat > 0, 9, 3)
    elif isinstance(lat, str):
        if lat.lower() == "north":
            month = 9
        elif lat.lower() == "south":
            month = 3
        else:
            raise NotImplementedError(f"Latitude value not implemented: {lat}.")
    else:
        raise ValueError("Latitude must be a DataArray or str ('north' or 'south').")

    tasmin = tasmin.where(months == month, drop=True)

    cni = tasmin.resample(time=freq).mean(keep_attrs=True)
    cni = cni.assign_attrs(units="degC")
    return cni


@declare_units(pr="[precipitation]", evspsblpot="[precipitation]", wo="[length]")
def dryness_index(  # numpydoc ignore=SS05
    pr: xr.DataArray,
    evspsblpot: xr.DataArray,
    lat: xr.DataArray | Literal["north", "south"] | None = None,
    wo: Quantified = "200 mm",
    freq: Literal["YS", "YS-JAN"] = "YS",
) -> xr.DataArray:
    r"""
    Dryness Index.

    Approximation of the water balance for the categorizing the winegrowing season. Uses both precipitation and an
    adjustment of potential evapotranspiration between April and September (Northern Hemisphere) or October and March
    (Southern hemisphere). Used in calculating the Géoviticulture Multicriteria Classification System
    (:cite:t:`tonietto_multicriteria_2004`).

    Parameters
    ----------
    pr : xr.DataArray
        Precipitation.
    evspsblpot : xr.DataArray
        Potential evapotranspiration.
    lat : xr.DataArray or {"north", "south"}, optional
        Latitude coordinate as an array, float or string.
        If None, a CF-conformant "latitude" field must be available within the passed DataArray.
    wo : Quantified
        The initial soil water reserve accessible to root systems [length]. Default: 200 mm.
    freq : {"YS", "YS-JAN"}
        Resampling frequency.
        Default: "YS".

    Returns
    -------
    xr.DataArray, [mm]
        Dryness Index.

    Warnings
    --------
    Dryness Index expects CF-Convention conformant potential evapotranspiration (positive up). This index is calculated
    using evapotranspiration and precipitation resampled and converted to monthly total accumulations, and therefore
    will accept monthly fluxes as inputs.

    Notes
    -----
    Given that this index only examines monthly total accumulations for six-month periods depending on the hemisphere,
    it is possible to send in DataArrays containing only these timesteps. Users should be aware that due to the missing
    values checks in wrapped Indicators, datasets that are missing several months will be flagged as invalid. This check
    can be ignored by setting the following context:

    .. code-block:: python

        with xclim.set_options(check_missing="skip"):
            di = dryness_index(pr, evspsblpot)

    Let :math:`Wo` be the initial useful soil water reserve (typically "200 mm"), :math:`P` be precipitation,
    :math:`T_{v}` be the potential transpiration in the vineyard, and :math:`E_{s}` be the direct evaporation from the
    soil. Then the Dryness Index, or the estimate of soil water reserve at the end of a period (1 April to 30 September
    in the Northern Hemispherere or 1 October to 31 March in the Southern Hemisphere), can be given by the following
    formulae:

    .. math::

       W = \sum_{\text{April 1}}^{\text{September 30}} \left( Wo + P - T_{v} - E_{s} \right)

    or (for the Southern Hemisphere):

    .. math::

       W = \sum_{\text{October 1}}^{\text{March 31}} \left( Wo + P - T_{v} - E_{s} \right)

    Where :math:`T_{v}` and :math:`E_{s}` are given by the following formulae:

    .. math::

       T_{v} = ETP * k

    and

    .. math::

       E_{s} = \frac{ETP}{N}\left( 1 - k \right) * JPm

    Where :math:`ETP` is evapotranspiration, :math:`N` is the number of days in the given month. :math:`k` is the
    coefficient for radiative absorption given by the vine plant architecture, and :math:`JPm` is the number of days of
    effective evaporation from the soil per month, both provided by the following formulae:

    .. math::

       k = \begin{cases}
            0.1, & \text{if month = April (NH) or October (SH)}  \\
            0.3, & \text{if month = May (NH) or November (SH)}  \\
            0.5, & \text{if month = June - September (NH) or December - March (SH)} \\
            \end{cases}

    .. math::

       JPm = \max\left( P / 5, N \right)

    References
    ----------
    :cite:cts:`tonietto_multicriteria_2004,riou_determinisme_1994`

    Examples
    --------
    >>> from xclim.compute import dryness_index
    >>> dryi = dryness_index(pr_dataset, evspsblpot_dataset, wo="200 mm")
    """
    if parse_offset(freq) != (1, "Y", True, "JAN"):
        raise ValueError(f"Freq not allowed: {freq}. Must be `YS` or `YS-JAN`")

    # Resample all variables to monthly totals in mm units.
    evspsblpot = amount2lwethickness(rate2amount(evspsblpot), out_units="mm").resample(time="MS").sum()
    pr = amount2lwethickness(rate2amount(pr), out_units="mm").resample(time="MS").sum()
    _wo = convert_units_to(wo, "mm")

    # Different potential evapotranspiration rates for northern hemisphere and southern hemisphere.
    # wo_adjustment is the initial soil moisture rate at beginning of season.
    adjustment_array_north = xr.DataArray(
        [0, 0, 0, 0.1, 0.3, 0.5, 0.5, 0.5, 0.5, 0, 0, 0],
        dims="month",
        coords={"month": np.arange(1, 13)},
    )
    adjustment_array_south = xr.DataArray(
        [0.5, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0.1, 0.3, 0.5],
        dims="month",
        coords={"month": np.arange(1, 13)},
    )

    has_north, has_south = False, False
    if lat is None:
        lat = _gather_lat(pr)
    if isinstance(lat, xr.DataArray):
        lat_array = lat
        if (lat_array >= 0).any():
            has_north = True
        if (lat_array < 0).any():
            has_south = True

        adjustment = xr.where(
            lat_array >= 0,
            adjustment_array_north,
            adjustment_array_south,
        )
    elif isinstance(lat, str):
        if lat.lower() == "north":
            adjustment = adjustment_array_north
            has_north = True
        elif lat.lower() == "south":
            adjustment = adjustment_array_south
            has_south = True
        else:
            raise ValueError(f"Latitude value not implemented: {lat}.")
    else:
        raise ValueError("Latitude must be a DataArray or str ('north' or 'south').")

    # Monthly weights array
    k = adjustment.sel(month=evspsblpot.time.dt.month)

    # Drop all pr outside seasonal bounds
    pr_masked = (k > 0) * pr

    # Potential transpiration of the vineyard
    t_v = evspsblpot * k

    # Direct soil evaporation
    e_s = (
        (evspsblpot / evspsblpot.time.dt.daysinmonth)
        * (1 - k)
        * (pr_masked / 5).clip(max=evspsblpot.time.dt.daysinmonth)
    )

    # Dryness index
    di_north: xr.DataArray
    di_south: xr.DataArray
    if has_north:
        di_north = _wo + (pr_masked - t_v - e_s).resample(time="YS-JAN").sum()
    if has_south:
        di_south = _wo + (pr_masked - t_v - e_s).resample(time="YS-JUL").sum()
        # Shift time for Southern Hemisphere to allow for concatenation with Northern Hemisphere
        di_south = di_south.shift(time=1).isel(time=slice(1, None))
        di_south["time"] = di_south.indexes["time"].shift(-6, "MS")

    if has_north and has_south:
        di = di_north.where(lat_array >= 0, di_south)
    elif has_north:
        di = di_north
    elif has_south:
        di = di_south
    else:
        raise ValueError("No hemisphere data found.")

    di = di.assign_attrs(units="mm")
    return di


@declare_units(tas="[temperature]", lat="[]")
def latitude_temperature_index(
    tas: xr.DataArray,
    lat: xr.DataArray | None = None,
    lat_factor: float = 75,
    freq: Freq = "YS",
) -> xr.DataArray:
    """
    Latitude-Temperature Index.

    Mean temperature of the warmest month with a latitude-based scaling factor :cite:p:`jackson_prediction_1988`.
    Used for categorizing wine-growing regions.

    Parameters
    ----------
    tas : xr.DataArray
        Mean daily temperature.
    lat : xr.DataArray, optional
        Latitude coordinate.
        If None, a CF-conformant "latitude" field must be available within the passed DataArray.
    lat_factor : float
        Latitude factor. Maximum poleward latitude. Default: 75.
    freq : Freq
        Resampling frequency. Default: "YS".

    Returns
    -------
    xr.DataArray, [unitless]
        Latitude Temperature Index.

    Notes
    -----
    The latitude factor of `75` is provided for examining the poleward expansion of wine-growing climates under
    scenarios of climate change :cite:p:`kenny_assessment_1992`. For comparing 20th century/observed historical
    records, the original scale factor of `60` is more appropriate :cite:p:`jackson_prediction_1988`.

    Let :math:`Tn_{j}` be the average temperature for a given month :math:`j`, :math:`lat_{f}` be the latitude factor,
    and :math:`lat` be the latitude of the area of interest. Then the Latitude-Temperature Index (:math:`LTI`) is:

    .. math::

       LTI = max(TN_{j}: j = 1..12)(lat_f - | lat | )

    References
    ----------
    :cite:cts:`jackson_prediction_1988,kenny_assessment_1992`
    """
    tas = convert_units_to(tas, "degC")

    tas = tas.resample(time="MS").mean(dim="time", keep_attrs=True)
    mtwm = tas.resample(time=freq).max(dim="time", keep_attrs=True)

    if lat is None:
        lat = _gather_lat(tas)

    lat_mask = (abs(lat) >= 0) & (abs(lat) <= lat_factor)
    lat_coeff = xr.where(lat_mask, lat_factor - abs(lat), 0)

    lti = mtwm * lat_coeff
    lti = lti.assign_attrs(units="")
    return lti


@declare_units(
    pr="[precipitation]",
    thresh_wet_start="[length]",
    thresh_dry_start="[length]",
    thresh_dry_end="[length]",
)
def rain_season(
    pr: xr.DataArray,
    thresh_wet_start: Quantified = "25.0 mm",
    window_wet_start: int = 3,
    window_not_dry_start: int = 30,
    thresh_dry_start: Quantified = "1.0 mm",
    window_dry_start: int = 7,
    method_dry_start: Literal["per_day", "total"] = "per_day",
    date_min_start: DayOfYearStr | None = "05-01",
    date_max_start: DayOfYearStr | None = "12-31",
    thresh_dry_end: Quantified = "0.0 mm",
    window_dry_end: int = 20,
    method_dry_end: Literal["per_day", "total"] = "per_day",
    date_min_end: DayOfYearStr | None = "09-01",
    date_max_end: DayOfYearStr | None = "12-31",
    freq: Freq = "YS-JAN",
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """
    Find the length of the rain season and the day of year of its start and its end.

    The rain season begins when two conditions are met: 1) There must be a number of wet days with precipitations above
    or equal to a given threshold; 2) There must be another sequence following, where, for a given period in time, there
    are no dry sequence (i.e. a certain number of days where precipitations are below or equal to a certain threshold).
    The rain season ends when there is a dry sequence.

    Parameters
    ----------
    pr : xr.DataArray
        Precipitation data.
    thresh_wet_start : Quantified
        Accumulated precipitation threshold associated with `window_wet_start`.
        Default: "20.0 mm".
    window_wet_start : int
        Number of days when accumulated precipitation is above `thresh_wet_start`.
        Defines the first condition to start the rain season. Default: 3.
    window_not_dry_start : int
        Number of days, after `window_wet_start` days, during which no dry period must be found as a second and last
        condition to start the rain season.
        A dry sequence is defined with `thresh_dry_start`, `window_dry_start` and `method_dry_start`.
        Default: 30.
    thresh_dry_start : Quantified
        Threshold length defining a dry day in the sequence related to `window_dry_start`.
        Default: "1.0 mm".
    window_dry_start : int
        Number of days used to define a dry sequence in the start of the season.
        Daily precipitations lower than `thresh_dry_start` during `window_dry_start` days are considered a dry sequence.
        The precipitations must be lower than `thresh_dry_start` for either every day in the sequence
        (`method_dry_start == "per_day"`) or for the total (`method_dry_start == "total"`).
        Default: 7.
    method_dry_start : {"per_day", "total"}
        Method used to define a dry sequence associated with `window_dry_start`.
        The threshold `thresh_dry_start` is either compared to every daily precipitation
        (`method_dry_start == "per_day"`) or to total precipitations (`method_dry_start == "total"`) in the sequence
        `window_dry_start` days.
        Default: "per_day".
    date_min_start : DayOfYearStr or None
        First day of year when season can start ("mm-dd").
        Setting `None` removes that constraint.
        Default: "05-01".
    date_max_start : DayOfYearStr or None
        Last day of year when season can start ("mm-dd").
        Setting `None` removes that constraint.
        Default: "12-31".
    thresh_dry_end : Quantified
        Threshold length defining a dry day in the sequence related to `window_dry_end`.
        Default: "0.0 mm".
    window_dry_end : int
        Number of days used to define a dry sequence in the end of the season.
        Daily precipitations lower than `thresh_dry_end` during `window_dry_end` days are considered a dry sequence.
        The precipitations must be lower than `thresh_dry_end` for either every day in the sequence
        (`method_dry_end == "per_day"`) or for the total (`method_dry_end == "total"`).
        Default: 20.
    method_dry_end : {"per_day", "total"}
        Method used to define a dry sequence associated with `window_dry_end`.
        The threshold `thresh_dry_end` is either compared to every daily precipitation (`method_dry_end == "per_day"`)
        or to total precipitations (`method_dry_end == "total"`) in the sequence `window_dry` days.
        Default: "per_day".
    date_min_end : DayOfYearStr or None
        First day of year when season can end ("mm-dd").
        Setting `None` removes that constraint.
        Default: "09-01".
    date_max_end : DayOfYearStr or None
        Last day of year when season can end ("mm-dd").
        Setting `None` removes that constraint.
        Default: "12-31".
    freq : Freq
      Resampling frequency. Default: "YS".

    Returns
    -------
    rain_season_start: xr.DataArray, [dimensionless]
        The beginning of the rain season.
    rain_season_end: xr.DataArray, [dimensionless]
        The end of the rain season.
    rain_season_length: xr.DataArray, [time]
        The length of the rain season.

    Notes
    -----
    The rain season starts at the end of a period of raining (a total precipitation  of `thresh_wet_start` over
    `window_wet_start` days). This must be directly followed by a period of `window_not_dry_start` days with no dry
    sequence. The dry sequence is a period of `window_dry_start` days where precipitations are below `thresh_dry_start`
    (either the total precipitations over the period, or the daily precipitations, depending on `method_dry_start`).
    The rain season stops when a dry sequence happens (the dry sequence is defined as in the start sequence, but with
    parameters `window_dry_end`, `thresh_dry_end` and `method_dry_end`). The dates on which the season can start are
    constrained by `date_min_start`and `date_max_start` (and similarly for the end of the season).

    References
    ----------
    :cite:cts:`sivakumar_predicting_1998`
    """
    # Unit conversion.
    pram = rate2amount(pr, out_units="mm")
    _thresh_wet_start = convert_units_to(thresh_wet_start, pram)
    _thresh_dry_start = convert_units_to(thresh_dry_start, pram)
    _thresh_dry_end = convert_units_to(thresh_dry_end, pram)

    # should we flag date_min_end  < date_max_start?
    def _get_first_run(run_positions, start_date, end_date):
        run_positions = select_time(run_positions, date_bounds=(start_date, end_date))
        first_start = run_positions.argmax("time")
        return xr.where(first_start != run_positions.argmin("time"), first_start, np.nan)

    # Find the start of the rain season
    def _get_first_run_start(_pram):
        last_doy = _pram.indexes["time"][-1].strftime("%m-%d")
        _pram = select_time(_pram, date_bounds=(date_min_start, last_doy))

        # First condition: Start with enough precipitation
        da_start = _pram.rolling({"time": window_wet_start}).sum() >= _thresh_wet_start

        # Second condition: No dry period after
        if method_dry_start == "per_day":
            da_stop = _pram <= _thresh_dry_start
            window_dry = window_dry_start
        elif method_dry_start == "total":
            da_stop = _pram.rolling({"time": window_dry_start}).sum() <= _thresh_dry_start
            # equivalent to rolling forward in time instead, i.e. end date will be at beginning of dry run
            da_stop = da_stop.shift({"time": -(window_dry_start - 1)}, fill_value=False)
            window_dry = 1
        else:
            raise ValueError(f"Unknown method_dry_start: {method_dry_start}.")

        # First and second condition combined in a run length
        events = rl.runs_with_holes(da_start, 1, da_stop, window_dry)
        run_positions = rl.rle(events) >= (window_not_dry_start + window_wet_start)

        return _get_first_run(run_positions, date_min_start, date_max_start)

    # Find the end of the rain season
    # FIXME: This function mixes local and parent-level variables. It should be refactored.
    def _get_first_run_end(_pram):
        if method_dry_end == "per_day":
            da_stop = _pram <= _thresh_dry_end
            run_positions = rl.rle(da_stop) >= window_dry_end
        elif method_dry_end == "total":
            run_positions = _pram.rolling({"time": window_dry_end}).sum() <= _thresh_dry_end
        else:
            raise ValueError(f"Unknown method_dry_end: {method_dry_end}.")
        return _get_first_run(run_positions, date_min_end, date_max_end)

    # Get start, end and length of rain season. Written as a function so it can be resampled
    # FIXME: This function mixes local and parent-level variables. It should be refactored.
    def _get_rain_season(_pram):
        start = _get_first_run_start(_pram)

        # masking value before  start of the season (end of season should be after)
        # Get valid integer indexer of the day after the first run starts.
        # `start != NaN` only possible if a condition on next few time steps is respected.
        # Thus, `start+1` exists if `start != NaN`
        start_ind = (start + 1).fillna(-1).astype(int)
        mask = _pram * np.nan
        # Put "True" on the day of run start
        mask[{"time": start_ind}] = 1
        # Mask back points without runs, propagate the True
        mask = mask.where(start.notnull()).ffill("time")
        mask = mask.notnull()
        end = _get_first_run_end(_pram.where(mask))

        length = xr.where(end.notnull(), end - start, _pram["time"].size - start)

        # converting to doy
        crd = _pram.time.dt.dayofyear
        start = rl.lazy_indexing(crd, start)
        end = rl.lazy_indexing(crd, end)

        _out = xr.Dataset(
            {
                "rain_season_start": start,
                "rain_season_end": end,
                "rain_season_length": length,
            }
        )
        return _out

    # Compute rain season, attribute units
    out = cast(xr.Dataset, pram.resample(time=freq).map(_get_rain_season))
    rain_season_start = out.rain_season_start.assign_attrs(units="", is_dayofyear=np.int32(1))
    rain_season_end = out.rain_season_end.assign_attrs(units="", is_dayofyear=np.int32(1))
    rain_season_length = out.rain_season_length.assign_attrs(units="days")
    return rain_season_start, rain_season_end, rain_season_length


@declare_units(
    pr="[precipitation]",
    params="[]",
)
def standardized_precipitation_index(
    pr: xr.DataArray,
    freq: Freq | None = "MS",
    window: int = 1,
    dist: Literal["gamma", "fisk", "genextreme", "lognorm"] | rv_continuous | None = None,
    method: Literal["APP", "ML", "PWM"] = "ML",
    fitkwargs: dict | None = None,
    cal_start: DateStr | None = None,
    cal_end: DateStr | None = None,
    params: xr.DataArray | None = None,
    prob_zero_interpolation: Literal["center", "upper"] | float = "upper",
    plotting_position_zero: Literal["ecdf", "weibull"] | tuple[float, float] = "ecdf",
    **indexer,
) -> xr.DataArray:
    r"""
    Standardized Precipitation Index (SPI).

    Parameters
    ----------
    pr : xr.DataArray
        Daily precipitation.
    freq : Freq, optional
        Resampling frequency. A monthly, weekly, or daily frequency is expected. Option `None` assumes
        that the desired resampling has already been applied input dataset and will skip the resampling step.
        Default: "MS".
    window : int
        Averaging window length relative to the resampling frequency. For example, if `freq="MS"`,
        i.e. a monthly resampling, the window is an integer number of months.
        Default: 1.
    dist : {"gamma", "fisk", "genextreme", "lognorm"} or scipy.stats.rv_continuous
        Name of the univariate distribution, or a callable scipy.stats.rv_continuous (see :py:mod:`scipy.stats`).
        Default: "gamma".
    method : {"APP", "ML", "PWM"}
        Name of the fitting method, such as "ML" (maximum likelihood), "APP" (approximate). The approximate method
        uses a deterministic function that does not involve any optimization, which can be sensitive to noise.
        "PWM" should be used with a `lmoments3` distribution.
        Default: "ML".
    fitkwargs : dict, optional
        Kwargs passed to ``xclim.compute.stats.fit`` used to impose values of certains parameters (`floc`, `fscale`).
        If method is "PWM", `fitkwargs` should be empty, except for `floc` with `dist="gamma"` which is allowed.
    cal_start : DateStr, optional
        Start date of the calibration period. A `DateStr` is expected, that is a `str` in format `"YYYY-MM-DD"`.
        Default option `None` means that the calibration period begins at the start of the input dataset.
    cal_end : DateStr, optional
        End date of the calibration period. A `DateStr` is expected, that is a `str` in format `"YYYY-MM-DD"`.
        Default option `None` means that the calibration period finishes at the end of the input dataset.
    params : xr.DataArray, optional
        Fit parameters.
        The `params` can be computed using ``xclim.compute.stats.standardized_index_fit_params`` in advance.
        The output can be given here as input, and it overrides other options.
    prob_zero_interpolation : {"center", "upper"} or float
        Interpolation method used to assign a probability to zero values (only used if `zero_inflated` is True).
        When the data contain multiple zeros, the admissible plotting position interval spans from the first zero rank
        to the last zero rank. This parameter selects a representative probability within that interval. The default
        method "upper" assigns the upper bound of the zero-rank interval. The "center" method assigns the
        midpoint of the zero-rank interval. If a float in [0, 1] is provided, it is used as a linear interpolation
        factor between the lower (0) and upper (1) zero-rank plotting positions.
        Default: "upper".
    plotting_position_zero : {"ecdf", "weibull"} or tuple of float and float
        Method used to assign a probability to a rank for the zeros (only used if `zero_inflated` is True).
        "ecdf" (default option) is the empirical cumulative distribution and divides the number or zeros
        by the total number of observations. "weibull" implements the unbiased version, dividing by the
        total number of observation plus one. A tuple consisting of two coefficients in [0,1] to relate the
        number of zeros and the total number of observations. "ecdf" corresponds to (0,1)  and "weibull" to (0,0).
        Default: "ecdf".
        See :py:func:`scipy.stats.mstats.plotting_positions`
    **indexer : {dim: indexer}, optional
        Indexing parameters to compute the indicator on a temporal subset of the data.
        It accepts the same arguments as :py:func:`xclim.compute.generic.select_time`.

    Returns
    -------
    xr.DataArray, [unitless]
        Standardized Precipitation Index.

    See Also
    --------
    xclim.compute.stats.standardized_index : Standardized Index.
    xclim.compute.stats.standardized_index_fit_params : Standardized Index Fit Params.

    Notes
    -----
    * If `dist` and `fitkwargs` are both unspecified, a two-parameter "gamma" distribution is fitted, constraining scipy "gamma" distribution
      to have `loc=0`. If `dist` is specified, the default for `fitkwargs` is an empty dict, i.e. no constraint.
    * N-month SPI / N-day SPI is determined by choosing the `window = N` and the appropriate frequency `freq`.
    * Supported statistical distributions are: ["gamma", "fisk"], where "fisk" is scipy's implementation of a log-logistic distribution
    * Supported frequencies are daily ("D"), weekly ("W"), and monthly ("MS").
    * Weekly frequency will only work if the input array has a "standard" (non-cftime) calendar.
    * If `params` is given as input, it overrides the `cal_start`, `cal_end`, `freq` and `window`, `dist` and `method` options.
    * "APP" method only supports two-parameter distributions. Parameter `loc` needs to be fixed to use method `APP`.
    * The results from `climate_indices` library can be reproduced with `method = "APP"` and `fitwkargs = {"floc": 0}`, except for the maximum
      and minimum values allowed which are greater in xclim ±8.21, . See `xclim.compute.stats.standardized_index`

    References
    ----------
    :cite:cts:`mckee_relationship_1993,stagge_candidate_2015`

    Examples
    --------
    >>> from datetime import datetime
    >>> from xclim.compute import standardized_precipitation_index
    >>> ds = xr.open_dataset(path_to_pr_file)
    >>> pr = ds.pr
    >>> cal_start, cal_end = "1990-05-01", "1990-08-31"
    >>> spi_3 = standardized_precipitation_index(
    ...     pr,
    ...     freq="MS",
    ...     window=3,
    ...     dist="gamma",
    ...     method="ML",
    ...     cal_start=cal_start,
    ...     cal_end=cal_end,
    ... )  # Computing SPI-3 months using a gamma distribution for the fit
    >>> # Fitting parameters can also be obtained first, then reused as input.
    >>> # To properly reproduce the example, we also need to specify that we use a
    >>> # (potentially) zero-inflated distribution. For a monthly SPI, this should rarely
    >>> # make a difference.
    >>> from xclim.compute.stats import standardized_index_fit_params
    >>> params = standardized_index_fit_params(
    ...     pr.sel(time=slice(cal_start, cal_end)),
    ...     freq="MS",
    ...     window=3,
    ...     dist="gamma",
    ...     method="ML",
    ...     zero_inflated=True,
    ... )  # First getting params
    >>> spi_3_fitted = standardized_precipitation_index(pr, params=params)
    """
    # special default if both `dist` and `fitkwargs` are not specified: 2-parameter gamma
    if dist is None and fitkwargs is None:
        warnings.warn(
            "The default behaviour of the SPI indicator has changed in xclim v1.0.1:"
            'If `dist` and `fitkwargs` are both unspecified, a two-parameter "gamma" distribution is fitted, constraining scipy "gamma" distribution '
            "to have `loc=0`. If `dist` is specified, the default for `fitkwargs` is an empty dict, i.e. no constraint. "
            'To obtain the previous behaviour with the three-parameters gamma distribution (equivalent to Pearson-III), specify `dist="gamma"` and `fitkwargs={}`.',
            DeprecationWarning,
        )
        dist, fitkwargs = "gamma", {"floc": 0}
    dist = dist or "gamma"
    fitkwargs = fitkwargs or {}

    dist_methods = {
        "fisk": ["ML", "APP"],
        "gamma": ["ML", "APP"],
        "genextreme": ["ML"],
        "lognorm": ["ML", "APP"],
    }
    if isinstance(dist, str):
        if dist in dist_methods:
            if method not in dist_methods[dist]:
                raise NotImplementedError(f"{method} method is not implemented for {dist} distribution")
        else:
            raise NotImplementedError(f"{dist} distribution is not yet implemented.")

    # Precipitation is expected to be zero-inflated
    zero_inflated = True
    spi = standardized_index(
        pr,
        freq=freq,
        window=window,
        dist=dist,
        method=method,  # type: ignore[arg-type]
        zero_inflated=zero_inflated,
        fitkwargs=fitkwargs,
        cal_start=cal_start,
        cal_end=cal_end,
        params=params,
        prob_zero_interpolation=prob_zero_interpolation,
        plotting_position_zero=plotting_position_zero,
        **indexer,
    )

    return spi


@declare_units(
    wb="[precipitation]",
    params="[]",
)
def standardized_precipitation_evapotranspiration_index(
    wb: xr.DataArray,
    freq: Freq | None = "MS",
    window: int = 1,
    dist: Literal["gamma", "fisk", "genextreme", "lognorm"] | rv_continuous = "gamma",
    method: Literal["APP", "ML", "PWM"] = "ML",
    fitkwargs: dict | None = None,
    cal_start: DateStr | None = None,
    cal_end: DateStr | None = None,
    params: xr.DataArray | None = None,
    **indexer,
) -> xr.DataArray:
    r"""
    Standardized Precipitation Evapotranspiration Index (SPEI).

    Precipitation minus potential evapotranspiration data (PET) fitted to a statistical distribution (dist), transformed
    to a cdf,  and inverted back to a gaussian normal pdf. The potential evapotranspiration is calculated with a given
    method (`method`).

    Parameters
    ----------
    wb : xr.DataArray
        Daily water budget (pr - pet).
    freq : Freq, optional
        Resampling frequency. A monthly, weekly, or daily frequency is expected. Option `None` assumes
        that the desired resampling has already been applied input dataset and will skip the resampling step.
        Default: "MS".
    window : int
        Averaging window length relative to the resampling frequency. For example, if `freq="MS"`, i.e. a monthly
        resampling, the window is an integer number of months.
        Default: 1.
    dist : {"gamma", "fisk", "genextreme", "lognorm"} or scipy.stats.rv_continuous
        Name of the univariate distribution, or a callable scipy.stats.rv_continuous (see :py:mod:`scipy.stats`).
        Default: "gamma".
    method : {"APP", "ML", "PWM"}
        Name of the fitting method, such as "ML" (maximum likelihood), "APP" (approximate). The approximate method
        uses a deterministic function that does not involve any optimization, which can be sensitive to noise.
        "PWM" should be used with a `lmoments3` distribution.
        Default: "ML".
    fitkwargs : dict, optional
        Kwargs passed to ``xclim.compute.stats.fit`` used to impose values of certains parameters (`floc`, `fscale`).
        If method is "PWM", `fitkwargs` should be empty, except for `floc` with `dist="gamma"` which is allowed.
    cal_start : DateStr, optional
        Start date of the calibration period. A `DateStr` is expected, that is a `str` in format `"YYYY-MM-DD"`.
        Default option `None` means that the calibration period begins at the start of the input dataset.
    cal_end : DateStr, optional
        End date of the calibration period. A `DateStr` is expected, that is a `str` in format `"YYYY-MM-DD"`.
        Default option `None` means that the calibration period finishes at the end of the input dataset.
    params : xr.DataArray, optional
        Fit parameters.
        The `params` can be computed using ``xclim.compute.stats.standardized_index_fit_params`` in advance.
        The output can be given here as input, and it overrides other options.
    **indexer : {dim: indexer}, optional
        Indexing parameters to compute the indicator on a temporal subset of the data.
        It accepts the same arguments as :py:func:`xclim.compute.generic.select_time`.

    Returns
    -------
    xr.DataArray
        Standardized Precipitation Evapotranspiration Index.

    See Also
    --------
    standardized_precipitation_index : Standardized Precipitation Index.
    xclim.compute.stats.standardized_index : Standardized Index.
    xclim.compute.stats.standardized_index_fit_params : Standardized Index Fit Params.
    """
    fitkwargs = fitkwargs or {}
    dist_methods = {
        "fisk": ["ML", "APP"],
        "gamma": ["ML", "APP"],
        "genextreme": ["ML"],
        "lognorm": ["ML", "APP"],
    }
    if isinstance(dist, str):
        if dist in dist_methods:
            if method not in dist_methods[dist]:
                raise NotImplementedError(f"{method} method is not implemented for {dist} distribution")
        else:
            raise NotImplementedError(f"{dist} distribution is not yet implemented.")

    # Water budget is not expected to be zero-inflated
    zero_inflated = False
    spei = standardized_index(
        wb,
        freq=freq,
        window=window,
        dist=dist,
        method=method,  # type: ignore[arg-type]
        zero_inflated=zero_inflated,
        fitkwargs=fitkwargs,
        cal_start=cal_start,
        cal_end=cal_end,
        params=params,
        **indexer,
    )

    return spei


@declare_units(tas="[temperature]")
def qian_weighted_mean_average(tas: xr.DataArray, dim: str = "time") -> xr.DataArray:
    r"""
    Binomial smoothed, five-day weighted mean average temperature.

    Calculates a five-day weighted moving average with emphasis on temperatures closer to day of interest.

    Parameters
    ----------
    tas : xr.DataArray
        Daily mean temperature.
    dim : str
        Time dimension. Default: "time".

    Returns
    -------
    xr.DataArray, [same as tas]
        Binomial smoothed, five-day weighted mean average temperature.

    Notes
    -----
    Qian Modified Weighted Mean index originally proposed in :cite:p:`qian_observed_2010`,
    based on :cite:p:`bootsma_impacts_2005`.

    Let :math:`X_{n}` be the average temperature for day :math:`n` and :math:`X_{t}` be the daily mean temperature
    on day :math:`t`. Then the weighted mean average can be calculated as follows:

    .. math::

       \overline{X}_{n} = \frac{X_{n-2} + 4X_{n-1} + 6X_{n} + 4X_{n+1} + X_{n+2}}{16}

    References
    ----------
    :cite:cts:`bootsma_impacts_2005,qian_observed_2010`
    """
    units = tas.attrs["units"]

    weights = xr.DataArray([0.0625, 0.25, 0.375, 0.25, 0.0625], dims=["window"])
    weighted_mean: xr.DataArray = tas.rolling({dim: 5}, center=True).construct("window").dot(weights)
    weighted_mean = weighted_mean.assign_attrs(units=units)
    return weighted_mean


@declare_units(
    tasmax="[temperature]",
    tasmin="[temperature]",
    thresh="[temperature]",
)
def effective_growing_degree_days(
    tasmax: xr.DataArray,
    tasmin: xr.DataArray,
    *,
    thresh: Quantified = "5 degC",
    method: Literal["bootsma", "qian"] = "bootsma",
    after_date: DayOfYearStr | None = "07-01",
    dim: str = "time",
    freq: Freq = "YS",
) -> xr.DataArray:
    r"""
    Effective growing degree days.

    Growing degree days based on a dynamic start and end of the growing season,
    as defined in :cite:p:`bootsma_impacts_2005`.

    Parameters
    ----------
    tasmax : xr.DataArray
        Daily mean temperature.
    tasmin : xr.DataArray
        Daily minimum temperature.
    thresh : Quantified
        The minimum temperature threshold. Default: "5 degC".
    method : {"bootsma", "qian"}
        The window method used to determine the temperature-based start date.
        For "bootsma", the start date is defined as 10 days after the average temperature exceeds a threshold.
        For "qian", the start date is based on a weighted 5-day rolling average, based on :py:func`qian_weighted_mean_average`.
        Default: "bootsma".
    after_date : DayOfYearStr or None
        Date of the year after which to look for the first frost event. Should have the format "%m-%d".
        Setting `None` removes that constraint.
        Default: "07-01".
    dim : str
        Time dimension. Default: "time".
    freq : Freq
        Resampling frequency. Default: "YS".

    Returns
    -------
    xr.DataArray, [K days]
        Effective growing degree days (EGDD).

    Notes
    -----
    The effective growing degree days for a given year :math:`EGDD_i` can be calculated as follows:

    .. math::

       EGDD_i = \sum_{i=j_{start}}^{j_{end}} \max\left(TG - Thresh, 0\right)

    Where :math:`TG` is the mean daly temperature, and :math:`j_{start}` and :math:`j_{end}` are the start and end dates
    of the growing season. The growing season start date methodology is determined via the `method` flag.
    For "bootsma", the start date is defined as 10 days after the average temperature exceeds a threshold (5 degC).
    For "qian", the start date is based on a weighted 5-day rolling average, based on :py:func:`qian_weighted_mean_average`.

    The end date is determined as the day preceding the first day with minimum temperature below 0 degC.

    References
    ----------
    :cite:cts:`bootsma_impacts_2005`
    """
    tasmax = convert_units_to(tasmax, "degC")
    tasmin = convert_units_to(tasmin, "degC")

    tas = (tasmin + tasmax) / 2
    tas.attrs["units"] = "degC"

    if method.lower() == "bootsma":
        fda = day_threshold_reached(tas, condition=">", thresh=thresh, which="first", window=1, freq=freq)
        start = fda + 10
    elif method.lower() == "qian":
        tas_weighted = qian_weighted_mean_average(tas=tas, dim=dim)
        start = day_threshold_reached(tas_weighted, condition=">", thresh=thresh, which="first", window=5, freq=freq)
    else:
        raise NotImplementedError(f"Method: {method}.")

    # The day before the first day below 0 degC
    end = (
        day_threshold_reached(
            tasmin,
            condition="<",
            thresh="0 degC",
            date=after_date,
            which="first",
            window=1,
            freq=freq,
        )
        - 1
    )

    thresh = convert_units_to(thresh, "degC")
    deg_days = (tas - thresh).clip(min=0).assign_attrs(**tas.attrs)
    return statistics_between_dates(deg_days, start=start, end=end, statistic="integral", freq=freq)


@declare_units(tasmin="[temperature]")
def hardiness_zones(
    tasmin: xr.DataArray, window: int = 30, method: Literal["usda", "anbg"] = "usda", freq: Freq = "YS"
):
    """
    Hardiness zones.

    Hardiness zones are a categorization of the annual extreme temperature minima, averaged over a certain period.
    The USDA method defines 14 zones, each divided into two sub-zones, using steps of 5°F, starting at -60°F.
    The Australian National Botanic Gardens method defines 7 zones, using steps of 5°C, starting at -15°C.

    Parameters
    ----------
    tasmin : xr.DataArray
        Minimum temperature.
    window : int
        The length of the averaging window, in years. Default: 30.
    method : {"usda", "anbg"}
        Whether to return the American (`usda`) or the Australian (`anbg`) classification zones.
        Default: "usda".
    freq : Freq
        Resampling frequency. Default: "YS".

    Returns
    -------
    xr.DataArray, [dimensionless]
        {method} hardiness zones.
        US sub-zones are denoted by using a half step. For example, Zone 4b is given as 4.5.
        Values are given at the end of the averaging window.

    References
    ----------
    :cite:cts:`usda_2012,dawson_plant_1991`
    """
    if method.lower() == "usda":
        zone_min, zone_max, zone_step = "-60 degF", "70 degF", "5 degF"
    elif method.lower() == "anbg":
        zone_min, zone_max, zone_step = "-15 degC", "20 degC", "5 degC"
    else:
        raise NotImplementedError(f"Method {method} not supported. Must be either `usda` or `anbg`.")

    flag_vals = ", ".join([str(n) for n in range(28)])
    flag_means = ", ".join([f"{(n // 2) + 1}{'a' if n % 2 == 0 else 'b'}" for n in range(0, 28)])

    tn_min_rolling = statistics(tasmin, statistic="min", freq=freq).rolling(time=window).mean()
    zones = get_zones(tn_min_rolling, zone_min=zone_min, zone_max=zone_max, zone_step=zone_step).clip(min=0)
    zones = zones.assign_attrs(units="", flag_values=flag_vals, flag_meanings=flag_means)
    return zones


def _accumulate_intermediate(prev_E, prev_xi, curr_xs, curr_ak1):
    """Accumulate the intermediate product based on the previous concentration and the current temperature."""
    curr_S = np.where(prev_E < 1, prev_E, prev_E - prev_E * prev_xi)
    return curr_xs - (curr_xs - curr_S) * np.exp(-curr_ak1)


def _chill_portion_one_season(tas_K):
    """Computes the chill portion for a single season based on the dynamic model on a numpy array."""
    # Constants as described in Luedeling et al. (2009)
    E0 = 4153.5
    E1 = 12888.8
    A0 = 139500
    A1 = 2.567e18
    SLP = 1.6
    TETMLT = 277
    AA = A0 / A1
    EE = E1 - E0

    ftmprt = SLP * TETMLT * (tas_K - TETMLT) / tas_K
    sr = np.exp(ftmprt)
    xi = sr / (1 + sr)
    xs = AA * np.exp(EE / tas_K)
    ak1 = A1 * np.exp(-E1 / tas_K)

    inter_E = np.zeros_like(tas_K)
    for i in range(1, tas_K.shape[-1]):
        inter_E[..., i] = _accumulate_intermediate(inter_E[..., i - 1], xi[..., i - 1], xs[..., i], ak1[..., i])
    delta = np.where(inter_E >= 1, inter_E * xi, 0)

    return delta


def _apply_chill_portion_one_season(tas_K):
    """Apply the chill portion function on to an xarray DataArray."""
    if uses_dask(tas_K):
        tas_K = tas_K.chunk(time=-1)
    return xr.apply_ufunc(
        _chill_portion_one_season,
        tas_K,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        output_dtypes=[tas_K.dtype],
        dask="parallelized",
    ).sum("time")


@declare_units(tas="[temperature]")
def chill_portions(tas: xr.DataArray, freq: Freq = "YS", **indexer) -> xr.DataArray:
    r"""
    Chill portion based on the dynamic model.

    Chill portions are a measure to estimate the bud breaking potential of different crop.
    The constants and functions are taken from Luedeling et al. (2009) which formalises the method described in
    Fishman et al. (1987). The model computes the accumulation of an intermediate product that is transformed to
    the final product once it exceeds a certain concentration. The intermediate product can be broken down at higher
    temperatures but the final product is stable even at higher temperature. Thus, the dynamic model is more accurate
    than the Utah model especially in moderate climates like Israel, California, or Spain.

    Parameters
    ----------
    tas : xr.DataArray
        Hourly temperature.
    freq : Freq
        Resampling frequency. Default: "YS".
    **indexer : {dim: indexer}, optional
        Indexing parameters to compute the indicator on a temporal subset of the data.
        It accepts the same arguments as :py:func:`xclim.compute.generic.select_time`.

    Returns
    -------
    xr.DataArray, [unitless]
        Chill portions after the Dynamic Model.

    Notes
    -----
    Typically, this indicator is computed for a period of the year. You can use the `**indexer` arguments
    of `select_time` in combination with the `freq` argument to select e.g. a winter period:

    .. code-block:: python

        cp = chill_portions(tas, date_bounds=("09-01", "03-30"), freq="YS-JUL")

    Note that incomplete periods will lead to NaNs.

    References
    ----------
    :cite:cts:`fishman_chill_1987,luedeling_chill_2009`

    Examples
    --------
    >>> from xclim.compute import chill_portions
    >>> from xclim.compute.helpers import make_hourly_temperature
    >>> tasmin = xr.open_dataset(path_to_tasmin_file).tasmin
    >>> tasmax = xr.open_dataset(path_to_tasmax_file).tasmax
    >>> tas_hourly = make_hourly_temperature(tasmin, tasmax)
    >>> cp = chill_portions(tas_hourly)
    """
    tas_K = select_time(convert_units_to(tas, "K"), drop=True, **indexer)
    cp = resample_map(tas_K, "time", freq, _apply_chill_portion_one_season).assign_attrs(units="")
    return cp


@declare_units(tas="[temperature]")
def chill_units(tas: xr.DataArray, positive_only: bool = False, freq: Freq = "YS") -> xr.DataArray:
    """
    Chill units using the Utah model.

    Chill units are a measure to estimate the bud breaking potential of different crop based on :cite:t:`richardson_chill_1974`.
    The Utah model assigns a weight to each hour depending on the temperature recognising that high temperatures can actual decrease,
    the potential for bud breaking. Providing `positive_only=True` will ignore days with negative chill units.

    Parameters
    ----------
    tas : xr.DataArray
        Hourly temperature.
    positive_only : bool
        If `True`, only positive daily chill units are aggregated. Default: False.
    freq : Freq
        Resampling frequency. Default: "YS".

    Returns
    -------
    xr.DataArray, [dimensionless]
        Chill units using the Utah model.

    References
    ----------
    :cite:cts:`richardson_chill_1974`

    Examples
    --------
    >>> from xclim.compute import chill_units
    >>> from xclim.compute.helpers import make_hourly_temperature
    >>> tasmin = xr.open_dataset(path_to_tasmin_file).tasmin
    >>> tasmax = xr.open_dataset(path_to_tasmax_file).tasmax
    >>> tas_hourly = make_hourly_temperature(tasmin, tasmax)
    >>> cu = chill_units(tasmin)
    """
    tas = convert_units_to(tas, "degC")
    cu = xr.where(
        (tas <= 1.4) | ((tas > 12.4) & (tas <= 15.9)),
        0,
        xr.where(
            ((tas > 1.4) & (tas <= 2.4)) | ((tas > 9.1) & (tas <= 12.4)),
            0.5,
            xr.where(
                (tas > 2.4) & (tas <= 9.1),
                1,
                xr.where((tas > 15.9) & (tas <= 17.9), -0.5, -1),
            ),
        ),
    )
    cu = cu.where(tas.notnull())

    if positive_only:
        daily = cu.resample(time="1D").sum()
        cu = daily.where(daily > 0)
    return cu.resample(time=freq).sum().assign_attrs(units="")


@declare_units(
    tasmin="[temperature]", tasmax="[temperature]", pr="[precipitation]", snd="[length]", wsgmax10m="[speed]"
)
def canadian_hardiness_zones(
    tasmin: xarray.DataArray,
    tasmax: xarray.DataArray,
    pr: xarray.DataArray,
    snd: xarray.DataArray,
    wsgmax10m: xarray.DataArray,
    freq: Literal["30YS", "30YS-JAN", "30YS-JUL"] | str = "30YS",
    # overlapping_periods: str = "10YS",
    # start_year: int | None = None
) -> xarray.DataArray:
    """
    Canadian hardiness zones.

    Parameters
    ----------
    tasmin : xarray.DataArray
        Minimum daily temperature.
    tasmax : xarray.DataArray
        Maximum daily temperature.
    pr : xarray.DataArray
        Precipitation.
    snd : xarray.DataArray
        Snow depth.
    wsgmax10m : xarray.DataArray
        Maximum wind gust.
    freq : {"30YS", "30YS-JAN", "30YS-JUL"} or str
        Resampling frequency for the climatology. Default is ``"30YS"`` (30-years).

    Returns
    -------
    xarray.DataArray
        Canadian hardiness zones.

    Notes
    -----
    This index is based on the Canadian hardiness zones, which are used to classify regions based on their climate
    suitability for growing plants. The index is calculated using a combination of temperature, precipitation,
    snow depth, and wind speed data. The formula is adapted from the Canadian hardiness zones index as described in
    :cite:t:`ouellet_hardiness_1967b` and :cite:t:`ouellet_hardiness_1967c`.

    For a more recent evaluation of this indicator, consult :cite:t:`mckenney_updated_2025`.

    References
    ----------
    :cite:cts:`ouellet_hardiness_1967b,ouellet_hardiness_1967c,mckenney_updated_2025`
    """
    if parse_offset(freq) in [(30, "Y", True, "JAN"), (30, "Y", True, "JUL")]:
        # FIXME: Should we support any period so long as annual?
        raise ValueError(f"Freq not allowed: {freq}. Must be `YS` or `YS-JAN` or `YS-JUL`")

    _tasmin = convert_units_to(tasmin, "degC")
    _tasmax = convert_units_to(tasmax, "degC")
    _pr = convert_units_to(pr, "mm")
    _snd = convert_units_to(snd, "mm")
    _wsgmax10m = convert_units_to(wsgmax10m, "km h-1")

    # Monthly mean of minimum temperatures of the coldest month
    x1 = statistics(_tasmin, statistic="mean", freq="MS").resample(time="YS").min().resample(time=freq).mean()

    # Length of the frost free period (FFP)
    x2 = (
        season(
            _tasmin,
            thresh="0.0 degC",
            window=5,
            condition=">",
            aspect="length",
            freq="YS",
            mid_date=None,
        )
        .resample(time=freq)
        .mean()
    )

    # Precipitation in the period from June to November in Northern Hemisphere or December to May in Southern Hemisphere, inclusive
    if freq in ["YS", "YS-JAN"]:
        months = (6, 7, 8, 9, 10, 11)
    else:
        months = (12, 1, 2, 3, 4, 5)
    _pr_constrained = select_time(_pr, month=months).resample(time="YS").sum().resample(time=freq).mean()
    # Empirical adjustment for millimeters of precipitation
    x3 = _pr_constrained / (_pr_constrained + 25.4)

    # Monthly mean of maximum temperatures of the warmest month
    x4 = statistics(_tasmax, statistic="mean", freq="MS").resample(time="YS").max().resample(time=freq).mean()

    # Winter factor
    x5 = (0 - x1) * select_time(_pr, month=months[0]).resample(time="YS").sum().resample(time=freq).mean()

    # Mean maximum snow depth
    snd_above_0 = _snd.resample(time="YS").max().resample(time=freq).mean()
    x6 = snd_above_0 / (snd_above_0 + 25.4)

    # Maximum wind gust in experienced in a 30-year period
    x7 = _wsgmax10m.resample(time=freq).max()

    canadian_hardiness_index = (
        -67.62
        + (1.734 * x1)
        + (0.1868 * x2)
        + (69.77 * x3)
        + (1.256 * x4)
        + (0.006119 * x5)
        + (22.37 * x6)
        - (0.01832 * x7)
    )
    canadian_hardiness_index = canadian_hardiness_index.assign_attrs(units="")
    zones = get_zones(
        canadian_hardiness_index,
        zone_min="0",
        zone_max="100",
        zone_step="5",
        exclude_boundary_zones=False,
        close_last_zone_right_boundary=False,
    ).clip(min=0)

    flag_vals = ", ".join([str(n) for n in range(20)])
    flag_means = ", ".join([f"{n // 2}{'a' if n % 2 == 0 else 'b'}" for n in range(20)])
    zones = zones.assign_attrs(flag_values=flag_vals, flag_meanings=flag_means)

    return zones


@declare_units(tas="[precipitation]")
def precipitation_concentration_index(pr: xr.DataArray, freq: Freq = "YS", subfreq: Freq = "MS") -> xr.DataArray:
    r"""
    Precipitation Concentration Index.

    A measure of the unevenness of precipitation distribution within a period.
    Computed as the ratio of the sum of squared sub-period totals to the square of the
    sum of sub-period totals, multiplied by 100 :cite:p:`oliver_precipitation_1980`.

    Parameters
    ----------
    pr : xr.DataArray
        Precipitation flux or rate, with units convertible to a precipitation unit (e.g. ``"mm/day"``).
    freq : Freq
        Resampling frequency for the output (main period). Default: "YS".
    subfreq : Freq
        Resampling frequency for computing sub-period totals. Default: "MS".

    Returns
    -------
    xr.DataArray, [%]
        Precipitation Concentration Index for each period defined by `freq`.

    Notes
    -----
    The precipitation concentration index (PCI) can be calculated as follows:

    .. math::

       PCI = \frac{\sum_{i=1}^{n} p_i^2}{\left(\sum_{i=1}^{n} p_i\right)^2} \times 100

    where :math:`p_i` is the precipitation total for sub-period :math:`i` and :math:`n` is the number
    of sub-periods per main period.

    A PCI of 8.3 (i.e. :math:`100/n`) indicates perfectly uniform precipitation. Higher values indicate
    increasing concentration. Values above ~20 indicate a highly irregular or seasonal distribution.

    References
    ----------
    :cite:cts:`oliver_precipitation_1980`
    """
    monthly = pr.resample(time=subfreq).sum()
    return (((monthly**2).resample(time=freq).sum() / (monthly.resample(time=freq).sum()) ** 2) * 100).assign_attrs(
        units="%"
    )
