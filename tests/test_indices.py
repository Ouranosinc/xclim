# Tests for `xclim` package.
#
# We want to test multiple things here:
#  - that data results are correct
#  - that metadata is correct and complete
#  - that missing data are handled appropriately
#  - that various calendar formats and supported
#  - that non-valid input frequencies or holes in the time series are detected
#
#
# For correctness, I think it would be useful to use a small dataset and run the original ICCLIM indicators on it,
# saving the results in a reference netcdf dataset. We could then compare the hailstorm output to this reference as
# a first line of defense.
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
import pytest
import scipy.stats
import xarray as xr

import xclim.compute as xcc
from xclim.compute import generic
from xclim.compute.converters import prsnd_to_prsn
from xclim.compute.stats import standardized_index, standardized_index_fit_params
from xclim.core.calendar import percentile_doy
from xclim.core.units import convert_units_to, units

K2C = 273.15


# TODO: Obey the line below:
# PLEASE MAINTAIN ALPHABETICAL ORDER
class TestColdSpellDurationIndex:
    def test_simple(self, tasmin_series, random):
        i = 3650
        A = 10.0
        tn = np.zeros(i) + A * np.sin(np.arange(i) / 365.0 * 2 * np.pi) + 0.1 * random.random(i)
        tn[10:20] -= 2
        tn = tasmin_series(tn)
        tn10 = percentile_doy(tn, per=10).sel(percentiles=10)

        out = xcc.cold_spell_duration_index(tn, tn10, freq="YS")
        assert out[0] == 10
        assert out.units == "d"


class TestDegreeDaysApproximations:
    def test_simple_above(self, tas_series, tasmin_series, tasmax_series):
        tmin = np.zeros(365) + 16
        tmin[:7] += [-3, -2, -1, 0, 1, 2, 3]
        tmean = np.zeros(365) + 18  # threshold
        tmax = np.zeros(365) + 20

        tas = tas_series(tmean + K2C)
        tasmin = tasmin_series(tmin + K2C)
        tasmax = tasmax_series(tmax + K2C)

        out = xcc.degree_days_above_approximation(tasmax, tasmin, tas, thresh="18 °C", freq="YS")

        np.testing.assert_array_equal(out[:1], 91.0)

    def test_simple_below(self, tas_series, tasmin_series, tasmax_series):
        tmin = np.zeros(365) + 15
        tmean = np.zeros(365) + 17  # threshold
        tmax = np.zeros(365) + 19
        tmax[:7] += [-3, -2, -1, 0, 1, 2, 3]

        tas = tas_series(tmean + K2C)
        tasmin = tasmin_series(tmin + K2C)
        tasmax = tasmax_series(tmax + K2C)

        out = xcc.degree_days_below_approximation(tasmax, tasmin, tas, thresh="17 °C", freq="YS")

        np.testing.assert_array_equal(out[:1], 89.75)

    @pytest.mark.parametrize("func", ["degree_days_above_approximation", "degree_days_below_approximation"])
    @pytest.mark.parametrize("celsius", ["tasmax", "tas"])
    def test_mixed_units(self, tas_series, tasmin_series, tasmax_series, func, celsius):
        tmin = np.zeros(365) + 15
        tmean = np.zeros(365) + 17
        tmax = np.zeros(365) + 19
        tmax[:7] += [-3, -2, -1, 0, 1, 2, 3]

        ref = {
            "tas": tas_series(tmean + K2C),
            "tasmin": tasmin_series(tmin + K2C),
            "tasmax": tasmax_series(tmax + K2C),
        }
        mixed = dict(ref)
        if celsius == "tasmax":
            mixed["tasmax"] = tasmax_series(tmax, units="degC")
        else:
            mixed["tas"] = tas_series(tmean, units="degC")
            mixed["tasmin"] = tasmin_series(tmin, units="degC")

        exp = getattr(xcc, func)(**ref, thresh="17 °C", freq="YS")
        out = getattr(xcc, func)(**mixed, thresh="17 °C", freq="YS")

        np.testing.assert_allclose(out, exp)


class TestAgroclimaticIndices:
    def test_corn_heat_units(self, tasmin_series, tasmax_series):
        tn = tasmin_series(np.array([-10, 5, 4, 3, 10]) + K2C)
        tx = tasmax_series(np.array([-5, 9, 10, 16, 20]) + K2C)

        out = xcc.corn_heat_units(tn, tx, thresh_tasmin="4.44 degC", thresh_tasmax="10 degC")
        np.testing.assert_allclose(out, [0, 0.504, 0, 8.478, 17.454])

    @pytest.mark.parametrize(
        "method, end_date, freq, deg_days, max_deg_days",
        [
            ("gladstones", "11-01", "YS", 1090.1, 1926.0),
            ("gladstones", "11-01", "MS", 152.6, 274.5),
            ("huglin", "11-01", "YS", 1112.8, 1926.0),
            ("huglin", "11-01", "MS", 152.5, 274.5),
            ("icclim", "10-01", "YS", 915.0, 1647.0),
            ("icclim", "10-01", "MS", 152.5, 274.5),
            ("interpolated", "11-01", "YS", 1102.1, 1926.0),
            ("interpolated", "11-01", "MS", 152.5, 274.5),
            ("jones", "11-01", "YS", 1214.65, 2127.05),
            ("jones", "11-01", "MS", None, None),  # Not implemented
        ],
    )
    def test_bedd(self, method, end_date, freq, deg_days, max_deg_days):
        time_data = xr.date_range(start="1992-01-01", end="1995-06-01", freq="D", calendar="standard")
        lat = xr.DataArray([35, 45, 48], dims=("lat",), name="lat", attrs={"units": "degrees_north"})

        tn = xr.DataArray(
            np.zeros((lat.size, time_data.size)) + 10 + K2C,
            dims=("lat", "time"),
            coords={"time": time_data, "lat": lat},
            attrs={"units": "K"},
        )
        tx = xr.DataArray(
            np.zeros((lat.size, time_data.size)) + 20 + K2C,
            dims=("lat", "time"),
            coords={"time": time_data, "lat": lat},
            attrs={"units": "K"},
        )
        tx_hot = xr.DataArray(
            np.zeros((lat.size, time_data.size)) + 50 + K2C,
            dims=("lat", "time"),
            coords={"time": time_data, "lat": lat},
            attrs={"units": "K"},
        )

        if method == "jones" and freq == "MS":
            with pytest.raises(NotImplementedError):
                xcc.biologically_effective_degree_days(
                    tasmin=tn,
                    tasmax=tx,
                    lat=lat,
                    method=method,
                    end_date=end_date,
                    freq=freq,
                )
        else:
            bedd = xcc.biologically_effective_degree_days(
                tasmin=tn,
                tasmax=tx,
                lat=lat,
                method=method,
                end_date=end_date,
                freq=freq,
            )
            bedd_hot = xcc.biologically_effective_degree_days(
                tasmin=tn,
                tasmax=tx_hot,
                lat=lat,
                method=method,
                end_date=end_date,
                freq=freq,
            )

            if freq == "YS":
                np.testing.assert_allclose(np.array([deg_days] * 3), bedd.isel(lat=1)[:3], atol=0.125)
                np.testing.assert_allclose(np.array([max_deg_days] * 3), bedd_hot.isel(lat=0)[:3], atol=0.1)
                if method == "icclim":
                    # Latitude has no influence on 'icclim' method
                    np.testing.assert_array_equal(bedd.isel(lat=0), bedd.isel(lat=-1))
                elif method in ["huglin", "interpolated"]:
                    # Leap year has no influence on 'huglin' or 'interpolated' method
                    np.testing.assert_array_equal(bedd.isel(lat=0)[0], bedd.isel(lat=0)[1])
                else:
                    # Higher latitudes have higher values
                    np.testing.assert_array_less(bedd.isel(lat=0), bedd.isel(lat=1))
                    np.testing.assert_array_less(bedd.isel(lat=1), bedd.isel(lat=2))

            elif freq == "MS":
                np.testing.assert_allclose(
                    np.array([deg_days] * 6 + ([deg_days] if method != "icclim" else [0])),
                    bedd.isel(lat=0)[3:10],
                    rtol=0.125,
                )
                np.testing.assert_allclose(
                    np.array([max_deg_days] * 6 + ([max_deg_days] if method != "icclim" else [0])),
                    bedd_hot.isel(lat=0)[3:10],
                    rtol=0.1,
                )
                if method == "icclim":
                    # Latitude has no influence on 'icclim' method
                    np.testing.assert_array_equal(bedd.isel(lat=0)[3:10], bedd.isel(lat=-1)[3:10])
                elif method in ["huglin", "interpolated"]:
                    # Leap year has no influence on 'huglin' or 'interpolated' method
                    np.testing.assert_array_equal(bedd.isel(lat=0)[3:10], bedd.isel(lat=0)[15:22])
                else:
                    # September has slightly higher values for lower latitudes
                    np.testing.assert_array_less(bedd[0][3:9], bedd[1][3:9])
                    np.testing.assert_array_less(bedd[1][9], bedd[0][9])
                    np.testing.assert_array_less(bedd[1][3:9], bedd[2][3:9])
                    np.testing.assert_array_less(bedd[2][9], bedd[1][9])

    def test_chill_portions(self, tas_series):
        tas = tas_series(np.linspace(0, 15, 120 * 24) + K2C, freq="h")
        out = xcc.chill_portions(tas)
        np.testing.assert_array_almost_equal(out, np.array([72.2441765]), decimal=7)

    def test_chill_units(self, tas_series):
        num_cu_0 = 10
        num_cu_1 = 20
        num_cu_05 = 15
        num_cu_min_05 = 10
        num_cu_min_1 = 5

        tas = tas_series(
            np.array(
                num_cu_0 * [1.1] + num_cu_05 * [2.0] + num_cu_1 * [5.6] + num_cu_min_05 * [16.0] + num_cu_min_1 * [20.0]
            )
            + K2C,
            freq="h",
        )
        out = xcc.chill_units(tas)
        assert out[0] == 0.5 * num_cu_05 + num_cu_1 - 0.5 * num_cu_min_05 - num_cu_min_1

        out = xcc.chill_units(tas, positive_only=True)
        # Only the last day contains negative chill units.
        assert out[0] == 0.5 * num_cu_05 + num_cu_1 - 0.5 * 3

    def test_cool_night_index(self, open_dataset):
        ds = open_dataset("cmip5/tas_Amon_CanESM2_rcp85_r1i1p1_200701-200712.nc")
        ds = ds.rename({"tas": "tasmin"})

        cni = xcc.cool_night_index(tasmin=ds.tasmin)  # find latitude implicitly
        tasmin = convert_units_to(ds.tasmin, "degC")

        cni_nh = cni.where(cni.lat >= 0, drop=True)
        cni_sh = cni.where(cni.lat < 0, drop=True)

        tn_nh = tasmin.where((tasmin.lat >= 0) & (tasmin.time.dt.month == 9), drop=True)
        tn_sh = tasmin.where((tasmin.lat < 0) & (tasmin.time.dt.month == 3), drop=True)

        np.testing.assert_array_equal(cni_nh, tn_nh)
        np.testing.assert_array_equal(cni_sh, tn_sh)

        # Treat all areas as Northern Hemisphere
        cni_all_nh = xcc.cool_night_index(tasmin=ds.tasmin, lat="north")
        tn_all_nh = tasmin.where(tasmin.time.dt.month == 9, drop=True)

        np.testing.assert_array_equal(cni_all_nh, tn_all_nh)

    @pytest.mark.parametrize(
        "lat_factor, values",
        [
            (60, [135.34, 918.79, 1498.31, 1221.80, 271.72]),
            (75, [55.35, 1058.55, 1895.97, 1472.18, 298.74]),
        ],
    )
    def test_lat_temperature_index(self, lat_factor, values, open_dataset):
        ds = open_dataset("cmip5/tas_Amon_CanESM2_rcp85_r1i1p1_200701-200712.nc")
        ds = ds.drop_isel(time=0)  # drop time=2006/12 for one year of data

        # find lat implicitly
        lti = xcc.latitude_temperature_index(tas=ds.tas, lat_factor=lat_factor)
        assert lti.where(abs(lti.lat) > lat_factor).sum() == 0

        lti = lti.where(abs(lti.lat) <= lat_factor, drop=True).where(lti.lon <= 35, drop=True)
        lti = lti.groupby_bins(lti.lon, 1).mean().groupby_bins(lti.lat, 5).mean()
        np.testing.assert_array_almost_equal(lti[0].squeeze(), np.array(values), 2)

    @pytest.mark.parametrize(
        "method, end_date, freq, values, cap_value",
        [
            ("interpolated", "10-01", "MS", 308.53, 1.0),
            ("interpolated", "10-01", "YS", 1707.15, np.nan),
            ("interpolated", "10-01", "YS", 1835.51, 1.0),
            ("huglin", "11-01", "MS", 283.88, np.nan),
            ("huglin", "11-01", "MS", 334.02, 1.0),
            ("huglin", "11-01", "YS", 2247.25, 1.0),
            ("jones", "10-01", "YS", 2299.30, np.nan),
            ("jones", "11-01", "YS", 2931.21, np.nan),
            ("jones", "10-01", "MS", None, np.nan),  # not implemented
        ],
    )
    def test_huglin_index(self, method, end_date, freq, values, cap_value, open_dataset):
        ds = open_dataset("cmip5/tas_Amon_CanESM2_rcp85_r1i1p1_200701-200712.nc")
        ds = ds.drop_isel(time=0)  # drop time=2006/12 for one year of data

        tasmax, tas = ds.tas + 15, ds.tas - 5
        # It would be much better if the index interpolated to daily from monthly data intelligently.
        tasmax, tas = (
            tasmax.resample(time="1D").interpolate("cubic"),
            tas.resample(time="1D").interpolate("cubic"),
        )
        tasmax.attrs["units"], tas.attrs["units"] = "K", "K"

        if method == "jones" and freq == "MS":
            with pytest.raises(NotImplementedError):
                xcc.huglin_index(
                    tasmax=tasmax, tas=tas, method=method, end_date=end_date, freq=freq, cap_value=cap_value
                )
        else:
            # find lat implicitly
            hi = xcc.huglin_index(
                tasmax=tasmax,
                tas=tas,
                method=method,
                end_date=end_date,
                freq=freq,
                cap_value=cap_value,
            )

            if freq == "MS":
                np.testing.assert_allclose(hi.isel(time=5).mean(), values, rtol=1e-2, atol=0)
            elif freq == "YS":
                if method == "jones":
                    pass
                np.testing.assert_allclose(np.mean(hi), values, rtol=1e-2, atol=0)

    def test_qian_weighted_mean_average(self, tas_series):
        mg = np.zeros(365)

        # False start
        mg[10:20] = [1, 2, 5, 6, 1, 2, 4, 5, 4, 1]
        mg[20:40] = np.ones(20)

        # Actual start
        mg[40:50] = np.arange(1, 11)

        mg = tas_series(mg + K2C)
        out = xcc.qian_weighted_mean_average(mg, dim="time")
        np.testing.assert_array_equal(out[7:12], [273.15, 273.2125, 273.525, 274.3375, 275.775])
        assert out[50].values < (10 + K2C)
        assert out[51].values > K2C
        assert out.attrs["units"] == "K"

    @pytest.mark.parametrize("method,expected", [("bootsma", 2267), ("qian", 2252.0)])
    def test_effective_growing_degree_days(self, tasmax_series, tasmin_series, method, expected):
        mg = np.zeros(547)

        # False start
        mg[192:202] = [1, 2, 5, 6, 1, 2, 4, 5, 4, 1]
        mg[202:222] = np.ones(20)
        mg[213] = 20  # An outlier day to test start date (Adds 15 deg days)

        # Actual start
        mg[222:242] = np.arange(1, 21)
        mg[242:382] = np.repeat(20, 140)
        mg[382:392] = np.array([20, 15, 12, 10, 7, 0, -1, 2, 1, -10])

        mx = tasmax_series(mg + K2C + 10)
        mn = tasmin_series(mg + K2C - 10)

        out = xcc.effective_growing_degree_days(tasmax=mx, tasmin=mn, method=method, freq="YS")

        np.testing.assert_array_equal(out, np.array([np.nan, expected]))


class TestStandardizedIndices:
    # gamma/APP reference results: Obtained with `monocongo/climate_indices` library
    # MS/fisk/ML reference results: Obtained with R package `SPEI`
    # Using the method `APP` in XClim matches the method from monocongo, hence the very low tolerance possible.
    # Repeated tests with lower tolerance means we want a more precise comparison, so we compare
    # the current version of XClim with the version where the test was implemented.
    # bottleneck was used when writing these tests, it needs enabling since xarray 2026.09
    # Additionally, xarray does not yet access "week" or "weekofyear"
    # with groupby in a pandas-compatible way for cftime objects.
    # See: https://github.com/pydata/xarray/discussions/6375
    @pytest.mark.slow
    @pytest.mark.parametrize(
        "freq, window, dist, method,  values, diff_tol",
        [
            ("MS", 1, "gamma", "APP", [1.31664, 1.45069, 1.94609, -3.09, 0.850681], 2e-2),
            ("MS", 12, "gamma", "APP", [0.598209, 1.55976, 1.69309, 0.9964, 0.7028], 2e-2),
            ("MS", 1, "gamma", "ML", [1.460105, 1.602951, 2.072521, -3.09, 0.891468], 0.04),
            ("MS", 12, "gamma", "ML", [0.59821, 1.5598, 1.6931, 0.9964, 0.7028], 0.04),
            ("MS", 1, "fisk", "ML", [1.41236, 1.51192, 1.93324, -2.74089, 0.932674], 2e-2),
            ("MS", 12, "fisk", "ML", [0.683273, 1.51189, 1.61597, 1.03875, 0.72531], 2e-2),
            ("D", 1, "gamma", "APP", [-0.18618353, 1.44582971, 0.95985043, 0.15779587, -0.37801587], 2e-2),
            ("D", 12, "gamma", "APP", [-0.24417774, -0.11404418, 0.64997039, 1.07670517, 0.6462852], 2e-2),
            ("D", 1, "gamma", "ML", [-0.083785, 1.457647, 0.993296, 0.271894, -0.449684], 2e-2),
            ("D", 1, "gamma2", "ML", [-0.153372, 1.43749, 0.960068, 0.174604, -0.36779], 2e-2),
            # Numbagg: [-0.158154, -0.04865 ,  0.672241,  1.083522,  0.661365]
            # Bottleneck: [-0.158854, -0.049165, 0.675863, >0.960247<, 0.660831]
            ("D", 12, "gamma", "ML", [-0.158154, -0.04865, 0.672241, 1.083522, 0.661365], 2e-2),
            ("D", 1, "fisk", "ML", [-0.194235, 1.308198, 0.530768, 0.22234, -0.502635], 2e-2),
            ("D", 12, "fisk", "ML", [-0.14151269, -0.01914608, 0.7080277, 1.01510279, 0.6954002], 2e-2),
            ("D", 1, "fisk", "APP", [-0.417288, 1.275686, 1.002566, 0.206854, -0.672117], 2e-2),
            ("D", 12, "fisk", "APP", [-0.220136, -0.065782, 0.783319, 1.134428, 0.782857], 2e-2),
            (None, 1, "gamma", "APP", [-0.18618353, 1.44582971, 0.95985043, 0.15779587, -0.37801587], 2e-2),
            (None, 12, "gamma", "APP", [-0.24417774, -0.11404418, 0.64997039, 1.07670517, 0.6462852], 2e-2),
            ("W", 1, "gamma", "APP", [0.64820146, 0.04991201, -1.62956493, 1.08898709, -0.01741762], 2e-2),
            ("W", 12, "gamma", "APP", [-1.08683311, -0.47230036, -0.7884111, 0.3341876, 0.06282969], 2e-2),
            ("W", 1, "gamma", "ML", [0.64676962, -0.06904886, -1.60493289, 1.07864037, -0.01415902], 2e-2),
            ("W", 12, "gamma", "ML", [-1.08627775, -0.46491398, -0.77806462, 0.31759127, 0.03794528], 2e-2),
            ("D", 1, "gamma", "PWM", [-0.13002, 1.346689, 0.965731, 0.245408, -0.427896], 2e-2),
            ("D", 12, "gamma", "PWM", [-0.209411, -0.086357, 0.636851, 1.022608, 0.634409], 2e-2),
            ("MS", 1, "gamma", "PWM", [1.364243, 1.478565, 1.915559, -3.055828, 0.905304], 2e-2),
            ("MS", 12, "gamma", "PWM", [0.577214, 1.522867, 1.634222, 0.967847, 0.689001], 2e-2),
            ("MS", 1, "genextreme", "ML", [1.916206, 1.756844, 2.412742, -3.042299, 0.813289], 0.04),
            ("MS", 1, "lognorm", "ML", [1.505441, 1.627014, 2.324989, -3.09, 0.879393], 0.15),
        ],
    )
    def test_standardized_precipitation_index(
        self, freq, window, dist, method, values, diff_tol, open_dataset, no_numbagg, no_bottleneck
    ):

        # change `dist` to a lmoments3 object if needed
        if method == "PWM":
            lmom = pytest.importorskip("lmoments3.distr")
            scipy2lmom = {"gamma": "gam"}
            dist = getattr(lmom, scipy2lmom[dist])

        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1)
        if freq == "D":
            # to compare with ``climate_indices``
            ds = ds.convert_calendar("366_day", missing=np.nan)
        elif freq == "W":
            # only standard calendar supported with freq="W"
            ds = ds.convert_calendar("standard", missing=np.nan, align_on="year", use_cftime=False)
        pr = ds.pr.sel(time=slice("1998", "2000"))
        pr_cal = ds.pr.sel(time=slice("1950", "1980"))

        fitkwargs = {}
        if method == "APP":
            fitkwargs["floc"] = 0

        # just a little shortcut notation so I don't have to add a new `fitkwargs` option above
        if dist == "gamma2":
            dist = "gamma"
            fitkwargs["floc"] = 0

        params = standardized_index_fit_params(
            pr_cal,
            freq=freq,
            window=window,
            dist=dist,
            method=method,
            fitkwargs=fitkwargs,
            zero_inflated=True,
        )

        spi = xcc.standardized_precipitation_index(pr, params=params)
        # Only a few moments before year 2000 are tested
        spi = spi.isel(time=slice(-11, -1, 2))
        # [Guttman, 1999]: The number of precipitation events (over a month/season or
        # other time period) is generally less than 100 in the US. This suggests that
        # bounds of ± 3.09 correspond to 0.999 and 0.001 probabilities. SPI indices outside
        # [-3.09, 3.09] might be non-statistically relevant. In `climate_indices` the SPI
        # index is clipped outside this region of value. In the values chosen above,
        # this doesn't play role, but let's clip it anyway to avoid future problems.
        # The last few values in time are tested
        spi = spi.clip(-3.09, 3.09)

        np.testing.assert_allclose(spi.values, values, rtol=0, atol=diff_tol)

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "freq, window, method,  values, diff_tol",
        [
            ("D", 1, "ML", [-0.153372, 1.43749, 0.960068, 0.174604, -0.36779], 2e-2),
        ],
    )
    def test_standardized_precipitation_index_default_option(
        self, freq, window, method, values, diff_tol, open_dataset, no_numbagg
    ):
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1)
        if freq == "D":
            # to compare with ``climate_indices``
            ds = ds.convert_calendar("366_day", missing=np.nan)
        elif freq == "W":
            # only standard calendar supported with freq="W"
            ds = ds.convert_calendar("standard", missing=np.nan, align_on="year", use_cftime=False)
        pr = ds.pr
        spi = xcc.standardized_precipitation_index(
            pr,
            freq=freq,
            window=window,
            method=method,
            cal_start="1950",
            cal_end="1980",
        ).sel(time=slice("1998", "2000"))
        # Only a few moments before year 2000 are tested
        spi = spi.isel(time=slice(-11, -1, 2))
        # [Guttman, 1999]: The number of precipitation events (over a month/season or
        # other time period) is generally less than 100 in the US. This suggests that
        # bounds of ± 3.09 correspond to 0.999 and 0.001 probabilities. SPI indices outside
        # [-3.09, 3.09] might be non-statistically relevant. In `climate_indices` the SPI
        # index is clipped outside this region of value. In the values chosen above,
        # this doesn't play role, but let's clip it anyway to avoid future problems.
        # The last few values in time are tested
        spi = spi.clip(-3.09, 3.09)

        np.testing.assert_allclose(spi.values, values, rtol=0, atol=diff_tol)

    @pytest.mark.slow
    @pytest.mark.parametrize("dist", ["gamma", "fisk", "lognorm", "genextreme"])
    def test_str_vs_rv_continuous(self, dist, open_dataset):
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1)
        window = 1
        method = "ML"
        freq = "MS"

        pr = ds.pr.sel(time=slice("1998", "2000"))
        pr_cal = ds.pr.sel(time=slice("1950", "1980"))
        fitkwargs = {}

        out = []
        for dist0 in [dist, getattr(scipy.stats, dist)]:
            params = standardized_index_fit_params(
                pr_cal,
                freq=freq,
                window=window,
                dist=dist0,
                method=method,
                fitkwargs=fitkwargs,
                zero_inflated=True,
            )
            spi = xcc.standardized_precipitation_index(pr, params=params)
            # Only a few moments before year 2000 are tested
            out.append(spi.isel(time=slice(-11, -1, 2)))
        assert (out[0] == out[1]).all

    # See SPI version
    @pytest.mark.slow
    @pytest.mark.parametrize(
        "freq, window, dist, method,  values, diff_tol",
        [
            ("MS", 1, "gamma", "APP", [1.3750, 1.5776, 1.6806, -3.09, 0.8681], 2e-2),
            ("MS", 12, "gamma", "APP", [0.6229, 1.6609, 1.8673, 1.0181, 0.6901], 2e-2),
            ("MS", 1, "gamma", "ML", [1.38, 1.58, 2.1, -3.09, 0.868], 1e-1),
            ("MS", 1, "gamma", "ML", [1.467832, 1.605313, 2.137688, -3.09, 0.878549], 5e-2),
            ("MS", 12, "gamma", "ML", [0.62417, 1.6479, 1.8005, 0.98574, 0.67063], 6e-2),
            ("MS", 12, "gamma", "ML", [0.651093, 1.614638, 1.83526, 1.014005, 0.69868], 5e-2),
            ("MS", 1, "fisk", "ML", [1.73, 1.51, 2.05, -3.09, 0.892], 3.5e-1),
            ("MS", 1, "fisk", "ML", [1.4167, 1.5117, 2.0562, -3.09, 0.9422], 2e-2),
            ("MS", 12, "fisk", "ML", [0.7041, 1.562985, 1.7041, 1.0388, 0.7165], 3e-2),
            ("MS", 12, "fisk", "ML", [0.7041, 1.562985, 1.7041, 1.0388, 0.71645], 2e-2),
            ("MS", 1, "genextreme", "ML", [1.916205, 1.756845, 3.09, -3.09, 0.813289], 0.04),
            ("MS", 1, "lognorm", "ML", [1.505439, 1.627014, 2.253865, -3.09, 0.879394], 0.04),
        ],
    )
    # Eventually, this should also be compared to monocongo
    # there are some issues where the data below can still have negative values
    # after the ``climate_indices`` 1000.0 offset, so it's a problem with ``climate_indices``
    # library. Address this in the future.
    def test_standardized_precipitation_evapotranspiration_index(
        self, freq, window, dist, method, values, diff_tol, open_dataset
    ):
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1).sel(time=slice("1950", "2000"))
        pr = ds.pr
        # generate water budget
        with xr.set_options(keep_attrs=True):
            tasmax = ds.tasmax
            tas = tasmax - 2.5
            tasmin = tasmax - 5
            wb = xcc.water_budget(pr, None, tasmin, tasmax, tas)
        if method == "APP":
            offset = convert_units_to("1 mm/d", wb, context="hydro")
            fitkwargs = {"floc": -offset}
        else:
            fitkwargs = {}
        params = standardized_index_fit_params(
            wb.sel(time=slice("1950", "1980")),
            freq=freq,
            window=window,
            dist=dist,
            method=method,
            fitkwargs=fitkwargs,
            zero_inflated=False,
        )
        spei = xcc.standardized_precipitation_evapotranspiration_index(
            wb.sel(time=slice("1998", "2000")), params=params
        )

        # Only a few moments before year 2000 are tested
        spei = spei.isel(time=slice(-11, -1, 2))

        # Same justification for clipping as in SPI tests
        spei = spei.clip(-3.09, 3.09)

        np.testing.assert_allclose(spei.values, values, rtol=0, atol=diff_tol)

    @pytest.mark.slow
    def test_standardized_precipitation_evapotranspiration_index_default_option(self, open_dataset):
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1).sel(time=slice("1950", "2000"))
        with xr.set_options(keep_attrs=True):
            tasmax = ds.tasmax
            tas = tasmax - 2.5
            tasmin = tasmax - 5
            wb = xcc.water_budget(ds.pr, None, tasmin, tasmax, tas)

        spei = xcc.standardized_precipitation_evapotranspiration_index(
            wb,
            freq="MS",
            window=1,
            cal_start="1950",
            cal_end="1980",
        ).sel(time=slice("1998", "2000"))
        assert spei.attrs["scipy_dist"] == "fisk"

        spei = spei.isel(time=slice(-11, -1, 2)).clip(-3.09, 3.09)
        np.testing.assert_allclose(spei.values, [1.4167, 1.5117, 2.0562, -3.09, 0.9422], rtol=0, atol=2e-2)

    def test_spei_default_avoids_gamma_loc_collapse(self):
        # Regression test for GH #2499: 3-parameter gamma ML collapsed loc onto the sample minimum
        # for December 1983 and February 2004 (giving SPEI < -6), whereas default fisk stays regular.
        rng = np.random.default_rng(42)
        d = pd.date_range("1981-01-01", "2020-12-31", freq="D")
        doy = d.day_of_year.values
        wet = rng.random(len(d)) < 0.35 + 0.15 * np.cos(2 * np.pi * (doy - 15) / 365)
        pr = np.where(wet, rng.gamma(0.8, 6.0, len(d)), 0.0)
        pet = np.clip(2.5 + 2.0 * np.sin(2 * np.pi * (doy - 100) / 365) + rng.normal(0, 0.6, len(d)), 0, None)
        m = pd.DataFrame({"pr": pr, "pet": pet}, index=d).resample("MS").sum()
        wb = xr.DataArray((m.pr - m.pet).values, coords={"time": m.index}, dims="time", attrs={"units": "mm/month"})

        spei_default = xcc.standardized_precipitation_evapotranspiration_index(wb, freq=None, window=3)
        spei_fisk = xcc.standardized_precipitation_evapotranspiration_index(wb, freq=None, window=3, dist="fisk")

        assert spei_default.attrs["scipy_dist"] == "fisk"
        np.testing.assert_allclose(spei_default.values, spei_fisk.values, equal_nan=True)
        np.testing.assert_allclose(
            spei_default.sel(time=["1983-12-01", "2004-02-01"]).values,
            [-1.7786, -1.8418],
            atol=1e-2,
        )

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "freq, window, dist, method,  values, diff_tol",
        [
            # reference results: Obtained with R package `standaRdized`
            ("D", 1, "genextreme", "ML", [0.5331, 0.5338, 0.5098, 0.4656, 0.4937], 9e-2),
            ("D", 12, "genextreme", "ML", [0.4414, 0.4695, 0.4861, 0.4838, 0.4877], 9e-2),
            # reference results : xclim version where the test was implemented
            ("D", 1, "genextreme", "ML", [0.6105, 0.6167, 0.5957, 0.5520, 0.5794], 2e-2),
            ("D", 1, "fisk", "ML", [0.3514, 0.3741, 0.1349, 0.4332, 0.1724], 2e-2),
            ("D", 1, "fisk", "APP", [0.3321, 0.3477, 0.3536, 0.3468, 0.3723], 2e-2),
            ("D", 12, "genextreme", "ML", [0.5131, 0.5442, 0.5645, 0.5660, 0.5720], 2e-2),
            # Numbagg: array([0.209653, 0.040342, 0.325969, 0.049798, 0.283785])
            # Bottleneck: array([0.2096, >0.2728<, 0.3259, >0.3466<, 0.2836])
            ("D", 12, "fisk", "ML", [0.209653, 0.040342, 0.325969, 0.049798, 0.283785], 2e-2),
            ("D", 12, "fisk", "APP", [0.2667, 0.2893, 0.3088, 0.3233, 0.3385], 2e-2),
            ("MS", 1, "genextreme", "ML", [0.7315, -1.4919, -0.5405, 0.9965, -0.7449], 2e-2),
            pytest.param(
                "MS",
                1,
                "fisk",
                "ML",
                [0.533154, -1.5777, -0.436331, 0.29581, -0.814988],
                2e-2,
                marks=[
                    pytest.mark.xfail(
                        reason="These values fail for unknown reason after an update, skipping.", strict=False
                    )
                ],
            ),
            ("MS", 1, "fisk", "APP", [0.4663, -1.9076, -0.5362, 0.8070, -0.8035], 2e-2),
            ("MS", 12, "genextreme", "ML", [-0.9795, -1.0398, -1.9019, -1.6970, -1.4761], 2e-2),
            ("MS", 12, "fisk", "ML", [-1.0776, -1.0827, -1.9333, -1.7764, -1.8391], 2e-2),
            ("MS", 12, "fisk", "APP", [-0.9607, -1.1265, -1.7004, -1.8747, -1.8132], 2e-2),
        ],
    )
    def test_standardized_streamflow_index(
        self, freq, window, dist, method, values, diff_tol, open_dataset, no_numbagg, no_bottleneck
    ):
        ds = open_dataset("Raven/q_sim.nc")
        q = ds.q_obs.rename("q")
        q_cal = ds.q_sim.rename("q").fillna(ds.q_sim.mean())
        if freq == "D":
            q = q.sel(time=slice("2008-01-01", "2008-01-30")).fillna(ds.q_obs.mean())
        else:
            q = q.sel(time=slice("2008-01-01", "2009-12-31")).fillna(ds.q_obs.mean())
        fitkwargs = {"floc": 0} if method == "APP" else {}
        params = standardized_index_fit_params(
            q_cal,
            freq=freq,
            window=window,
            dist=dist,
            method=method,
            fitkwargs=fitkwargs,
            zero_inflated=True,
        )
        ssi = xcc.standardized_streamflow_index(q, params=params)
        ssi = ssi.isel(time=slice(-11, -1, 2)).values.flatten()
        np.testing.assert_allclose(ssi, values, rtol=0, atol=diff_tol)

    # TODO: Find another package to test against
    # For now, we just take a snapshot of what xclim produces when this function
    # was added
    @pytest.mark.slow
    @pytest.mark.parametrize(
        "freq, window, dist, method,  values, diff_tol",
        [
            ("MS", 12, "gamma", "APP", [0.053303, 0.243638, 0.184645, 0.365087, 0.702955], 5e-2),
            ("MS", 12, "gamma", "ML", [0.054521, 0.244173, 0.185881, 0.360743, 0.695511], 0.04),
            ("D", 12, "gamma", "APP", [0.697812, 0.822368, 0.980493, 1.088905, 1.210871], 5e-2),
            ("D", 12, "gamma", "ML", [0.689838, 0.806486, 0.945229, 1.066726, 1.164071], 5e-2),
            ("MS", 12, "lognorm", "APP", [0.054521, 0.244173, 0.185881, 0.360743, 0.695511], 5e-2),
            ("MS", 12, "lognorm", "ML", [0.052334, 0.243673, 0.185901, 0.360868, 0.695515], 0.04),
            ("D", 12, "lognorm", "APP", [0.697812, 0.822368, 0.980493, 1.088905, 1.210871], 5e-2),
            ("D", 12, "lognorm", "ML", [0.698288, 0.822422, 0.983334, 1.094167, 1.212815], 5e-2),
            ("MS", 12, "genextreme", "ML", [-0.266746, -0.043151, -0.149119, -0.036864, 1.01006], 5e-2),
            ("D", 12, "genextreme", "ML", [0.466671, 0.69093, 1.126953, 3.09, 2.489967], 4e-2),
        ],
    )
    def test_standardized_groundwater_index(self, freq, window, dist, method, values, diff_tol, open_dataset):
        ds = open_dataset("Raven/gwl_obs.nc")
        gwl0 = ds.gwl

        gwl = gwl0.sel(time=slice("1989", "1991"))

        gwl_cal = gwl0
        fitkwargs = {}
        if method == "APP":
            fitkwargs["floc"] = 0

        params = standardized_index_fit_params(
            gwl_cal,
            freq=freq,
            window=window,
            dist=dist,
            method=method,
            fitkwargs=fitkwargs,
            zero_inflated=True,
        )
        sgi = xcc.standardized_groundwater_index(gwl, params=params)
        # Only a few moments before year 2000 are tested
        sgi = sgi.isel(time=slice(-11, -1, 2))

        sgi = sgi.clip(-3.09, 3.09)

        np.testing.assert_allclose(sgi.values, values, rtol=0, atol=diff_tol)

    @pytest.mark.parametrize(
        "indexer",
        [
            ({}),
            ({"month": [2, 3]}),
            ({"month": [2, 3], "drop": True}),
        ],
    )
    def test_standardized_index_modularity(self, tmp_path, indexer, open_dataset):
        freq, window, dist, method = "MS", 6, "gamma", "APP"
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1).sel(time=slice("1950", "2000"))
        pr = ds.pr

        # generate water budget
        with xr.set_options(keep_attrs=True):
            tasmax = ds.tasmax
            tas = tasmax - 2.5
            tasmin = tasmax - 5
            wb = xcc.water_budget(pr, None, tasmin, tasmax, tas)

        offset = convert_units_to("1 mm/d", wb, context="hydro")
        fitkwargs = {"floc": -offset}

        params = standardized_index_fit_params(
            wb.sel(time=slice("1950", "1980")),
            freq=freq,
            window=window,
            dist=dist,
            method=method,
            fitkwargs=fitkwargs,
            **indexer,
        )

        # Save the parameters to a file to test against that saving process may modify the netCDF file
        paramsfile = tmp_path / "params0.nc"
        params.to_netcdf(paramsfile, engine="h5netcdf")
        params.close()
        params = xr.open_dataset(paramsfile).__xarray_dataarray_variable__

        spei1 = xcc.standardized_precipitation_evapotranspiration_index(
            wb.sel(time=slice("1998", "2000")), params=params
        )

        spei2 = xcc.standardized_precipitation_evapotranspiration_index(
            wb,
            freq=freq,
            window=window,
            dist=dist,
            method=method,
            fitkwargs=fitkwargs,
            cal_start="1950",
            cal_end="1980",
            **indexer,
        ).sel(time=slice("1998", "2000"))

        # In the previous computation, the first {window-1} values are NaN because the rolling is performed
        # on the period [1998,2000]. Here, the computation is performed on the period [1950,2000],
        # *then* subsetted to [1998,2000], so it doesn't have NaNs for the first values
        nan_window = xr.date_range(spei1.time.values[0], periods=window - 1, freq=freq, use_cftime=True)
        spei2.loc[{"time": spei2.time.isin(nan_window)}] = (
            np.nan
        )  # select time based on the window is necessary when `drop=True`

        np.testing.assert_allclose(spei1.values, spei2.values, rtol=0, atol=1e-4)

    def test_zero_inflated(self, open_dataset):
        # This tests that the zero_inflated option makes a difference with zero inflated data
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1).sel(time=slice("1950", "1980"))
        pr = ds.pr

        # july 1st (doy=180) with 10 years with zero precipitation
        pr[{"time": slice(179, 365 * 11, 365)}] = 0
        spid = {}
        input_params = dict(
            freq=None,
            window=1,
            dist="gamma",
            method="ML",
            fitkwargs={},
            doy_bounds=(180, 180),
        )
        for zero_inflated in [False, True]:
            input_params["zero_inflated"] = zero_inflated
            params = standardized_index_fit_params(pr, **input_params)
            spid[zero_inflated] = standardized_index(pr, params=params, cal_start=None, cal_end=None, **input_params)
            # drop doys other than 180 that will be NaNs
            spid[zero_inflated] = spid[zero_inflated].where(spid[zero_inflated].notnull(), drop=True)
        np.testing.assert_equal(np.all(np.not_equal(spid[False].values, spid[True].values)), True)

    @pytest.mark.parametrize(
        "prob_zero_interpolation, plotting_position_zero",
        [
            ("center", "ecdf"),
            ("upper", "ecdf"),
            ("center", "weibull"),
            ("upper", "weibull"),
        ],
    )
    def test_prob_zero_interpolation(self, open_dataset, prob_zero_interpolation, plotting_position_zero):
        # This tests the theoretical values of the zero_inflated probability method options
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1).sel(time=slice("1950", "1960"))
        pr = ds.pr

        # july 1st (doy=180) with 10 years with zero precipitation
        # 11 years, 10 zeros -> prob_of_zero = 9/11
        pr[{"time": slice(179, 365 * 11, 365)}] = 0
        pr[{"time": 179}] = 1.0  # One non-zero value
        # pr[{"time": 179+365}] = 2.0  # Two non-zero values

        input_params = dict(
            freq=None,
            window=1,
            dist="gamma",
            method="ML",
            fitkwargs={},
            doy_bounds=(180, 180),
            zero_inflated=True,
        )

        # Get parameters
        params = standardized_index_fit_params(pr, **input_params)

        spi = standardized_index(
            pr,
            params=params,
            cal_start=None,
            cal_end=None,
            prob_zero_interpolation=prob_zero_interpolation,
            plotting_position_zero=plotting_position_zero,
            **input_params,
        )
        # Select a zero value
        spi_val = spi.isel(time=365 + 179).values

        # Calculate number_of_zeros and number_of_notnull directly for doy=180
        number_of_zeros = (pr.sel(time=pr.time.dt.dayofyear == 180).values == 0.0).sum()
        number_of_notnull = (~np.isnan(pr.sel(time=pr.time.dt.dayofyear == 180).values)).sum()

        # Compute expected probability based on prob_zero_interpolation and plotting_position_zero
        # plotting_position_zero determines alpha, beta: ecdf=(0,1), weibull=(0,0)
        # prob_zero_interpolation determines zero_factor: center=0.5, upper=1
        alpha, beta = {"ecdf": (0, 1), "weibull": (0, 0)}[plotting_position_zero]
        zero_factor = {"center": 0.5, "upper": 1}[prob_zero_interpolation]
        # Formula uses interpolation between rank_1 and rank_n
        prob_of_zero_rank_1 = (1 - alpha) / (number_of_notnull + 1 - alpha - beta)
        prob_of_zero_rank_n = (number_of_zeros - alpha) / (number_of_notnull + 1 - alpha - beta)
        expected_prob = (1 - zero_factor) * prob_of_zero_rank_1 + zero_factor * prob_of_zero_rank_n

        expected_val = scipy.stats.norm.ppf(expected_prob)
        # Account for clipping in standardized_index
        expected_val = np.clip(expected_val, -8.21, 8.21)
        np.testing.assert_allclose(spi_val, expected_val, atol=1e-4)

    def test_PWM_and_fitkwargs(self, open_dataset):
        ds = open_dataset("sdba/CanESM2_1950-2100.nc").isel(location=1).sel(time=slice("1950", "1980"))
        pr = ds.pr

        lmom = pytest.importorskip("lmoments3.distr")
        # for now, only one function used
        scipy2lmom = {"gamma": "gam"}
        dist = getattr(lmom, scipy2lmom["gamma"])
        fitkwargs = {"floc": 0}
        input_params = dict(
            freq=None,
            window=1,
            method="PWM",
            dist=dist,
            fitkwargs=fitkwargs,
        )
        # this should not cause a problem
        params_d0 = standardized_index_fit_params(pr, **input_params).isel(dayofyear=0)
        np.testing.assert_allclose(params_d0, np.array([5.63e-01, 0, 3.37e-05]), rtol=0, atol=2e-2)
        # this should cause a problem
        fitkwargs["fscale"] = 1
        input_params["fitkwargs"] = fitkwargs
        with pytest.raises(
            ValueError,
            match="Lmoments3 does not use `fitkwargs` arguments, except for `floc` with the Gamma distribution.",
        ):
            standardized_index_fit_params(pr, **input_params)


class TestDailyFreezeThawCycles:
    @pytest.mark.parametrize(
        "thresholds",
        [
            {},
            {"thresh_tasmax": "0 degC", "thresh_tasmin": "0 degC"},
        ],
    )
    def test_simple(self, tasmin_series, tasmax_series, thresholds):
        mn = np.zeros(365)
        mx = np.zeros(365)

        # 5 days in 1st month
        mn[10:20] -= 1
        mx[10:15] += 1

        # 1 day in 2nd month
        mn[40:44] += [1, 1, -1, -1]
        mx[40:44] += [1, -1, 1, -1]

        mn = tasmin_series(mn + K2C)
        mx = tasmax_series(mx + K2C)
        out = xcc.multiday_temperature_swing(mn, mx, **thresholds, statistic="sum", window=1, freq="ME")
        np.testing.assert_array_equal(out[:2], [5, 1])
        np.testing.assert_array_equal(out[2:], 0)


class TestDaysOverPrecipThresh:
    def test_simple(self, pr_series, per_doy):
        a = np.zeros(365)
        a[:8] = np.arange(8)
        pr = pr_series(a, start="1/1/2000")

        per = per_doy(np.zeros(366))
        per[5:] = 5

        out = xcc.days_over_precip_thresh(pr, per, thresh="2 kg/m**2/s")
        np.testing.assert_array_almost_equal(out[0], 4)

        out = xcc.fraction_over_precip_thresh(pr, per, thresh="2 kg/m**2/s")
        np.testing.assert_array_almost_equal(out[0], (3 + 4 + 6 + 7) / (3 + 4 + 5 + 6 + 7))

    def test_quantile(self, pr_series):
        a = np.zeros(365)
        a[:8] = np.arange(8)
        pr = pr_series(a, start="1/1/2000")

        # Create synthetic percentile
        pr0 = pr_series(np.ones(365) * 5, start="1/1/2000")
        per = pr0.quantile(0.5, dim="time", keep_attrs=True)
        per.attrs["units"] = "kg m-2 s-1"  # This won't be needed with xarray 0.13

        out = xcc.days_over_precip_thresh(pr, per, thresh="2 kg/m**2/s")
        np.testing.assert_array_almost_equal(out[0], 2)  # Only days 6 and 7 meet criteria.

    def test_nd(self, pr_ndseries):
        pr = pr_ndseries(np.ones((300, 2, 3)))
        pr0 = pr_ndseries(np.zeros((300, 2, 3)))
        per = pr0.quantile(0.5, dim="time", keep_attrs=True)
        per.attrs["units"] = "kg m-2 s-1"  # This won't be needed with xarray 0.13

        out = xcc.days_over_precip_thresh(pr, per, thresh="0.5 kg/m**2/s")
        np.testing.assert_array_almost_equal(out, 300)


class TestHolidayIndices:
    def test_xmas_days_simple(self, snd_series):
        # 5ish years of data, starting from 2000-07-01
        snd = snd_series(np.zeros(365 * 5), units="cm")

        # add snow on ground on December 25 for first 3 years
        snd.loc["2000-12-25"] = 2
        snd.loc["2001-12-25"] = 1.5  # not enough
        snd.loc["2002-12-25"] = 2
        snd.loc["2003-12-25"] = 0  # no snow
        snd.loc["2004-12-25"] = 6

        out = xcc.holiday_snow_days(snd)
        np.testing.assert_array_equal(out, [1, 0, 1, 0, 1, 0])

    def test_xmas_days_range(self, snd_series):
        # 5ish years of data, starting from 2000-07-01
        snd = snd_series(np.zeros(365 * 5), units="cm")

        # add snow on ground on December 25 for first 3 years
        snd.loc["2000-12-25"] = 2
        snd.loc["2001-12-25"] = 1.5  # not enough
        snd.loc["2002-12-24"] = 10  # a réveillon miracle
        snd.loc["2002-12-25"] = 2
        snd.loc["2003-12-25"] = 0  # no snow
        snd.loc["2004-12-25"] = 6

        out = xcc.holiday_snow_days(snd, date_start="12-24", date_end="12-25")
        np.testing.assert_array_equal(out, [1, 0, 2, 0, 1, 0])

    def test_perfect_xmas_days(self, snd_series, prsn_series):
        # 5ish years of data, starting from 2000-07-01
        a = np.zeros(365 * 5)
        snd = snd_series(a, units="mm")
        # prsnd is snowfall using snow density of 100 kg/m3
        prsnd = prsn_series(a.copy(), units="cm day-1")

        # add snow on ground on December 25
        snd.loc["2000-12-25"] = 20
        snd.loc["2001-12-25"] = 15  # not enough
        snd.loc["2001-12-26"] = 30  # too bad it's Boxing Day
        snd.loc["2002-12-25"] = 20
        snd.loc["2003-12-25"] = 0  # no snow
        snd.loc["2004-12-25"] = 60

        # add snowfall on December 25
        prsnd.loc["2000-12-25"] = 5
        prsnd.loc["2001-12-25"] = 2
        prsnd.loc["2001-12-26"] = 30  # too bad it's Boxing Day
        prsnd.loc["2002-12-25"] = 0.995  # not quite enough
        prsnd.loc["2003-12-25"] = 0  # no snow
        prsnd.loc["2004-12-25"] = 10

        prsn = prsnd_to_prsn(prsnd)
        prsn = convert_units_to(prsn, "kg m-2 s-1", context="hydro")

        out1 = xcc.holiday_snow_and_snowfall_days(snd, prsn)
        np.testing.assert_array_equal(out1, [1, 0, 0, 0, 1])

        out2 = xcc.holiday_snow_and_snowfall_days(snd, prsn, snd_thresh="15 mm", prsn_thresh="0.5 mm")
        np.testing.assert_array_equal(out2, [1, 1, 1, 0, 1])

        out3 = xcc.holiday_snow_and_snowfall_days(
            snd,
            prsn,
            snd_thresh="10 mm",
            prsn_thresh="0.5 mm",
            date_start="12-25",
            date_end="12-26",
        )
        np.testing.assert_array_equal(out3, [1, 2, 1, 0, 1])


class TestHotSpellMaxMagnitude:
    def test_simple(self, tasmax_series):
        a = np.zeros(365)
        a[15:20] += 30  # 5 days
        a[40:42] += 50  # too short -> 0
        a[86:96] += 30  # at the end and beginning
        da = tasmax_series(a + K2C)

        out = xcc.hot_spell_max_magnitude(da, thresh="25 C", freq="ME")
        np.testing.assert_array_equal(out, [25, 0, 30, 20, 0, 0, 0, 0, 0, 0, 0, 0])


class TestJetStreamIndices:
    # data needs to consist of at least 61 days for Lanczos filter (here: 66 days)
    time_coords = pd.date_range("2000-01-01", "2000-03-06", freq="D")
    # make fake ua data array of shape (66 days, 3 plevs, 3 lons, 3 lats) to mimic jet at 16.N
    zeros_arr = np.zeros(shape=(66, 3, 3, 1))
    ones_arr = np.ones(shape=(66, 3, 3, 1))
    fake_jet = np.concatenate([zeros_arr, ones_arr, zeros_arr], axis=3)  # axis 3 is lat
    da_ua = xr.DataArray(
        fake_jet,
        coords={
            "time": time_coords,
            "Z": [75000, 85000, 100000],
            "X": [120, 121, 122],
            "Y": [15, 16, 17],
        },
        dims=["time", "Z", "X", "Y"],
        attrs={
            "standard_name": "eastward_wind",
            "units": "m s-1",
        },
    )

    da_ua.Z.attrs = {"units": "Pa", "standard_name": "air_pressure"}
    da_ua.X.attrs = {"units": "degrees_east", "standard_name": "longitude"}
    da_ua.Y.attrs = {"units": "degrees_north", "standard_name": "latitude"}
    da_ua.T.attrs = {"standard_name": "time"}

    def test_jetstream_metric_woollings(self):
        da_ua = self.da_ua
        # Should raise ValueError as longitude is in 0-360 instead of -180.E-180.W
        with pytest.raises(ValueError):
            _ = xcc.jetstream_metric_woollings(da_ua)
        # redefine longitude coordinates to -180.E-180.W so function runs
        da_ua = da_ua.cf.assign_coords(
            {
                "X": (
                    "X",
                    (da_ua.cf["longitude"] - 180).data,
                    da_ua.cf["longitude"].attrs,
                )
            }
        )
        out = xcc.jetstream_metric_woollings(da_ua)
        np.testing.assert_equal(len(out), 2)
        jetlat, jetstr = out
        # should be 6 values that are not NaN because of 61 day moving window and 66 chosen
        np.testing.assert_equal(np.sum(~np.isnan(jetlat).data), 6)
        np.testing.assert_equal(np.sum(~np.isnan(jetstr).data), 6)
        np.testing.assert_equal(jetlat.max().data, 16.0)
        np.testing.assert_equal(
            jetstr.max().data, 0.999276877412766
        )  # manually checked (sum of lanzcos weights for 61-day window and 0.1 cutoff)
        assert jetlat.units == da_ua.cf["latitude"].units
        assert jetstr.units == da_ua.units


class TestLiquidPrecipitationRatio:
    def test_simple(self, pr_series, tas_series):
        pr = np.zeros(100)
        pr[10:20] = 1
        pr = pr_series(pr)

        tas = np.zeros(100)
        tas[:14] -= 20
        tas[14:] += 10
        tas = tas_series(tas + K2C)

        out = xcc.liquid_precip_ratio(pr, tas=tas, freq="ME")
        np.testing.assert_almost_equal(out[:1], [0.6])


class TestPrecipAccumulation:
    def test_simple(self, pr_series):
        pr = np.zeros(100)
        pr[5:10] = 1
        pr = pr_series(pr)

        out = xcc.precip_accumulation(pr, freq="ME")
        np.testing.assert_array_equal(out[0], 5 * 3600 * 24)

    def test_yearly(self):
        time_std = pd.date_range("2000-01-01", "2010-12-31", freq="D")
        da_std = xr.DataArray(time_std.year, coords=[time_std], dims="time", attrs={"units": "mm d-1"})
        out_std = xcc.precip_accumulation(da_std)
        target = [(365 + calendar.isleap(y)) * y for y in np.unique(da_std.time.dt.year)]
        np.testing.assert_allclose(out_std.values, target)

    def test_mixed_phases(self, pr_series, tas_series):
        pr = np.zeros(100)
        pr[5:20] = 1
        pr = pr_series(pr)

        tas = np.ones(100) * 280
        tas[5:10] = 270
        tas[10:15] = 268
        tas = tas_series(tas)

        out_snow = xcc.precip_accumulation(pr, tas=tas, phase="solid", freq="ME")
        out_snow_thresh = xcc.precip_accumulation(pr, tas=tas, phase="solid", thresh="269 K", freq="ME")
        out_rain = xcc.precip_accumulation(pr, tas=tas, phase="liquid", freq="ME")

        np.testing.assert_array_equal(out_snow[0], 10 * 3600 * 24)
        np.testing.assert_array_equal(out_snow_thresh[0], 5 * 3600 * 24)
        np.testing.assert_array_equal(out_rain[0], 5 * 3600 * 24)


class TestPrecipAverage:
    def test_simple(self, pr_series):
        pr = np.zeros(100)
        pr[5:10] = 1
        pr = pr_series(pr)

        out = xcc.precip_average(pr, freq="ME")
        np.testing.assert_array_equal(out[0], 5 * 3600 * 24 / 31)

    def test_yearly(self):
        time_std = pd.date_range("2000-01-01", "2010-12-31", freq="D")
        da_std = xr.DataArray(time_std.year, coords=[time_std], dims="time", attrs={"units": "mm d-1"})
        out_std = xcc.precip_average(da_std)
        target = [*np.unique(da_std.time.dt.year)]
        np.testing.assert_allclose(out_std.values, target)

    def test_mixed_phases(self, pr_series, tas_series):
        pr = np.zeros(100)
        pr[5:20] = 1
        pr = pr_series(pr)

        tas = np.ones(100) * 280
        tas[5:10] = 270
        tas[10:15] = 268
        tas = tas_series(tas)

        outsn = xcc.precip_average(pr, tas=tas, phase="solid", freq="ME")
        outsn2 = xcc.precip_average(pr, tas=tas, phase="solid", thresh="269 K", freq="ME")
        outrn = xcc.precip_average(pr, tas=tas, phase="liquid", freq="ME")

        np.testing.assert_array_equal(outsn[0], 10 * 3600 * 24 / 31)
        np.testing.assert_array_equal(outsn2[0], 5 * 3600 * 24 / 31)
        np.testing.assert_array_equal(outrn[0], 5 * 3600 * 24 / 31)


class TestRainOnFrozenGround:
    def test_simple(self, tas_series, pr_series):
        tas = np.zeros(30) - 1
        pr = np.zeros(30)

        tas[10] += 5
        pr[10] += 2

        tas = tas_series(tas + K2C)
        pr = pr_series(pr / 3600 / 24)

        out = xcc.rain_on_frozen_ground_days(pr, tas, freq="MS")
        assert out[0] == 1

    def test_small_rain(self, tas_series, pr_series):
        tas = np.zeros(30) - 1
        pr = np.zeros(30)

        tas[10] += 5
        pr[10] += 0.5

        tas = tas_series(tas + K2C)
        pr = pr_series(pr / 3600 / 24)

        out = xcc.rain_on_frozen_ground_days(pr, tas, freq="MS")
        assert out[0] == 0

    def test_consecutive_rain(self, tas_series, pr_series):
        tas = np.zeros(30) - 1
        pr = np.zeros(30)

        tas[10:16] += 5
        pr[10:16] += 5

        tas = tas_series(tas + K2C)
        pr = pr_series(pr)

        out = xcc.rain_on_frozen_ground_days(pr, tas, freq="MS")
        assert out[0] == 1


class TestSnowfallFrequency:
    @pytest.mark.parametrize("units", ["kg m-2 s-1", "mm/day"])
    def test_simple(self, prsn_series, units):
        a = np.zeros(365)
        a[:7] += [0.5, 1, 2, 3, 0, 4, 1.5]  # 4 days above 1 mm/day in the first month
        if units == "kg m-2 s-1":
            a /= 86400

        prsn = prsn_series(a, units=units)

        out = xcc.snowfall_frequency(prsn, thresh="1 mm/day", freq="MS")
        np.testing.assert_allclose(out[0], 4 / 31 * 100)
        assert out.units == "%"


class TestTGXN10p:
    def test_tg10p_simple(self, tas_series):
        i = 366
        tas = np.array(range(i))
        tas = tas_series(tas, start="1/1/2000")
        t10 = percentile_doy(tas, per=10).sel(percentiles=10)

        # create cold spell in june
        tas[175:180] = 1

        out = xcc.tg10p(tas, t10, freq="MS")
        assert out[0] == 0
        assert out[5] == 5

        with pytest.raises(AttributeError):
            out = xcc.tg10p(tas, tas, freq="MS")

    def test_tx10p_simple(self, tasmax_series):
        i = 366
        tas = np.array(range(i))
        tas = tasmax_series(tas, start="1/1/2000")
        t10 = percentile_doy(tas, per=10).sel(percentiles=10)

        # create cold spell in june
        tas[175:180] = 1

        out = xcc.tx10p(tas, t10, freq="MS")
        assert out[0] == 0
        assert out[5] == 5

    def test_tn10p_simple(self, tas_series):
        i = 366
        tas = np.array(range(i))
        tas = tas_series(tas, start="1/1/2000")
        t10 = percentile_doy(tas, per=10).sel(percentiles=10)

        # create cold spell in june
        tas[175:180] = 1

        out = xcc.tn10p(tas, t10, freq="MS")
        assert out[0] == 0
        assert out[5] == 5

    def test_doy_interpolation(self, open_dataset):
        # Just a smoke test
        with open_dataset("ERA5/daily_surface_cancities_1990-1993.nc") as ds:
            t10 = percentile_doy(ds.tasmin, per=10).sel(percentiles=10)
            xcc.tn10p(ds.tasmin, t10, freq="MS")


class TestTGXN90p:
    def test_tg90p_simple(self, tas_series):
        i = 366
        tas = np.array(range(i))
        tas = tas_series(tas, start="1/1/2000")
        t90 = percentile_doy(tas, per=10).sel(percentiles=10)

        # create cold spell in june
        tas[175:180] = 1

        out = xcc.tg90p(tas, t90, freq="MS")
        assert out[0] == 30
        assert out[1] == 29
        assert out[5] == 25

    def test_tx90p_simple(self, tasmax_series):
        i = 366
        tas = np.array(range(i))
        tas = tasmax_series(tas, start="1/1/2000")
        t90 = percentile_doy(tas, per=10).sel(percentiles=10)

        # create cold spell in june
        tas[175:180] = 1

        out = xcc.tx90p(tas, t90, freq="MS")
        assert out[0] == 30
        assert out[1] == 29
        assert out[5] == 25

    def test_tn90p_simple(self, tasmin_series):
        i = 366
        tas = np.array(range(i))
        tas = tasmin_series(tas, start="1/1/2000")
        t90 = percentile_doy(tas, per=10).sel(percentiles=10)

        # create cold spell in june
        tas[175:180] = 1

        out = xcc.tn90p(tas, t90, freq="MS")
        assert out[0] == 30
        assert out[1] == 29
        assert out[5] == 25


class TestFreezeThawCycles:
    def test_uniform_freeze_thaw_cycles(self, tasmin_series, tasmax_series):
        temp_values = np.zeros(365)
        tasmax, tasmin = (
            tasmax_series(temp_values + 5 + K2C),
            tasmin_series(temp_values - 5 + K2C),
        )
        ft = xcc.multiday_temperature_swing(
            tasmin,
            tasmax,
            thresh_tasmin="0 degC",
            thresh_tasmax="0 degC",
            statistic="sum",
            window=1,
            freq="YS",
        )

        np.testing.assert_array_equal([np.sum(ft)], [365])

    def test_static_freeze_thaw_cycles(self, tasmin_series, tasmax_series):
        max_values = np.add([22, 10, 35.2, 25.1, 18.9, 12, 16], K2C)
        min_values = np.add([17, 3.5, 22.7, 16, 12.4, 7, 12], K2C)
        tasmax = tasmax_series(max_values)
        tasmin = tasmin_series(min_values)
        tasmin -= 15
        ft = xcc.multiday_temperature_swing(
            tasmin,
            tasmax,
            thresh_tasmin="0 degC",
            thresh_tasmax="0 degC",
            statistic="sum",
            window=1,
            freq="YS",
        )

        np.testing.assert_array_equal([np.sum(ft)], [4])


class TestTemperatureSeasonality:
    def test_simple(self, tas_series):
        a = np.zeros(365)
        a = tas_series(a + K2C, start="1971-01-01")

        a[(a.time.dt.season == "DJF")] += -15
        a[(a.time.dt.season == "MAM")] += -5
        a[(a.time.dt.season == "JJA")] += 22
        a[(a.time.dt.season == "SON")] += 2

        out = xcc.temperature_seasonality(a)
        np.testing.assert_array_almost_equal(out, 4.940925)

        t_weekly = generic.statistics(a, statistic="mean", freq="7D")
        out = xcc.temperature_seasonality(t_weekly)
        np.testing.assert_array_almost_equal(out, 4.87321337)
        assert out.units == "%"

    def test_celsius(self, tas_series):
        a = np.zeros(365)
        a = tas_series(a, start="1971-01-01")
        a.attrs["units"] = "°C"
        a[(a.time.dt.season == "DJF")] += -15
        a[(a.time.dt.season == "MAM")] += -5
        a[(a.time.dt.season == "JJA")] += 22
        a[(a.time.dt.season == "SON")] += 2

        out = xcc.temperature_seasonality(a)
        np.testing.assert_array_almost_equal(out, 4.940925)


class TestPrecipSeasonality:
    def test_simple(self, pr_series):
        a = np.zeros(365)

        a = pr_series(a, start="1971-01-01")

        a[(a.time.dt.month == 12)] += 2 / 3600 / 24
        a[(a.time.dt.month == 8)] += 10 / 3600 / 24
        a[(a.time.dt.month == 1)] += 5 / 3600 / 24

        out = xcc.precip_seasonality(a)
        np.testing.assert_array_almost_equal(out, 206.29127187)

        p_weekly = xcc.precip_accumulation(a, freq="7D")
        p_weekly.attrs["units"] = "mm week-1"
        out = xcc.precip_seasonality(p_weekly)
        np.testing.assert_array_almost_equal(out, 197.25293501)

        p_month = xcc.precip_accumulation(a, freq="MS")
        p_month.attrs["units"] = "mm month-1"
        out = xcc.precip_seasonality(p_month)
        np.testing.assert_array_almost_equal(out, 208.71994117)


class TestPrecipWettestDriestQuarter:
    @staticmethod
    def get_data(pr_series):
        a = np.ones(731)
        a = pr_series(a, start="1971-01-01", units="mm/d")
        a[(a.time.dt.month == 9)] += 5
        a[(a.time.dt.month == 3)] += -1
        return a

    def test_exceptions(self, pr_series):
        a = self.get_data(pr_series)
        with pytest.raises(NotImplementedError):
            xcc.prcptot_wetdry_quarter(a, op="toto")

    def test_simple(self, pr_series):
        a = self.get_data(pr_series)

        out = xcc.prcptot_wetdry_quarter(a, op="wettest")
        np.testing.assert_array_almost_equal(out, [241, 241])

        out = xcc.prcptot_wetdry_quarter(a, op="driest")
        np.testing.assert_array_almost_equal(out, [60, 60])

    def test_weekly_monthly(self, pr_series):
        a = self.get_data(pr_series)

        p_weekly = xcc.precip_accumulation(a, freq="7D")
        p_weekly.attrs["units"] = "mm week-1"
        out = xcc.prcptot_wetdry_quarter(p_weekly, op="wettest")
        np.testing.assert_array_almost_equal(out, [241, 241])
        out = xcc.prcptot_wetdry_quarter(p_weekly, op="driest")
        np.testing.assert_array_almost_equal(out, [60, 60])

        # Can't use precip_accumulation cause "month" is not a constant unit
        p_month = a.resample(time="MS").mean(keep_attrs=True)
        out = xcc.prcptot_wetdry_quarter(p_month, op="wettest")
        np.testing.assert_array_almost_equal(out, [242, 242])
        out = xcc.prcptot_wetdry_quarter(p_month, op="driest")
        np.testing.assert_array_almost_equal(out, [58, 59])

    def test_convertunits_nondaily(self, pr_series):
        a = self.get_data(pr_series)
        p_month = a.resample(time="MS").mean(keep_attrs=True)
        p_month_m = p_month / 10
        p_month_m.attrs["units"] = "cm day-1"
        out = xcc.prcptot_wetdry_quarter(p_month_m, op="wettest")
        np.testing.assert_array_almost_equal(out, [24.2, 24.2])


class TestTempWetDryPrecipWarmColdQuarter:
    @staticmethod
    def get_data(tas_series, pr_series, random):
        times = pd.date_range("2000-01-01", "2001-12-31", name="time")
        annual_cycle = np.sin(2 * np.pi * (times.dayofyear.values / 365.25 - 0.28))
        base = 10 + 15 * annual_cycle.reshape(-1, 1)
        values = base + 3 * random.standard_normal((annual_cycle.size, 1)) + K2C
        tas = tas_series(values.squeeze(), start="2001-01-01").sel(time=slice("2001", "2002"))
        base = 15 * annual_cycle.reshape(-1, 1)
        values = base + 10 + 10 * random.standard_normal((annual_cycle.size, 1))
        values = values / 3600 / 24
        values[values < 0] = 0
        pr = pr_series(values.squeeze(), start="2001-01-01").sel(time=slice("2001", "2002"))
        return tas, pr

    @pytest.mark.parametrize(
        "freq,op,expected",
        [
            ("D", "wettest", [296.138132, 295.823782]),
            ("7D", "wettest", [296.138132, 295.823782]),
            ("MS", "wettest", [296.429311, 296.192342]),
            ("D", "driest", [271.8105, 269.993252]),
            ("7D", "driest", [271.8105, 269.993252]),
            ("MS", "driest", [271.655305, 269.736969]),
        ],
    )
    @pytest.mark.parametrize("use_dask", [True, False])
    def test_tg_wetdry(self, tas_series, pr_series, use_dask, freq, op, expected, random):
        tas, pr = self.get_data(tas_series, pr_series, random)
        pr = pr.resample(time=freq).mean(keep_attrs=True)

        tas = generic.statistics(tas, statistic="mean", freq=freq)

        if use_dask:
            if freq == "D":
                pytest.skip("Daily input freq and dask arrays not working")
            tas = tas.expand_dims(lat=[0, 1, 2, 3]).chunk({"lat": 1})
            pr = pr.expand_dims(lat=[0, 1, 2, 3]).chunk({"lat": 1})

        out = xcc.tg_mean_wetdry_quarter(tas=tas, pr=pr, freq="YS", op=op)
        if use_dask:
            out = out.isel(lat=0)
        np.testing.assert_array_almost_equal(out, expected)

    @pytest.mark.parametrize(
        "freq,op,expected",
        [
            ("D", "warmest", [2042.826039, 2131.651904]),
            ("7D", "warmest", [2042.826039, 2131.651904]),
            ("MS", "warmest", [2085.393869, 2193.985419]),
            ("D", "coldest", [246.965006, 229.86537]),
            ("7D", "coldest", [246.965006, 229.86537]),
            ("MS", "coldest", [245.550801, 233.847277]),
        ],
    )
    def test_pr_warmcold(self, tas_series, pr_series, freq, op, expected, random):
        tas, pr = self.get_data(tas_series, pr_series, random)
        pr = convert_units_to(pr.resample(time=freq).mean(keep_attrs=True), "mm/d", context="hydro")

        tas = generic.statistics(tas, statistic="mean", freq=freq)

        out = xcc.prcptot_warmcold_quarter(tas=tas, pr=pr, freq="YS", op=op)
        np.testing.assert_array_almost_equal(out, expected)


class TestTempWarmestColdestQuarter:
    @staticmethod
    def get_data(tas_series, units="K"):
        a = np.zeros(365 * 2)
        a = tas_series(a + (K2C if units == "K" else 0), start="1971-01-01", units=units)
        a[(a.time.dt.season == "JJA") & (a.time.dt.year == 1971)] += 22
        a[(a.time.dt.season == "SON") & (a.time.dt.year == 1972)] += 25
        return a

    def test_simple(self, tas_series):
        a = self.get_data(tas_series)
        a[(a.time.dt.season == "DJF") & (a.time.dt.year == 1971)] += -15
        a[(a.time.dt.season == "MAM") & (a.time.dt.year == 1972)] += -10

        out = xcc.tg_mean_warmcold_quarter(a, op="warmest")
        np.testing.assert_array_almost_equal(out, [294.66648352, 298.15])

        out = xcc.tg_mean_warmcold_quarter(a, op="coldest")
        np.testing.assert_array_almost_equal(out, [263.42472527, 263.25989011])

        t_weekly = generic.statistics(a, statistic="mean", freq="7D")
        out = xcc.tg_mean_warmcold_quarter(t_weekly, op="coldest")
        np.testing.assert_array_almost_equal(out, [263.42472527, 263.25989011])

        t_month = generic.statistics(a, statistic="mean", freq="MS")
        out = xcc.tg_mean_warmcold_quarter(t_month, op="coldest")
        np.testing.assert_array_almost_equal(out, [263.15, 263.15])

    def test_celsius(self, tas_series):
        a = self.get_data(tas_series, units="°C")

        a[(a.time.dt.month >= 1) & (a.time.dt.month <= 3) & (a.time.dt.year == 1971)] += -15
        a[(a.time.dt.season == "MAM") & (a.time.dt.year == 1972)] += -10

        out = xcc.tg_mean_warmcold_quarter(a, op="warmest")
        np.testing.assert_array_almost_equal(out, [21.51648352, 25])

        out = xcc.tg_mean_warmcold_quarter(a, op="coldest")
        np.testing.assert_array_almost_equal(out, [-14.835165, -9.89011])

    def test_exceptions(self, tas_series):
        a = self.get_data(tas_series)

        with pytest.raises(NotImplementedError):
            xcc.tg_mean_warmcold_quarter(a, op="toto")


class TestPrcptot:
    @staticmethod
    def get_data(pr_series):
        pr = pr_series(np.ones(731), start="1971-01-01", units="mm / d")
        pr[0:7] += 10
        pr[-7:] += 11
        return pr

    @pytest.mark.parametrize(
        "freq,expected",
        [
            ("D", [435.0, 443.0]),
            ("7D", [441.0, 485.0]),
            ("MS", [435.0, 443.0]),
        ],
    )
    def test_simple(self, pr_series, freq, expected):
        pr = self.get_data(pr_series)
        pr = pr.resample(time=freq).mean(keep_attrs=True)
        out = xcc.prcptot(pr=pr, freq="YS")
        np.testing.assert_array_almost_equal(out, expected)


class TestPrecipWettestDriestPeriod:
    @staticmethod
    def get_data(pr_series):
        pr = pr_series(np.ones(731), start="1971-01-01", units="mm / d")
        pr[0:7] += 10
        pr[-7:] += 11
        return pr

    @pytest.mark.parametrize(
        "freq,op,expected",
        [
            ("D", "wettest", [11.0, 12.0]),
            ("D", "driest", [1, 1]),
            ("7D", "wettest", [77, 84]),
            ("7D", "driest", [7, 7]),
            ("MS", "wettest", [101, 108]),
            ("MS", "driest", [28, 29]),
        ],
    )
    def test_simple(self, pr_series, freq, op, expected):
        pr = self.get_data(pr_series)
        pr = pr.resample(time=freq).mean(keep_attrs=True)
        out = xcc.prcptot_wetdry_period(pr=pr, op=op, freq="YS")
        np.testing.assert_array_almost_equal(out, expected)


class TestIsothermality:
    @pytest.mark.parametrize(
        "freq,expected",
        [
            ("D", [19.798229, 19.559826]),
            ("7D", [23.835284, 24.15181]),
            ("MS", [25.260527, 26.647243]),
        ],
    )
    def test_simple(self, tasmax_series, tasmin_series, freq, expected, random):
        times = pd.date_range("2000-01-01", "2001-12-31", name="time")
        annual_cycle = np.sin(2 * np.pi * (times.dayofyear.values / 365.25 - 0.28))
        base = 10 + 15 * annual_cycle.reshape(-1, 1)
        values = base + 3 * random.standard_normal((annual_cycle.size, 1)) + K2C
        tasmin = tasmin_series(values.squeeze(), start="2001-01-01").sel(time=slice("2001", "2002"))
        values = base + 10 + 3 * random.standard_normal((annual_cycle.size, 1)) + K2C
        tasmax = tasmax_series(values.squeeze(), start="2001-01-01").sel(time=slice("2001", "2002"))

        # weekly
        tmin = tasmin.resample(time=freq).mean(dim="time", keep_attrs=True)
        tmax = tasmax.resample(time=freq).mean(dim="time", keep_attrs=True)
        out = xcc.isothermality(tasmax=tmax, tasmin=tmin, freq="YS")
        np.testing.assert_array_almost_equal(out, expected)
        assert out.units == "%"


class TestWarmSpellDurationIndex:
    def test_simple(self, tasmax_series, random):
        i = 3650
        A = 10.0
        tx = np.zeros(i) + A * np.sin(np.arange(i) / 365.0 * 2 * np.pi) + 0.1 * random.random(i)
        tx[10:20] += 2
        tx = tasmax_series(tx)
        tx90 = percentile_doy(tx, per=90).sel(percentiles=90)

        out = xcc.warm_spell_duration_index(tx, tx90, freq="YS")
        assert out[0] == 10


class TestWindConversion:
    da_uas = xr.DataArray(
        np.array([[3.6, -3.6], [-1, 0]]),
        coords={"lon": [-72, -72], "lat": [55, 55]},
        dims=["lon", "lat"],
    )
    da_uas.attrs["units"] = "km/h"
    da_vas = xr.DataArray(
        np.array([[3.6, 3.6], [-1, -18]]),
        coords={"lon": [-72, -72], "lat": [55, 55]},
        dims=["lon", "lat"],
    )
    da_vas.attrs["units"] = "km/h"
    da_wind = xr.DataArray(
        np.array([[np.hypot(3.6, 3.6), np.hypot(3.6, 3.6)], [np.hypot(1, 1), 18]]),
        coords={"lon": [-72, -72], "lat": [55, 55]},
        dims=["lon", "lat"],
    )
    da_wind.attrs["units"] = "km/h"
    da_windfromdir = xr.DataArray(
        np.array([[225, 135], [0, 360]]),
        coords={"lon": [-72, -72], "lat": [55, 55]},
        dims=["lon", "lat"],
    )
    da_windfromdir.attrs["units"] = "degree"

    def test_uas_vas_to_sfcwind(self):
        sfcwind = xcc.uas_vas_to_sfcwind(self.da_uas, self.da_vas)

        assert (sfcwind.wind.values == sfcwind[0].values).all()
        assert np.all(np.around(sfcwind.wind.values, decimals=10) == np.around(self.da_wind.values / 3.6, decimals=10))
        assert np.all(
            np.around(sfcwind.wind_from_dir.values, decimals=10) == np.around(self.da_windfromdir.values, decimals=10)
        )

    def test_sfcwind_to_uas_vas(self):
        wind_components = xcc.sfcwind_to_uas_vas(self.da_wind, self.da_windfromdir)

        assert (wind_components.uas.values == wind_components[0].values).all()
        assert np.all(np.around(wind_components.uas.values, decimals=10) == np.array([[1, -1], [0, 0]]))
        assert np.all(
            np.around(wind_components.vas.values, decimals=10)
            == np.around(np.array([[1, 1], [-(np.hypot(1, 1)) / 3.6, -5]]), decimals=10)
        )


@pytest.mark.parametrize("method", ["bohren98", "tetens30", "sonntag90", "goffgratch46", "wmo08"])
@pytest.mark.parametrize("invalid_values,exp0", [("clip", 100), ("mask", np.nan), (None, 151)])
def test_relative_humidity_dewpoint(tas_series, hurs_series, method, invalid_values, exp0):
    np.testing.assert_allclose(
        xcc.relative_humidity(
            tas=tas_series(np.array([-20, -10, -1, 10, 20, 25, 30, 40, 60]) + K2C),
            tdps=tas_series(np.array([-15, -10, -2, 5, 10, 20, 29, 20, 30]) + K2C),
            method=method,
            invalid_values=invalid_values,
        ),
        # Expected values obtained by hand calculation
        hurs_series([exp0, 100, 93, 71, 52, 73, 94, 31, 20]),
        rtol=0.02,
        atol=1,
    )


def test_specific_humidity_from_dewpoint(tas_series, ps_series):
    """Specific humidity from dewpoint."""
    # Test taken from MetPy
    ps = ps_series([1013.25])
    ps.attrs["units"] = "mbar"

    tdps = tas_series([16.973])
    tdps.attrs["units"] = "degC"

    q = xcc.specific_humidity_from_dewpoint(tdps, ps)
    np.testing.assert_allclose(q, 0.012, 3)


@pytest.mark.parametrize(
    "method", ["tetens30", "sonntag90", "goffgratch46", "wmo08", "its90", "buck81", "aerk96", "ecmwf"]
)
@pytest.mark.parametrize(
    "ice_thresh,power,exp0",
    [(None, None, [51, 125, 286, 568]), ("0 degC", None, [38, 103, 260, 563]), ("-23 degC", 2, [38, 103, 268, 568])],
)
@pytest.mark.parametrize("temp_units", ["degC", "degK"])
def test_saturation_vapor_pressure(tas_series, method, ice_thresh, power, exp0, temp_units):
    tas = tas_series(np.array([-30, -20, -10, -1, 10, 20, 25, 30, 40, 60]) + K2C)
    tas = convert_units_to(tas, temp_units)

    # Expected values obtained with the Sonntag90 method
    e_sat_exp = exp0 + [1228, 2339, 3169, 4247, 7385, 19947]

    e_sat = xcc.saturation_vapor_pressure(
        tas=tas,
        method=method,
        ice_thresh=ice_thresh,
        interp_power=power,
    )
    # tetens is bad at very low temps
    if method == "tetens30":
        e_sat = e_sat[1:]
        e_sat_exp = e_sat_exp[1:]

    np.testing.assert_allclose(e_sat, e_sat_exp, atol=0.5, rtol=0.005)


def test_vapor_pressure(tas_series, ps_series):
    tas = tas_series(np.array([-1, 10, 20, 25, 30, 40, 60]) + K2C)
    ps = ps_series(np.array([101325] * 7))

    huss = xcc.specific_humidity_from_dewpoint(tdps=tas, ps=ps, method="buck81")

    vp = xcc.vapor_pressure(huss=huss, ps=ps)
    esat = xcc.saturation_vapor_pressure(tas=tas, method="buck81")

    np.testing.assert_allclose(vp, esat, rtol=1e-6)


@pytest.mark.parametrize("method", ["tetens30", "sonntag90", "goffgratch46", "wmo08", "its90"])
def test_vapor_pressure_deficit(tas_series, hurs_series, method):
    tas = tas_series(np.array([-1, 10, 20, 25, 30, 40, 60]) + K2C)
    hurs = hurs_series(np.array([0, 0.5, 0.8, 0.9, 0.95, 0.99, 1]))

    # Expected values obtained with the GoffGratch46 method
    svp_exp = [567, 1220, 2317, 3136, 4200, 7300, 19717]

    vpd = xcc.vapor_pressure_deficit(
        tas=tas,
        hurs=hurs,
        method=method,
    )
    np.testing.assert_allclose(vpd, svp_exp, atol=0.5, rtol=0.005)


@pytest.mark.parametrize("method", ["tetens30", "sonntag90", "goffgratch46", "wmo08"])
@pytest.mark.parametrize("invalid_values,exp0", [("clip", 100), ("mask", np.nan), (None, 188)])
def test_relative_humidity(tas_series, hurs_series, huss_series, ps_series, method, invalid_values, exp0):
    tas = tas_series(np.array([-10, -10, 10, 20, 35, 50, 75, 95]) + K2C)

    # Expected values obtained with the Sonntag90 method, rounded to the nearest half unit
    hurs_exp = hurs_series([exp0, 62.5, 66.0, 35.0, 14.5, 6.5, 2.0, 1.0])
    ps = ps_series([101325] * 8)
    huss = huss_series([0.003, 0.001] + [0.005] * 7)

    hurs = xcc.relative_humidity(
        tas=tas,
        huss=huss,
        ps=ps,
        method=method,
        invalid_values=invalid_values,
        ice_thresh="0 degC",
    )
    np.testing.assert_allclose(hurs, hurs_exp, atol=0.5, rtol=0.005)


@pytest.mark.parametrize("method", ["tetens30", "sonntag90", "goffgratch46", "wmo08"])
@pytest.mark.parametrize("invalid_values,exp0", [("clip", 1.4e-2), ("mask", np.nan), (None, 2.2e-2)])
def test_specific_humidity(tas_series, hurs_series, huss_series, ps_series, method, invalid_values, exp0):
    tas = tas_series(np.array([20, -10, 10, 20, 35, 50, 75, 95]) + K2C)
    hurs = hurs_series([150, 10, 90, 20, 80, 50, 70, 40, 30])
    ps = ps_series(1000 * np.array([100] * 4 + [101] * 4))
    # Expected values obtained with the Sonntag90 method
    huss_exp = huss_series([exp0, 1.6e-4, 6.9e-3, 3.0e-3, 2.9e-2, 4.1e-2, 2.1e-1, 5.7e-1])

    huss = xcc.specific_humidity(
        tas=tas,
        hurs=hurs,
        ps=ps,
        method=method,
        invalid_values=invalid_values,
        ice_thresh="0 degC",
    )
    np.testing.assert_allclose(huss, huss_exp, atol=1e-4, rtol=0.05)


@pytest.mark.parametrize("method", ["tetens30", "wmo08", "aerk96", "buck81"])
def test_dewpoint_from_specific_humidity(huss_series, ps_series, method, tas_series):
    huss = huss_series(np.linspace(0, 0.01, 8))
    ps = ps_series(1000 * np.array([100] * 4 + [101] * 4))

    # Expected values obtained with the WMO08 method
    tdps_exp = tas_series(np.array([np.nan, 260.3, 269.3, 274.8, 279.0, 282.3, 285.0, 287.3]))

    tdps = xcc.dewpoint_from_specific_humidity(
        huss=huss,
        ps=ps,
        method=method,
    )
    np.testing.assert_allclose(tdps, tdps_exp, atol=0.1, rtol=0.05)


def test_degree_days_exceedance_date(tas_series):
    tas = tas_series(np.ones(366) + K2C, start="2000-01-01")

    out = xcc.degree_days_exceedance_date(tas, thresh="0 degC", condition=">", sum_thresh="150 K days")
    assert out[0] == 151

    out = xcc.degree_days_exceedance_date(tas, thresh="2 degC", condition="<", sum_thresh="150 degC days")
    assert out[0] == 151

    out = xcc.degree_days_exceedance_date(
        tas, thresh="2 degC", condition="<", sum_thresh="150 K days", after_date="04-15"
    )
    assert out[0] == 256

    for attr in ["units", "is_dayofyear", "calendar"]:
        assert attr in out.attrs.keys()
    assert out.attrs["units"] == "1"

    assert out.attrs["is_dayofyear"] == 1


@pytest.mark.parametrize(
    "method,exp,kws",
    [
        ("binary", [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], {"thresh": "2 °C"}),
        ("brown", [1, 1, 1, 0.5, 0, 0, 0, 0, 0, 0], {"thresh": "2 °C"}),
        ("auer", [1, 1, 1, 0.89805, 0.593292, 0.289366, 0.116624, 0.055821, 0, 0], {"thresh": "2 °C"}),
        ("dai_annual", [0.82387, 0.55053, 0.23377, 0.07485, 0.02674, 0.01459, 0.01166, 0.01097, 0.01081, 0.01077], {}),
        ("dai_annual", [0.84246, 0.55791, 0.22817, 0.06274, 0.01265, 0.0, 0.0, 0.0, 0.0, 0.0], {"clip_temp": "5 °C"}),
        (
            "dai_annual",
            [0.78895, 0.65031, 0.46730, 0.28835, 0.15796, 0.08192, 0.04319, 0.02483, 0.01642, 0.01263],
            {"landmask": False},
        ),
        ("dai_seasonal", [0.71875, 0.421, 0.16181, 0.05264, 0.02091, 0.01276, 0.01073, 0.01023, 0.01011, 0.01008], {}),
    ],
)
def test_snowfall_approximation(pr_series, tasmax_series, method, exp, kws):
    pr = pr_series(np.ones(10))
    tasmax = tasmax_series(np.arange(10), units="°C")

    prsn = xcc.snowfall_approximation(pr, tas=tasmax, method=method, **kws)

    np.testing.assert_allclose(prsn, exp, atol=1e-5, rtol=1e-3)


def test_snowfall_approximation_dai_landmask(pr_series, tas_series):
    pr = pr_series(np.ones(10)).expand_dims(surface=["land", "ocean"])
    tas = tas_series(np.arange(10), units="°C").expand_dims(surface=["land", "ocean"])
    landmask = xr.DataArray([True, False], dims=("surface",), coords={"surface": tas.surface})

    prsn = xcc.snowfall_approximation(pr, tas=tas, method="dai_annual", landmask=landmask)
    np.testing.assert_allclose(
        prsn,
        np.array(
            [
                [0.82387, 0.55053, 0.23377, 0.07485, 0.02674, 0.01459, 0.01166, 0.01097, 0.01081, 0.01077],
                [0.78895, 0.65031, 0.46730, 0.28835, 0.15796, 0.08192, 0.04319, 0.02483, 0.01642, 0.01263],
            ]
        ),
        atol=1e-5,
        rtol=1e-3,
    )


@pytest.mark.parametrize(
    "method,exp,kws",
    [
        ("binary", [0, 0, 0, 0, 0, 0, 1, 1, 1, 1], {"thresh": "5 °C"}),
        ("dai_annual", [0.12941, 0.34293, 0.65902, 0.86974, 0.94718, 0.96909, 0.97481, 0.97627, 0.97664, 0.976732], {}),
        ("dai_annual", [0.11507, 0.34009, 0.67322, 0.89529, 0.97691, 1.0, 1.0, 1.0, 1.0, 1.0], {"clip_temp": "5 °C"}),
    ],
)
def test_rain_approximation(pr_series, tas_series, method, exp, kws):
    pr = pr_series(np.ones(10))
    tas = tas_series(np.arange(10), units="°C")

    prlp = xcc.rain_approximation(pr, tas=tas, method=method, **kws)

    np.testing.assert_allclose(prlp, exp, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize(
    "result_type",
    ["season_found", "start_cond1_fails", "start_cond2_fails", "end_cond_fails"],
)
@pytest.mark.parametrize(
    "method_dry_start",
    ["per_day", "total"],
)
def test_rain_season(pr_series, result_type, method_dry_start):
    pr = pr_series(np.arange(365) * np.nan, start="2000-01-01", units="mm/d")
    # input values in mm (amount): a correcting factor is used below
    pr[{"time": slice(0, 0 + 3)}] = 10  # to satisfy cond1_start
    pr[{"time": slice(3, 3 + 30)}] = 5  # to satisfy cond2_start
    pr[{"time": slice(99, 99 + 20)}] = 0  # to satisfy cond_end
    if result_type == "season_found":
        out_exp = [3, 100, 97]
    elif result_type == "start_cond1_fails":
        pr[{"time": 2}] = 0
        out_exp = [np.nan, np.nan, np.nan]
    elif result_type == "start_cond2_fails":
        pr[{"time": slice(10, 10 + 7)}] = 0
        out_exp = [np.nan, np.nan, np.nan]
    elif result_type == "end_cond_fails":
        pr[{"time": 99 + 20 - 1}] = 5
        out_exp = [3, np.nan, 363]
    else:
        raise ValueError(f"Unknown result_type: {result_type}")

    out = {}
    out["start"], out["end"], out["length"] = xcc.rain_season(
        pr,
        date_min_start="01-01",
        date_min_end="01-01",
        method_dry_start=method_dry_start,
    )
    out_arr = np.array([out[var].values for var in ["start", "end", "length"]]).flatten()
    np.testing.assert_array_equal(out_arr, out_exp)


def test_blowing_snow(snd_series, sfcWind_series):
    snd = snd_series([0, 0.1, 0.2, 0, 0, 0.1, 0.3, 0.5, 0.7, 0])
    w = sfcWind_series([9, 0, 0, 0, 0, 1, 1, 0, 5, 0])

    out = xcc.blowing_snow(snd, w, snd_thresh="50 cm", sfcWind_thresh="4 km/h")
    np.testing.assert_array_equal(out, [1])


def test_snd_storm_days(snd_series):
    snd = snd_series([0, 0.5, 0.2, 0.7, 0, 0.4])
    out = xcc.snd_storm_days(snd, thresh="30 cm")
    np.testing.assert_array_equal(out, [3])


def test_snw_storm_days(snw_series):
    snw = snw_series([0, 50, 0, 70, 0, 80])
    out = xcc.snw_storm_days(snw, thresh="60 kg m-2")
    np.testing.assert_array_equal(out, [2])


def test_humidex(tas_series):
    tas = tas_series([15, 25, 35, 40])
    tas.attrs["units"] = "C"

    dtps = tas_series([10, 15, 25, 25])
    dtps.attrs["units"] = "C"

    # expected values from https://en.wikipedia.org/wiki/Humidex
    expected = np.array([16, 29, 47, 52]) * units.degC

    # Celsius
    hc = xcc.humidex(tas, dtps)
    np.testing.assert_array_almost_equal(hc, expected, 0)

    # Kelvin
    hk = xcc.humidex(convert_units_to(tas, "K"), dtps)
    np.testing.assert_array_almost_equal(hk, expected.to("K"), 0)

    # Fahrenheit
    hf = xcc.humidex(convert_units_to(tas, "fahrenheit"), dtps)
    np.testing.assert_array_almost_equal(hf, expected.to("fahrenheit"), 0)

    # With relative humidity
    hurs = xcc.relative_humidity(tas, dtps, method="bohren98")
    hr = xcc.humidex(tas, hurs=hurs)
    np.testing.assert_array_almost_equal(hr, expected, 0)

    # With relative humidity and Kelvin
    hk = xcc.humidex(convert_units_to(tas, "K"), hurs=hurs)
    np.testing.assert_array_almost_equal(hk, expected.to("K"), 0)


def test_heat_index(tas_series, hurs_series):
    tas = tas_series([15, 20, 25, 25, 30, 30, 35, 35, 40, 40, 45, 45])
    tas.attrs["units"] = "C"

    hurs = hurs_series([5, 5, 0, 25, 25, 50, 25, 50, 25, 50, 25, 50, 25, 50])

    expected = np.array([np.nan, np.nan, 24, 25, 28, 31, 34, 41, 41, 55, 50, 73]) * units.degC

    # Celsius
    hc = xcc.heat_index(tas, hurs)
    np.testing.assert_array_almost_equal(hc, expected, 0)

    # Kelvin
    hk = xcc.heat_index(convert_units_to(tas, "K"), hurs)
    np.testing.assert_array_almost_equal(hk, expected.to("K"), 0)

    # Fahrenheit
    hf = xcc.heat_index(convert_units_to(tas, "fahrenheit"), hurs)
    np.testing.assert_array_almost_equal(hf, expected.to("fahrenheit"), 0)


def test_heat_index_nws(tas_series, hurs_series):
    # Values from the NWS procedure (simple formula below 80 degF, regression with adjustments above)
    # Cases: simple formula (saturated and moderate), low-RH adjustment, high-RH adjustment, regression only
    tas = tas_series(np.array([69.8, 75.2, 100.0, 85.0, 96.0]), units="degF")
    hurs = hurs_series(np.array([100, 50, 10, 90, 65]))

    expected = np.array([71.18, 74.77, 94.12, 101.78, 121.03])

    hf = xcc.heat_index(tas, hurs)
    np.testing.assert_allclose(hf, expected, atol=0.01)


@pytest.mark.parametrize("op,exp", [("max", 11), ("sum", 21), ("count", 3), ("mean", 7)])
def test_freezethaw_spell(tasmin_series, tasmax_series, op, exp):
    tmin = np.ones(365)
    tmax = np.ones(365)

    tmin[3:5] = -1
    tmin[10:15] = -1
    tmin[20:31] = -1
    tmin[50:55] = -1

    tasmax = tasmax_series(tmax + K2C)
    tasmin = tasmin_series(tmin + K2C)

    out = xcc.multiday_temperature_swing(tasmin=tasmin, tasmax=tasmax, freq="YS-JUL", window=3, statistic=op)
    np.testing.assert_array_equal(out, exp)


def test_wind_chill(tas_series, sfcWind_series):
    tas = tas_series(np.array([-1, -10, -20, 10, -15]) + K2C)
    sfcWind = sfcWind_series([10, 60, 20, 6, 2])

    out = xcc.wind_chill_index(tas=tas, sfcWind=sfcWind)
    # Expected values taken from the online calculator of the ECCC.
    # The calculator was altered to remove the rounding of the output.
    np.testing.assert_allclose(
        out,
        [-4.509267062481955, -22.619869069856854, -30.478945408950928, np.nan, -16.443],
    )

    out = xcc.wind_chill_index(tas=tas, sfcWind=sfcWind, method="US")
    assert out[-1].isnull()


class TestClausiusClapeyronScaledPrecip:
    def test_simple(self):
        pr_baseline = xr.DataArray(
            np.arange(4).reshape(1, 2, 2),
            dims=["time", "lat", "lon"],
            coords={"time": [1], "lat": [-45, 45], "lon": [30, 60]},
            attrs={"units": "mm/day"},
        )
        tas_baseline = xr.DataArray(
            np.arange(4).reshape(1, 2, 2),
            dims=["time", "lat", "lon"],
            coords={"time": [1], "lat": [-45, 45], "lon": [30, 60]},
            attrs={"units": "degC"},
        )
        tas_future = xr.DataArray(
            np.arange(40).reshape(10, 2, 2),
            dims=["time_fut", "lat", "lon"],
            coords={"time_fut": np.arange(10), "lat": [-45, 45], "lon": [30, 60]},
            attrs={"units": "degC"},
        )
        delta_tas = tas_future - tas_baseline
        delta_tas.attrs["units"] = "delta_degC"
        out = xcc.clausius_clapeyron_scaled_precipitation(delta_tas, pr_baseline)

        np.testing.assert_allclose(
            out.isel(time=0),
            [
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [
                        1.0,
                        1.31079601,
                        1.71818618,
                        2.25219159,
                        2.95216375,
                        3.86968446,
                        5.07236695,
                        6.64883836,
                        8.7152708,
                        11.42394219,
                    ],
                ],
                [
                    [
                        2.0,
                        2.62159202,
                        3.43637236,
                        4.50438318,
                        5.9043275,
                        7.73936892,
                        10.14473391,
                        13.29767673,
                        17.4305416,
                        22.84788438,
                    ],
                    [
                        3.0,
                        3.93238803,
                        5.15455854,
                        6.75657477,
                        8.85649125,
                        11.60905339,
                        15.21710086,
                        19.94651509,
                        26.1458124,
                        34.27182657,
                    ],
                ],
            ],
        )

    def test_workflow(self, tas_series, pr_series, random):
        """Test typical workflow."""
        n = int(365.25 * 10)
        tref = tas_series(random.random(n), start="1961-01-01")
        tfut = tas_series(random.random(n) + 2, start="2051-01-01")
        pr = pr_series(random.random(n) * 10, start="1961-01-01")

        # Compute climatologies
        with xr.set_options(keep_attrs=True):
            tref_m = tref.mean(dim="time")
            tfut_m = tfut.mean(dim="time")
            pr_m = pr.mean(dim="time")

        delta_tas = tfut_m - tref_m
        delta_tas.attrs["units"] = "delta_degC"
        pr_m_cc = xcc.clausius_clapeyron_scaled_precipitation(delta_tas, pr_m)
        np.testing.assert_array_almost_equal(pr_m_cc, pr_m * 1.07**2, 1)

        # Compute monthly climatologies
        with xr.set_options(keep_attrs=True):
            tref_mm = tref.groupby("time.month").mean()
            tfut_mm = tfut.groupby("time.month").mean()
            pr_mm = pr.groupby("time.month").mean()

        delta_tas_m = tfut_mm - tref_mm
        delta_tas_m.attrs["units"] = "delta_degC"

        pr_mm_cc = xcc.clausius_clapeyron_scaled_precipitation(delta_tas_m, pr_mm)
        np.testing.assert_array_almost_equal(pr_mm_cc, pr_mm * 1.07**2, 1)


class TestPotentialEvapotranspiration:
    def test_baier_robertson(self, tasmin_series, tasmax_series, lat_series):
        lat = lat_series([45])
        tn = tasmin_series(np.array([0, 5, 10]) + 273.15).expand_dims(lat=lat)
        tx = tasmax_series(np.array([10, 15, 20]) + 273.15).expand_dims(lat=lat)

        out = xcc.potential_evapotranspiration(tn, tx, lat=lat, method="BR65")
        np.testing.assert_allclose(out.isel(lat=0, time=2), [3.861079 / 86400], rtol=1e-2)

    def test_hargreaves(self, tasmin_series, tasmax_series, tas_series, lat_series):
        lat = lat_series([45])
        tn = tasmin_series(np.array([0, 5, 10]) + 273.15).expand_dims(lat=lat)
        tx = tasmax_series(np.array([10, 15, 20]) + 273.15).expand_dims(lat=lat)
        tm = tas_series(np.array([5, 10, 15]) + 273.15).expand_dims(lat=lat)

        out = xcc.potential_evapotranspiration(tn, tx, tm, lat=lat, method="HG85")
        np.testing.assert_allclose(out.isel(lat=0, time=2), [4.030339 / 86400], rtol=1e-2)

    def test_droogersallen02(self, tasmin_series, tasmax_series, tas_series, pr_series, lat_series):
        lat = lat_series([45])
        tn = tasmin_series(np.array([0, 5, 10]), start="1990-01-01", freq="MS", units="degC").expand_dims(lat=lat)
        tx = tasmax_series(np.array([10, 15, 20]), start="1990-01-01", freq="MS", units="degC").expand_dims(lat=lat)
        tg = tas_series(np.array([5, 10, 15]), start="1990-01-01", freq="MS", units="degC").expand_dims(lat=lat)
        pr = pr_series(np.array([30, 0, 60]), start="1990-01-01", freq="MS", units="mm/month").expand_dims(lat=lat)

        out = xcc.potential_evapotranspiration(tasmin=tn, tasmax=tx, tas=tg, pr=pr, lat=lat, method="DA02")
        np.testing.assert_allclose(out.isel(lat=0, time=2), [2.32659206 / 86400], rtol=1e-2)

    def test_thornthwaite(self, tas_series, lat_series):
        lat = lat_series([45])
        tm = (
            tas_series(np.ones(12), start="1990-01-01", freq="MS", units="degC")
            .expand_dims(lat=lat)
            .assign_coords(lat=lat)
        )

        # find lat implicitly
        out = xcc.potential_evapotranspiration(tas=tm, method="TW48")
        np.testing.assert_allclose(out.isel(lat=0, time=1), [42.7619242 / (86400 * 30)], rtol=1e-1)

    @staticmethod
    def _tw48_exponent(heat_idx):
        return 6.75e-7 * heat_idx**3 - 7.71e-5 * heat_idx**2 + 0.01791 * heat_idx + 0.49239

    def test_thornthwaite_climatological_heat_index(self, tas_series, lat_series):
        # A year at 10 degC followed by a year at 20 degC: with a single climatological heat index,
        # PET in the second year is (20/10)**a times PET in the first, for every month.
        lat = lat_series([45])
        tm = (
            tas_series(np.repeat([10.0, 20.0], 12), start="1990-01-01", freq="MS", units="degC")
            .expand_dims(lat=lat)
            .assign_coords(lat=lat)
        )

        # Reference period = whole input (default): normals are 15 degC in every month
        out = xcc.potential_evapotranspiration(tas=tm, method="TW48").isel(lat=0)
        a = self._tw48_exponent(12 * 3**1.514)
        np.testing.assert_allclose(out[12:].values / out[:12].values, 2**a, rtol=1e-5)

        # Reference period = first year only: normals are 10 degC in every month
        out = xcc.potential_evapotranspiration(
            tas=tm, method="TW48", ref_start="1990-01-01", ref_end="1990-12-31"
        ).isel(lat=0)
        a = self._tw48_exponent(12 * 2**1.514)
        np.testing.assert_allclose(out[12:].values / out[:12].values, 2**a, rtol=1e-5)

    def test_thornthwaite_month_length(self, tas_series, lat_series):
        # Thornthwaite assumes 30-day months; scaling the monthly total by days/30 makes the daily rate
        # independent of month length. At the equator, with constant temperature, February and March agree.
        lat = lat_series([0])
        tm = (
            tas_series(np.full(12, 25.0), start="1990-01-01", freq="MS", units="degC")
            .expand_dims(lat=lat)
            .assign_coords(lat=lat)
        )
        out = xcc.potential_evapotranspiration(tas=tm, method="TW48").isel(lat=0)
        np.testing.assert_allclose(out.isel(time=1), out.isel(time=2), rtol=1e-2)

    def test_mcguinnessbordne(self, tasmin_series, tasmax_series, lat_series):
        lat = lat_series([45])
        tn = tasmin_series(np.array([0, 5, 10]) + 273.15).expand_dims(lat=lat)
        tx = tasmax_series(np.array([10, 15, 20]) + 273.15).expand_dims(lat=lat)

        out = xcc.potential_evapotranspiration(tn, tx, lat=lat, method="MB05")
        np.testing.assert_allclose(out.isel(lat=0, time=2), [2.78253138816 / 86400], rtol=1e-2)

    def test_allen(
        self,
        tasmin_series,
        tasmax_series,
        tas_series,
        lat_series,
        hurs_series,
        rsds_series,
        rsus_series,
        rlds_series,
        rlus_series,
        sfcWind_series,
    ):
        lat = lat_series([45])
        tn = tasmin_series(np.array([0, 5, 10]) + 273.15).expand_dims(lat=lat)
        tx = tasmax_series(np.array([10, 15, 20]) + 273.15).expand_dims(lat=lat)
        tm = tas_series(np.array([5, 10, 15]) + 273.15).expand_dims(lat=lat)
        hurs = hurs_series(np.array([80, 70, 73])).expand_dims(lat=lat)
        rsds = rsds_series(np.array([43.09, 43.57, 70.20])).expand_dims(lat=lat)
        rsus = rsus_series(np.array([12.51, 14.46, 20.36])).expand_dims(lat=lat)
        rlds = rlds_series(np.array([293.65, 228.96, 275.40])).expand_dims(lat=lat)
        rlus = rlus_series(np.array([311.39, 280.50, 311.30])).expand_dims(lat=lat)
        sfcWind = sfcWind_series(np.array([14.11, 15.27, 10.70])).expand_dims(lat=lat)
        out = xcc.potential_evapotranspiration(
            tn,
            tx,
            tm,
            lat=lat,
            hurs=hurs,
            rsds=rsds,
            rsus=rsus,
            rlds=rlds,
            rlus=rlus,
            sfcWind=sfcWind,
            method="FAO_PM98",
        )
        np.testing.assert_allclose(out.isel(lat=0, time=2), [1.2241834 / 86400], rtol=1e-2)


def test_water_budget_from_tas(pr_series, tasmin_series, tasmax_series, tas_series, lat_series):
    lat = lat_series([45])
    pr = pr_series(np.array([10, 10, 10])).expand_dims(lat=lat)
    pr.attrs["units"] = "mm/day"
    tn = tasmin_series(np.array([0, 5, 10]) + K2C).expand_dims(lat=lat).assign_coords(lat=lat)
    tx = tasmax_series(np.array([10, 15, 20]) + K2C).expand_dims(lat=lat).assign_coords(lat=lat)

    out = xcc.water_budget(pr, tasmin=tn, tasmax=tx, lat=lat, method="BR65")
    np.testing.assert_allclose(out[0, 2], 6.138921 / 86400, rtol=2e-3)

    out = xcc.water_budget(pr, tasmin=tn, tasmax=tx, lat=lat, method="HG85")
    np.testing.assert_allclose(out[0, 2], 5.969661 / 86400, rtol=2e-3)

    tm = (
        tas_series(np.ones(12), start="1990-01-01", freq="MS", units="degC").expand_dims(lat=lat).assign_coords(lat=lat)
    )
    prm = (
        pr_series(np.ones(12) * 10, start="1990-01-01", freq="MS", units="mm/day")
        .expand_dims(lat=lat)
        .assign_coords(lat=lat)
    )

    # find lat implicitly
    out = xcc.water_budget(prm, tas=tm, method="TW48")
    np.testing.assert_allclose(out.isel(lat=0, time=1), [8.5746025 / 86400], rtol=2e-1)


def test_water_budget(pr_series, evspsblpot_series):
    pr = pr_series(np.array([10, 10, 10]))
    pr.attrs["units"] = "mm/day"
    pet = evspsblpot_series(np.array([0, 10, 20]))
    pet.attrs["units"] = "mm/day"

    out = xcc.water_budget(pr, evspsblpot=pet)
    np.testing.assert_allclose(out, [10 / 86400, 0, -10 / 86400], rtol=1e-5)


class TestRPRCTot:
    def test_simple(self, pr_series, prc_series):
        a_pr = np.zeros(365)
        a_pr[:7] += [2, 4, 6, 8, 10, 12, 14]
        a_pr[35] = 6
        a_pr[100:105] += [2, 6, 10, 14, 20]

        a_prc = a_pr.copy() * 2  # Make ratio 2
        a_prc[35] = 0  # zero convective precip

        pr = pr_series(a_pr)
        pr.attrs["units"] = "mm/day"

        prc = prc_series(a_prc)
        prc.attrs["units"] = "mm/day"

        out = xcc.rprctot(pr, prc, thresh="5 mm/day", freq="ME")
        np.testing.assert_allclose(
            out,
            [
                2,
                0,
                np.nan,
                2,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            ],
        )


class TestWetDaysProp:
    def test_simple(self, pr_series):
        a = np.zeros(365)
        a[:7] += [4, 5.5, 6, 6, 2, 7, 5]  # 4 above 5 and 1 at 5 in Jan
        a[100:106] += [1, 6, 7, 5, 2, 1]  # 2 above 5 and 1 at 5 in Mar

        pr = pr_series(a)
        pr.attrs["units"] = "mm/day"

        out = xcc.wetdays_prop(pr, thresh="5 mm/day", freq="ME")
        np.testing.assert_allclose(out, [5 / 31, 0, 0, 3 / 31, 0, 0, 0, 0, 0, 0, 0, 0])

        out = xcc.wetdays_prop(pr, thresh="5 mm/day", freq="ME", condition=">")
        np.testing.assert_allclose(out, [4 / 31, 0, 0, 2 / 31, 0, 0, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize(
    "wind_cap_min,wind,expected",
    [(False, 2, 17.70), (False, 1, np.nan), (True, 1, 17.76)],
)
def test_universal_thermal_climate_index(
    tas_series,
    hurs_series,
    sfcWind_series,
    wind_cap_min,
    wind,
    expected,
):
    tas = tas_series(np.array([16]) + K2C)
    hurs = hurs_series(np.array([36]))
    sfcWind = sfcWind_series(np.array([wind]))
    mrt = tas_series(np.array([22]) + K2C)

    utci = xcc.universal_thermal_climate_index(
        tas=tas,
        hurs=hurs,
        sfcWind=sfcWind,
        mrt=mrt,
        wind_cap_min=wind_cap_min,
    )
    np.testing.assert_allclose(utci, expected, rtol=1e-03)


@pytest.mark.parametrize("stat,expected", [("sunlit", 295.0), ("instant", 294.9)])
def test_mean_radiant_temperature(
    rsds_series,
    rsus_series,
    rlds_series,
    rlus_series,
    stat,
    expected,
):
    rsds = rsds_series(np.array([195.08]))
    rsus = rsus_series(np.array([36.686]))
    rlds = rlds_series(np.array([294.91]))
    rlus = rlus_series(np.array([396.19]))
    lat = xr.DataArray(-21.45, attrs={"units": "degrees_north"})
    lon = xr.DataArray(133.125, attrs={"units": "degrees_east"})
    rsds["lat"] = lat
    rsds["lon"] = lon
    rsus["lat"] = lat
    rsus["lon"] = lon
    rlds["lat"] = lat
    rlds["lon"] = lon
    rlus["lat"] = lat
    rlus["lon"] = lon

    mrt = xcc.mean_radiant_temperature(
        rsds,
        rsus,
        rlds,
        rlus,
        stat=stat,
    )

    np.testing.assert_allclose(mrt, expected, rtol=1e-03)


class TestDrynessIndex:
    def test_dryness_index(self, atmosds):
        ds = atmosds.isel(location=3)

        evspsblpot = ds.evspsblpot
        pr = ds.pr

        di = xcc.dryness_index(pr, evspsblpot)
        di_wet = xcc.dryness_index(pr, evspsblpot, wo="300 mm")
        di_plus_100 = di + 100
        np.testing.assert_allclose(di, np.array([13.355, 102.426, 65.576, 158.078]), rtol=1e-03)
        np.testing.assert_allclose(di_wet, di_plus_100)


@pytest.mark.parametrize(
    "tmin,meth,zone",
    [
        (-6, "usda", 16),
        (19, "usda", 25),
        (-47, "usda", 1),
        (-6, "anbg", 1),
        (19, "anbg", 6),
        (-47, "anbg", np.nan),
    ],
    # There are 26 USDA zones: 1a -> 1, 1b -> 2, ... 13b -> 26
    # There are 7 angb zones: 1,2, ..., 7
    # Example for "angb":
    # Zone 1 : -15 degC <= tmin < -10 degC
    # Zone 2 : -10 degC <= tmin < -5 degC
    # ...
    # Zone 7 : 15 degC <= tmin <= 20 degC
    # Below -15 degC or above 20 degC, this is NaN
)
def test_hardiness_zones(tasmin_series, tmin, meth, zone):
    tasmin = tasmin_series(np.zeros(10957) + 20, start="1997-01-01", units="degC")
    tasmin = tasmin.where(tasmin.time.dt.dayofyear != 1, tmin)

    hz = xcc.hardiness_zones(tasmin=tasmin, method=meth)
    np.testing.assert_array_equal(hz[-1], zone)
    assert hz[:-1].isnull().all()


class TestWindProfile:
    def test_simple(self, sfcWind_series):
        a = np.linspace(0, 100)
        v = xcc.wind_profile(sfcWind_series(a), h="100 m", h_r="10 m")
        np.testing.assert_allclose(v, a * 10 ** (1 / 7))


class TestWindPowerPotential:
    def test_simple(self, sfcWind_series):
        v = [2, 6, 20, 30]
        p = xcc.wind_power_potential(sfcWind_series(v, units="m/s"), cut_in="4 m/s", rated="8 m/s")
        np.testing.assert_allclose(p, [0, (6**3 - 4**3) / (8**3 - 4**3), 1, 0])

        # Test discontinuities at the default thresholds
        v = np.array([3.5, 15])
        a = sfcWind_series(v - 1e-7, units="m/s")
        b = sfcWind_series(v + 1e-7, units="m/s")

        pa = xcc.wind_power_potential(a)
        pb = xcc.wind_power_potential(b)

        np.testing.assert_array_almost_equal(pa, pb, decimal=6)


class TestWaterCycleIntensity:
    def test_simple(self, pr_series, evspsbl_series):
        pr = pr_series(np.ones(31))
        evspsbl = evspsbl_series(np.ones(31))

        wci = xcc.water_cycle_intensity(pr=pr, evspsbl=evspsbl, freq="MS")
        np.testing.assert_allclose(wci, 2 * 60 * 60 * 24 * 31)
