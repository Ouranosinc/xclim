from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xclim.core import missing

K2C = 273.15


class test_expected_count:
    """The base class is well tested for daily input through the subclasses."""

    def test_3hourly_input(self, random):
        """Creating array with 21 days of 3h"""
        n = 21 * 8
        time = xr.date_range(start="2002-01-01", periods=n, freq="3h")
        ts = xr.DataArray(random.random(n), dims="time", coords={"time": time})
        count = missing.expected_count(ts, freq="MS", src_timestep="3h")
        # Make sure count is 31  * 8, because we're requesting a MS freq.
        assert count == 31 * 8

    def test_monthly_input(self, random):
        """Creating array with 11 months."""
        n = 11
        time = xr.date_range(start="2002-01-01", periods=n, freq="ME")
        ts = xr.DataArray(random.random(n), dims="time", coords={"time": time})
        count = missing.expected_count(ts, freq="YS", src_timestep="ME")
        # Make sure count is 12, because we're requesting a YS freq.
        assert count == 12

        n = 5
        time = xr.date_range(start="2002-06-01", periods=n, freq="MS")
        ts = xr.DataArray(random.random(n), dims="time", coords={"time": time})
        count = missing.expected_count(ts, freq="YS", src_timestep="MS", season="JJA")
        assert count == 3

    def test_seasonal_input(self, random):
        """Creating array with 11 seasons."""
        n = 11
        time = xr.date_range(start="2002-04-01", periods=n, freq="QS-JAN")
        ts = xr.DataArray(random.random(n), dims="time", coords={"time": time})
        count = missing.expected_count(ts, freq="YS", src_timestep="QS-JAN")
        # Make sure count is 12, because we're requesting a YS freq.
        np.testing.assert_array_equal(count, [4, 4, 4, 1])

        with pytest.raises(
            NotImplementedError,
            match="frequency that is not aligned with the source timestep.",
        ):
            missing.expect_count(ts, freq="YS", src_timestep="QS-DEC")


class TestMissingAnyFills:
    def test_missing_days(self, tas_series):
        a = np.arange(360.0)
        a[5:10] = np.nan
        ts = tas_series(a)
        out = missing.missing_any(ts, freq="MS")
        assert out[0]
        assert not out[1]

    def test_missing_months(self):
        n = 66
        times = pd.date_range("2001-12-30", freq="1D", periods=n)
        da = xr.DataArray(np.arange(n), [("time", times)])
        miss = missing.missing_any(da, "MS")
        np.testing.assert_array_equal(miss, [True, False, False, True])

    def test_missing_years(self):
        n = 378
        times = pd.date_range("2001-12-31", freq="1D", periods=n)
        da = xr.DataArray(np.arange(n), [("time", times)])
        miss = missing.missing_any(da, "YS")
        np.testing.assert_array_equal(miss, [True, False, True])

    def test_missing_season(self):
        n = 378
        times = pd.date_range("2001-12-31", freq="1D", periods=n)
        da = xr.DataArray(np.arange(n), [("time", times)])
        miss = missing.missing_any(da, "QE-NOV")
        np.testing.assert_array_equal(miss, [True, False, False, False, True])

    def test_to_period_start(self, tasmin_series):
        a = np.zeros(365) + K2C + 5.0
        a[2] -= 20
        ts = tasmin_series(a)
        miss = missing.missing_any(ts, freq="YS-JUL")
        np.testing.assert_equal(miss, [False])

    def test_to_period_end(self, tasmin_series):
        a = np.zeros(365) + K2C + 5.0
        a[2] -= 20
        ts = tasmin_series(a)
        miss = missing.missing_any(ts, freq="YE-JUN")
        np.testing.assert_equal(miss, [False])

    def test_month(self, tasmin_series):
        ts = tasmin_series(np.zeros(36))
        miss = missing.missing_any(ts, freq="YS", month=7)
        np.testing.assert_equal(miss, [False])

        miss = missing.missing_any(ts, freq="YS", month=8)
        np.testing.assert_equal(miss, [True])

        miss = missing.missing_any(ts, freq="YS", month=[7, 8])
        np.testing.assert_equal(miss, [True])

        ts = tasmin_series(np.zeros(76))
        miss = missing.missing_any(ts, freq="YS", month=[7, 8])
        np.testing.assert_equal(miss, [False])

    @pytest.mark.parametrize("calendar", ("proleptic_gregorian", "noleap", "360_day"))
    def test_season(self, tasmin_series, calendar):
        ts = tasmin_series(np.zeros(360), start="2000-01-01")
        ts = ts.convert_calendar(calendar, missing=0, align_on="date")

        miss = missing.missing_any(ts, freq="YS", season="MAM")
        np.testing.assert_array_equal(miss, [False])

        miss = missing.missing_any(ts, freq="YS", season="DJF")
        np.testing.assert_array_equal(miss, [True])

    def test_no_freq(self, tasmin_series):
        ts = tasmin_series(np.zeros(360))

        miss = missing.missing_any(ts, freq=None)
        np.testing.assert_array_equal(miss, False)

        t = list(range(31))
        t.pop(5)
        ts2 = ts.isel(time=t)
        miss = missing.missing_any(ts2, freq=None, src_timestep="h")
        np.testing.assert_array_equal(miss, True)

        # With indexer
        miss = missing.missing_any(ts, freq=None, month=[7])
        np.testing.assert_array_equal(miss, False)

        miss = missing.missing_any(ts2, freq=None, month=[7], src_timestep="h")
        np.testing.assert_array_equal(miss, True)

    def test_hydro(self, open_dataset):
        ds = open_dataset("Raven/q_sim.nc")
        miss = missing.missing_any(ds.q_sim, freq="YS")
        np.testing.assert_array_equal(miss[:-1], False)
        np.testing.assert_array_equal(miss[-1], True)

    def test_hourly(self, pr_hr_series):
        a = np.arange(2.0 * 32 * 24)
        a[5:10] = np.nan
        pr = pr_hr_series(a)
        out = missing.missing_any(pr, freq="MS")
        np.testing.assert_array_equal(out, [True, False, True])

    def test_seasonal(self, random):
        n = 11
        time = xr.date_range(start="2002-01-01", periods=n, freq="QS-JAN")
        ts = xr.DataArray(random.random(n), dims="time", coords={"time": time})
        out = missing.missing_any(ts, freq="YS")
        np.testing.assert_array_equal(out, [False, False, True])


class TestMissingWMO:
    def test_missing_days(self, tas_series):
        a = np.arange(360.0)
        a[5:7] = np.nan  # Number of missing values under acceptable limit in a month
        a[40:45] = np.nan  # Too many consecutive missing values
        a[70:92:2] = np.nan  # Too many non-consecutive missing values
        ts = tas_series(a)
        out = missing.missing_wmo(ts, freq="MS")
        assert not out[0]
        assert out[1]
        assert out[2]

    def test_no_freq(self, tasmin_series):
        ts = tasmin_series(np.zeros(360))

        miss = missing.missing_wmo(ts, freq=None)
        np.testing.assert_array_equal(miss, False)

    def test_missing_days_in_quarter(self, tas_series):
        a = np.arange(350.0)
        a[5:16] = np.nan  # Number of missing values under acceptable limit in a month
        ts = tas_series(a)
        out = missing.missing_wmo(ts, freq="QS-JAN")
        np.testing.assert_array_equal(out, [True, False, False, True])

    def test_hourly(self, pr_hr_series):
        pr = pr_hr_series(np.zeros(30))

        with pytest.raises(ValueError):
            missing.missing_wmo(pr, freq="MS")

    def test_incomplete_year(self, tas_series):
        # One complete month
        a = np.arange(31)
        ts = tas_series(a)
        out = missing.missing_wmo(ts, freq="YS")
        np.testing.assert_array_equal(out, [True])


class TestMissingClimdex:
    def test_missing_days(self, tas_series):
        a = np.arange(366.0)
        a[0:3] = np.nan  # Number of missing values within acceptable limit in a month (Jan)
        a[31:34] = np.nan  # Number of missing values within acceptable limit in a month (Feb)
        a[60:63] = np.nan  # Number of missing values within acceptable limit in a month (Mar)
        a[91:94] = np.nan  # Number of missing values within acceptable limit in a month (Apr)
        a[121:124] = np.nan  # Number of missing values within acceptable limit in a month (May)
        a[152:155] = np.nan  # Number of missing values within acceptable limit in a month (Jun)
        # Collective number of missing values beyond acceptable limit for a year (18 > 16 days)
        ts = tas_series(a, start="2000-01-01")

        out_ms = missing.missing_climdex(ts, freq="MS")
        assert not np.any(out_ms)

        out_ys = missing.missing_climdex(ts, freq="YS")
        np.testing.assert_array_equal(out_ys, [True])

    def test_missing_days_in_quarter(self, tas_series):
        a = np.arange(366.0)
        a[0:5] = np.nan  # Number of missing values beyond acceptable limit in a month (4 days)
        a[362:365] = np.nan  # Number of missing values within acceptable limit in a month (3 days)
        # Collective number of missing values beyond acceptable limit for Q1, within limit for Q4
        # Collective number of missing values within acceptable limit for a year
        ts = tas_series(a, start="2000-01-01")

        out_ms = missing.missing_climdex(ts, freq="MS")
        assert out_ms[0]
        assert not out_ms[11]

        out_q = missing.missing_climdex(ts, freq="QS-JAN")
        np.testing.assert_array_equal(out_q, [True, False, False, False])

        out_ys = missing.missing_climdex(ts, freq="YS")
        np.testing.assert_array_equal(out_ys, [True])

    def test_hourly(self, pr_hr_series):
        pr = pr_hr_series(np.zeros(30))

        with pytest.raises(ValueError):
            missing.missing_climdex(pr, freq="MS")

    def test_incomplete_year(self, tas_series):
        # One complete month
        a = np.arange(31)
        ts = tas_series(a)
        out = missing.missing_climdex(ts, freq="YS")
        np.testing.assert_array_equal(out, [True])

    def test_multiyear_invalidmonth(self, tas_series):
        a = np.arange(1461.0)
        a[0:4] = np.nan  # Number of missing values beyond acceptable limit in a month (Jan)
        ts = tas_series(a, start="2000-01-01")

        out_ys = missing.missing_climdex(ts, freq="YS")
        np.testing.assert_array_equal(out_ys[0], True)

        out_4ys = missing.missing_climdex(ts, freq="4YS")
        np.testing.assert_array_equal(out_4ys[0], True)

    def test_multiyear_invalidyear(self, tas_series):
        a = np.arange(1461.0)
        a[0:3] = np.nan  # Number of missing values within acceptable limit in a month (Jan)
        a[31:34] = np.nan  # Number of missing values within acceptable limit in a month (Feb)
        a[60:63] = np.nan  # Number of missing values within acceptable limit in a month (Mar)
        a[91:94] = np.nan  # Number of missing values within acceptable limit in a month (Apr)
        a[121:124] = np.nan  # Number of missing values within acceptable limit in a month (May)
        a[152:155] = np.nan  # Number of missing values within acceptable limit in a month (Jun)
        # Collective number of missing values beyond acceptable limit for a year (18 > 16 days)
        ts = tas_series(a, start="2000-01-01")

        out_ys = missing.missing_climdex(ts, freq="YS")
        np.testing.assert_array_equal(out_ys[0], True)

        out_4ys = missing.missing_climdex(ts, freq="4YS")
        np.testing.assert_array_equal(out_4ys[0], True)


class TestMissingPct:
    def test_missing_days(self, tas_series):
        a = np.arange(360.0)
        a[5:7] = np.nan  # Number of missing values under acceptable limit in a month
        a[40:45] = np.nan  # Too many missing values
        ts = tas_series(a)
        out = missing.missing_pct(ts, freq="MS", tolerance=0.1)
        assert not out[0]
        assert out[1]

    def test_hourly(self, pr_hr_series):
        a = np.arange(2.0 * 32 * 24)
        a[5:50] = np.nan
        pr = pr_hr_series(a)
        out = missing.missing_pct(pr, freq="MS", tolerance=0.01)
        np.testing.assert_array_equal(out, [True, False, True])

    def test_missing_period(self, tas_series):
        tas = tas_series(np.ones(366), start="2000-01-01")
        tas = tas.sel(time=tas.time.dt.month.isin([1, 2, 3, 4, 12]))
        out = missing.missing_pct(tas, freq="MS", tolerance=0.9, src_timestep="D")
        np.testing.assert_array_equal(out, [False] * 4 + [True] * 7 + [False])


class TestAtLeastNValid:
    def test_at_least_n_valid(self, tas_series):
        a = np.arange(360.0)
        a[5:10] = np.nan  # Number of missing values under acceptable limit in a month
        a[40:55] = np.nan  # Too many missing values
        ts = tas_series(a)
        out = missing.at_least_n_valid(ts, freq="MS", n=20)
        np.testing.assert_array_equal(out[:2], [False, True])

    def test_hourly(self, pr_hr_series):
        a = np.arange(2.0 * 32 * 24)
        a[0:240] = np.nan
        pr = pr_hr_series(a)
        out = missing.at_least_n_valid(pr, freq="MS", n=25 * 24)
        np.testing.assert_array_equal(out, [True, False, True])


class TestHourly:
    """Test that missing algorithms also work on resampling from hourly to daily."""

    def pr(self, pr_hr_series):
        a = np.arange(24.0 * 10)
        a[10] = np.nan
        a[-12:] = np.nan
        return pr_hr_series(a)

    def test_any(self, pr_hr_series):
        pr = self.pr(pr_hr_series)
        out = missing.missing_any(pr, "D", src_timestep="h")
        np.testing.assert_array_equal(
            out,
            [True] + 8 * [False] + [True],
        )

    def test_pct(self, pr_hr_series):
        pr = self.pr(pr_hr_series)
        out = missing.missing_pct(pr, "D", src_timestep="h", tolerance=0.1)
        np.testing.assert_array_equal(
            out,
            9 * [False] + [True],
        )

    def test_at_least_n_valid(self, pr_hr_series):
        pr = self.pr(pr_hr_series)
        out = missing.at_least_n_valid(pr, "D", src_timestep="h", n=20)
        np.testing.assert_array_equal(
            out,
            9 * [False] + [True],
        )


class TestMissingSome:
    def test_missing_days(self, tas_series):
        a = np.arange(360.0)
        a[:40] = np.nan
        ts = tas_series(a)
        out = missing.missing_some_but_not_all(ts, freq="MS")
        # all missing in first month, ok
        assert not out[0]
        # some missing in second month, raise
        assert out[1]
        # none missing in third month, ok
        assert not out[2]
