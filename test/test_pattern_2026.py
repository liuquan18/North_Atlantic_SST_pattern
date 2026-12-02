"""Tests for the 2026 pattern-correlation machinery in src/pattern_2026.py."""
import sys

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
import src.pattern_2026 as p2


@pytest.fixture
def grid():
    """The common 0.25 deg analysis grid: 20-60N, 80W-40E."""
    lat = np.arange(p2.REGION["lat"][0] + 0.125, p2.REGION["lat"][1], 0.25)
    lon = np.arange(-79.875, 40, 0.25)
    return lat, lon


@pytest.fixture
def ones(grid):
    lat, lon = grid
    return xr.DataArray(np.ones((len(lat), len(lon))),
                        coords=[("lat", lat), ("lon", lon)])


def test_coarsen_preserves_constant(ones):
    c = p2.coarsen_to_1deg(ones)
    assert c.shape == (40, 120)
    assert np.allclose(c.values, 1.0)


def test_coarsen_is_area_weighted(ones):
    """A field equal to cos(lat) must coarsen to the cos-weighted block mean."""
    field = ones * np.cos(np.deg2rad(ones.lat))
    coarse = p2.coarsen_to_1deg(field)

    block = field.isel(lat=slice(0, 4), lon=slice(0, 4))
    w = np.cos(np.deg2rad(block.lat)) * xr.ones_like(block)
    expected = float((block * w).sum() / w.sum())
    assert float(coarse.values[0, 0]) == pytest.approx(expected, rel=1e-9)


def test_coarsen_drops_cells_below_ocean_fraction(ones):
    """A 1 deg cell that is mostly land must not enter the correlation."""
    mostly_land = ones.where(~((ones.lat < 31.0) & (ones.lon < -79.0)))
    assert np.isnan(p2.coarsen_to_1deg(mostly_land).values[0, 0])

    # 12 of 16 sub-cells valid is above the 0.5 threshold and must survive
    partial = ones.copy(deep=True)
    partial[0:1, 0:4] = np.nan
    assert np.isfinite(p2.coarsen_to_1deg(partial).values[0, 0])


@pytest.fixture
def noise(grid):
    lat, lon = grid
    rng = np.random.RandomState(0)
    return xr.DataArray(rng.randn(len(lat), len(lon)),
                        coords=[("lat", lat), ("lon", lon)])


def test_centered_correlation_bounds(noise):
    assert float(p2.pattern_corr(noise, noise, centered=True)) == pytest.approx(1.0)
    assert float(p2.pattern_corr(noise, -noise, centered=True)) == pytest.approx(-1.0)


def test_centered_correlation_ignores_offsets(noise):
    """The 'spatial mean removed' metric must not care about a uniform offset."""
    assert float(p2.pattern_corr(noise + 5, noise, centered=True)) == pytest.approx(1.0)


def test_uncentered_correlation_sees_offsets(noise):
    """The 'global mean removed' metric keeps basin-mean warmth as signal."""
    shifted = float(p2.pattern_corr(noise + 5, noise, centered=False))
    assert abs(shifted - 1.0) > 0.1


def test_correlation_broadcasts_over_member_and_year(noise):
    """One call must score the whole ensemble-by-year matrix."""
    stack = noise.expand_dims(year=[2000, 2001, 2002]).expand_dims(member=[1, 2])
    r = p2.pattern_corr(stack, noise, centered=True)
    assert set(r.dims) == {"member", "year"}
    assert np.allclose(r.values, 1.0)


def test_remove_spatial_mean_zeroes_the_area_mean(noise):
    out = p2.remove_spatial_mean(noise)
    w = np.cos(np.deg2rad(out.lat)) * xr.ones_like(out.lon)
    assert float((out * w).sum() / w.sum()) == pytest.approx(0.0, abs=1e-12)


def test_common_ocean_mask_is_an_intersection(ones):
    a = ones.where(ones.lon > -70)
    b = ones.where(ones.lat < 55)
    mask = p2.common_ocean_mask({"a": a, "b": b})
    assert bool(mask.sel(lon=0.125, lat=40.125, method="nearest"))
    assert not bool(mask.sel(lon=-75.125, lat=40.125, method="nearest"))
    assert not bool(mask.sel(lon=0.125, lat=58.125, method="nearest"))


def test_common_ocean_mask_ignores_seasons_a_member_was_not_run(ones):
    # member 2 was not run in year 1 (all-NaN padding), and has land at 58N
    a = xr.concat([ones, ones], "year").assign_coords(year=[1, 2])
    a = xr.concat([a, a.where(a.lat < 55)], "member")
    a[1, 0] = np.nan
    mask = p2.common_ocean_mask({"a": a})
    assert bool(mask.sel(lon=0.125, lat=40.125, method="nearest"))
    assert not bool(mask.sel(lon=0.125, lat=58.125, method="nearest"))


# --- event composites --------------------------------------------------------
def test_event_onsets_counts_a_spell_once():
    x = np.array([0.1, 0.6, 0.7, 0.2, 0.5, np.nan, 0.9, 0.1])
    # 0.6 begins a two-season spell; 0.5 is a fresh onset; 0.9 follows a gap,
    # so whether it is an onset is unknown and it is skipped
    assert list(p2.event_onsets(x, 0.5)) == [1, 4]


def test_event_onsets_skips_a_spell_open_at_the_start():
    assert list(p2.event_onsets(np.array([0.8, 0.9, 0.1, 0.6]), 0.5)) == [3]


def test_epoch_windows_pad_past_the_record():
    w = p2.epoch_windows(np.arange(5.0), np.array([0, 4]), 2)
    assert np.array_equal(w[0], [np.nan, np.nan, 0, 1, 2], equal_nan=True)
    assert np.array_equal(w[1], [2, 3, 4, np.nan, np.nan], equal_nan=True)


def test_internal_component_large_ensemble_removes_member_mean():
    years = np.arange(1900, 2000)
    rng = np.random.default_rng(1)
    r = xr.DataArray(rng.normal(size=(12, 100)) + 0.01 * (years - 1900),
                     coords=[("member_X", np.arange(12)), ("year", years)])
    a = p2.internal_component(r)
    assert np.allclose(a.mean("member_X"), 0)


def test_internal_component_single_run_removes_trend_not_oscillation():
    years = np.arange(1940, 2026)
    cycle = 0.2 * np.sin(2 * np.pi * (years - 1940) / 65)
    r = xr.DataArray(0.004 * (years - 1940) + cycle, coords=[("year", years)])
    a = p2.internal_component(r)
    # a linear fit (86-yr record) leaves most of a 65-yr cycle in place
    assert np.corrcoef(a, cycle)[0, 1] > 0.9
    assert abs(float(a.mean())) < 1e-10


def test_random_onset_band_brackets_zero_for_noise():
    rng = np.random.default_rng(2)
    series = [rng.normal(size=200) for _ in range(5)]
    lo, hi = p2.random_onset_band(series, 30, 5, n_draws=300)
    assert np.all(lo < 0) and np.all(hi > 0)


def test_running_mean_is_centred_and_nan_at_the_edges():
    out = p2.running_mean(np.arange(5.0), 3)
    assert np.array_equal(out, [np.nan, 1, 2, 3, np.nan], equal_nan=True)


def test_decluster_keeps_the_higher_of_close_events():
    x = np.array([0.0, 0.5, 0.0, 0.6, 0.0, 0.0, 0.0, 0.45])
    assert list(p2.decluster(np.array([1, 3, 7]), x, 3)) == [3, 7]


def test_split_halves_are_disjoint_and_split_at_0E(ones):
    c = p2.coarsen_to_1deg(ones)
    atl, med = p2.split_mask(c, "atl"), p2.split_mask(c, "med")
    assert not bool((atl & med).any())
    assert float(c.lon.where(atl).max()) < 0 < float(c.lon.where(med).min())
    # North Sea / Baltic (east of 0, north of 48N) belong to neither half
    assert not bool((atl | med).sel(lat=55.5, lon=5.5))


def test_dipole_index_is_med_minus_nal(ones):
    c = p2.coarsen_to_1deg(ones)
    field = c.where(~p2.in_box(c, p2.DIPOLE_BOXES["med"]), 3.0)
    field = field.where(~p2.in_box(c, p2.DIPOLE_BOXES["nal"]), -1.0)
    parts = p2.dipole_index(field, xr.ones_like(c, dtype=bool))
    assert float(parts["med"]) == pytest.approx(3.0)
    assert float(parts["nal"]) == pytest.approx(-1.0)
    assert float(parts["index"]) == pytest.approx(4.0)


def test_red_sea_is_excluded_but_the_mediterranean_is_not(ones):
    ex = p2.excluded_mask(ones)
    assert bool(ex.sel(lat=22.125, lon=38.125))
    assert not bool(ex.sel(lat=34.125, lon=25.125))


def test_regression_map_matches_linregress_pooled_with_gaps():
    from scipy import stats
    rng = np.random.default_rng(3)
    member, year, pts = 4, 30, 5
    x = xr.DataArray(rng.normal(size=(member, year)), dims=("member", "year"))
    y = xr.DataArray(rng.normal(size=(member, year, pts)), dims=("member", "year", "pt"))
    y = y + 0.7 * x
    y[1, 3, 0] = np.nan
    x[2, 5] = np.nan
    out = p2.regression_map(y, x, ("member", "year"))
    for k in range(pts):
        xs, ys = x.values.ravel(), y.values[..., k].ravel()
        ok = np.isfinite(xs) & np.isfinite(ys)
        ref = stats.linregress(xs[ok], ys[ok])
        assert float(out.slope[k]) == pytest.approx(ref.slope)
        assert float(out.r[k]) == pytest.approx(ref.rvalue)
        assert float(out.p[k]) == pytest.approx(ref.pvalue, rel=1e-6, abs=1e-300)
        assert int(out.n[k]) == ok.sum()


def test_regression_map_is_nan_where_too_few_samples():
    x = xr.DataArray(np.arange(5.0), dims="year")
    y = xr.DataArray(np.array([[1.0, np.nan, np.nan, np.nan, 2.0], np.arange(5.0) * 2]),
                     dims=("pt", "year"))
    out = p2.regression_map(y, x)
    assert np.isnan(float(out.slope[0]))
    assert float(out.slope[1]) == pytest.approx(2.0)


def test_lagged_sums_match_corrcoef_within_records():
    rng = np.random.default_rng(5)
    lags = range(-5, 6)
    years = [rng.normal(size=(2, 60)) for _ in range(4)]
    base = np.zeros(60, bool)
    base[10:50] = True
    total = sum(p2.lagged_sums(s, p, base, lags) for s, p in years)
    r = p2.corr_from_sums(total)
    for k, lag in enumerate(lags):
        a = np.concatenate([s[10:50] for s, _ in years])
        b = np.concatenate([p[10 + lag:50 + lag] for _, p in years])
        assert r[k] == pytest.approx(np.corrcoef(a, b)[0, 1])
    # a series with itself: r = 1 at lag 0
    s = years[0][0]
    assert p2.corr_from_sums(p2.lagged_sums(s, s, base, [0]))[0] == pytest.approx(1.0)


def test_lagged_sums_points_match_one_by_one():
    """(time, points) input gives, point by point, the sums of the 1-D call,
    with NaNs skipped per point (a land cell's gaps do not drop the others)."""
    rng = np.random.default_rng(3)
    s, p = rng.normal(size=(60, 4)), rng.normal(size=(60, 4))
    s[5:9, 1] = np.nan
    p[20, 2] = np.nan
    base = np.zeros(60, bool)
    base[10:50] = True
    lags = [-3, 0, 2]
    both = p2.lagged_sums(s, p, base, lags)
    assert both.shape == (3, 4, 6)
    for i in range(4):
        np.testing.assert_allclose(both[:, i], p2.lagged_sums(s[:, i], p[:, i], base, lags),
                                   err_msg="exact: the same pairs summed in the same order")


def test_lagged_sums_peak_when_p_leads_an_integrating_s():
    # s integrates p (s_t = 0.8 s_{t-1} + p_{t-1}): p leads, so r peaks at lag -1
    rng = np.random.default_rng(7)
    p = rng.normal(size=5000)
    s = np.zeros_like(p)
    for t in range(1, len(p)):
        s[t] = 0.8 * s[t - 1] + p[t - 1]
    lags = list(range(-10, 11))
    r = p2.corr_from_sums(p2.lagged_sums(s, p, np.ones(len(p), bool), lags))
    assert lags[int(np.argmax(r))] == -1
    assert abs(r[lags.index(5)]) < 0.05


def test_pattern_projection_recovers_amplitude_and_ignores_orthogonal(noise):
    """field = a P + Q with Q orthogonal to P (weighted) must project to a, per time step."""
    w = np.cos(np.deg2rad(noise.lat)) * xr.ones_like(noise.lon)
    rng = np.random.RandomState(1)
    q = xr.DataArray(rng.randn(*noise.shape), coords=noise.coords)
    q = q - (w * q * noise).sum() / (w * noise ** 2).sum() * noise
    amp = xr.DataArray([-0.5, 0.0, 2.0], dims="time")
    a = p2.pattern_projection(amp * noise + q, noise)
    assert np.allclose(a.values, amp.values)


def test_pattern_projection_skips_missing_points(noise):
    """Points missing in the field drop out of numerator and denominator alike."""
    field = (3 * noise).where(noise.lat > 40)
    assert float(p2.pattern_projection(field, noise)) == pytest.approx(3.0)
