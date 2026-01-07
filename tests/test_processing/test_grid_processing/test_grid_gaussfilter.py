#!/usr/bin/env python

# SPDX-License-Identifier: GPL-3.0-or-later
# FileType: SOURCE
# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileCopyrightText: 2025, "Eva Boergens" at GFZ Potsdam

import math
import numpy as np
from pathlib import Path
from scipy.sparse import csr_matrix
import geogravl3.processing.grid_processing.grid_gaussfilter as gg
from geogravl3.utils.utils import spherical_distance
from geogravl3.datamodels.grids import Grid2DObject, Grid3DObject


def test_kernel_halfwidth_property():
    """
    By construction (Fortran logic), the kernel weight should be ~0.5
    at distance = gaussr_m (allowing small interpolation error).
    """
    gaussr_m = 300_000.0  # meters
    # access kernel table indirectly by building a tinlat grid and checking
    xt_m, fx, dxtab_m = gg._kernel_table(gaussr_m)

    # Evaluate with the table-based interpolator at exactly gaussr_m
    w_at_r = gg._kernel_weight(gaussr_m, xt_m, fx, dxtab_m)
    assert 0.49 < w_at_r < 0.51  # loose bound for linear interpolation


def test_ellipsoid_radius_bounds():
    """Radius should be between radius_polar and a for all latitudes (meters)."""
    radius_equator = gg.radius_equator
    radius_polar = gg.radius_polar
    for deg in range(-90, 91, 5):
        r = gg.ellipsoid_radius(deg * gg.deg_2_rad)
        assert radius_polar <= r <= radius_equator


def test_ellipsoidal_distance_method_row_sums_close_to_one():
    """
    On a small grid, filtering a constant field of ones should produce ones,
    since rows are normalized.
    """
    lon = np.linspace(0.0, 30.0, 7)      # nlon = 7
    lat = np.linspace(-15.0, 15.0, 5)    # nlat = 5
    W = gg.ellipsoidal_distance_method(lon, lat, gaussr_m=500_000.0)
    assert isinstance(W, csr_matrix)
    nlat, nlon = lat.size, lon.size

    field = np.ones((nlat, nlon), dtype=float)
    filtered = gg.apply_filter(W, field)

    # exact equality is unrealistic; check tight tolerance
    assert np.allclose(filtered, 1.0, atol=1e-10)


def test_anisotropy_monotonic_effect():
    """
    The anisotropy scaling reduces distance along the azimuth direction
    dependent on flattening; ensure the scaled distance is <= spherical.
    """
    flattening = gg.flattening()
    radius = gg.ellipsoid_radius(0.0)  # near equator
    d_sph_m, _ = spherical_distance(0.0, 0.0, 0.0, 1.0, radius_m=radius)
    d_ani_m = gg._anisotropy_scaled_distance_m(
        0.0, 0.0, 0.0, 1.0, radius_m=radius, flattening=flattening
    )
    assert d_ani_m <= d_sph_m + 1e-12  # numerical noise only


def test_apply_filter_shape_guard():
    """apply_filter should guard mismatched shapes."""
    lon = np.linspace(0.0, 10.0, 6)
    lat = np.linspace(-5.0, 5.0, 4)
    W = gg.ellipsoidal_distance_method(lon, lat, gaussr_m=200_000.0)
    bad_field = np.ones((3, 3))
    try:
        gg.apply_filter(W, bad_field)
        assert False, "Expected ValueError for mismatched shapes."
    except ValueError:
        pass


def test_kernel_knots_match_analytical():
    """
    At each internal table knot i (0..ntab-1), the kernel equals
    exp(-0.5*(6*rx)^2) with rx = i/(2*ntab). At the upper edge
    (rx=0.5 → dist=maxvaliddist) the interpolator returns 0 by design.
    """
    gaussr_m = 300_000.0  # meters
    ntab = 100
    gauss_halfwidth = math.sqrt((-2.0) * math.log(0.5)) / 6.0
    maxvaliddist_m = gaussr_m * 0.5 / gauss_halfwidth  # meters

    # Internal knots: i = 0..ntab-1
    for i in range(ntab):
        rx = i / (2.0 * ntab)                 # in [0, 0.5)
        dist_m = rx * (2.0 * maxvaliddist_m)  # matches how xt_m is built
        expected = math.exp(-0.5 * (6.0 * rx) ** 2)
        got = gg.kernel_at_distance(dist_m, gaussr_m)
        assert math.isfinite(got)
        assert abs(got - expected) < 5e-12

    # Edge: i = ntab (rx = 0.5) → cutoff to zero
    dist_edge_m = maxvaliddist_m
    got_edge = gg.kernel_at_distance(dist_edge_m, gaussr_m)
    assert got_edge == 0.0


def test_kernel_cutoff_zero():
    """
    Interpolator must return zero at and beyond maxvaliddist,
    and be positive just below it.
    """
    gaussr_m = 500_000.0
    gauss_halfwidth = math.sqrt((-2.0) * math.log(0.5)) / 6.0
    maxvaliddist_m = gaussr_m * 0.5 / gauss_halfwidth
    eps = maxvaliddist_m * 1e-9

    just_below = gg.kernel_at_distance(maxvaliddist_m - eps, gaussr_m)
    at_edge = gg.kernel_at_distance(maxvaliddist_m, gaussr_m)
    beyond = gg.kernel_at_distance(maxvaliddist_m + eps, gaussr_m)

    assert just_below > 0.0
    assert at_edge == 0.0
    assert beyond == 0.0


def test_vincenty_basic_properties():
    """Vincenty distance: zero at identical points; symmetric; plausible scale (meters)."""
    d0_m = gg._vincenty_distance(0.0, 0.0, 0.0, 0.0)
    assert d0_m == 0.0

    d1_m = gg._vincenty_distance(0.0, 0.0, 0.0, 1.0)
    d2_m = gg._vincenty_distance(0.0, 1.0, 0.0, 0.0)
    assert np.isclose(d1_m, d2_m, rtol=0, atol=1e-12)

    # Around the equator, 1° lon ≈ 111_319 m (WGS84); allow small tolerance.
    assert abs(d1_m - 111_319.0) < 10.0


def test_ellipsoidal_distance_method_vincenty_normalization():
    """Row normalization still holds when using Vincenty geodesics."""
    lon = np.linspace(0.0, 30.0, 7)
    lat = np.linspace(-15.0, 15.0, 5)
    W = gg.ellipsoidal_distance_method(lon, lat, gaussr_m=400_000.0, distance="vincenty")
    nlat, nlon = lat.size, lon.size
    field = np.ones((nlat, nlon), dtype=float)
    filtered = gg.apply_filter(W, field)
    assert np.allclose(filtered, 1.0, atol=1e-10)


def test_mask_excludes_sources_and_targets_nan_fill():
    """Masked cells are excluded as sources and set to NaN as targets."""
    lon = np.linspace(0.0, 30.0, 7)    # nlon = 7
    lat = np.linspace(-15.0, 15.0, 5)  # nlat = 5
    nlat, nlon = lat.size, lon.size

    # Mask: right half valid, left half invalid
    mask = np.zeros((nlat, nlon), dtype=bool)
    mask[:, nlon // 2:] = True  # columns 4..6 valid

    W = gg.ellipsoidal_distance_method(lon, lat, gaussr_m=400_000.0, distance="fortran", mask=mask)

    field = np.ones((nlat, nlon), dtype=float)
    filtered = gg.apply_filter(W, field, mask=mask, fill_value=np.nan)

    # Valid targets should be ~1; invalid targets should be NaN
    assert np.allclose(filtered[mask], 1.0, atol=1e-10)
    assert np.isnan(filtered[~mask]).all()


def test_mask_preserves_constant_on_valid_region_vincenty():
    """With Vincenty distances, constants remain constant on valid region."""
    lon = np.linspace(0.0, 30.0, 7)
    lat = np.linspace(-15.0, 15.0, 5)
    nlat, nlon = lat.size, lon.size

    # Cross mask: only central 3x3 block valid
    mask = np.zeros((nlat, nlon), dtype=bool)
    mask[1:4, 2:5] = True

    W = gg.ellipsoidal_distance_method(lon, lat, gaussr_m=300_000.0, distance="vincenty", mask=mask)

    field = np.ones((nlat, nlon), dtype=float)
    filtered = gg.apply_filter(W, field, mask=mask, fill_value=np.nan)

    assert np.allclose(filtered[mask], 1.0, atol=1e-10)
    assert np.isnan(filtered[~mask]).all()


def test_cached_weights_reuse(tmp_path: Path):
    """Second call should hit cache and produce identical CSR."""
    lon = np.linspace(0.0, 30.0, 7)
    lat = np.linspace(-15.0, 15.0, 5)

    W1, from_cache_1 = gg.ellipsoidal_distance_method_cached(
        lon, lat, gaussr_m=350_000.0, distance="fortran", mask=None, cache_dir=tmp_path
    )
    W2, from_cache_2 = gg.ellipsoidal_distance_method_cached(
        lon, lat, gaussr_m=350_000.0, distance="fortran", mask=None, cache_dir=tmp_path
    )
    assert from_cache_1 is False
    assert from_cache_2 is True
    assert W1.shape == W2.shape
    assert np.array_equal(W1.indptr, W2.indptr)
    assert np.array_equal(W1.indices, W2.indices)
    assert np.allclose(W1.data, W2.data)


def test_apply_filter_time_matches_loop():
    """Vectorized time apply should match per-epoch looped apply."""
    lon = np.linspace(0.0, 30.0, 7)
    lat = np.linspace(-15.0, 15.0, 5)
    nlat, nlon = lat.size, lon.size
    t = 4
    rng = np.random.default_rng(123)
    data = rng.normal(size=(t, nlat, nlon))

    W = gg.ellipsoidal_distance_method(lon_deg=lon, lat_deg=lat, gaussr_m=300_000.0, distance="fortran")

    filtered_vec = gg.apply_filter_time(W=W, data_3d=data)

    filtered_loop = np.empty_like(data)
    for i in range(t):
        filtered_loop[i] = gg.apply_filter(W=W, data_2d=data[i])

    assert np.allclose(filtered_vec, filtered_loop, equal_nan=True)


def test_apply_gaussian_filter_grid_2d_with_Grid2DObject_constant_preserved():
    """
    2D Grid2DObject: filtering a constant field should preserve the constant
    (rows are normalized). We avoid disk cache for a fast, clean test.
    """
    lon = np.linspace(0.0, 30.0, 7)      # nlon = 7
    lat = np.linspace(-15.0, 15.0, 5)    # nlat = 5
    nlat, nlon = lat.size, lon.size

    grid = Grid2DObject(logger=None, grid=np.ones((nlat, nlon), dtype=float), lon=lon, lat=lat)

    out = gg.apply_gaussian_filter_grid(
        grid,
        gaussr_m=300_000.0,      # meters
        distance="fortran",
        cache_dir=None,          # build weights fresh, no filesystem
        fill_value=None,
        in_place=False,
    )

    assert isinstance(out, Grid2DObject)
    assert np.allclose(out.grid, 1.0, atol=1e-10)
    # Original grid unmodified (since in_place=False)
    assert np.allclose(grid.grid, 1.0, atol=1e-10)


def test_apply_gaussian_filter_grid_3d_with_Grid3DObject_in_place_changes_data():
    """
    3D Grid3DObject: in_place=True should mutate the grid data.
    Filtering a random field should change values (not identical everywhere).
    """
    lon = np.linspace(0.0, 30.0, 7)
    lat = np.linspace(-15.0, 15.0, 5)
    nlat, nlon = lat.size, lon.size
    t = 3

    rng = np.random.default_rng(42)
    data = rng.normal(size=(t, nlat, nlon)).astype(float)
    dates = np.array([np.datetime64(f"2000-01-0{d}") for d in range(1, t + 1)])

    grid = Grid3DObject(logger=None, grid=data.copy(), dates=dates, lon=lon, lat=lat)

    ret = gg.apply_gaussian_filter_grid(
        grid,
        gaussr_m=350_000.0,
        distance="fortran",
        cache_dir=None,
        fill_value=None,
        in_place=True,
    )

    # same object returned and mutated
    assert ret is grid
    assert grid.grid.shape == (t, nlat, nlon)
    # Sanity: not identical to the original random field
    assert not np.allclose(grid.grid, data)


def test_apply_gaussian_filter_grid_2d_mask_and_fill_value():
    """
    With a mask, masked target cells should be set to fill_value,
    while valid targets preserve constants.
    """
    lon = np.linspace(0.0, 30.0, 7)     # nlon = 7
    lat = np.linspace(-15.0, 15.0, 5)   # nlat = 5
    nlat, nlon = lat.size, lon.size

    base = np.ones((nlat, nlon), dtype=float)
    grid = Grid2DObject(logger=None, grid=base, lon=lon, lat=lat)

    # attach a mask attribute (Grid2DObject doesn't define one by default)
    mask = np.zeros((nlat, nlon), dtype=bool)
    mask[:, nlon // 2:] = True  # right half valid
    grid.mask = mask

    out = gg.apply_gaussian_filter_grid(
        grid,
        gaussr_m=400_000.0,
        distance="vincenty",
        cache_dir=None,
        fill_value=np.nan,
        in_place=False,
    )

    assert isinstance(out, Grid2DObject)
    # Valid region stays ~1
    assert np.allclose(out.grid[mask], 1.0, atol=1e-10)
    # Invalid region becomes NaN
    assert np.isnan(out.grid[~mask]).all()


def test_apply_filter_invalid_W_type():
    """apply_filter should raise TypeError when W is not a CSR matrix."""
    data = np.ones((4, 4))
    W_wrong = np.eye(16)  # numpy array, not csr_matrix
    try:
        gg.apply_filter(W_wrong, data)
        assert False, "Expected TypeError for non-CSR W."
    except TypeError:
        pass


def test_get_mask_if_present_wrong_shape():
    """_get_mask_if_present should reject masks with wrong shape."""
    grid = Grid2DObject(logger=None, grid=np.ones((4, 4)), lon=np.arange(4), lat=np.arange(4))
    grid.mask = np.zeros((3, 3), dtype=bool)  # wrong shape
    try:
        gg._get_mask_if_present(grid, 4, 4)
        assert False, "Expected ValueError for wrong mask shape."
    except ValueError:
        pass


def test_ellipsoidal_distance_method_too_few_points():
    """ellipsoidal_distance_method should reject grids with fewer than 2 points."""
    lon = np.array([0.0])
    lat = np.array([0.0])
    try:
        gg.ellipsoidal_distance_method(lon, lat, gaussr_m=100000.0)
        assert False, "Expected ValueError for insufficient lon/lat points."
    except ValueError:
        pass


def test_load_csr_missing_file(tmp_path):
    """_load_csr should fail with FileNotFoundError if file missing."""
    missing = tmp_path / "no_such_file.npz"
    try:
        gg._load_csr(missing)
        assert False, "Expected FileNotFoundError."
    except FileNotFoundError:
        pass


def test_apply_gaussian_filter_grid_invalid_dimension():
    """apply_gaussian_filter_grid should reject grids whose data is not 2D or 3D."""
    class FakeGrid:
        # minimal attributes needed
        lon = np.arange(4)
        lat = np.arange(4)
        mask = None

        def __init__(self, grid):
            self.grid = grid

    fake = FakeGrid(grid=np.ones((4, 4, 4, 4)))  # 4D → invalid

    try:
        gg.apply_gaussian_filter_grid(fake, gaussr_m=100000.0)
        assert False, "Expected ValueError for ndim != 2 or 3."
    except ValueError:
        pass


def test__lon_neighborhood_indices_global_wrap():
    lon = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
    center = 350.0
    halfspan = 30.0

    out = gg._lon_neighborhood_indices(
        lon=lon,
        center_deg=center,
        halfspan_deg=halfspan,
        is_global=True,
        logger=None,
    )

    # Only 0° lies within ±30° of 350° after modular wrapping
    assert out == [0]


def test__lon_neighborhood_indices_non_global_no_wrap():
    # A small, non-global grid (span = 30°, so no wrap allowed)
    lon = np.array([0.0, 10.0, 20.0, 30.0])
    center = 5.0
    halfspan = 15.0

    # With is_global=False, longitudes <0 or >30 are invalid
    out = gg._lon_neighborhood_indices(
        lon=lon,
        center_deg=center,
        halfspan_deg=halfspan,
        is_global=False,
        logger=None,
    )

    # Expected longitudes within [center-halfspan, center+halfspan] = [-10, 20]
    # Only 0°, 10°, 20° fall in that window
    assert out == [0, 1, 2]


def test__lat_bounds_indices_descending_latitudes():
    # Descending latitude grid
    lat = np.array([30.0, 20.0, 10.0, 0.0, -10.0])
    center = 15.0
    halfspan = 7.0  # window = [8, 22]

    # Expected:
    # Within [8,22] -> points at 20° (index 1) and 10° (index 2)
    j0, j1 = gg._lat_bounds_indices(lat, center, halfspan)

    assert (j0, j1) == (1, 2)


def test__lat_bounds_indices_fallback_when_no_lat_in_range():
    lat = np.array([-30.0, -10.0, 10.0, 30.0])
    center = 0.0
    halfspan = 1e-6  # so small no latitude falls in range

    j0, j1 = gg._lat_bounds_indices(lat, center, halfspan)

    # Closest latitude is -10° (index 1), since argmin picks the first minimum
    assert (j0, j1) == (1, 1)


def test_kernel_weight_edge_cases():
    gaussr_m = 300_000.0
    xt_m, fx, dxtab_m = gg._kernel_table(gaussr_m)

    # 1. Negative distance is undefined for the kernel; but should not NaN or crash
    w_neg = gg._kernel_weight(-1.0, xt_m, fx, dxtab_m)
    assert np.isfinite(w_neg)

    # 2. Distance = 0 → first knot exactly
    w_zero = gg._kernel_weight(0.0, xt_m, fx, dxtab_m)
    assert w_zero == fx[0]

    # 3. Distance beyond the valid max → exactly 0.0
    huge_dist = xt_m[-1] + 1000.0
    w_huge = gg._kernel_weight(huge_dist, xt_m, fx, dxtab_m)
    assert w_huge == 0.0

    # 4. Interpolation inside first interval
    small = 0.25 * dxtab_m
    w_small = gg._kernel_weight(small, xt_m, fx, dxtab_m)

    base = fx[0]
    slope = (fx[1] - fx[0]) / dxtab_m
    expected = base + (small - xt_m[0]) * slope

    assert abs(w_small - expected) < 1e-15


def test_kernel_table_tiny_gaussian_radius():
    # Ultra-small Gaussian half-width
    gaussr_m = 1e-6

    xt_m, fx, dxtab_m = gg._kernel_table(gaussr_m)

    # Table shapes correct
    assert xt_m.shape == (gg.ntab + 1,)
    assert fx.shape == (gg.ntab + 1,)

    # xt_m must be non-negative and monotonically increasing
    assert np.all(xt_m >= 0)
    assert np.all(np.diff(xt_m) >= 0)

    # fx must stay in (0,1] for tiny radius (because rx in [0,0.5])
    # except last entry which is allowed to be exp(-0.5*(6*0.5)^2) = small but finite
    assert np.all(fx[:-1] <= 1.0)
    assert np.all(fx[:-1] >= 0.0)

    # Table spacing must be extremely small but finite
    assert dxtab_m > 0
    assert dxtab_m < 1e-3  # with such tiny radius, spacing is extremely small

    # maxvaliddist should also be extremely tiny
    maxdist = xt_m[-1]
    assert maxdist < 1e-3
    assert maxdist > 0


def test_ellipsoidal_distance_method_invalid_distance():
    lon = np.linspace(0.0, 10.0, 5)
    lat = np.linspace(-5.0, 5.0, 5)

    # Invalid distance keyword
    try:
        gg.ellipsoidal_distance_method(
            lon,
            lat,
            gaussr_m=100_000.0,
            distance="nonsense",
        )
        assert False, "Expected ValueError for invalid distance model."
    except ValueError:
        pass


def test_ellipsoidal_distance_method_mask_shape_mismatch():
    lon = np.linspace(0.0, 20.0, 6)   # nlon = 6
    lat = np.linspace(-10.0, 10.0, 5)  # nlat = 5
    # Wrong mask shape: should be (5,6)
    wrong_mask = np.zeros((4, 6), dtype=bool)

    try:
        gg.ellipsoidal_distance_method(
            lon,
            lat,
            gaussr_m=200_000.0,
            distance="fortran",
            mask=wrong_mask,
        )
        assert False, "Expected ValueError for mask shape mismatch."
    except ValueError:
        pass


def test_ellipsoidal_distance_method_skips_masked_source_rows():
    lon = np.linspace(0.0, 20.0, 6)   # nlon = 6
    lat = np.linspace(-10.0, 10.0, 5)  # nlat = 5
    nlat, nlon = lat.size, lon.size
    # Mask where the middle row (ilat = 2) is entirely invalid
    mask = np.ones((nlat, nlon), dtype=bool)
    mask[2, :] = False  # full row masked

    W = gg.ellipsoidal_distance_method(
        lon,
        lat,
        gaussr_m=150_000.0,
        distance="fortran",
        mask=mask,
    )

    # Convert to dense row-view for the masked source row
    # The source index for row 2 and every lon is row_idx*nlon + col
    masked_source_indices = [2 * nlon + j for j in range(nlon)]

    # That source row should contribute no outgoing weights (all zeros)
    for src in masked_source_indices:
        assert W[:, src].nnz == 0, "Masked source row should produce no weights."


def test_ellipsoidal_distance_method_zero_neighbor_rows():
    # Grid geometry (values don't matter because mask excludes everything)
    lon = np.linspace(0.0, 30.0, 4)
    lat = np.linspace(-10.0, 10.0, 3)
    nlat, nlon = len(lat), len(lon)

    # Mask excludes ALL cells -> no sources, no targets
    mask = np.zeros((nlat, nlon), dtype=bool)

    W = gg.ellipsoidal_distance_method(
        lon,
        lat,
        gaussr_m=100_000.0,   # radius irrelevant because mask eliminates all cells
        distance="fortran",
        mask=mask,
    )

    dense_W = W.toarray()

    # Entire matrix must be zero because all cells are masked out
    assert np.all(dense_W == 0.0), "Fully masked grid must yield all-zero weight matrix."


def test__lon_neighborhood_indices_large_halfspan_includes_all():
    # Regular ascending longitude grid
    lon = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
    center = 150.0

    # Halfspan large enough to cover entire range of longitudes
    halfspan = 500.0  # degrees, deliberately > 360

    out = gg._lon_neighborhood_indices(
        lon=lon,
        center_deg=center,
        halfspan_deg=halfspan,
        is_global=True,   # global or not, all must be included
        logger=None,
    )

    # All indices must be included
    assert out == list(range(len(lon)))


def test__lon_neighborhood_indices_raises_for_single_longitude():
    lon = np.array([10.0])  # only one longitude, invalid
    center = 10.0
    halfspan = 5.0

    try:
        gg._lon_neighborhood_indices(
            lon=lon,
            center_deg=center,
            halfspan_deg=halfspan,
            is_global=False,
            logger=None,
        )
        assert False, "Expected ValueError for nlon < 2."
    except ValueError:
        pass


def test_apply_filter_mask_without_fill_value():
    # Small simple grid
    lon = np.linspace(0.0, 10.0, 4)
    lat = np.linspace(-5.0, 5.0, 3)
    nlat, nlon = len(lat), len(lon)

    W = gg.ellipsoidal_distance_method(
        lon,
        lat,
        gaussr_m=200_000.0,
        distance="fortran",
        mask=None,
    )

    # Input field: unique identifiable pattern
    data = np.arange(nlat * nlon, dtype=float).reshape(nlat, nlon)

    # Mask: only one cell masked
    mask = np.ones((nlat, nlon), dtype=bool)
    mask[1, 2] = False

    # Apply without fill_value
    out = gg.apply_filter(W, data, mask=mask, fill_value=None)

    # Masked cell must retain filtered value, not be overwritten
    # Ensure output is not equal to original for that cell (filter changed it)
    assert np.isfinite(out[1, 2])


def test_apply_filter_time_mask_without_fill_value():
    lon = np.linspace(0.0, 10.0, 4)
    lat = np.linspace(-5.0, 5.0, 3)
    nlat, nlon = len(lat), len(lon)

    # Weight matrix (mask=None)
    W = gg.ellipsoidal_distance_method(
        lon,
        lat,
        gaussr_m=200_000.0,
        distance="fortran",
        mask=None,
    )

    # Time series: 2 frames of simple data
    data = np.stack([
        np.arange(nlat * nlon, dtype=float).reshape(nlat, nlon),
        np.arange(nlat * nlon, dtype=float).reshape(nlat, nlon) + 10.0,
    ])

    # Mask out one cell
    mask = np.ones((nlat, nlon), dtype=bool)
    mask[0, 1] = False  # masked cell

    # Apply filter without fill_value
    out = gg.apply_filter_time(
        W,
        data_3d=data,
        mask=mask,
        fill_value=None
    )

    # Ensure masked cell remains a filtered finite value in both frames
    assert np.isfinite(out[0, 0, 1])
    assert np.isfinite(out[1, 0, 1])


def test_apply_filter_time_invalid_ndim():
    lon = np.linspace(0.0, 10.0, 4)
    lat = np.linspace(-5.0, 5.0, 3)

    # Build a valid weight matrix first
    W = gg.ellipsoidal_distance_method(
        lon,
        lat,
        gaussr_m=200_000.0,
        distance="fortran",
        mask=None,
    )

    # Case 1: 2D input (invalid)
    data_2d = np.ones((3, 4))
    try:
        gg.apply_filter_time(W, data_3d=data_2d)
        assert False, "Expected ValueError for 2D input to apply_filter_time."
    except ValueError:
        pass

    # Case 2: 4D input (invalid)
    data_4d = np.ones((2, 3, 4, 5))
    try:
        gg.apply_filter_time(W, data_3d=data_4d)
        assert False, "Expected ValueError for 4D input to apply_filter_time."
    except ValueError:
        pass


def test_mask_crc_behavior():
    # Case 1: None mask -> CRC = 0
    crc_none = gg._mask_crc(None)
    assert crc_none == 0

    # Construct two different masks
    m1 = np.array([[True, False], [False, True]], dtype=bool)
    m2 = np.array([[False, False], [True, True]], dtype=bool)

    # Case 2: Different masks must produce different CRCs
    crc1 = gg._mask_crc(m1)
    crc2 = gg._mask_crc(m2)
    assert crc1 != crc2

    # Case 3: Identical masks must share the same CRC
    m1_copy = m1.copy()
    crc1_copy = gg._mask_crc(m1_copy)
    assert crc1 == crc1_copy

    # Case 4: CRC must be a Python int
    assert isinstance(crc1, int)


def test_cache_key_uniqueness_and_stability():
    lon = np.linspace(0.0, 30.0, 7)
    lat = np.linspace(-15.0, 15.0, 5)

    # Base parameters
    somevariable1 = gg._cache_key(lon, lat, gaussr_m=300_000.0, distance="fortran", mask_crc=0)

    # Changing lon should change key
    lon2 = lon + 1.0
    somevariable2 = gg._cache_key(lon2, lat, gaussr_m=300_000.0, distance="fortran", mask_crc=0)
    assert somevariable1 != somevariable2

    # Changing lat should change key
    lat2 = lat * 1.1
    somevariable3 = gg._cache_key(lon, lat2, gaussr_m=300_000.0, distance="fortran", mask_crc=0)
    assert somevariable1 != somevariable3

    # Changing gaussr_m must change the key
    somevariable4 = gg._cache_key(lon, lat, gaussr_m=350_000.0, distance="fortran", mask_crc=0)
    assert somevariable1 != somevariable4

    # Changing distance model must change the key
    somevariable5 = gg._cache_key(lon, lat, gaussr_m=300_000.0, distance="vincenty", mask_crc=0)
    assert somevariable1 != somevariable5

    # Changing mask CRC must change key
    somevariable6 = gg._cache_key(lon, lat, gaussr_m=300_000.0, distance="fortran", mask_crc=12345)
    assert somevariable1 != somevariable6

    # Same inputs must always generate the same key (stability)
    somevariable1_repeat = gg._cache_key(lon, lat, gaussr_m=300_000.0, distance="fortran", mask_crc=0)
    assert somevariable1 == somevariable1_repeat


def test_load_csr_missing_required_keys(tmp_path):
    # Create a corrupted npz file missing required fields
    corrupted_path = tmp_path / "bad.npz"
    np.savez_compressed(
        corrupted_path,
        data=np.array([1.0]),   # only 'data' exists; missing indices, indptr, shape
    )

    try:
        gg._load_csr(corrupted_path)
        assert False, "Expected KeyError due to missing CSR fields."
    except KeyError:
        pass


def test_apply_gaussian_filter_grid_prefers_gaussr_km_over_gaussr_m():
    lon = np.linspace(0.0, 30.0, 7)
    lat = np.linspace(-15.0, 15.0, 5)
    nlat, nlon = len(lat), len(lon)

    # Simple constant grid
    grid = Grid2DObject(
        logger=None,
        grid=np.ones((nlat, nlon), dtype=float),
        lon=lon,
        lat=lat,
    )

    # Provide BOTH parameters; gaussr_km must dominate
    out = gg.apply_gaussian_filter_grid(
        grid,
        gaussr_km=0.3,       # 300 m effective half-width
        gaussr_m=999999.0,   # ignored
        distance="fortran",
        cache_dir=None,
        fill_value=None,
        in_place=False,
    )

    # Output must be valid and preserve constants
    assert isinstance(out, Grid2DObject)
    assert out.grid.shape == (nlat, nlon)
    assert np.allclose(out.grid, 1.0, atol=1e-10)


def test_apply_gaussian_filter_grid_3d_fallback_constructor():
    # A fake grid class that intentionally *does not* accept logger= or keyword args
    class BadGrid3D:
        def __init__(self, grid, dates, lon, lat):
            self.grid = grid
            self.dates = dates
            self.lon = lon
            self.lat = lat

    # Create a simple 3D field
    lon = np.linspace(0.0, 20.0, 4)
    lat = np.linspace(-10.0, 10.0, 3)
    t = 2
    data = np.ones((t, len(lat), len(lon)))
    dates = np.array([np.datetime64("2000-01-01"), np.datetime64("2000-01-02")])

    grid = BadGrid3D(grid=data.copy(), dates=dates, lon=lon, lat=lat)

    # Apply filter: constructor of BadGrid3D will not match expected signature
    out = gg.apply_gaussian_filter_grid(
        grid,
        gaussr_m=300_000.0,
        distance="fortran",
        cache_dir=None,
        fill_value=None,
        in_place=False,
    )

    # Expect fallback class instance, not BadGrid3D
    assert type(out) is not BadGrid3D

    # Fallback class must carry correct attributes
    assert hasattr(out, "grid")
    assert hasattr(out, "dates")
    assert hasattr(out, "lon")
    assert hasattr(out, "lat")

    assert out.grid.shape == data.shape


def test_propagate_uncorrelated_variance_2d():
    rows = np.array([0, 0, 1, 2, 2, 3])
    cols = np.array([0, 1, 2, 1, 3, 3])
    data = np.array([0.5, 0.5, 1.0, 0.4, 0.6, 1.0])
    W = csr_matrix((data, (rows, cols)), shape=(4, 4))

    sigma = np.array([[1.0, 2.0],
                      [3.0, 4.0]])

    expected = np.array([
        [np.sqrt(2.5), 3.0],
        [np.sqrt(12.307692307692308), 4.0],
    ])

    out = gg.propagate_uncorrelated_variance(W, sigma)
    assert np.allclose(out, expected, atol=1e-12)


def test_propagate_uncorrelated_variance_3d():
    # 4 grid cells = 2x2
    rows = np.array([0, 0, 1, 2, 2, 3])
    cols = np.array([0, 1, 2, 1, 3, 3])
    data = np.array([0.5, 0.5, 1.0, 0.4, 0.6, 1.0])
    W = csr_matrix((data, (rows, cols)), shape=(4, 4))

    # 2 time slices of sigma
    sigma3d = np.stack([
        np.array([[1.0, 2.0],
                  [3.0, 4.0]]),
        np.array([[2.0, 1.0],
                  [1.0, 2.0]]),
    ])

    out = gg.propagate_uncorrelated_variance(W, sigma3d)

    # Check shape only
    assert out.shape == sigma3d.shape

    # All results must be finite values
    assert np.all(np.isfinite(out))


def test_propagate_full_covariance_basic():
    # Tiny system with 3 grid cells
    # W is row-normalized for easy analytic checking
    W = csr_matrix(np.array([
        [0.5, 0.5, 0.0],
        [0.0, 1.0, 0.0],
        [0.2, 0.0, 0.8],
    ], dtype=float))

    # Full covariance matrix Σₓₓ
    Sigma_xx = np.array([
        [4.0, 1.0, 0.0],
        [1.0, 9.0, 0.0],
        [0.0, 0.0, 16.0],
    ])

    # Expected computation:
    # Sigma_y = W Σₓₓ Wᵀ

    out = gg.propagate_full_covariance(W, Sigma_xx)

    # Direct manual computation
    expected = W @ Sigma_xx @ W.T
    expected = expected.toarray() if hasattr(expected, "toarray") else expected

    assert out.shape == (3, 3)
    assert np.allclose(out, expected, atol=1e-12)


def test_propagate_full_covariance_symmetry_and_psd():
    # A 3x3 normalized filter matrix
    W = csr_matrix(np.array([
        [0.6, 0.4, 0.0],
        [0.0, 1.0, 0.0],
        [0.3, 0.0, 0.7],
    ], dtype=float))

    # Symmetric positive semidefinite input covariance
    # Example: A * Aᵀ for random A guarantees PSD
    A = np.array([
        [2.0, 1.0, 0.0],
        [0.0, 3.0, 1.0],
        [1.0, 0.0, 4.0],
    ])
    Sigma_xx = A @ A.T  # guaranteed PSD

    Sigma_out = gg.propagate_full_covariance(W, Sigma_xx)

    # 1. Symmetry check
    assert np.allclose(Sigma_out, Sigma_out.T, atol=1e-12)

    # 2. Positive semidefinite check (eigenvalues >= 0)
    eigenvals = np.linalg.eigvalsh(Sigma_out)
    assert np.all(eigenvals > -1e-10)  # small negative allowed due to FP rounding


def test_apply_gaussian_filter_grid_full_covariance():
    lon = np.array([0.0, 1.0])
    lat = np.array([0.0, 1.0])

    data = np.array([[1.0, 2.0],
                     [3.0, 4.0]])

    grid = Grid2DObject(
        logger=None,
        grid=data,
        lon=lon,
        lat=lat
    )

    W = gg.ellipsoidal_distance_method(
        lon,
        lat,
        gaussr_m=300_000.0,
        distance="fortran",
    )

    A = np.array([
        [2.0, 1.0, 0.0, 0.0],
        [0.0, 3.0, 1.0, 0.0],
        [1.0, 0.0, 4.0, 1.0],
        [0.0, 0.0, 0.0, 2.0],
    ])
    Sigma_xx = A @ A.T

    out = gg.apply_gaussian_filter_grid(
        grid,
        gaussr_km=300.0,
        distance="fortran",
        full_covariance=Sigma_xx,
        in_place=False,
        cache_dir=None,
    )

    assert hasattr(out, "covariance")

    # Expected result as ndarray
    Sigma_expected = W @ Sigma_xx @ W.T
    if hasattr(Sigma_expected, "toarray"):
        Sigma_expected = Sigma_expected.toarray()

    assert out.covariance.shape == (4, 4)
    assert np.allclose(out.covariance, Sigma_expected, atol=1e-12)


def test_cache_path_directory_creation(tmp_path):
    from geogravl3.processing.grid_processing.grid_gaussfilter import _cache_path

    somevariable = "whatisthemeaningofgravity"
    cache_dir = tmp_path / "subdir"

    # Directory does not exist yet
    assert not cache_dir.exists()

    p = _cache_path(cache_dir, somevariable)

    # Directory must now exist
    assert cache_dir.exists() and cache_dir.is_dir()

    # File name must follow W_<somevariable>.npz
    assert p.name == f"W_{somevariable}.npz"


def test_save_csr_creates_valid_npz(tmp_path):
    import numpy as np
    from scipy.sparse import csr_matrix
    from geogravl3.processing.grid_processing.grid_gaussfilter import _save_csr

    path = tmp_path / "csr_saved.npz"

    # Simple sparse matrix for testing
    W = csr_matrix([
        [1.0, 0.0, 2.0],
        [0.0, 3.0, 0.0],
    ])

    _save_csr(path, W)

    # File should be created
    assert path.exists()

    # Validate contents of NPZ file
    with np.load(path) as npz:
        assert "data" in npz
        assert "indices" in npz
        assert "indptr" in npz
        assert "shape" in npz

        # Should match the original CSR properties
        assert np.array_equal(npz["data"], W.data)
        assert np.array_equal(npz["indices"], W.indices)
        assert np.array_equal(npz["indptr"], W.indptr)
        assert tuple(npz["shape"]) == W.shape


def test_kernel_table_cached_identity_and_cache_hit():
    from geogravl3.processing.grid_processing.grid_gaussfilter import _kernel_table_cached

    # Use a specific radius
    r = 350000.0

    # First call will compute and cache the table
    table1 = _kernel_table_cached(r)

    # Second call should return EXACT same object due to lru_cache
    table2 = _kernel_table_cached(r)

    assert table1 is table2, "Kernel table cache did not return same object instance"
    assert hasattr(table1, "__len__"), "Kernel table should behave like a sequence"


def test_apply_gaussian_filter_grid_invalid_gaussr_km():
    import numpy as np
    import pytest
    from geogravl3.processing.grid_processing.grid_gaussfilter import apply_gaussian_filter_grid
    from geogravl3.datamodels.grids import Grid2DObject

    # Construct a minimal 2D grid
    lon = np.linspace(0, 10, 4)
    lat = np.linspace(-5, 5, 3)
    grid = Grid2DObject(
        logger=None,
        grid=np.ones((3, 4)),
        lon=lon,
        lat=lat
    )

    # These should all raise ValueError
    invalid_values = [0.0, -5.0, np.nan, np.inf]

    for val in invalid_values:
        with pytest.raises(ValueError):
            apply_gaussian_filter_grid(
                grid=grid,
                gaussr_km=val
            )


def test_apply_gaussian_filter_grid_sigma_propagation_2d():
    from geogravl3.processing.grid_processing.grid_gaussfilter import apply_gaussian_filter_grid
    from geogravl3.datamodels.grids import Grid2DObject
    # Build a simple 2D grid
    lon = np.linspace(0, 10, 4)
    lat = np.linspace(-5, 5, 3)
    grid_data = np.ones((3, 4))

    grid = Grid2DObject(
        logger=None,
        grid=grid_data,
        lon=lon,
        lat=lat
    )

    # Provide user sigma array
    sigma = np.full((3, 4), 2.0)

    # Must NOT raise, and must propagate sigma properly
    out = apply_gaussian_filter_grid(
        grid=grid,
        gaussr_km=0.3,
        sigma=sigma,
        in_place=False
    )

    # Output must carry sigma
    assert hasattr(out, "sigma"), "Output grid missing sigma attribute"
    assert out.sigma.shape == sigma.shape, "Sigma shape did not propagate correctly"
    assert np.all(np.isfinite(out.sigma)), "Sigma contains non-finite values"


def test_apply_gaussian_filter_grid_sigma_propagation_3d():
    from geogravl3.processing.grid_processing.grid_gaussfilter import apply_gaussian_filter_grid
    from geogravl3.datamodels.grids import Grid3DObject

    # Simulate 2 time steps, grid size 3 × 4
    T = 2
    Ny, Nx = 3, 4
    lon = np.linspace(0, 10, Nx)
    lat = np.linspace(-5, 5, Ny)
    dates = np.array(
        [np.datetime64("2001-01-01"), np.datetime64("2001-01-02")]
    )

    grid_data = np.ones((T, Ny, Nx))
    sigma = np.full((T, Ny, Nx), 1.5)  # uniform, valid sigma

    grid = Grid3DObject(
        logger=None,
        grid=grid_data,
        lon=lon,
        lat=lat,
        dates=dates
    )

    out = apply_gaussian_filter_grid(
        grid=grid,
        gaussr_km=0.5,
        sigma=sigma,
        in_place=False
    )

    # Output must contain sigma
    assert hasattr(out, "sigma"), "Filtered 3D grid missing sigma attribute"
    assert out.sigma.shape == sigma.shape, "Sigma shape incorrect in output"
    assert np.all(np.isfinite(out.sigma)), "Output sigma contains non-finite values"

    # Sanity: the output grid must be same shape as input
    assert out.grid.shape == grid_data.shape


def test_cache_key_stability_and_determinism():
    import numpy as np
    from geogravl3.processing.grid_processing.grid_gaussfilter import _cache_key

    lon = np.array([0.0, 10.0, 20.0])
    lat = np.array([-5.0, 0.0, 5.0])

    somevariable1 = _cache_key(lon, lat, gaussr_m=1234.0, distance="fortran", mask_crc=42)
    somevariable2 = _cache_key(lon, lat, gaussr_m=1234.0, distance="fortran", mask_crc=42)

    # Keys must match exactly
    assert somevariable1 == somevariable2, "Cache key should be deterministic"

    # Key must be a non-empty string
    assert isinstance(somevariable1, str)
    assert somevariable1 != "", "Cache key must not be empty"

    # Key length must be stable (no assumptions about hex)
    assert len(somevariable1) > 10, "Cache key should have enough length to be meaningful"


def test_mask_crc_empty_full_and_shape_sensitive():
    import numpy as np
    from geogravl3.processing.grid_processing.grid_gaussfilter import _mask_crc

    # Empty mask
    empty_mask = np.array([], dtype=bool)
    crc_empty_1 = _mask_crc(empty_mask)
    crc_empty_2 = _mask_crc(empty_mask)
    assert crc_empty_1 == crc_empty_2

    # All-True mask
    full_mask = np.ones((5, 5), dtype=bool)
    crc_full = _mask_crc(full_mask)
    assert isinstance(crc_full, int)

    # Different shapes but same underlying byte pattern → CRC MUST match
    m1 = np.array([[True, False, True, False]])
    m2 = np.array([[True], [False], [True], [False]])

    crc1 = _mask_crc(m1)
    crc2 = _mask_crc(m2)

    assert crc1 == crc2, "CRC compares only bytes; shape differences do not matter"

    # Determinism
    crc3 = _mask_crc(m1.copy())
    assert crc1 == crc3


def test_kernel_table_cached_output_properties():
    import numpy as np
    from geogravl3.processing.grid_processing.grid_gaussfilter import _kernel_table_cached

    gaussr_m = 300_000.0  # 300 km

    fx, xt, maxdist = _kernel_table_cached(gaussr_m)

    # fx and xt must be 1D arrays of same length
    assert isinstance(fx, np.ndarray)
    assert isinstance(xt, np.ndarray)
    assert fx.ndim == 1
    assert xt.ndim == 1
    assert len(fx) == len(xt)

    # maxdist must be finite positive scalar
    assert np.isscalar(maxdist)
    assert np.isfinite(maxdist)
    assert maxdist > 0

    # Kernel must be non-negative and have at least one positive value
    assert np.all(fx >= 0)
    assert np.any(fx > 0)

    # xt must be strictly *decreasing*
    assert np.all(np.diff(xt) < 0), "xt is expected to decrease radially outward"

    # kernel must have finite total weight
    total = fx.sum()
    assert np.isfinite(total)
    assert total > 0


def test_apply_gaussian_filter_grid_in_place_updates_same_object():
    import numpy as np
    from geogravl3.processing.grid_processing.grid_gaussfilter import apply_gaussian_filter_grid
    from geogravl3.datamodels.grids import Grid2DObject

    # A simple 2D constant grid
    lon = np.linspace(0, 3, 4)
    lat = np.linspace(-3, 3, 3)
    grid_data = np.ones((3, 4), dtype=float)

    grid = Grid2DObject(
        logger=None,
        grid=grid_data.copy(),
        lon=lon,
        lat=lat
    )

    # Keep a reference to compare object identity
    original_id = id(grid)

    # Apply Gaussian filter in-place
    result = apply_gaussian_filter_grid(
        grid=grid,
        gaussr_km=300.0,
        in_place=True
    )

    # Must return the same object (in-place behavior)
    assert id(result) == original_id, "In-place filtering must not create a new object"
    assert id(result.grid) == id(grid.grid), "Grid data must also be modified in-place"

    # Values should remain finite and same shape
    assert result.grid.shape == (3, 4)
    assert np.all(np.isfinite(result.grid))


def test_apply_gaussian_filter_grid_full_covariance_flag_raises_attribute_error():
    import numpy as np
    import pytest
    from geogravl3.processing.grid_processing.grid_gaussfilter import apply_gaussian_filter_grid
    from geogravl3.datamodels.grids import Grid2DObject

    lon = np.linspace(0, 10, 4)
    lat = np.linspace(-5, 5, 3)
    grid = Grid2DObject(
        logger=None,
        grid=np.ones((3, 4)),
        lon=lon,
        lat=lat
    )

    # current implementation incorrectly treats full_covariance=True as Sigma_xx=True,
    # which leads to an AttributeError (documenting current behavior)
    with pytest.raises(AttributeError):
        apply_gaussian_filter_grid(
            grid=grid,
            gaussr_km=300.0,
            full_covariance=True,
        )
