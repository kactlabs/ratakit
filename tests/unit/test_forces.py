import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import lpmv

from ratakit import (
    EARTH,
    DataError,
    Drag,
    Epoch,
    EpochArray,
    Frame,
    HarmonicGravity,
    PointMassGravity,
    PropagationError,
    SolarRadiationPressure,
    ThirdBody,
    moon_position,
    sun_position,
)
from ratakit._impl import atmosphere
from ratakit._impl.gravity import GravityField, HarmonicEvaluator, load_egm96, parse_gfc
from ratakit._impl.shadow import limb_apparent_radius, shadow_angles, sunlight_fraction
from ratakit.frames import rotation
from ratakit.propagation.forces import SOLAR_PRESSURE_1AU, ForceEnvironment

EPOCH = Epoch.from_iso("2024-03-01T12:00:00")
ENV = ForceEnvironment(EPOCH, -3600.0, 2 * 86400.0)
R_SUN = 6.957e8

GFC = """\
modelname TEST
earth_gravity_constant 3.986004415D+14
radius 6378136.3
max_degree 3
norm fully_normalized
end_of_head
gfc 0 0 1.0 0.0
gfc 2 0 -4.84165371736e-04 0.0
gfc 2 2 2.43914352398e-06 -1.40016683654e-06
gfc 3 1 2.02998882184e-06 2.48513158716e-07
"""


# ---- gravity field files ---------------------------------------------------------------------
def test_parse_gfc_reads_header_and_coefficients() -> None:
    field = parse_gfc(GFC)
    assert (field.name, field.degree, field.order) == ("TEST", 3, 2)
    assert field.gm_m3s2 == 3.986004415e14 and field.radius_m == 6378136.3
    assert field.c[2, 0] == -4.84165371736e-04 and field.s[2, 2] == -1.40016683654e-06
    assert field.c[1, 0] == 0.0  # absent rows are zero
    assert parse_gfc(GFC, max_degree=2).degree == 2


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (GFC.replace("radius 6378136.3\n", ""), "radius"),
        (GFC.replace("fully_normalized", "unnormalized"), "normalization"),
        (GFC + "gfc 4 x 1.0 0.0\n", "line 11"),
        (GFC + "gfc 2 3 1.0 0.0\n", "invalid degree/order"),
        (GFC.split("end_of_head")[0] + "end_of_head\n", "no coefficients"),
        (GFC.replace("radius 6378136.3", "radius -1"), "positive"),
        (GFC.replace("radius 6378136.3", "radius abc"), "not a number"),
    ],
)
def test_parse_gfc_errors(text: str, match: str) -> None:
    with pytest.raises(DataError, match=match):
        parse_gfc(text)


def test_bundled_egm96() -> None:
    field = load_egm96()
    assert (field.name, field.degree, field.order) == ("EGM96", 70, 70)
    assert field.c[2, 0] == pytest.approx(-0.484165371736e-3)
    assert field.gm_m3s2 == 3.986004415e14 and field.radius_m == 6378136.3
    small = field.truncated(8, 4)
    assert small.degree == 8 and not small.c[:, 5:].any() and small.c[8, 4] == field.c[8, 4]
    with pytest.raises(DataError):
        field.truncated(80, 80)
    with pytest.raises(DataError):
        field.truncated(4, 5)


# ---- Holmes-Featherstone acceleration ------------------------------------------------------------
def _potential(field: GravityField, pos: np.ndarray) -> float:
    """Independent potential from SciPy's associated Legendre functions."""
    r = float(np.linalg.norm(pos))
    sin_lat, lon = pos[2] / r, math.atan2(pos[1], pos[0])
    total = 0.0
    for n in range(field.degree + 1):
        for m in range(min(n, field.order) + 1):
            norm = math.sqrt(
                (2 - (m == 0)) * (2 * n + 1) * math.factorial(n - m) / math.factorial(n + m)
            )
            p = norm * (-1) ** m * lpmv(m, n, sin_lat)  # remove the Condon-Shortley phase
            harmonic = field.c[n, m] * math.cos(m * lon) + field.s[n, m] * math.sin(m * lon)
            total += (field.radius_m / r) ** (n + 1) * p * harmonic
    return field.gm_m3s2 / field.radius_m * total


def test_acceleration_is_the_gradient_of_the_potential() -> None:
    field = load_egm96().truncated(8, 8)
    evaluator = HarmonicEvaluator(field)
    rng = np.random.default_rng(3)
    for _ in range(5):
        pos = rng.normal(size=3)
        pos *= rng.uniform(6.6e6, 3e7) / np.linalg.norm(pos)
        numeric = np.array(
            [(_potential(field, pos + e) - _potential(field, pos - e)) / 2.0 for e in np.eye(3)]
        )
        assert np.linalg.norm(evaluator.acceleration(pos) - numeric) < 2e-8 * np.linalg.norm(
            numeric
        )


def test_j2_matches_the_closed_form() -> None:
    field = load_egm96().truncated(2, 0)
    r = np.array([6.9e6, 1.0e6, 2.0e6])
    rn = float(np.linalg.norm(r))
    j2 = -field.c[2, 0] * math.sqrt(5.0)
    k = 1.5 * j2 * (field.radius_m / rn) ** 2
    zz = r[2] ** 2 / rn**2
    expected = (
        -field.gm_m3s2 * r / rn**3 * np.array([1 + k * (1 - 5 * zz)] * 2 + [1 + k * (3 - 5 * zz)])
    )
    got = HarmonicEvaluator(field).acceleration(r)
    assert np.linalg.norm(got - expected) < 1e-14 * np.linalg.norm(expected)


def test_acceleration_is_finite_at_the_poles_and_rejects_the_origin() -> None:
    evaluator = HarmonicEvaluator(load_egm96().truncated(20, 20))
    for pos in ([0.0, 0.0, 7e6], [0.0, 0.0, -7e6]):
        acc = evaluator.acceleration(pos)
        assert np.isfinite(acc).all() and abs(acc[2]) == pytest.approx(8.11, abs=0.01)
    with pytest.raises(DataError):
        evaluator.acceleration([0.0, 0.0, 0.0])


# ---- force environment -----------------------------------------------------------------------
def test_environment_interpolates_rotation_and_ephemerides() -> None:
    t = 4321.0  # between nodes
    state = ENV.at(t)
    exact, _ = rotation(Frame.GCRF, Frame.ITRF, EPOCH + t)
    assert np.abs(state.rotation - exact[0]).max() < 1e-11  # 0.07 mm at LEO
    assert state.rotation is state.rotation  # cached
    one = EpochArray.from_epochs([EPOCH + t])
    np.testing.assert_allclose(state.sun, sun_position(one)[0], rtol=1e-9)
    np.testing.assert_allclose(state.moon, moon_position(one)[0], rtol=1e-9)
    assert np.linalg.norm(state.earth_rotation_vector) == pytest.approx(7.2921e-5, rel=1e-4)
    with pytest.raises(PropagationError, match="outside"):
        ENV.at(10 * 86400.0)


# ---- individual forces -----------------------------------------------------------------------
R_LEO = np.array([6.9e6, 0.0, 0.0])
V_LEO = np.array([0.0, 7.6e3, 0.0])


def test_point_mass_and_harmonic_central_term() -> None:
    a = PointMassGravity().acceleration(ENV.at(0.0), R_LEO, V_LEO)
    np.testing.assert_allclose(a, -EARTH.gm_m3s2 / 6.9e6**2 * np.array([1, 0, 0]))
    monopole = HarmonicGravity(0, 0).acceleration(ENV.at(0.0), R_LEO, V_LEO)
    np.testing.assert_allclose(monopole, a, rtol=1e-14, atol=1e-15)


def test_harmonic_gravity_field_sources(tmp_path: Path) -> None:
    path = tmp_path / "test.gfc"
    path.write_text(GFC)
    from_file = HarmonicGravity(2, 2, field=path)
    assert from_file.field.name == "test" and from_file.field.degree == 2
    from_object = HarmonicGravity(3, 2, field=parse_gfc(GFC))
    assert from_object.field.order == 2
    with pytest.raises(DataError):
        HarmonicGravity(2, field=tmp_path / "missing.gfc")
    with pytest.raises(DataError):
        HarmonicGravity(71)


def test_drag_opposes_the_relative_velocity_with_the_expected_magnitude() -> None:
    drag = Drag(area_m2=2.0, cd=2.2, mass_kg=100.0)
    state = ENV.at(0.0)
    a = drag.acceleration(state, R_LEO, V_LEO)
    v_rel = V_LEO - np.cross(state.earth_rotation_vector, R_LEO)
    rho = drag.density(state, R_LEO)
    assert 1e-13 < rho < 1e-11  # about 520 km
    np.testing.assert_allclose(a, -0.5 * rho * 2.2 * 2.0 / 100.0 * np.linalg.norm(v_rel) * v_rel)
    exponential = Drag(2.0, 2.2, 100.0, model="exponential")
    assert 1e-13 < exponential.density(state, R_LEO) < 1e-11
    high = np.array([8.0e6, 0.0, 0.0])
    assert not Drag(2.0, 2.2, 100.0).acceleration(state, high, V_LEO).any()  # above 1000 km


@pytest.mark.parametrize(
    "kwargs",
    [{"area_m2": 0.0}, {"cd": -1.0}, {"mass_kg": 0.0}, {"model": "jacchia"}, {"n": 7.0}],
)
def test_drag_validation(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {"area_m2": 1.0, "cd": 2.2, "mass_kg": 10.0}
    base.update(kwargs)
    with pytest.raises(PropagationError):
        Drag(**base)  # type: ignore[arg-type]


def test_srp_points_away_from_the_sun_and_vanishes_in_umbra() -> None:
    srp = SolarRadiationPressure(area_m2=2.0, cr=1.5, mass_kg=100.0)
    state = ENV.at(0.0)
    sun_dir = state.sun / np.linalg.norm(state.sun)
    lit = 6.9e6 * sun_dir
    a = srp.acceleration(state, lit, V_LEO)
    assert np.dot(a, sun_dir) < 0
    expected = SOLAR_PRESSURE_1AU * 1.5 * 2.0 / 100.0
    assert np.linalg.norm(a) == pytest.approx(expected, rel=0.04)  # distance factor (AU / d)^2
    assert not srp.acceleration(state, -lit, V_LEO).any()
    no_shadow = SolarRadiationPressure(2.0, 1.5, 100.0, shadow=None)
    assert np.linalg.norm(no_shadow.acceleration(state, -lit, V_LEO)) > 0
    assert no_shadow.event_functions() == []


def test_srp_event_functions_change_sign_at_the_shadow_boundaries() -> None:
    srp = SolarRadiationPressure(2.0, 1.5, 100.0)
    umbra, penumbra = srp.event_functions()
    state = ENV.at(0.0)
    sun_dir = state.sun / np.linalg.norm(state.sun)
    lit, dark = 6.9e6 * sun_dir, -6.9e6 * sun_dir
    assert umbra(state, lit) > 0 and penumbra(state, lit) > 0
    assert umbra(state, dark) < 0 and penumbra(state, dark) < 0


@pytest.mark.parametrize(
    "kwargs", [{"area_m2": 0.0}, {"cr": 0.0}, {"mass_kg": -1.0}, {"shadow": "cylindrical"}]
)
def test_srp_validation(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {"area_m2": 1.0, "cr": 1.5, "mass_kg": 10.0}
    base.update(kwargs)
    with pytest.raises(PropagationError):
        SolarRadiationPressure(**base)  # type: ignore[arg-type]


def test_third_body_is_the_tidal_acceleration() -> None:
    state = ENV.at(0.0)
    for name, body in (("sun", state.sun), ("moon", state.moon)):
        force = ThirdBody(name)  # type: ignore[arg-type]
        d = float(np.linalg.norm(body))
        toward = 6.9e6 * body / d
        a = force.acceleration(state, toward, V_LEO)
        # Near the line to the body the tide pulls outward with about 2 GM r / d^3
        assert np.dot(a, body) > 0
        assert np.linalg.norm(a) == pytest.approx(2 * force._gm * 6.9e6 / d**3, rel=0.06)
    with pytest.raises(PropagationError):
        ThirdBody("jupiter")  # type: ignore[arg-type]


# ---- shadow geometry -------------------------------------------------------------------------
SUN_FAR = np.array([1.496e11, 0.0, 0.0])


def test_sunlight_fraction_regions() -> None:
    assert sunlight_fraction([7e6, 0, 0], SUN_FAR, EARTH.eq_radius_m, R_SUN) == 1.0
    assert sunlight_fraction([-7e6, 0, 0], SUN_FAR, EARTH.eq_radius_m, R_SUN) == 0.0
    assert sunlight_fraction([1e6, 0, 0], SUN_FAR, EARTH.eq_radius_m, R_SUN) == 0.0  # inside
    ys = np.linspace(6.30e6, 6.45e6, 400)
    fractions = [sunlight_fraction([-7e6, y, 0], SUN_FAR, EARTH.eq_radius_m, R_SUN) for y in ys]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0
    assert np.all(np.diff(fractions) >= -1e-12)  # monotone through the penumbra
    assert any(0.0 < f < 1.0 for f in fractions)


def test_annular_eclipse_by_a_small_occulter() -> None:
    # A 100 km body 1e6 km away, seen exactly in front of the Sun: a ring of sunlight remains.
    fraction = sunlight_fraction([-1e9, 0, 0], SUN_FAR, 1e5, R_SUN)
    a, b = math.asin(R_SUN / (1.496e11 + 1e9)), math.asin(1e5 / 1e9)
    assert fraction == pytest.approx(1.0 - (b / a) ** 2, rel=1e-6)


def test_limb_radius_of_sphere_and_spheroid() -> None:
    r = np.array([5e6, 2e6, 4e6])
    sphere = limb_apparent_radius(r, SUN_FAR, EARTH.eq_radius_m, 0.0)
    assert sphere == pytest.approx(math.asin(EARTH.eq_radius_m / np.linalg.norm(r)), rel=1e-12)
    oblate = limb_apparent_radius(r, SUN_FAR, EARTH.eq_radius_m, EARTH.flattening)
    polar = math.asin(EARTH.polar_radius_m / np.linalg.norm(r))
    assert polar < oblate < sphere
    aligned = limb_apparent_radius(
        np.array([7e6, 0, 0]), np.array([1.0, 0, 0]), EARTH.eq_radius_m, 0.0
    )
    assert aligned == pytest.approx(math.asin(EARTH.eq_radius_m / 7e6), rel=1e-12)
    with pytest.raises(ValueError):
        shadow_angles([1e6, 0, 0], SUN_FAR, EARTH.eq_radius_m, R_SUN)


# ---- atmosphere models -----------------------------------------------------------------------
def test_harris_priester_profile() -> None:
    table = atmosphere._HP_TABLE
    for h, rho_min, rho_max in table[::7]:
        assert atmosphere.harris_priester_density(h, -1.0) == pytest.approx(rho_min, rel=1e-12)
        assert atmosphere.harris_priester_density(h, 1.0) == pytest.approx(rho_max, rel=1e-12)
    mid = atmosphere.harris_priester_density(400e3, 0.0, n=2.0)
    assert mid == pytest.approx(table[24, 1] + 0.5 * (table[24, 2] - table[24, 1]), rel=1e-12)
    assert atmosphere.harris_priester_density(50e3, 1.0) == table[0, 2]  # clamped at 100 km
    assert atmosphere.harris_priester_density(1.2e6, 1.0) == 0.0


def test_exponential_profile() -> None:
    assert atmosphere.exponential_density(0.0) == 1.225
    assert atmosphere.exponential_density(400e3) == pytest.approx(3.725e-12)
    assert atmosphere.exponential_density(450e3) < atmosphere.exponential_density(449e3)
    assert atmosphere.exponential_density(1.5e6) > 0.0
