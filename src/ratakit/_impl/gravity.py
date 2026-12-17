"""Spherical-harmonic gravity: ICGEM file parsing and the Holmes-Featherstone acceleration.

The geopotential is

    V = (GM / R) sum_n (R / r)^(n+1) sum_m Pbar_nm(sin phi) (Cbar_nm cos m lam + Sbar_nm sin m lam)

for degrees n = 0..N and orders m = 0..n,

with fully normalized coefficients. Legendre functions follow the forward-column recursion of
Holmes and Featherstone (2002, J. Geodesy 76, 279-299). They are scaled as
``Pbar_nm = cos(phi)^m Q_nm(sin phi)``, so ``Q_nm`` is a polynomial in ``sin phi`` and
``cos(phi)^m (cos m lam, sin m lam)`` is the real and imaginary part of ``((x + i y) / r)^m``.
This makes the acceleration free of the singularity at the poles. The recursion runs over the
degree with all orders handled by NumPy vector operations.
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass
from importlib import resources

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ratakit.errors import DataError

FloatArray = NDArray[np.float64]

_HEADER_KEYS = ("earth_gravity_constant", "radius", "max_degree")


@dataclass(frozen=True, eq=False)
class GravityField:
    """Fully normalized spherical-harmonic coefficients.

    Attributes:
        name: Model name.
        gm_m3s2: Gravitational parameter of the model [m^3/s^2].
        radius_m: Reference radius of the model [m].
        degree: Maximum degree stored.
        order: Maximum order stored (``<= degree``).
        c: Normalized cosine coefficients ``(degree + 1, degree + 1)``, indexed ``[n, m]``.
        s: Normalized sine coefficients, same layout.
    """

    name: str
    gm_m3s2: float
    radius_m: float
    degree: int
    order: int
    c: FloatArray
    s: FloatArray

    def truncated(self, degree: int, order: int) -> GravityField:
        """Return the field limited to ``degree`` and ``order``.

        Raises:
            DataError: If more than the stored degree or order is requested, or ``order > degree``.
        """
        if not 0 <= order <= degree:
            raise DataError("gravity field order must satisfy 0 <= order <= degree")
        if degree > self.degree or order > self.order:
            raise DataError(
                f"gravity field {self.name} has degree {self.degree} and order {self.order}; "
                f"requested {degree}x{order}"
            )
        c = self.c[: degree + 1, : degree + 1].copy()
        s = self.s[: degree + 1, : degree + 1].copy()
        c[:, order + 1 :] = 0.0
        s[:, order + 1 :] = 0.0
        return GravityField(self.name, self.gm_m3s2, self.radius_m, degree, order, c, s)


def parse_gfc(text: str, max_degree: int | None = None, name: str | None = None) -> GravityField:
    """Parse an ICGEM ``.gfc`` gravity-field file.

    Reads the header keys ``earth_gravity_constant``, ``radius``, ``max_degree`` (and optional
    ``modelname``, ``norm``) and the ``gfc`` (and ``gfct``) coefficient rows. Time-variable
    drift terms (``trnd``, ``asin``, ``acos``) are ignored. Only fully normalized fields are
    supported. The rows of degree 0 and 1 may be absent; missing coefficients are zero.

    Args:
        text: File content.
        max_degree: Only read coefficients up to this degree (default: all in the file).
        name: Name to store (default: the ``modelname`` header, or ``"gfc"``).

    Raises:
        DataError: For missing header keys, an unsupported normalization, or bad rows (the
            message names the line number).
    """
    header: dict[str, str] = {}
    rows: list[tuple[int, int, float, float]] = []
    in_data = False
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if not in_data:
            if parts[0] == "end_of_head":
                in_data = True
            elif len(parts) >= 2:
                header[parts[0]] = parts[1]
            continue
        if parts[0] not in ("gfc", "gfct"):
            continue
        try:
            n, m = int(parts[1]), int(parts[2])
            c, s = float(parts[3].replace("D", "E")), float(parts[4].replace("D", "E"))
        except (ValueError, IndexError):
            raise DataError(f"gravity field line {number}: cannot parse {line.strip()!r}") from None
        if not 0 <= m <= n:
            raise DataError(f"gravity field line {number}: invalid degree/order {n}/{m}")
        if max_degree is None or n <= max_degree:
            rows.append((n, m, c, s))
    for key in _HEADER_KEYS:
        if key not in header:
            raise DataError(f"gravity field header is missing {key!r}")
    if header.get("norm", "fully_normalized") != "fully_normalized":
        raise DataError(f"unsupported normalization {header['norm']!r}; need fully_normalized")
    if not rows:
        raise DataError("gravity field contains no coefficients")
    degree = max(r[0] for r in rows)
    if max_degree is not None:
        degree = min(degree, max_degree)
    c_arr = np.zeros((degree + 1, degree + 1))
    s_arr = np.zeros((degree + 1, degree + 1))
    order = 0
    for n, m, c, s in rows:
        c_arr[n, m] = c
        s_arr[n, m] = s
        if c != 0.0 or s != 0.0:
            order = max(order, m)
    try:
        gm = float(header["earth_gravity_constant"].replace("D", "E"))
        radius = float(header["radius"].replace("D", "E"))
    except ValueError:
        raise DataError("gravity field header GM or radius is not a number") from None
    if not (gm > 0.0 and radius > 0.0):
        raise DataError("gravity field GM and radius must be positive")
    c_arr[0, 0] = 1.0  # the monopole is the point-mass term, always present
    return GravityField(
        name or header.get("modelname", "gfc"), gm, radius, degree, order, c_arr, s_arr
    )


def load_egm96() -> GravityField:
    """Load the EGM96 field (degree and order 70) bundled with Ratakit."""
    try:
        raw = resources.files("ratakit._data").joinpath("egm96_70x70.gfc.gz").read_bytes()
        text = gzip.decompress(raw).decode("ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataError(f"cannot read bundled EGM96 table: {exc}") from exc
    return parse_gfc(text, name="EGM96")


class HarmonicEvaluator:
    """Evaluate the gravitational acceleration of a :class:`GravityField` in the body frame.

    The coefficient-independent recursion factors are precomputed once, so each call performs
    about ``degree`` rounds of small NumPy operations.
    """

    def __init__(self, field: GravityField) -> None:
        """Precompute the recursion coefficients for ``field``."""
        self.field = field
        nmax = field.degree
        self._nmax = nmax
        n = np.arange(nmax + 1, dtype=np.float64)
        self._n = n
        self._m = n.copy()
        self._c = field.c
        self._s = field.s
        qdiag = np.empty(nmax + 1)
        qdiag[0] = 1.0
        if nmax >= 1:
            qdiag[1] = math.sqrt(3.0)
        for k in range(2, nmax + 1):
            qdiag[k] = math.sqrt((2.0 * k + 1.0) / (2.0 * k)) * qdiag[k - 1]
        self._qdiag = qdiag
        self._sub = np.zeros(nmax + 1)  # Q[n, n-1] = sub[n] * t
        for k in range(1, nmax + 1):
            self._sub[k] = math.sqrt(2.0 * k + 1.0) * qdiag[k - 1]
        a = np.zeros((nmax + 1, nmax + 1))
        b = np.zeros((nmax + 1, nmax + 1))
        for k in range(2, nmax + 1):
            for mm in range(0, k - 1):
                a[k, mm] = math.sqrt((2.0 * k - 1.0) * (2.0 * k + 1.0) / ((k - mm) * (k + mm)))
                b[k, mm] = math.sqrt(
                    (2.0 * k + 1.0)
                    * (k + mm - 1.0)
                    * (k - mm - 1.0)
                    / ((k - mm) * (k + mm) * (2.0 * k - 3.0))
                )
        self._a = a
        self._b = b
        idx = np.arange(1, nmax + 1)
        self._sub_idx = (idx, idx - 1)

    def acceleration(self, r_fixed: ArrayLike) -> FloatArray:
        """Return the gravitational acceleration [m/s^2] at a body-fixed position [m]."""
        pos = np.asarray(r_fixed, dtype=np.float64)
        r = float(np.sqrt(pos @ pos))
        if not r > 0.0:
            raise DataError("gravity is undefined at the origin")
        ex, ey, ez = pos / r
        nmax = self._nmax
        t = ez
        q = np.zeros((nmax + 1, nmax + 1))
        dq = np.zeros((nmax + 1, nmax + 1))
        diag = np.arange(nmax + 1)
        q[diag, diag] = self._qdiag
        if nmax >= 1:
            q[self._sub_idx] = self._sub[1:] * t
            dq[self._sub_idx] = self._sub[1:]
        a, b = self._a, self._b
        for n in range(2, nmax + 1):
            k = n - 1
            an = a[n, :k]
            q1 = q[n - 1, :k]
            q[n, :k] = an * (t * q1) - b[n, :k] * q[n - 2, :k]
            dq[n, :k] = an * (q1 + t * dq[n - 1, :k]) - b[n, :k] * dq[n - 2, :k]

        z = complex(ex, ey) ** self._m
        cm, sm = z.real, z.imag
        cm1 = np.concatenate(([0.0], cm[:-1]))
        sm1 = np.concatenate(([0.0], sm[:-1]))
        c, s = self._c, self._s
        f = c * cm + s * sm
        g1 = self._m * (c * cm1 + s * sm1)
        g2 = self._m * (s * cm1 - c * sm1)
        rho = (self.field.radius_m / r) ** (self._n + 1.0)
        w = rho[:, None] * q
        s_r = float(np.sum((self._n + 1.0)[:, None] * w * f))
        d_t = float(np.sum(rho[:, None] * dq * f))
        d1 = float(np.sum(w * g1))
        d2 = float(np.sum(w * g2))
        radial = -s_r - d_t * ez - d1 * ex - d2 * ey
        scale = self.field.gm_m3s2 / (self.field.radius_m * r)
        out: FloatArray = scale * np.array([radial * ex + d1, radial * ey + d2, radial * ez + d_t])
        return out
