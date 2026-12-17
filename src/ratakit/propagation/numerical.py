"""Numerical orbit propagation with configurable force models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ratakit.data import DataContext
from ratakit.errors import PropagationError
from ratakit.frames import Frame, transform_states
from ratakit.geodesy import itrf_to_geodetic
from ratakit.orbits import State, StateArray
from ratakit.propagation.forces import ForceEnvironment, ForceModel
from ratakit.time import Epoch, EpochArray

__all__ = ["NumericalPropagator", "PropagationResult"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PropagationResult:
    """Outcome of a numerical propagation.

    Attributes:
        states: States at the requested epochs that were reached (in the order requested).
        stopped_early: True if the propagation ended before the last requested epoch.
        stop_reason: Why it ended early (None if it did not).
        stop_epoch: The epoch at which it ended early (None if it did not).
    """

    states: StateArray | None
    stopped_early: bool
    stop_reason: str | None
    stop_epoch: Epoch | None


class NumericalPropagator:
    """Propagate a state under a list of force models with a Runge-Kutta integrator.

    The equations of motion are integrated in GCRF with :func:`scipy.integrate.solve_ivp`.
    Output epochs are evaluated from the integrator's dense output, so the integration is never
    restarted at them.

    Args:
        initial_state: Starting state, in any frame (it is converted to GCRF internally).
        forces: Force models whose accelerations are summed.
        integrator: ``"DOP853"`` (8th order, default) or ``"RK45"`` (Dormand-Prince 5(4)).
        rtol: Relative tolerance of the step-size control.
        atol: Absolute tolerance [m, m/s].
        max_step_s: Largest step [s].
        stop_altitude_m: Stop when the geodetic altitude falls below this value [m]; ``None``
            disables the check.
        ctx: Data context (EOP, leap seconds); default: the active context.
        allow_extrapolation: Allow UTC-dependent Earth orientation past the leap-second table.

    Raises:
        PropagationError: For invalid options.
    """

    def __init__(
        self,
        initial_state: State,
        forces: Sequence[ForceModel],
        integrator: Literal["DOP853", "RK45"] = "DOP853",
        rtol: float = 1e-12,
        atol: float = 1e-6,
        max_step_s: float = 300.0,
        stop_altitude_m: float | None = 100e3,
        ctx: DataContext | None = None,
        allow_extrapolation: bool = False,
    ) -> None:
        """Validate options and convert the initial state to GCRF."""
        if integrator not in ("DOP853", "RK45"):
            raise PropagationError(f"unknown integrator {integrator!r}; use 'DOP853' or 'RK45'")
        if not (rtol > 0 and atol > 0 and max_step_s > 0):
            raise PropagationError("rtol, atol and max_step_s must be positive")
        if len(forces) == 0:
            raise PropagationError("at least one force model is required")
        self._initial = initial_state
        self._gcrf = initial_state.to_frame(Frame.GCRF, ctx)
        self._forces = tuple(forces)
        self._method = integrator
        self._rtol, self._atol, self._max_step = rtol, atol, max_step_s
        self._stop_altitude = stop_altitude_m
        self._ctx = ctx
        self._allow = allow_extrapolation

    @property
    def initial_state(self) -> State:
        """The state the propagation starts from, in its original frame."""
        return self._initial

    def _acceleration(self, env: ForceEnvironment, t: float, y: FloatArray) -> FloatArray:
        state = env.at(t)
        r, v = y[:3], y[3:]
        total = np.zeros(3)
        for force in self._forces:
            total += force.acceleration(state, r, v)
        return total

    def _integrate(
        self, env: ForceEnvironment, targets: FloatArray
    ) -> tuple[FloatArray, FloatArray, str | None, float | None]:
        """Integrate toward ``targets`` (all on one side of t = 0).

        Returns ``(times, states, reason, t_stop)`` for the targets reached, as arrays sorted in
        the order of travel.
        """
        direction = 1.0 if targets[0] >= 0 else -1.0
        order = np.argsort(direction * targets)
        t_end = float(targets[order[-1]])
        y0 = self._gcrf.pv

        def rhs(t: float, y: FloatArray) -> FloatArray:
            return np.concatenate([y[3:], self._acceleration(env, t, y)])

        events = None
        if self._stop_altitude is not None:
            limit = self._stop_altitude

            def altitude_event(t: float, y: FloatArray) -> float:
                _, _, h = itrf_to_geodetic(env.at(t).rotation @ y[:3])
                return float(h) - limit

            altitude_event.terminal = True  # type: ignore[attr-defined]
            altitude_event.direction = -1.0  # type: ignore[attr-defined]
            events = altitude_event
        sol = solve_ivp(
            rhs,
            (0.0, t_end),
            y0,
            method=self._method,
            rtol=self._rtol,
            atol=self._atol,
            max_step=self._max_step,
            dense_output=True,
            events=events,
        )
        if sol.status == -1:
            raise PropagationError(f"integration failed: {sol.message}")
        t_stop = None
        reason = None
        if sol.status == 1 and self._stop_altitude is not None:
            t_stop = float(sol.t[-1])
            reason = f"altitude fell below {self._stop_altitude / 1e3:.0f} km"
        reached = (
            direction * targets[order] <= direction * t_stop + 1e-9
            if t_stop is not None
            else np.ones(order.size, dtype=bool)
        )
        times = targets[order][reached]
        dense = sol.sol
        if dense is None:  # pragma: no cover - dense_output=True always provides it
            raise PropagationError("integrator returned no dense output")
        states = dense(times).T if times.size else np.empty((0, 6))
        return times, states, reason, t_stop

    def run(
        self,
        epochs: Epoch | EpochArray,
        frame: Frame | None = None,
    ) -> PropagationResult:
        """Propagate to the epochs and report whether it ended early.

        Epochs may lie before and after the initial epoch (they are integrated separately in each
        direction) and need not be sorted. If the stop altitude is reached, the states up to that
        point are returned together with the reason.

        Args:
            epochs: One Epoch or an EpochArray.
            frame: Output frame (default: the frame of the initial state).

        Returns:
            A :class:`PropagationResult`. ``states`` is ``None`` if no requested epoch was reached.

        Raises:
            PropagationError: If the integrator fails or an epoch is outside the supported range.
        """
        array = EpochArray.from_epochs([epochs]) if isinstance(epochs, Epoch) else epochs
        out_frame = frame if frame is not None else self._initial.frame
        start = self._gcrf.epoch
        t_req = array.seconds_since(start)
        env = ForceEnvironment(
            start,
            float(min(t_req.min(), 0.0)),
            float(max(t_req.max(), 0.0)),
            self._ctx,
            self._allow,
        )
        pieces_t: list[FloatArray] = []
        pieces_y: list[FloatArray] = []
        reason: str | None = None
        t_stop: float | None = None
        for mask in (t_req >= 0.0, t_req < 0.0):
            if not mask.any():
                continue
            times, states, why, stop = self._integrate(env, t_req[mask])
            pieces_t.append(times)
            pieces_y.append(states)
            if why is not None:
                reason, t_stop = why, stop
        times_all = np.concatenate(pieces_t) if pieces_t else np.empty(0)
        y_all = np.concatenate(pieces_y) if pieces_y else np.empty((0, 6))
        # Return the states in the order the epochs were requested (those reached only)
        keep: list[int] = []
        rows: list[FloatArray] = []
        for i, t in enumerate(t_req):
            hit = np.nonzero(times_all == t)[0]
            if hit.size:
                keep.append(i)
                rows.append(y_all[hit[0]])
        stop_epoch = start + t_stop if t_stop is not None else None
        if not keep:
            return PropagationResult(None, reason is not None, reason, stop_epoch)
        pv = np.array(rows)
        if out_frame is not Frame.GCRF:
            pv = transform_states(pv, array[np.array(keep)], Frame.GCRF, out_frame, self._ctx)
        states_out = StateArray(array[np.array(keep)], out_frame, pv, self._gcrf.gm_m3s2)
        return PropagationResult(states_out, reason is not None, reason, stop_epoch)

    @overload
    def propagate(self, epoch: Epoch, frame: Frame | None = ...) -> State: ...
    @overload
    def propagate(self, epoch: EpochArray, frame: Frame | None = ...) -> StateArray: ...
    @overload
    def propagate(
        self, epoch: Epoch | EpochArray, frame: Frame | None = ...
    ) -> State | StateArray: ...
    def propagate(
        self, epoch: Epoch | EpochArray, frame: Frame | None = None
    ) -> State | StateArray:
        """Return the state(s) at the epoch(s).

        Raises:
            PropagationError: If the propagation stops early (for example on reaching the stop
                altitude). Use :meth:`run` to get the states reached and the reason.
        """
        result = self.run(epoch, frame)
        if result.stopped_early or result.states is None:
            raise PropagationError(
                f"propagation stopped early: {result.stop_reason} at "
                f"{result.stop_epoch.to_iso(digits=1) if result.stop_epoch else 'unknown time'}"
            )
        if isinstance(epoch, Epoch):
            out = result.states[0]
            assert isinstance(out, State)
            return out
        return result.states
