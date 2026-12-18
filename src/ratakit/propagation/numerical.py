"""Numerical orbit propagation with configurable force models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import OdeSolution, solve_ivp

from ratakit.data import DataContext
from ratakit.errors import PropagationError
from ratakit.frames import Frame, transform_states
from ratakit.geodesy import itrf_to_geodetic
from ratakit.orbits import State, StateArray
from ratakit.propagation.forces import EnvironmentState, ForceEnvironment, ForceModel
from ratakit.time import Epoch, EpochArray

__all__ = ["NumericalEphemeris", "NumericalPropagator", "PropagationResult"]

FloatArray = NDArray[np.float64]

#: Offset past a discontinuity at which integration restarts [s].
_RESTART_OFFSET_S = 1e-4
_MAX_RESTARTS = 100000


def _terminal(
    function: Callable[[float, FloatArray], float], direction: float = 0.0
) -> Callable[[float, FloatArray], float]:
    """Mark an event function as terminal for :func:`scipy.integrate.solve_ivp`."""
    function.terminal = True  # type: ignore[attr-defined]
    function.direction = direction  # type: ignore[attr-defined]
    return function


def _evaluate(
    segments: list[tuple[float, OdeSolution]], direction: float, times: FloatArray
) -> FloatArray:
    """Evaluate dense-output segments (in order of travel) at ``times``."""
    starts = direction * np.array([s[0] for s in segments])
    states = np.empty((times.size, 6))
    for k, t in enumerate(times):
        idx = max(int(np.searchsorted(starts, direction * t, side="right")) - 1, 0)
        states[k] = segments[idx][1](t)
    return states


def _rk4_step(
    rhs: Callable[[float, FloatArray], FloatArray], t: float, y: FloatArray, h: float
) -> FloatArray:
    """Advance ``y`` by one classical Runge-Kutta step of size ``h`` (used for tiny restarts)."""
    k1 = rhs(t, y)
    k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = rhs(t + h, y + h * k3)
    out: FloatArray = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return out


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

    def _event_functions(
        self,
    ) -> list[Callable[[EnvironmentState, FloatArray], float]]:
        """Collect the discontinuity functions declared by the force models."""
        functions: list[Callable[[EnvironmentState, FloatArray], float]] = []
        for force in self._forces:
            declare = getattr(force, "event_functions", None)
            if declare is not None:
                functions.extend(declare())
        return functions

    def _segments(
        self, env: ForceEnvironment, t_end: float
    ) -> tuple[list[tuple[float, OdeSolution]], str | None, float | None]:
        """Integrate from t = 0 to ``t_end`` and return the dense-output segments.

        The integration is split at every discontinuity declared by the forces: it stops at the
        sign change of the event function, then restarts just beyond it so that no integrator
        step straddles a kink in the acceleration.

        Returns:
            ``(segments, reason, t_stop)``: segments as ``(t_start, dense_solution)`` in the order
            of travel, and the reason and time if the stop altitude ended the integration.
        """
        direction = 1.0 if t_end >= 0 else -1.0

        def rhs(t: float, y: FloatArray) -> FloatArray:
            return np.concatenate([y[3:], self._acceleration(env, t, y)])

        def bind(
            function: Callable[[EnvironmentState, FloatArray], float],
        ) -> Callable[[float, FloatArray], float]:
            def event(t: float, y: FloatArray) -> float:
                return function(env.at(t), y[:3])

            return _terminal(event)

        events: list[Callable[[float, FloatArray], float]] = [
            bind(function) for function in self._event_functions()
        ]
        altitude_index = -1
        if self._stop_altitude is not None:
            limit = self._stop_altitude

            def altitude_event(t: float, y: FloatArray) -> float:
                _, _, h = itrf_to_geodetic(env.at(t).rotation @ y[:3])
                return float(h) - limit

            altitude_index = len(events)
            events.append(_terminal(altitude_event, direction=-1.0))

        segments: list[tuple[float, OdeSolution]] = []
        t_cur, y_cur = 0.0, self._gcrf.pv
        reason: str | None = None
        t_stop: float | None = None
        for _ in range(_MAX_RESTARTS):
            sol = solve_ivp(
                rhs,
                (t_cur, t_end),
                y_cur,
                method=self._method,
                rtol=self._rtol,
                atol=self._atol,
                max_step=self._max_step,
                dense_output=True,
                events=events or None,
            )
            if sol.status == -1:
                raise PropagationError(f"integration failed: {sol.message}")
            dense = sol.sol
            if dense is None:  # pragma: no cover - dense_output=True always provides it
                raise PropagationError("integrator returned no dense output")
            if sol.status != 1:
                segments.append((t_cur, dense))
                break
            fired = next(i for i, te in enumerate(sol.t_events) if len(te))
            t_event = float(sol.t_events[fired][-1])
            y_event = np.asarray(sol.y_events[fired][-1], dtype=np.float64)
            if fired != altitude_index and t_event != t_cur:
                # The step that straddled the discontinuity was accepted with a larger error than
                # the controller estimated. Integrate the segment again, ending exactly at the
                # event, so that no step contains the kink.
                again = solve_ivp(
                    rhs,
                    (t_cur, t_event),
                    y_cur,
                    method=self._method,
                    rtol=self._rtol,
                    atol=self._atol,
                    max_step=self._max_step,
                    dense_output=True,
                )
                if again.status != 0 or again.sol is None:
                    raise PropagationError(f"integration failed: {again.message}")
                dense = again.sol
                y_event = np.asarray(again.y[:, -1], dtype=np.float64)
            segments.append((t_cur, dense))
            if fired == altitude_index and self._stop_altitude is not None:
                t_stop = t_event
                reason = f"altitude fell below {self._stop_altitude / 1e3:.0f} km"
                break
            # Restart just past the discontinuity with one short RK4 step.
            nudge = direction * _RESTART_OFFSET_S
            y_cur = _rk4_step(rhs, t_event, y_event, nudge)
            t_cur = t_event + nudge
            if direction * (t_cur - t_end) >= 0.0:
                break
        else:
            raise PropagationError("too many discontinuity restarts during integration")

        return segments, reason, t_stop

    def _integrate(
        self, env: ForceEnvironment, targets: FloatArray
    ) -> tuple[FloatArray, FloatArray, str | None, float | None]:
        """Integrate toward ``targets`` (all on one side of t = 0).

        Returns ``(times, states, reason, t_stop)`` for the targets reached, as arrays in the
        order of travel.
        """
        direction = 1.0 if targets[0] >= 0 else -1.0
        order = np.argsort(direction * targets)
        segments, reason, t_stop = self._segments(env, float(targets[order[-1]]))
        reached = np.ones(order.size, dtype=bool)
        if t_stop is not None:
            reached = direction * targets[order] <= direction * t_stop + 1e-9
        times = targets[order][reached]
        return times, _evaluate(segments, direction, times), reason, t_stop

    def ephemeris(self, start: Epoch, end: Epoch) -> NumericalEphemeris:
        """Integrate once over ``[start, end]`` and return an ephemeris backed by dense output.

        Evaluating the ephemeris at an epoch in the span costs a polynomial evaluation instead
        of a new integration, which suits event searches that query many single epochs.

        Raises:
            PropagationError: If ``end`` precedes ``start``, or the stop altitude is reached
                before the span is covered (the message gives the time).
        """
        if end < start:
            raise PropagationError("ephemeris end must not precede its start")
        origin = self._gcrf.epoch
        t0 = (start - origin).total_seconds()
        t1 = (end - origin).total_seconds()
        env = ForceEnvironment(origin, min(t0, 0.0), max(t1, 0.0), self._ctx, self._allow)
        branches: list[tuple[float, list[tuple[float, OdeSolution]]]] = []
        for direction, t_end in ((1.0, t1), (-1.0, t0)):
            if direction * t_end <= 0.0:
                continue
            segments, reason, t_stop = self._segments(env, t_end)
            if reason is not None and t_stop is not None:
                stop = (origin + t_stop).to_iso(digits=1)
                raise PropagationError(f"propagation stopped early: {reason} at {stop}")
            branches.append((direction, segments))
        return NumericalEphemeris(
            origin,
            self._gcrf.pv,
            start,
            end,
            branches,
            self._initial.frame,
            self._gcrf.gm_m3s2,
            self._ctx,
        )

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


class NumericalEphemeris:
    """States between two epochs from one numerical integration (dense output).

    Created by :meth:`NumericalPropagator.ephemeris`. It satisfies the
    :class:`~ratakit.propagation.base.Propagator` protocol for epochs inside its span.
    """

    def __init__(
        self,
        origin: Epoch,
        origin_pv: FloatArray,
        start: Epoch,
        end: Epoch,
        branches: list[tuple[float, list[tuple[float, OdeSolution]]]],
        frame: Frame,
        gm_m3s2: float,
        ctx: DataContext | None,
    ) -> None:
        """Store the integration results; use :meth:`NumericalPropagator.ephemeris`."""
        self._origin = origin
        self._origin_pv = origin_pv
        self.start = start
        self.end = end
        self._branches = branches
        self._frame = frame
        self._gm = gm_m3s2
        self._ctx = ctx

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
        """Return the state(s) at epochs inside ``[start, end]``.

        Args:
            epoch: One Epoch or an EpochArray.
            frame: Output frame (default: the frame of the propagator's initial state).

        Raises:
            PropagationError: For epochs outside the span.
        """
        array = EpochArray.from_epochs([epoch]) if isinstance(epoch, Epoch) else epoch
        t = array.seconds_since(self._origin)
        lo = (self.start - self._origin).total_seconds()
        hi = (self.end - self._origin).total_seconds()
        if np.any(t < lo - 1e-9) or np.any(t > hi + 1e-9):
            raise PropagationError(
                f"epoch outside the ephemeris span {self.start.to_iso(digits=3)} to "
                f"{self.end.to_iso(digits=3)}"
            )
        pv = np.empty((t.size, 6))
        at_origin = t == 0.0
        pv[at_origin] = self._origin_pv
        for direction, segments in self._branches:
            mask = (direction * t > 0.0) & ~at_origin
            if mask.any():
                pv[mask] = _evaluate(segments, direction, t[mask])
        out_frame = frame if frame is not None else self._frame
        if out_frame is not Frame.GCRF:
            pv = transform_states(pv, array, Frame.GCRF, out_frame, self._ctx)
        if isinstance(epoch, Epoch):
            return State(epoch, out_frame, pv[0], self._gm)
        return StateArray(epoch, out_frame, pv, self._gm)
