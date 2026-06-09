"""
Student-facing CR3BP utilities for HW3.

The functions in this file are intentionally explicit and close to the
operations requested in the homework: propagation, target-orbit refinement,
monodromy/Floquet analysis, manifold generation, and a simple arrival search.
All quantities are nondimensional in the synodic CR3BP frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.linalg import norm
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar


EARTH_MOON_MU = 0.01215058560962404
EARTH_MOON_DISTANCE_KM = 384400.0
EARTH_MOON_TIME_UNIT_S = 375190.25852
MOON_RADIUS_KM = 1737.4
MOON_RADIUS_ND = MOON_RADIUS_KM / EARTH_MOON_DISTANCE_KM


@dataclass
class CorrectionResult:
    state0: np.ndarray
    period: float
    converged: bool
    iterations: int
    correction_norm: float
    closure_error: float
    jacobi: float
    half_period_residual: float | None = None


@dataclass
class StabilityResult:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    broucke_b1: float | None
    broucke_b2: float | None
    stability_index_nu: float
    unstable_idx: int | None
    stable_idx: int | None


def primaries_state(mu: float) -> tuple[np.ndarray, np.ndarray]:
    return np.array([-mu, 0.0, 0.0]), np.array([1.0 - mu, 0.0, 0.0])


def _distances(x: float, y: float, z: float, mu: float) -> tuple[float, float]:
    r1 = np.sqrt((x + mu) ** 2 + y**2 + z**2)
    r2 = np.sqrt((x - 1.0 + mu) ** 2 + y**2 + z**2)
    return float(r1), float(r2)


def omega_potential(x: float, y: float, z: float, mu: float) -> float:
    r1, r2 = _distances(x, y, z, mu)
    return (1.0 - mu) / r1 + mu / r2 + 0.5 * (x * x + y * y)


def jacobi_constant(state6: np.ndarray, mu: float) -> float:
    s = np.asarray(state6, dtype=float).reshape(6)
    x, y, z, vx, vy, vz = s
    return 2.0 * omega_potential(float(x), float(y), float(z), mu) - float(vx * vx + vy * vy + vz * vz)


def zero_velocity_value(x: float, y: float, z: float, jacobi: float, mu: float) -> float:
    return 2.0 * omega_potential(x, y, z, mu) - float(jacobi)


def cr3bp_rhs(t: float, state6: np.ndarray, mu: float) -> np.ndarray:
    s = np.asarray(state6, dtype=float).reshape(6)
    x, y, z, vx, vy, vz = s
    r1, r2 = _distances(float(x), float(y), float(z), mu)
    r1_3 = r1**3
    r2_3 = r2**3
    mc = 1.0 - mu

    ax = 2.0 * vy + x - mc * (x + mu) / r1_3 - mu * (x - 1.0 + mu) / r2_3
    ay = -2.0 * vx + y - mc * y / r1_3 - mu * y / r2_3
    az = -mc * z / r1_3 - mu * z / r2_3
    return np.array([vx, vy, vz, ax, ay, az], dtype=float)


def cr3bp_A_matrix(state6: np.ndarray, mu: float) -> np.ndarray:
    s = np.asarray(state6, dtype=float).reshape(6)
    x, y, z = float(s[0]), float(s[1]), float(s[2])
    r1, r2 = _distances(x, y, z, mu)
    r1_2, r2_2 = r1**2, r2**2
    r1_3, r2_3 = r1**3, r2**3
    r1_5, r2_5 = r1_3 * r1_2, r2_3 * r2_2
    mc = 1.0 - mu
    x1 = x + mu
    x2 = x - 1.0 + mu

    u_xx = 1.0 - mc * (1.0 / r1_3 - 3.0 * x1 * x1 / r1_5) - mu * (1.0 / r2_3 - 3.0 * x2 * x2 / r2_5)
    u_yy = 1.0 - mc * (1.0 / r1_3 - 3.0 * y * y / r1_5) - mu * (1.0 / r2_3 - 3.0 * y * y / r2_5)
    u_zz = -mc * (1.0 / r1_3 - 3.0 * z * z / r1_5) - mu * (1.0 / r2_3 - 3.0 * z * z / r2_5)
    u_xy = 3.0 * mc * x1 * y / r1_5 + 3.0 * mu * x2 * y / r2_5
    u_xz = 3.0 * mc * x1 * z / r1_5 + 3.0 * mu * x2 * z / r2_5
    u_yz = 3.0 * mc * y * z / r1_5 + 3.0 * mu * y * z / r2_5

    A = np.zeros((6, 6), dtype=float)
    A[0:3, 3:6] = np.eye(3)
    A[3, 0], A[3, 1], A[3, 2], A[3, 4] = u_xx, u_xy, u_xz, 2.0
    A[4, 0], A[4, 1], A[4, 2], A[4, 3] = u_xy, u_yy, u_yz, -2.0
    A[5, 0], A[5, 1], A[5, 2] = u_xz, u_yz, u_zz
    return A


def propagate(
    state0: np.ndarray,
    period: float,
    mu: float,
    *,
    n_eval: int = 2000,
    tol: tuple[float, float] = (1e-12, 1e-12),
    dense_output: bool = False,
):
    t_eval = np.linspace(0.0, float(period), int(n_eval))
    return solve_ivp(
        lambda t, y: cr3bp_rhs(t, y, mu),
        (0.0, float(period)),
        np.asarray(state0, dtype=float).reshape(6),
        method="DOP853",
        atol=tol[0],
        rtol=tol[1],
        t_eval=t_eval,
        dense_output=dense_output,
    )


def closure_error(state0: np.ndarray, period: float, mu: float, tol: tuple[float, float] = (1e-12, 1e-12)) -> float:
    sol = propagate(state0, period, mu, n_eval=2, tol=tol)
    return float(norm(sol.y[:, -1] - np.asarray(state0, dtype=float).reshape(6)))


def _stm_rhs(t: float, y: np.ndarray, mu: float) -> np.ndarray:
    state = y[:6]
    Phi = y[6:].reshape(6, 6)
    return np.hstack((cr3bp_rhs(t, state, mu), (cr3bp_A_matrix(state, mu) @ Phi).reshape(-1)))


def propagate_with_stm(state0: np.ndarray, t_end: float, mu: float, tol: tuple[float, float] = (1e-12, 1e-12)) -> tuple[np.ndarray, np.ndarray]:
    y0 = np.hstack((np.asarray(state0, dtype=float).reshape(6), np.eye(6).reshape(-1)))
    sol = solve_ivp(
        lambda t, y: _stm_rhs(t, y, mu),
        (0.0, float(t_end)),
        y0,
        method="DOP853",
        atol=tol[0],
        rtol=tol[1],
    )
    return sol.y[:6, -1], sol.y[6:, -1].reshape(6, 6)


def _find_half_period(
    state0: np.ndarray,
    mu: float,
    *,
    t_max: float = 50.0,
    tol: tuple[float, float] = (1e-12, 1e-12),
    direction: int = -1,
    t_guard: float = 1e-4,
) -> tuple[float, np.ndarray]:
    def event(t, y):
        if t < t_guard:
            return 1.0
        return y[1]

    event.terminal = True
    event.direction = direction
    sol = solve_ivp(
        lambda t, y: cr3bp_rhs(t, y, mu),
        (0.0, t_max),
        np.asarray(state0, dtype=float).reshape(6),
        method="DOP853",
        atol=tol[0],
        rtol=tol[1],
        events=[event],
        dense_output=True,
    )
    if sol.status != 1 or len(sol.t_events[0]) == 0:
        raise RuntimeError("No y=0 half-period crossing found.")
    t_half = float(sol.t_events[0][0])
    return t_half, sol.sol(t_half).reshape(6)


def refine_planar_lyapunov(
    state0: np.ndarray,
    mu: float,
    *,
    tol_correction: float = 1e-12,
    max_iter: int = 25,
    integrator_tol: tuple[float, float] = (1e-12, 1e-12),
) -> CorrectionResult:
    initial = np.asarray(state0, dtype=float).reshape(6)
    s0 = np.array([initial[0], 0.0, 0.0, 0.0, initial[4], 0.0], dtype=float)
    t_half = np.nan

    for iteration in range(1, max_iter + 1):
        t_half, s_half = _find_half_period(s0, mu, tol=integrator_tol)
        err = float(s_half[3])
        if abs(err) < tol_correction:
            period = 2.0 * t_half
            return CorrectionResult(s0, period, True, iteration, float(norm(s0 - initial)), closure_error(s0, period, mu), jacobi_constant(s0, mu))

        h = max(1e-8, abs(s0[4]) * 1e-8)
        sp = s0.copy()
        sp[4] += h
        _, sp_half = _find_half_period(sp, mu, tol=integrator_tol)
        derivative = (float(sp_half[3]) - err) / h
        if not np.isfinite(derivative) or abs(derivative) < 1e-14:
            raise RuntimeError("Bad finite-difference derivative in planar Lyapunov correction.")
        s0[4] -= err / derivative

    period = 2.0 * float(t_half)
    return CorrectionResult(s0, period, False, max_iter, float(norm(s0 - initial)), closure_error(s0, period, mu), jacobi_constant(s0, mu))


def refine_halo(
    state0: np.ndarray,
    mu: float,
    *,
    tol_correction: float = 1e-12,
    max_iter: int = 30,
    integrator_tol: tuple[float, float] = (1e-12, 1e-12),
) -> CorrectionResult:
    initial = np.asarray(state0, dtype=float).reshape(6)
    x0 = float(initial[0])
    z0 = float(initial[2])
    vy0 = float(initial[4])
    t_half = np.nan

    for iteration in range(1, max_iter + 1):
        s0 = np.array([x0, 0.0, z0, 0.0, vy0, 0.0])
        t_half, _ = _find_half_period(s0, mu, tol=integrator_tol)
        s_half, Phi = propagate_with_stm(s0, t_half, mu, integrator_tol)
        F = np.array([s_half[3], s_half[5]], dtype=float)
        if norm(F) < tol_correction:
            period = 2.0 * t_half
            return CorrectionResult(s0, period, True, iteration, float(norm(s0 - initial)), closure_error(s0, period, mu), jacobi_constant(s0, mu))

        ydot_half = s_half[4]
        f_half = cr3bp_rhs(t_half, s_half, mu)
        dt_dx0 = -Phi[1, 0] / ydot_half
        dt_dvy0 = -Phi[1, 4] / ydot_half
        J = np.array(
            [
                [Phi[3, 0] + f_half[3] * dt_dx0, Phi[3, 4] + f_half[3] * dt_dvy0],
                [Phi[5, 0] + f_half[5] * dt_dx0, Phi[5, 4] + f_half[5] * dt_dvy0],
            ],
            dtype=float,
        )
        try:
            dX = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            dX = np.linalg.lstsq(J, -F, rcond=None)[0]
        x0 += dX[0]
        vy0 += dX[1]

    s0 = np.array([x0, 0.0, z0, 0.0, vy0, 0.0])
    period = 2.0 * float(t_half)
    return CorrectionResult(s0, period, False, max_iter, float(norm(s0 - initial)), closure_error(s0, period, mu), jacobi_constant(s0, mu))


def refine_planar_lyapunov_fixed_period(
    state0: np.ndarray,
    period: float,
    mu: float,
    *,
    tol_correction: float = 1e-13,
    max_iter: int = 20,
    integrator_tol: tuple[float, float] = (1e-14, 2.3e-14),
) -> CorrectionResult:
    """Correct [x0, vy0] while holding the assigned period fixed."""
    initial = np.asarray(state0, dtype=float).reshape(6)
    x0 = float(initial[0])
    vy0 = float(initial[4])
    half_period = 0.5 * float(period)
    residual = np.full(2, np.nan)

    for iteration in range(1, max_iter + 1):
        s0 = np.array([x0, 0.0, 0.0, 0.0, vy0, 0.0])
        s_half, Phi = propagate_with_stm(s0, half_period, mu, integrator_tol)
        residual = np.array([s_half[1], s_half[3]], dtype=float)
        if norm(residual) < tol_correction:
            return CorrectionResult(
                s0,
                float(period),
                True,
                iteration,
                float(norm(s0 - initial)),
                closure_error(s0, period, mu, tol=integrator_tol),
                jacobi_constant(s0, mu),
                float(norm(residual)),
            )

        J = Phi[np.ix_([1, 3], [0, 4])]
        try:
            dX = np.linalg.solve(J, -residual)
        except np.linalg.LinAlgError:
            dX = np.linalg.lstsq(J, -residual, rcond=None)[0]
        x0 += dX[0]
        vy0 += dX[1]

    s0 = np.array([x0, 0.0, 0.0, 0.0, vy0, 0.0])
    return CorrectionResult(
        s0,
        float(period),
        False,
        max_iter,
        float(norm(s0 - initial)),
        closure_error(s0, period, mu, tol=integrator_tol),
        jacobi_constant(s0, mu),
        float(norm(residual)),
    )


def refine_halo_fixed_period(
    state0: np.ndarray,
    period: float,
    mu: float,
    *,
    tol_correction: float = 1e-13,
    max_iter: int = 20,
    integrator_tol: tuple[float, float] = (1e-14, 2.3e-14),
) -> CorrectionResult:
    """Correct [x0, z0, vy0] while holding the assigned period fixed."""
    initial = np.asarray(state0, dtype=float).reshape(6)
    x0 = float(initial[0])
    z0 = float(initial[2])
    vy0 = float(initial[4])
    half_period = 0.5 * float(period)
    residual = np.full(3, np.nan)

    for iteration in range(1, max_iter + 1):
        s0 = np.array([x0, 0.0, z0, 0.0, vy0, 0.0])
        s_half, Phi = propagate_with_stm(s0, half_period, mu, integrator_tol)
        residual = np.array([s_half[1], s_half[3], s_half[5]], dtype=float)
        if norm(residual) < tol_correction:
            return CorrectionResult(
                s0,
                float(period),
                True,
                iteration,
                float(norm(s0 - initial)),
                closure_error(s0, period, mu, tol=integrator_tol),
                jacobi_constant(s0, mu),
                float(norm(residual)),
            )

        J = Phi[np.ix_([1, 3, 5], [0, 2, 4])]
        try:
            dX = np.linalg.solve(J, -residual)
        except np.linalg.LinAlgError:
            dX = np.linalg.lstsq(J, -residual, rcond=None)[0]
        x0 += dX[0]
        z0 += dX[1]
        vy0 += dX[2]

    s0 = np.array([x0, 0.0, z0, 0.0, vy0, 0.0])
    return CorrectionResult(
        s0,
        float(period),
        False,
        max_iter,
        float(norm(s0 - initial)),
        closure_error(s0, period, mu, tol=integrator_tol),
        jacobi_constant(s0, mu),
        float(norm(residual)),
    )


def refine_target_orbit_fixed_period(target: dict, *, tol_correction: float = 1e-13) -> CorrectionResult:
    correction_type = target["correction"]["type"]
    mu = float(target["mu"])
    state0 = np.asarray(target["state0"], dtype=float)
    period = float(target["period"])
    if correction_type == "symmetric_planar_lyapunov":
        return refine_planar_lyapunov_fixed_period(state0, period, mu, tol_correction=tol_correction)
    if correction_type == "symmetric_halo":
        return refine_halo_fixed_period(state0, period, mu, tol_correction=tol_correction)
    raise ValueError(f"Unsupported correction type: {correction_type}")


def refine_target_orbit(target: dict, *, tol_correction: float | None = None) -> CorrectionResult:
    correction_type = target["correction"]["type"]
    mu = float(target["mu"])
    state0 = np.asarray(target["state0"], dtype=float)
    tol = float(tol_correction if tol_correction is not None else min(target.get("target_closure_tol", 1e-10), 1e-13))
    if correction_type == "symmetric_planar_lyapunov":
        return refine_planar_lyapunov(state0, mu, tol_correction=tol)
    if correction_type == "symmetric_halo":
        return refine_halo(state0, mu, tol_correction=tol)
    raise ValueError(f"Unsupported correction type: {correction_type}")


def monodromy_matrix(state0: np.ndarray, period: float, mu: float, tol: tuple[float, float] = (1e-12, 1e-12)) -> np.ndarray:
    _, Phi = propagate_with_stm(state0, period, mu, tol)
    return Phi


def classify_floquet_multipliers(M: np.ndarray) -> StabilityResult:
    eigvals, eigvecs = np.linalg.eig(M)
    mags = np.abs(eigvals)
    n = len(eigvals)
    used = [False] * n
    pairs = []
    for i in range(n):
        if used[i]:
            continue
        target = 1.0 / eigvals[i]
        candidates = [(abs(eigvals[j] - target), j) for j in range(n) if j != i and not used[j]]
        if not candidates:
            continue
        _, j = min(candidates)
        used[i] = used[j] = True
        pairs.append((float(np.real(eigvals[i] + eigvals[j])), i, j))

    pairs = sorted(pairs, key=lambda item: abs(item[0] - 2.0))
    nontrivial = [p[0] for p in pairs[1:]]
    nontrivial.sort(key=lambda v: -abs(v))
    b1 = nontrivial[0] if len(nontrivial) > 0 else None
    b2 = nontrivial[1] if len(nontrivial) > 1 else None

    unstable_idx = None
    stable_idx = None
    for i, mag in enumerate(mags):
        if mag > 1.0 + 1e-6 and (unstable_idx is None or mag > mags[unstable_idx]):
            unstable_idx = i
        if mag < 1.0 - 1e-6 and (stable_idx is None or mag < mags[stable_idx]):
            stable_idx = i
    return StabilityResult(eigvals, eigvecs, b1, b2, float(np.max(mags)), unstable_idx, stable_idx)


def manifold_seed_states(
    state0: np.ndarray,
    period: float,
    mu: float,
    *,
    n_phases: int = 40,
    eps: float = 1e-6,
    direction: str = "stable",
    tol: tuple[float, float] = (1e-12, 1e-12),
) -> list[dict]:
    M = monodromy_matrix(state0, period, mu, tol)
    eigvals, eigvecs = np.linalg.eig(M)
    idx = int(np.argmin(np.abs(eigvals))) if direction == "stable" else int(np.argmax(np.abs(eigvals)))
    v0 = np.real(eigvecs[:, idx])
    v0 = v0 / norm(v0[:3])

    seeds = []
    for k, phase_time in enumerate(np.linspace(0.0, period, int(n_phases), endpoint=False)):
        if phase_time == 0.0:
            sk = np.asarray(state0, dtype=float).reshape(6)
            vk = v0
        else:
            sk, Phi = propagate_with_stm(state0, float(phase_time), mu, tol)
            vk = Phi @ v0
            vk = vk / norm(vk[:3])
        seeds.append(
            {
                "phase_index": k,
                "phase_time": float(phase_time),
                "plus": sk + eps * vk,
                "minus": sk - eps * vk,
                "eigenvalue": eigvals[idx],
            }
        )
    return seeds


def propagate_manifold_arcs(
    state0: np.ndarray,
    period: float,
    mu: float,
    *,
    n_phases: int = 40,
    eps: float = 1e-6,
    direction: str = "stable",
    t_prop: float | None = None,
    n_eval: int = 1500,
    tol: tuple[float, float] = (1e-11, 1e-11),
) -> list[dict]:
    if t_prop is None:
        t_prop = 4.0 * period
    sign = -1.0 if direction == "stable" else 1.0
    arcs = []
    for seed in manifold_seed_states(state0, period, mu, n_phases=n_phases, eps=eps, direction=direction, tol=tol):
        for branch in ("plus", "minus"):
            sol = propagate(seed[branch], sign * float(t_prop), mu, n_eval=n_eval, tol=tol)
            arcs.append(
                {
                    "direction": direction,
                    "branch": branch,
                    "phase_index": seed["phase_index"],
                    "phase_time": seed["phase_time"],
                    "t": sol.t,
                    "y": sol.y,
                }
            )
    return arcs


def arrival_surface_matches(
    arcs: list[dict],
    mu: float,
    *,
    moon_radius: float = MOON_RADIUS_ND,
    altitude: float = 0.08,
    max_results: int = 20,
) -> list[dict]:
    """Find closest approaches of manifold arcs to a sphere centered on the Moon."""
    _, moon = primaries_state(mu)
    surface_radius = float(moon_radius + altitude)
    matches = []
    for arc in arcs:
        states = arc["y"].T
        rho = norm(states[:, :3] - moon.reshape(1, 3), axis=1)
        idx = int(np.argmin(np.abs(rho - surface_radius)))
        matches.append(
            {
                "branch": arc["branch"],
                "phase_index": int(arc["phase_index"]),
                "tof": float(abs(arc["t"][idx])),
                "surface_residual": float(rho[idx] - surface_radius),
                "state": states[idx].copy(),
            }
        )
    matches.sort(key=lambda item: abs(item["surface_residual"]))
    return matches[: int(max_results)]


def match_arrival_candidates(candidates: list[dict], manifold_matches: list[dict], *, position_weight: float = 1.0, velocity_weight: float = 1.0) -> list[dict]:
    """Rank candidate arrival states against manifold-surface states."""
    ranked = []
    for candidate in candidates:
        sc = np.asarray(candidate["state"], dtype=float).reshape(6)
        for match in manifold_matches:
            sm = np.asarray(match["state"], dtype=float).reshape(6)
            dr = norm(sc[:3] - sm[:3])
            dv = norm(sc[3:] - sm[3:])
            ranked.append(
                {
                    "candidate_id": candidate.get("id", ""),
                    "branch": match["branch"],
                    "phase_index": match["phase_index"],
                    "tof": match["tof"],
                    "position_error": float(dr),
                    "delta_v": float(dv),
                    "score": float(position_weight * dr + velocity_weight * dv),
                    "candidate_state": sc,
                    "manifold_state": sm,
                }
            )
    ranked.sort(key=lambda item: item["score"])
    return ranked


def _colinear_equilibrium_function(x: np.ndarray, mu: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r1 = np.abs(x + mu)
    r2 = np.abs(x - 1.0 + mu)
    return x - (1.0 - mu) * (x + mu) / r1**3 - mu * (x - 1.0 + mu) / r2**3


def _root_in_interval(f: Callable[[np.ndarray, float], np.ndarray], a: float, b: float, mu: float) -> float:
    xs = np.linspace(float(a), float(b), 2000)
    fs = f(xs, mu)
    for x0, x1, f0, f1 in zip(xs[:-1], xs[1:], fs[:-1], fs[1:], strict=False):
        if np.isfinite(f0) and np.isfinite(f1) and f0 * f1 < 0.0:
            sol = root_scalar(lambda x: float(f(np.array([x]), mu)[0]), bracket=(float(x0), float(x1)), method="brentq")
            if sol.converged:
                return float(sol.root)
    raise RuntimeError(f"Could not bracket root in [{a}, {b}].")


def lagrange_points(mu: float) -> dict[str, np.ndarray]:
    x_m1 = -mu
    x_m2 = 1.0 - mu
    eps = 1e-6
    return {
        "L1": np.array([_root_in_interval(_colinear_equilibrium_function, x_m1 + eps, x_m2 - eps, mu), 0.0, 0.0]),
        "L2": np.array([_root_in_interval(_colinear_equilibrium_function, x_m2 + eps, 3.0, mu), 0.0, 0.0]),
        "L3": np.array([_root_in_interval(_colinear_equilibrium_function, -3.0, x_m1 - eps, mu), 0.0, 0.0]),
        "L4": np.array([0.5 - mu, np.sqrt(3.0) / 2.0, 0.0]),
        "L5": np.array([0.5 - mu, -np.sqrt(3.0) / 2.0, 0.0]),
    }


def nondim_dv_to_mps(dv_nd: float, distance_km: float = EARTH_MOON_DISTANCE_KM, time_unit_s: float = EARTH_MOON_TIME_UNIT_S) -> float:
    return float(dv_nd) * distance_km * 1000.0 / time_unit_s
