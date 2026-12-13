"""Safeguarded Anderson acceleration of Higham's Dykstra iteration."""

from __future__ import annotations

import typing as t

from ._maths import xp


def _anderson_step(states: list[t.Any], residuals: list[t.Any], depth: int) -> t.Any:
    """Propose a Type-II Anderson step in the constrained subspace.

    Args:
        states: Recent fixed-point iterates.
        residuals: Corresponding fixed-point residuals.
        depth: Maximum number of residual differences to retain.

    Returns:
        An accelerated iterate, or None if the extrapolation is unreliable.
    """
    if len(states) > depth + 1:
        states.pop(0)
        residuals.pop(0)
    if len(states) < 2:
        return None
    df = xp.stack([b - a for a, b in zip(residuals[:-1], residuals[1:], strict=True)], axis=1)
    dx = xp.stack([b - a for a, b in zip(states[:-1], states[1:], strict=True)], axis=1)
    try:
        coefficients = xp.linalg.lstsq(df, residuals[-1], rcond=1e-12)[0]
    except xp.linalg.LinAlgError:
        return None
    if not bool(xp.all(xp.isfinite(coefficients))) or float(xp.linalg.norm(coefficients).item()) > 1e3:
        return None
    return states[-1] + residuals[-1] - (dx + df) @ coefficients


def higham_projection(
    source: t.Any,
    *,
    pattern: t.Sequence[tuple[int, int]] | None,
    minimum_eigenvalue: float,
    tolerance: float,
    max_iterations: int,
    anderson_depth: int,
    weight: t.Any = None,
) -> t.Any:
    """Solve the nearest-correlation problem in the constrained dual subspace.

    Args:
        source: Symmetric matrix with unit diagonal on the active backend.
        pattern: Optional fixed symmetric correlation entries.
        minimum_eigenvalue: Lower eigenvalue bound on the original scale.
        tolerance: Relative fixed-point residual tolerance.
        max_iterations: Maximum number of PSD projections, including rejected trials.
        anderson_depth: Anderson history length; zero selects plain Dykstra.
        weight: Optional normalised positive row weight vector.

    Returns:
        The nearest correlation matrix to numerical tolerance.

    Raises:
        RuntimeError: If the projection budget is exhausted.
    """
    n = source.shape[0]
    if weight is None:
        matrix = source.copy()
        scale = None
    else:
        root = xp.sqrt(weight)
        scale = root[:, None] * root[None, :]
        matrix = source * scale

    # Shift the floor to zero before the weighted congruence transformation.
    index = xp.arange(n)
    matrix[index, index] = 1.0 - minimum_eigenvalue if weight is None else (1.0 - minimum_eigenvalue) * weight
    mask = xp.eye(n, dtype=bool)
    if pattern:
        rows = xp.asarray([i for i, _ in pattern], dtype=int)
        cols = xp.asarray([j for _, j in pattern], dtype=int)
        mask[rows, cols] = True
        mask[cols, rows] = True

    # R = Y - correction in Dykstra's iteration. Its unconstrained entries
    # never change: R_next = R + P_affine(P_psd(R)) - P_psd(R).
    # Keeping only constrained entries also preserves the dual optimality
    # condition under Anderson extrapolation, unlike accelerating Y alone.
    target = matrix[mask].copy()
    state = target.copy()
    states: list[t.Any] = []
    residuals: list[t.Any] = []
    fallback = None
    threshold = 0.0
    for _ in range(max_iterations):
        matrix[mask] = state
        eigenvalues, eigenvectors = xp.linalg.eigh((matrix + matrix.T) * 0.5)
        projected = (eigenvectors * xp.maximum(eigenvalues, 0.0)) @ eigenvectors.T
        projected = (projected + projected.T) * 0.5
        residual = target - projected[mask]
        norm = float(xp.linalg.norm(residual).item())

        # Accept extrapolation only if its actual residual decreases enough.
        # Otherwise restart history and resume from the ordinary Dykstra step.
        if fallback is not None and not norm <= threshold:
            state = fallback
            fallback = None
            states.clear()
            residuals.clear()
            continue
        fallback = None

        if norm <= tolerance * max(1.0, float(xp.linalg.norm(projected).item())):
            candidate = projected if scale is None else projected / scale
            candidate[mask] = source[mask]
            if float(xp.linalg.eigvalsh(candidate)[0].item()) >= minimum_eigenvalue - 10.0 * tolerance:
                return candidate

        plain = state + residual
        if anderson_depth:
            states.append(state)
            residuals.append(residual)
            proposal = _anderson_step(states, residuals, anderson_depth)
            if proposal is not None and bool(xp.all(xp.isfinite(proposal))):
                fallback = plain
                threshold = 0.9 * norm
                state = proposal
                continue
            if len(states) > 1:
                states.clear()
                residuals.clear()
        state = plain

    raise RuntimeError("Nearest correlation matrix iteration did not converge; increase max_iterations.")
