"""Normalización, indicadores de calidad y contrastes estadísticos."""

import numpy as np
from scipy.stats import wilcoxon


def to_losses(objectives, lower, upper):
    """Convierte objetivos que se maximizan en pérdidas entre 0 y 1."""
    objectives = np.atleast_2d(np.asarray(objectives, dtype=float))
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    span = upper - lower
    span = np.where(span <= 1e-12, 1.0, span)

    return np.clip((upper - objectives) / span, 0.0, 1.0)


def igd_plus(approximation, reference):
    """Calcula IGD+ para objetivos expresados como pérdidas a minimizar."""
    approximation = np.atleast_2d(np.asarray(approximation, dtype=float))
    reference = np.atleast_2d(np.asarray(reference, dtype=float))

    if approximation.shape[1] != reference.shape[1]:
        raise ValueError("Los dos conjuntos deben tener el mismo número de objetivos.")

    distances = np.maximum(
        approximation[np.newaxis, :, :] - reference[:, np.newaxis, :],
        0.0,
    )
    distances = np.sqrt(np.sum(distances ** 2, axis=2))
    return float(np.mean(np.min(distances, axis=1)))


def safe_wilcoxon_paired(a, b, tolerance=1e-12):
    """Compara dos listas emparejadas y trata aparte las diferencias nulas."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError("Las dos listas deben tener el mismo tamaño.")

    valid = np.isfinite(a) & np.isfinite(b)
    differences = a[valid] - b[valid]
    differences[np.abs(differences) <= tolerance] = 0.0

    if len(differences) == 0 or np.all(differences == 0):
        return 0.0, 1.0

    result = wilcoxon(
        differences,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto",
    )
    return float(result.statistic), float(result.pvalue)


def holm_adjust(p_values):
    """Aplica el ajuste de Holm a una lista de valores p."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan, dtype=float)
    valid_indices = np.flatnonzero(np.isfinite(p_values))

    if len(valid_indices) == 0:
        return adjusted

    order = valid_indices[np.argsort(p_values[valid_indices])]
    running = 0.0
    count = len(order)

    for rank, index in enumerate(order):
        corrected = min(1.0, (count - rank) * p_values[index])
        running = max(running, corrected)
        adjusted[index] = running

    return adjusted
