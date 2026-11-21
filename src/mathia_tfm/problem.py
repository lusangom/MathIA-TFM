"""Modelo biobjetivo de asignación y reparación de la restricción temporal."""

import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair

from .config import DIAGNOSTICS, T_MAX


def resource_delta(resource, student):
    """Desajuste de curso y nivel de una actividad respecto al estudiante."""
    area = resource["area"]
    delta = (
        int(resource["course"]) - student["course"]
        + int(resource["level"]) - student["L"][area]
    )

    if delta < 0:
        raise ValueError(
            "El recurso está por debajo del nivel permitido para el estudiante."
        )

    return delta


def objective_weights(resources, student, pair):
    """Aportación de cada actividad a cada objetivo: matriz de forma (2, n).

    La aportación de la actividad i al objetivo k es
    (1 / GE_j) * s_k / (s_k + Δ_i), donde j es el área de la actividad.
    """
    weights = np.zeros((len(pair), len(resources)))

    for i, resource in enumerate(resources):
        delta = resource_delta(resource, student)
        ge = student["GE"][resource["area"]]

        for k, diagnosis in enumerate(pair):
            s = DIAGNOSTICS[diagnosis]
            weights[k, i] = (1 / ge) * s / (s + delta)

    return weights


def objective_values(x, resources, student, pair):
    """Calcula la utilidad de la selección para cada uno de los dos diagnósticos."""
    return objective_values_from_weights(
        x, objective_weights(resources, student, pair)
    )


def objective_values_from_weights(x, weights):
    """Suma las aportaciones de las actividades seleccionadas.

    Se suma en orden y de una en una, como en la versión original del código,
    para obtener exactamente los mismos valores en coma flotante. Por eso no
    se usa ``np.sum`` ni ``sum``, que redondean de otra manera.
    """
    selected = np.flatnonzero(np.asarray(x, dtype=bool))
    values = np.zeros(weights.shape[0])

    for k in range(weights.shape[0]):
        total = 0.0
        for value in weights[k, selected].tolist():
            total += value
        values[k] = total

    return values


class AllocationProblem(ElementwiseProblem):
    """Selección binaria con dos objetivos y un límite de tiempo."""

    def __init__(self, instance):
        self.instance = instance
        self.resources = instance["resources"]
        self.student = instance["student"]
        self.pair = instance["pair"]
        self.times = np.array(
            [resource["time"] for resource in self.resources],
            dtype=float,
        )
        # Las aportaciones no cambian durante la búsqueda: se calculan una vez.
        self.weights = objective_weights(self.resources, self.student, self.pair)

        super().__init__(
            n_var=len(self.resources),
            n_obj=2,
            n_ieq_constr=1,
            xl=0,
            xu=1,
            vtype=bool,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        # pymoo minimiza por defecto; se cambia el signo para maximizar utilidades.
        out["F"] = -objective_values_from_weights(x, self.weights)

        # En pymoo, una restricción es factible cuando G <= 0.
        out["G"] = float(np.sum(self.times * np.asarray(x, dtype=bool)) - T_MAX)


class RepairTime(Repair):
    """Elimina actividades al azar hasta respetar el tiempo máximo."""

    def _do(self, problem, X, **kwargs):
        X = np.asarray(X, dtype=bool).copy()

        for individual in X:
            total_time = float(problem.times[individual].sum())

            if total_time > T_MAX:
                selected_indices = np.flatnonzero(individual)
                np.random.shuffle(selected_indices)

                for index in selected_indices:
                    if total_time <= T_MAX:
                        break

                    individual[index] = False
                    total_time -= problem.times[index]

        return X
