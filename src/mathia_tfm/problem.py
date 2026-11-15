"""Modelo biobjetivo de asignación y reparación de la restricción temporal."""

import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair

from .config import DIAGNOSTICS, T_MAX


def objective_values(x, resources, student, pair):
    """Calcula la utilidad de la selección para cada uno de los dos diagnósticos."""
    x = np.asarray(x, dtype=bool)
    values = np.zeros(2)

    for objective_index, diagnosis in enumerate(pair):
        s = DIAGNOSTICS[diagnosis]

        for selected, resource in zip(x, resources):
            if not selected:
                continue

            area = resource["area"]
            delta = (
                int(resource["course"]) - student["course"]
                + int(resource["level"]) - student["L"][area]
            )

            if delta < 0:
                raise ValueError(
                    "El recurso está por debajo del nivel permitido para el estudiante."
                )

            values[objective_index] += (
                (1 / student["GE"][area]) * s / (s + delta)
            )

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
        out["F"] = -objective_values(
            x,
            self.resources,
            self.student,
            self.pair,
        )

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
