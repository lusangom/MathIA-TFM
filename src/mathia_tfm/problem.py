"""Fichero problem.py.

Contiene el modelo biobjetivo del trabajo: el desajuste de cada actividad, su
término en las dos funciones objetivo, la definición del problema para pymoo y
la reparación de la restricción de tiempo.
"""

import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair

from .config import DIAGNOSTICS, T_MAX


def resource_delta(resource, student):
    """Función desajuste de una actividad.

    Función usada para calcular el desajuste Δ de una actividad respecto al
    estudiante. El desajuste es la diferencia de curso más la diferencia de
    nivel en el área de la actividad.

    Args:
        resource (dict): Diccionario con el curso, el área y el nivel de la actividad.
        student (dict): Diccionario con el curso del estudiante y su nivel en cada área.

    Returns:
        int: Desajuste de la actividad respecto al estudiante.

    Raises:
        ValueError: Si la actividad está por debajo del nivel permitido.
    """
    # Calculamos la diferencia de curso más la diferencia de nivel en el área
    area = resource["area"]
    delta = (
        int(resource["course"]) - student["course"]
        + int(resource["level"]) - student["L"][area]
    )

    if delta < 0:
        raise ValueError(
            "La actividad está por debajo del nivel permitido para el estudiante."
        )

    return delta


def objective_weights(resources, student, pair):
    """Función términos de los objetivos.

    Función usada para calcular el término de cada actividad en las dos
    funciones objetivo, f_k(x) = Σ_j (1 / GE_j) · Σ_{i: a_i = j} s_k / (s_k + Δ_i) · x_i.
    El término de la actividad i en el objetivo k es (1 / GE_j) · s_k / (s_k + Δ_i),
    donde j es el área de la actividad.

    Args:
        resources (list): Lista de diccionarios con las actividades elegibles.
        student (dict): Diccionario con la información del estudiante.
        pair (tuple): Pareja de diagnósticos del estudiante.

    Returns:
        np.ndarray: Matriz de forma (2, n) con el término de cada actividad en cada objetivo.
    """
    weights = np.zeros((len(pair), len(resources)))

    # Recorremos las actividades y calculamos su utilidad para cada diagnóstico
    for i, resource in enumerate(resources):
        delta = resource_delta(resource, student)
        ge = student["GE"][resource["area"]]

        for k, diagnosis in enumerate(pair):
            s = DIAGNOSTICS[diagnosis]
            weights[k, i] = (1 / ge) * s / (s + delta)

    return weights


def objective_values(x, resources, student, pair):
    """Función valores de los objetivos.

    Función usada para calcular la utilidad de una selección para cada uno de
    los dos diagnósticos, a partir de las actividades y del estudiante.

    Args:
        x (np.ndarray): Vector binario con un 1 en las actividades seleccionadas.
        resources (list): Lista de diccionarios con las actividades elegibles.
        student (dict): Diccionario con la información del estudiante.
        pair (tuple): Pareja de diagnósticos del estudiante.

    Returns:
        np.ndarray: Vector con los valores de f1 y f2.
    """
    return objective_values_from_weights(
        x, objective_weights(resources, student, pair)
    )


def objective_values_from_weights(x, weights):
    """Función valores de los objetivos a partir de los términos.

    Función usada para sumar los términos de las actividades seleccionadas
    en cada objetivo. Se suman en orden y de uno en uno, de modo que los
    valores en coma flotante coinciden exactamente con los guardados en los
    resultados del experimento. Por ello no se usa ``np.sum`` ni ``sum``, que
    suman en otro orden y pueden diferir en el último decimal.

    Args:
        x (np.ndarray): Vector binario con un 1 en las actividades seleccionadas.
        weights (np.ndarray): Matriz de forma (2, n) con el término de cada actividad en cada objetivo.

    Returns:
        np.ndarray: Vector con los valores de f1 y f2.
    """
    selected = np.flatnonzero(np.asarray(x, dtype=bool))
    values = np.zeros(weights.shape[0])

    # Sumamos uno a uno los términos de las actividades seleccionadas
    for k in range(weights.shape[0]):
        total = 0.0
        for value in weights[k, selected].tolist():
            total += value
        values[k] = total

    return values


class AllocationProblem(ElementwiseProblem):
    """Clase problema de selección de actividades.

    Clase usada para definir el problema en pymoo: una selección binaria de
    actividades con dos objetivos que se maximizan y una restricción de tiempo.
    """

    def __init__(self, instance):
        """Inicializa la clase con la instancia del problema.

        Args:
            instance (dict): Diccionario con las actividades elegibles, el estudiante y la pareja de diagnósticos.
        """
        self.instance = instance
        self.resources = instance["resources"]
        self.student = instance["student"]
        self.pair = instance["pair"]
        self.times = np.array(
            [resource["time"] for resource in self.resources],
            dtype=float,
        )
        # Los términos no cambian durante la búsqueda, por lo que los calculamos una sola vez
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
        """Función evaluar una selección.

        Función usada por pymoo para evaluar una selección. Calcula los dos
        objetivos y la restricción de tiempo y los guarda en ``out``.

        Args:
            x (np.ndarray): Vector binario con la selección.
            out (dict): Diccionario de pymoo donde se guardan los objetivos (F) y la restricción (G).
        """
        # pymoo minimiza por defecto, por lo que cambiamos el signo para maximizar las utilidades
        out["F"] = -objective_values_from_weights(x, self.weights)

        # En pymoo, una restricción se cumple cuando G <= 0
        out["G"] = float(np.sum(self.times * np.asarray(x, dtype=bool)) - T_MAX)


class RepairTime(Repair):
    """Clase reparación de la restricción de tiempo.

    Clase usada para reparar las selecciones que superan el tiempo máximo. A
    cada selección no factible se le quitan actividades al azar hasta que
    cumple el límite de tiempo.
    """

    def _do(self, problem, X, **kwargs):
        """Función reparar.

        Función usada por pymoo para reparar un conjunto de selecciones.

        Args:
            problem (AllocationProblem): Problema con la duración de cada actividad.
            X (np.ndarray): Matriz con una selección por fila.

        Returns:
            np.ndarray: Matriz con las selecciones reparadas.
        """
        X = np.asarray(X, dtype=bool).copy()

        for individual in X:
            # Calculamos el tiempo total de la selección
            total_time = float(problem.times[individual].sum())

            # Si supera el límite, quitamos actividades en orden aleatorio hasta cumplirlo
            if total_time > T_MAX:
                selected_indices = np.flatnonzero(individual)
                np.random.shuffle(selected_indices)

                for index in selected_indices:
                    if total_time <= T_MAX:
                        break

                    individual[index] = False
                    total_time -= problem.times[index]

        return X
