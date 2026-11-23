"""Fichero metrics.py.

Contiene la normalización de los objetivos, el cálculo del IGD+ y los
contrastes estadísticos (test de Wilcoxon y ajuste de Holm).
"""

import numpy as np
from scipy.stats import wilcoxon


def to_losses(objectives, lower, upper):
    """Función convertir en pérdidas.

    Función usada para normalizar los objetivos de una instancia y
    convertirlos en pérdidas entre 0 y 1, que se minimizan. Una pérdida de 0
    corresponde al mayor valor encontrado del objetivo y una de 1 al menor.

    Args:
        objectives (np.ndarray): Valores de los objetivos, una solución por fila.
        lower (np.ndarray): Menor valor encontrado de cada objetivo.
        upper (np.ndarray): Mayor valor encontrado de cada objetivo.

    Returns:
        np.ndarray: Pérdidas normalizadas entre 0 y 1.
    """
    objectives = np.atleast_2d(np.asarray(objectives, dtype=float))
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    # Si un objetivo tiene siempre el mismo valor, evitamos dividir entre cero
    span = upper - lower
    span = np.where(span <= 1e-12, 1.0, span)

    return np.clip((upper - objectives) / span, 0.0, 1.0)


def igd_plus(approximation, reference):
    """Función IGD+.

    Función usada para calcular el indicador IGD+ de un frente respecto a un
    frente de referencia, con los objetivos expresados como pérdidas. Para
    cada punto de la referencia se calcula la distancia al punto más cercano
    del frente, contando solo lo que el frente es peor, y después se hace la
    media.

    Args:
        approximation (np.ndarray): Frente del run, en pérdidas.
        reference (np.ndarray): Frente de referencia, en pérdidas.

    Returns:
        float: Valor del IGD+ (cuanto menor, mejor).

    Raises:
        ValueError: Si los dos frentes no tienen el mismo número de objetivos.
    """
    approximation = np.atleast_2d(np.asarray(approximation, dtype=float))
    reference = np.atleast_2d(np.asarray(reference, dtype=float))

    if approximation.shape[1] != reference.shape[1]:
        raise ValueError("Los dos conjuntos deben tener el mismo número de objetivos.")

    # Distancia de cada punto de la referencia a cada punto del frente, solo donde el frente es peor
    distances = np.maximum(
        approximation[np.newaxis, :, :] - reference[:, np.newaxis, :],
        0.0,
    )
    distances = np.sqrt(np.sum(distances ** 2, axis=2))
    return float(np.mean(np.min(distances, axis=1)))


def safe_wilcoxon_paired(a, b, tolerance=1e-12):
    """Función test de Wilcoxon pareado.

    Función usada para comparar dos algoritmos con el test de Wilcoxon de
    rangos con signo, emparejando sus runs. Las diferencias muy pequeñas se
    consideran nulas. Si todas las diferencias son nulas, los dos algoritmos
    han obtenido lo mismo y se devuelve p = 1 sin llamar al test.

    Args:
        a (list): Valores del indicador del primer algoritmo, uno por run.
        b (list): Valores del indicador del segundo algoritmo, emparejados con los de a.
        tolerance (float): Diferencia por debajo de la cual se considera nula.

    Returns:
        tuple: Estadístico del test y valor p.

    Raises:
        ValueError: Si las dos listas no tienen el mismo tamaño.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError("Las dos listas deben tener el mismo tamaño.")

    # Calculamos las diferencias por run y ponemos a cero las muy pequeñas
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
    """Función ajuste de Holm.

    Función usada para corregir los valores p cuando se hacen varias
    comparaciones a la vez. Los valores p se ordenan de menor a mayor, cada
    uno se multiplica por el número de comparaciones que quedan y se mantiene
    el orden entre ellos.

    Args:
        p_values (list): Lista de valores p.

    Returns:
        np.ndarray: Valores p ajustados, en el mismo orden que los originales.
    """
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan, dtype=float)
    valid_indices = np.flatnonzero(np.isfinite(p_values))

    if len(valid_indices) == 0:
        return adjusted

    # Recorremos los valores p de menor a mayor
    order = valid_indices[np.argsort(p_values[valid_indices])]
    running = 0.0
    count = len(order)

    for rank, index in enumerate(order):
        corrected = min(1.0, (count - rank) * p_values[index])
        running = max(running, corrected)
        adjusted[index] = running

    return adjusted
