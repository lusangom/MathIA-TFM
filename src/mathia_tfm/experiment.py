"""Fichero experiment.py.

Contiene la ejecución de los runs del experimento y el guardado de sus
resultados: para cada instancia y run se generan la población inicial, se
ejecutan los tres algoritmos y se preparan las filas de los cuatro ficheros de
resultados.
"""

import numpy as np
import pandas as pd

from .algorithms import (
    feasible_population,
    initial_population,
    run_algorithm,
    unique_front_indices,
)
from .config import ALGORITHMS, MAX_EVALS
from .problem import AllocationProblem


def sample_hv_history(history, max_points=301):
    """Función reducir el historial del hipervolumen.

    Función usada para conservar como mucho ``max_points`` valores del
    hipervolumen registrado durante un run, repartidos de forma uniforme a lo
    largo de las evaluaciones. Así el fichero de convergencia no crece
    demasiado y se puede dibujar igualmente la curva de cada run.

    Args:
        history (list): Lista de diccionarios con las evaluaciones y el HV registrados durante el run.
        max_points (int): Número máximo de valores que se conservan.

    Returns:
        list: Lista de diccionarios con las evaluaciones y el HV conservados.
    """
    evaluations = np.asarray([row["evaluations"] for row in history], dtype=int)
    values = np.asarray([row["HV"] for row in history], dtype=float)
    order = np.argsort(evaluations)
    evaluations, values = evaluations[order], values[order]

    # Elegimos evaluaciones repartidas uniformemente a lo largo del run
    target = np.linspace(evaluations[0], evaluations[-1],
                         num=min(max_points, len(evaluations)), dtype=int)
    positions = np.clip(np.searchsorted(evaluations, target, side="right") - 1,
                        0, len(values) - 1)
    return [{"evaluations": int(evaluations[p]), "HV": float(values[p])}
            for p in np.unique(positions)]


def rows_from_run(instance_id, instance, problem, algorithm, run, seed,
                  result, history):
    """Función filas de un run.

    Función usada para preparar, a partir de un run terminado, las filas de los
    cuatro ficheros de resultados: el resumen del run, las soluciones factibles
    de la población final, los puntos del frente y el historial del
    hipervolumen.

    Args:
        instance_id (str): Identificador de la instancia.
        instance (dict): Instancia del experimento.
        problem (AllocationProblem): Problema de la instancia.
        algorithm (str): Nombre del algoritmo.
        run (int): Número de run.
        seed (int): Semilla del run.
        result (Result): Resultado de pymoo del run.
        history (list): Historial del hipervolumen registrado durante el run.

    Returns:
        tuple: Fila del resumen y listas de filas de candidatos, frente e historial del HV.

    Raises:
        RuntimeError: Si la población final no tiene ninguna solución factible.
    """
    X, F = feasible_population(result)
    if len(X) == 0:
        raise RuntimeError(f"No hubo soluciones factibles en {instance_id}, {algorithm}, run {run}.")
    front = unique_front_indices(F)
    keys = {"instance_id": instance_id, "algorithm": algorithm, "run": run, "seed": seed}

    # Resumen del run
    run_row = {**keys, "n_eval": int(result.algorithm.evaluator.n_eval),
               "n_feasible": len(X), "front_points": len(front)}

    # Todas las soluciones factibles de la población final
    candidate_rows = [
        {**keys, "candidate": number, "f1": float(f[0]), "f2": float(f[1]),
         "total_time": float(problem.times[x].sum()), "n_resources": int(x.sum())}
        for number, (x, f) in enumerate(zip(X, F))]

    # Puntos del frente, con las actividades seleccionadas y el cromosoma
    front_rows = []
    for number, index in enumerate(front, start=1):
        ids = [instance["resources"][j]["id"] for j in np.flatnonzero(X[index])]
        front_rows.append({**keys, "front_point": number,
                           "f1": float(F[index, 0]), "f2": float(F[index, 1]),
                           "selected_ids": ",".join(map(str, ids)),
                           "chromosome": "".join(map(str, X[index].astype(int)))})

    # Historial del HV reducido
    hv_rows = [{**keys, **row} for row in sample_hv_history(history)]
    return run_row, candidate_rows, front_rows, hv_rows


def append_rows(rows, path):
    """Función añadir filas.

    Función usada para añadir filas al final de un fichero CSV. La cabecera
    solo se escribe la primera vez, cuando el fichero todavía no existe.

    Args:
        rows (list): Lista de diccionarios, uno por fila.
        path (Path): Ruta del fichero CSV.
    """
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def run_instances(instances, n_runs, seed_function):
    """Función ejecutar runs.

    Función usada para ejecutar los tres algoritmos en cada instancia y run.
    En cada run se genera una población inicial y los tres algoritmos parten de
    ella con la misma semilla. Al terminar cada run se devuelven sus filas de
    resultados, para que se puedan guardar sin esperar al final del
    experimento.

    Args:
        instances (dict): Instancias del experimento.
        n_runs (int): Número de runs por instancia y algoritmo.
        seed_function (callable): Función que recibe la posición de la instancia, la instancia y el run, y devuelve la semilla.

    Yields:
        tuple: Identificador de la instancia, número de run y diccionario con las filas de los cuatro ficheros.
    """
    for i, (instance_id, instance) in enumerate(instances.items()):
        problem = AllocationProblem(instance)

        for run in range(1, n_runs + 1):
            seed = seed_function(i, instance, run)
            initial = initial_population(problem, seed)
            rows = {"runs": [], "candidates": [], "fronts": [], "hv": []}

            # Los tres algoritmos parten de la misma población inicial y usan la misma semilla
            for algorithm in ALGORITHMS:
                result, history = run_algorithm(problem, algorithm, initial.copy(),
                                                seed, MAX_EVALS)
                run_row, candidates, front, hv = rows_from_run(
                    instance_id, instance, problem, algorithm, run, seed,
                    result, history)
                rows["runs"].append(run_row)
                rows["candidates"].extend(candidates)
                rows["fronts"].extend(front)
                rows["hv"].extend(hv)

            yield instance_id, run, rows
