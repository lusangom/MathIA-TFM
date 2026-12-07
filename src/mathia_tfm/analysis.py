"""Fichero analysis.py.

Contiene el cálculo de los indicadores de cada run y los contrastes entre
algoritmos. Estas funciones trabajan con las tablas que guarda el notebook de
experimentación (resumen por run, candidatos factibles y frentes), de modo que
el análisis se puede repetir a partir de los CSV sin volver a ejecutar runs.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

from .algorithms import unique_front_indices
from .metrics import holm_adjust, igd_plus, safe_wilcoxon_paired, to_losses

HV_REFERENCE = np.array([1.1, 1.1])

# Sentido de cada indicador: True si un valor menor es mejor
LOWER_IS_BETTER = {"HV": False, "IGD_plus": True}

CSV_TEXT_COLUMNS = {"chromosome": str, "selected_ids": str}


def read_results_csv(path):
    """Función leer CSV de resultados.

    Función usada para leer un CSV de resultados conservando los cromosomas y
    los identificadores como texto. Sin ``dtype=str``, pandas convierte
    «0010…» en un número y se pierden los ceros iniciales del cromosoma.

    Args:
        path (Path): Ruta del fichero CSV.

    Returns:
        pd.DataFrame: Tabla con los resultados.
    """
    return pd.read_csv(path, dtype=CSV_TEXT_COLUMNS)


def compute_run_metrics(instances, df_runs, df_candidates, df_fronts):
    """Función indicadores de cada run.

    Función usada para calcular el HV y el IGD+ del frente de cada run. Dentro
    de cada instancia, todos los algoritmos comparten la normalización: los
    límites se calculan con los candidatos factibles de todos sus runs. La
    referencia del IGD+ es el conjunto de soluciones no dominadas de esos
    candidatos, es decir, lo mejor encontrado en la instancia y no el frente
    de Pareto verdadero, que no se conoce. Solo se usa para calcular el
    indicador y nunca se presenta como el frente de un run.

    Args:
        instances (dict): Instancias del experimento.
        df_runs (pd.DataFrame): Resumen de cada run.
        df_candidates (pd.DataFrame): Soluciones factibles de cada run.
        df_fronts (pd.DataFrame): Puntos del frente de cada run.

    Returns:
        tuple: Tabla con los límites de normalización de cada instancia y tabla con el HV y el IGD+ de cada run.
    """
    bounds_rows, metric_rows = [], []
    hv_indicator = HV(ref_point=HV_REFERENCE)

    for instance_id in instances:
        # Límites de normalización de la instancia
        candidates = df_candidates[df_candidates.instance_id == instance_id]
        all_F = candidates[["f1", "f2"]].to_numpy(dtype=float)
        lower, upper = all_F.min(axis=0), all_F.max(axis=0)
        bounds_rows.append({
            "instance_id": instance_id,
            "f1_min": lower[0], "f1_max": upper[0],
            "f2_min": lower[1], "f2_max": upper[1],
        })

        # Frente de referencia para el IGD+
        all_losses = to_losses(all_F, lower, upper)
        indices = unique_front_indices(-all_losses)
        reference = np.unique(np.round(all_losses[indices], 12), axis=0)

        runs = df_runs[df_runs.instance_id == instance_id].set_index(["algorithm", "run"])
        fronts = df_fronts[df_fronts.instance_id == instance_id]

        # HV e IGD+ del frente de cada run
        for (algorithm, run), group in fronts.groupby(["algorithm", "run"]):
            front_F = group.sort_values("front_point")[["f1", "f2"]].to_numpy(float)
            losses = to_losses(front_F, lower, upper)
            metric_rows.append({
                "instance_id": instance_id,
                "algorithm": algorithm,
                "run": int(run),
                "seed": int(group.seed.iloc[0]),
                "n_eval": int(runs.loc[(algorithm, run), "n_eval"]),
                "front_points": len(front_F),
                "HV": float(hv_indicator.do(losses)),
                "IGD_plus": igd_plus(losses, reference),
            })

    return pd.DataFrame(bounds_rows), pd.DataFrame(metric_rows)


def paired_tests(df_metrics, algorithms, metrics, instance_ids=None):
    """Función contrastes por parejas.

    Función usada para comparar cada pareja de algoritmos en cada instancia e
    indicador con el test de Wilcoxon pareado por run. Los valores p de las
    tres parejas de una misma instancia e indicador se corrigen con el ajuste
    de Holm.

    Args:
        df_metrics (pd.DataFrame): Tabla con el HV y el IGD+ de cada run.
        algorithms (list): Nombres de los algoritmos.
        metrics (list): Nombres de los indicadores.
        instance_ids (list): Instancias que se comparan (opcional, por defecto todas).

    Returns:
        pd.DataFrame: Tabla con un contraste por fila.
    """
    if instance_ids is None:
        instance_ids = list(dict.fromkeys(df_metrics.instance_id))

    rows = []
    for instance_id in instance_ids:
        part = df_metrics[df_metrics.instance_id == instance_id]
        for metric in metrics:
            # Ponemos los runs en filas y los algoritmos en columnas para emparejarlos
            wide = (part.pivot(index="run", columns="algorithm", values=metric)
                    .reindex(columns=algorithms).sort_index())
            pair_rows = []
            for alg_a, alg_b in combinations(algorithms, 2):
                a, b = wide[alg_a].to_numpy(), wide[alg_b].to_numpy()
                statistic, p_value = safe_wilcoxon_paired(a, b)
                pair_rows.append({
                    "instance_id": instance_id, "metric": metric,
                    "algorithm_a": alg_a, "algorithm_b": alg_b,
                    "median_diff_a_minus_b": float(np.median(a - b)),
                    "mean_diff_a_minus_b": float(np.mean(a - b)),
                    "statistic": statistic, "p_raw": p_value, "n_pairs": len(a),
                })
            # Corregimos los valores p de las tres parejas con el ajuste de Holm
            adjusted = holm_adjust([row["p_raw"] for row in pair_rows])
            for row, p_adj in zip(pair_rows, adjusted):
                row["p_holm"] = float(p_adj)
                row["significant_0.05"] = bool(p_adj < 0.05)
                rows.append(row)

    return pd.DataFrame(rows)


def mean_tables(df_metrics, algorithms, metrics, instance_ids=None):
    """Función medias de los indicadores.

    Función usada para calcular la media de cada indicador en los runs de cada
    algoritmo e instancia, y para indicar qué algoritmo obtiene la mejor media
    en cada instancia: la mayor en el HV y la menor en el IGD+.

    Args:
        df_metrics (pd.DataFrame): Tabla con el HV y el IGD+ de cada run.
        algorithms (list): Nombres de los algoritmos.
        metrics (list): Nombres de los indicadores.
        instance_ids (list): Orden de las instancias (opcional, por defecto el de la tabla).

    Returns:
        tuple: Tabla de medias, con una fila por instancia y una columna por indicador y algoritmo,
            y tabla con el algoritmo de mejor media en cada instancia e indicador.
    """
    if instance_ids is None:
        instance_ids = list(dict.fromkeys(df_metrics.instance_id))

    means = (df_metrics.groupby(["instance_id", "algorithm"])[metrics].mean()
             .unstack("algorithm")
             .reindex(index=instance_ids,
                      columns=pd.MultiIndex.from_product([metrics, algorithms])))

    # Mejor media de cada instancia: la mayor en el HV y la menor en el IGD+
    best = pd.DataFrame(index=means.index)
    for metric in metrics:
        values = means[metric]
        best[metric] = values.idxmin(axis=1) if LOWER_IS_BETTER[metric] else values.idxmax(axis=1)
    return means, best


def test_symbols(df_tests, algorithms, metrics, instance_ids=None, alpha=0.05):
    """Función símbolos de los contrastes.

    Función usada para resumir los contrastes de Wilcoxon con un símbolo por
    pareja de algoritmos, desde el punto de vista del primero: «+» si es
    significativamente mejor que el segundo, «−» si es significativamente
    peor y «≈» si no se detecta una diferencia significativa tras el ajuste
    de Holm. El símbolo «≈» no indica que los dos algoritmos sean
    equivalentes, sino que el test no ha encontrado una diferencia.

    Args:
        df_tests (pd.DataFrame): Tabla de contrastes obtenida con paired_tests.
        algorithms (list): Nombres de los algoritmos.
        metrics (list): Nombres de los indicadores.
        instance_ids (list): Orden de las instancias (opcional, por defecto el de la tabla).
        alpha (float): Nivel de significación.

    Returns:
        pd.DataFrame: Tabla con una fila por instancia y una columna por indicador y pareja de algoritmos.
    """
    if instance_ids is None:
        instance_ids = list(dict.fromkeys(df_tests.instance_id))

    tests = df_tests.set_index(["instance_id", "metric", "algorithm_a", "algorithm_b"])
    pairs = list(combinations(algorithms, 2))
    columns = pd.MultiIndex.from_tuples([(metric, f"{alg_a} vs {alg_b}")
                                         for metric in metrics for alg_a, alg_b in pairs])
    symbols = pd.DataFrame(index=instance_ids, columns=columns)

    for instance_id in instance_ids:
        for metric in metrics:
            for alg_a, alg_b in pairs:
                test = tests.loc[(instance_id, metric, alg_a, alg_b)]
                if test.p_holm < alpha:
                    # Sentido de la diferencia: si la mediana de las diferencias es 0, usamos la media
                    diff = test.median_diff_a_minus_b or test.mean_diff_a_minus_b
                    a_is_better = diff < 0 if LOWER_IS_BETTER[metric] else diff > 0
                    symbol = "+" if a_is_better else "−"
                else:
                    symbol = "≈"
                symbols.loc[instance_id, (metric, f"{alg_a} vs {alg_b}")] = symbol
    return symbols
