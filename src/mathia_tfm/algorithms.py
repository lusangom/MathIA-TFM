"""Configuración de los algoritmos para extraer sus frentes."""

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.population import Population
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize

from .config import ALGORITHMS, P_CROSS, P_MUTATION, POP_SIZE
from .monitoring import HVProgressCallback
from .problem import RepairTime


def initial_population(problem, seed, pop_size=POP_SIZE):
    """Genera una población factible y sin cromosomas duplicados."""
    rng = np.random.default_rng(seed)

    # RepairTime mezcla los recursos con el generador global de NumPy.
    np.random.seed(seed)
    repair = RepairTime()

    individuals = []
    seen = set()
    attempts = 0

    while len(individuals) < pop_size:
        attempts += 1
        if attempts > pop_size * 100:
            raise RuntimeError("No se pudo generar una población única.")

        chromosome = rng.random(problem.n_var) < 0.5
        chromosome = repair._do(problem, chromosome.reshape(1, -1))[0]
        key = np.packbits(chromosome).tobytes()

        if key not in seen:
            seen.add(key)
            individuals.append(chromosome)

    return np.asarray(individuals, dtype=bool)


def make_algorithm(name, initial_individuals, problem):
    """Crea un algoritmo con representación y operadores comunes."""
    if name not in ALGORITHMS:
        raise ValueError(f"Algoritmo no contemplado: {name}")

    common = {
        "pop_size": POP_SIZE,
        "sampling": Population.new("X", initial_individuals.copy()),
        "crossover": TwoPointCrossover(prob=P_CROSS),
        "mutation": BitflipMutation(
            prob=P_MUTATION,
            prob_var=1 / problem.n_var,
        ),
        "repair": RepairTime(),
        "eliminate_duplicates": True,
    }

    if name == "NSGA-II":
        return NSGA2(**common)

    if name == "SPEA2":
        return SPEA2(**common)

    # SMS-EMOA es de estado estacionario: un descendiente por iteración.
    return SMSEMOA(**common, n_offsprings=1)


def run_algorithm(problem, name, initial_individuals, seed, max_evals,
                  hv_record_every=100):
    """Ejecuta un algoritmo y registra el HV cada ``hv_record_every`` evaluaciones."""
    algorithm = make_algorithm(name, initial_individuals, problem)
    callback = HVProgressCallback(
        reference_point=[0.0, 0.0],
        record_every=hv_record_every,
    )

    result = minimize(
        problem=problem,
        algorithm=algorithm,
        termination=("n_eval", max_evals),
        seed=seed,
        callback=callback,
        verbose=False,
    )

    # pymoo trabaja con una copia del algoritmo; el callback queda en result.
    result.algorithm.callback.finalize(result.algorithm)
    hv_history = result.algorithm.callback.records

    return result, hv_history


def nondominated_indices_max(objectives, tolerance=1e-12):
    """Devuelve los índices no dominados cuando se maximizan los objetivos."""
    objectives = np.asarray(objectives, dtype=float)
    keep = np.ones(len(objectives), dtype=bool)

    for i in range(len(objectives)):
        dominates_i = (
            np.all(objectives >= objectives[i] - tolerance, axis=1)
            & np.any(objectives > objectives[i] + tolerance, axis=1)
        )
        dominates_i[i] = False
        keep[i] = not dominates_i.any()

    return np.flatnonzero(keep)


def unique_front_indices(objectives):
    """Devuelve los índices del frente sin vectores de objetivos repetidos."""
    objectives = np.asarray(objectives, dtype=float)
    front_indices = nondominated_indices_max(objectives)

    if len(front_indices) == 0:
        return front_indices

    _, first_indices = np.unique(
        np.round(objectives[front_indices], 12),
        axis=0,
        return_index=True,
    )
    return front_indices[np.sort(first_indices)]


def feasible_population(result, tolerance=1e-9):
    """Extrae la población factible y devuelve objetivos en convención de maximización."""
    chromosomes = np.atleast_2d(result.pop.get("X")).astype(bool)
    objectives = -np.atleast_2d(result.pop.get("F"))
    constraints = np.atleast_2d(result.pop.get("G"))

    feasible = np.all(constraints <= tolerance, axis=1)
    return chromosomes[feasible], objectives[feasible]
