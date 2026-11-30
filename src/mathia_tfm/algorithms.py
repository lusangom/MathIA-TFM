"""Fichero algorithms.py.

Contiene la generación de la población inicial, la configuración de NSGA-II,
SPEA2 y SMS-EMOA, la ejecución de un run y la extracción del frente de la
población final.
"""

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
    """Función inicializar población.

    Función usada para generar la población inicial de un run. Cada selección
    se crea al azar, con probabilidad 0,5 para cada actividad, se repara para
    que cumpla el límite de tiempo y se añade solo si no está repetida, hasta
    tener ``pop_size`` selecciones.

    Args:
        problem (AllocationProblem): Problema de la instancia.
        seed (int): Semilla del run.
        pop_size (int): Tamaño de la población.

    Returns:
        np.ndarray: Matriz booleana con una selección por fila.

    Raises:
        RuntimeError: Si no se consigue una población sin selecciones repetidas.
    """
    rng = np.random.default_rng(seed)

    # RepairTime mezcla las actividades con el generador global de NumPy, por lo que también lo fijamos
    np.random.seed(seed)
    repair = RepairTime()

    individuals = []
    seen = set()
    attempts = 0

    # Generamos selecciones hasta tener la población completa
    while len(individuals) < pop_size:
        attempts += 1
        if attempts > pop_size * 100:
            raise RuntimeError("No se pudo generar una población única.")

        # Creamos una selección al azar y la reparamos
        chromosome = rng.random(problem.n_var) < 0.5
        chromosome = repair._do(problem, chromosome.reshape(1, -1))[0]
        key = np.packbits(chromosome).tobytes()

        # Solo la añadimos si no está repetida
        if key not in seen:
            seen.add(key)
            individuals.append(chromosome)

    return np.asarray(individuals, dtype=bool)


def make_algorithm(name, initial_individuals, problem):
    """Función crear algoritmo.

    Función usada para crear NSGA-II, SPEA2 o SMS-EMOA con la misma
    configuración: población inicial, cruce de dos puntos, mutación bit-flip,
    reparación y eliminación de duplicados.

    Args:
        name (str): Nombre del algoritmo ("NSGA-II", "SPEA2" o "SMS-EMOA").
        initial_individuals (np.ndarray): Población inicial.
        problem (AllocationProblem): Problema de la instancia.

    Returns:
        Algorithm: Algoritmo de pymoo configurado.

    Raises:
        ValueError: Si el nombre no corresponde a ninguno de los tres algoritmos.
    """
    if name not in ALGORITHMS:
        raise ValueError(f"Algoritmo no contemplado: {name}")

    # Configuración común a los tres algoritmos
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

    # SMS-EMOA es de estado estacionario: genera un solo descendiente por iteración
    return SMSEMOA(**common, n_offsprings=1)


def run_algorithm(problem, name, initial_individuals, seed, max_evals,
                  hv_record_every=100):
    """Función ejecutar algoritmo.

    Función usada para ejecutar un run completo de un algoritmo. Durante la
    búsqueda se registra el hipervolumen cada ``hv_record_every``
    evaluaciones.

    Args:
        problem (AllocationProblem): Problema de la instancia.
        name (str): Nombre del algoritmo.
        initial_individuals (np.ndarray): Población inicial.
        seed (int): Semilla del run.
        max_evals (int): Número máximo de evaluaciones.
        hv_record_every (int): Cada cuántas evaluaciones se registra el hipervolumen.

    Returns:
        tuple: Resultado de pymoo y lista con la evolución del hipervolumen.
    """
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

    # pymoo trabaja con una copia del algoritmo, por lo que el registro del HV está en result
    result.algorithm.callback.finalize(result.algorithm)
    hv_history = result.algorithm.callback.records

    return result, hv_history


def nondominated_indices_max(objectives, tolerance=1e-12):
    """Función índices no dominados.

    Función usada para encontrar las soluciones que no están dominadas por
    ninguna otra cuando los dos objetivos se maximizan. Una solución está
    dominada si otra es igual o mejor en los dos objetivos y estrictamente
    mejor en al menos uno.

    Args:
        objectives (np.ndarray): Matriz con los valores de los objetivos, una solución por fila.
        tolerance (float): Tolerancia para comparar valores en coma flotante.

    Returns:
        np.ndarray: Índices de las soluciones no dominadas.
    """
    objectives = np.asarray(objectives, dtype=float)
    keep = np.ones(len(objectives), dtype=bool)

    # Para cada solución comprobamos si alguna otra la domina
    for i in range(len(objectives)):
        dominates_i = (
            np.all(objectives >= objectives[i] - tolerance, axis=1)
            & np.any(objectives > objectives[i] + tolerance, axis=1)
        )
        dominates_i[i] = False
        keep[i] = not dominates_i.any()

    return np.flatnonzero(keep)


def unique_front_indices(objectives):
    """Función índices del frente.

    Función usada para obtener los puntos del frente de un conjunto de
    soluciones: las no dominadas, con un solo punto por cada par de valores de
    los objetivos, ya que varias selecciones distintas pueden tener los mismos.

    Args:
        objectives (np.ndarray): Matriz con los valores de los objetivos, una solución por fila.

    Returns:
        np.ndarray: Índices de las soluciones del frente, en su orden original.
    """
    objectives = np.asarray(objectives, dtype=float)
    front_indices = nondominated_indices_max(objectives)

    if len(front_indices) == 0:
        return front_indices

    # Si dos soluciones tienen los mismos objetivos, nos quedamos con la primera
    _, first_indices = np.unique(
        np.round(objectives[front_indices], 12),
        axis=0,
        return_index=True,
    )
    return front_indices[np.sort(first_indices)]


def feasible_population(result, tolerance=1e-9):
    """Función población factible.

    Función usada para quedarse con las soluciones de la población final que
    cumplen el límite de tiempo. Los objetivos se devuelven con signo
    positivo, es decir, como utilidades que se maximizan.

    Args:
        result (Result): Resultado de pymoo del run.
        tolerance (float): Tolerancia para considerar que se cumple la restricción.

    Returns:
        tuple: Selecciones factibles y sus valores de f1 y f2.
    """
    # Cambiamos el signo de F, porque pymoo guarda los objetivos como si se minimizaran
    chromosomes = np.atleast_2d(result.pop.get("X")).astype(bool)
    objectives = -np.atleast_2d(result.pop.get("F"))
    constraints = np.atleast_2d(result.pop.get("G"))

    feasible = np.all(constraints <= tolerance, axis=1)
    return chromosomes[feasible], objectives[feasible]
