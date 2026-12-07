"""Fichero data.py.

Contiene la generación de los datos sintéticos (catálogo de actividades y
perfiles de los estudiantes), el filtro de las actividades elegibles y la
construcción de las instancias del experimento.
"""

from itertools import combinations

import numpy as np

from .config import (
    AREAS,
    CONTROL_PAIR,
    COURSES,
    DIAGNOSTICS,
    DURATION_LABELS,
    DURATION_SEED,
    DURATIONS,
    LEVELS,
    N_CATALOGUE,
    PROFILES,
    REFERENCE_CATALOGUE,
    OTHER_DATA_CONDITIONS,
    OTHER_DATA_SEEDS,
    STUDENT_COURSE,
    T_MAX,
    TYPES,
)


def generate_base_resources(seed=1, n_catalogue=N_CATALOGUE):
    """Función generar catálogo base.

    Función usada para generar las características de las actividades del
    catálogo: curso, área, nivel y tipo. La duración se añade después con
    ``with_duration``.

    Args:
        seed (int): Semilla del generador aleatorio.
        n_catalogue (int): Número de actividades del catálogo.

    Returns:
        list: Lista de diccionarios, uno por actividad.
    """
    rng = np.random.default_rng(seed)
    return [
        {
            "id": i,
            "course": int(rng.choice(COURSES)),
            "area": str(rng.choice(AREAS)),
            "level": int(rng.choice(LEVELS)),
            "type": str(rng.choice(TYPES)),
        }
        for i in range(n_catalogue)
    ]


def with_duration(base_resources, name, seed=DURATION_SEED):
    """Función añadir duraciones.

    Función usada para añadir la duración de cada actividad según el catálogo
    ``name``. Cada actividad recibe un número aleatorio q en [0, 1), generado
    con ``seed``, que indica la posición de su duración dentro del intervalo,
    y su duración es ``mínimo + floor(q · (máximo - mínimo))``. Con la misma
    semilla, los tres catálogos usan los mismos números, de modo que solo
    cambia la amplitud del intervalo y cada actividad mantiene su posición.

    Args:
        base_resources (list): Lista de actividades sin duración.
        name (str): Nombre del catálogo de duraciones.
        seed (int): Semilla de los números aleatorios que fijan la posición de cada actividad.

    Returns:
        list: Lista de actividades con su duración en minutos.

    Raises:
        ValueError: Si el nombre del catálogo no existe.
    """
    if name not in DURATIONS:
        raise ValueError(f"Catálogo de duraciones desconocido: {name}")

    # Generamos un número aleatorio por actividad y lo escalamos al intervalo del catálogo
    low, high = DURATIONS[name]
    positions = np.random.default_rng(seed).random(len(base_resources))
    durations = low + np.floor(positions * (high - low)).astype(int)

    return [
        {**resource, "time": int(duration)}
        for resource, duration in zip(base_resources, durations)
    ]


def level_from_evaluation(value):
    """Función nivel del estudiante.

    Función usada para obtener el nivel del estudiante en un área a partir de
    su evaluación global GE: nivel 1 si GE es menor que 5, nivel 2 si está
    entre 5 y 9, y nivel 3 si es 10 o más.

    Args:
        value (int): Evaluación global GE del estudiante en el área.

    Returns:
        int: Nivel del estudiante en el área (1, 2 o 3).
    """
    return 1 if value <= 4 else 2 if value <= 9 else 3


def make_profile(name, seed=None):
    """Función generar perfil.

    Función usada para generar un estudiante sintético con necesidad de
    refuerzo alta, media o baja. Su evaluación global GE en cada área (de 1 a
    15) se genera al azar dentro del intervalo del perfil. Un valor bajo
    indica más necesidad de refuerzo. Si no se indica ``seed``, se usa la
    semilla fija del perfil en ``PROFILES``.

    Args:
        name (str): Nombre del perfil ("alta", "media" o "baja").
        seed (int): Semilla del generador aleatorio (opcional).

    Returns:
        dict: Diccionario con el perfil, el curso, la evaluación GE y el nivel en cada área.

    Raises:
        ValueError: Si el nombre del perfil no existe.
    """
    if name not in PROFILES:
        raise ValueError(f"Perfil desconocido: {name}")

    # Generamos la evaluación de cada área y calculamos el nivel correspondiente
    low, high, profile_seed = PROFILES[name]
    rng = np.random.default_rng(profile_seed if seed is None else seed)
    evaluations = {area: int(rng.integers(low, high + 1)) for area in AREAS}
    levels = {
        area: level_from_evaluation(value)
        for area, value in evaluations.items()
    }

    return {
        "profile": name,
        "course": STUDENT_COURSE,
        "GE": evaluations,
        "L": levels,
    }


def eligible_resources(catalogue, student):
    """Función actividades elegibles.

    Función usada para quedarse con las actividades que puede hacer el
    estudiante: las que tienen al menos su nivel en el área y son de su curso
    o del siguiente.

    Args:
        catalogue (list): Lista de actividades del catálogo.
        student (dict): Diccionario con la información del estudiante.

    Returns:
        list: Lista de actividades elegibles.
    """
    return [
        resource
        for resource in catalogue
        if resource["level"] >= student["L"][resource["area"]]
        and student["course"] <= resource["course"] <= student["course"] + 1
    ]


def build_main_instances():
    """Función construir instancias principales.

    Función usada para construir las doce condiciones y las diez instancias
    del diseño. E1 cambia el catálogo de duraciones, E2 el perfil del
    estudiante y E3 la pareja de diagnósticos. El caso de referencia
    (catálogo con mucha variedad, perfil medio y pareja AACC-Discalculia)
    aparece en los tres bloques y se crea una sola vez.

    Returns:
        tuple: Diccionario con las diez instancias y lista con las doce condiciones.

    Raises:
        AssertionError: Si no se obtienen 12 condiciones y 10 instancias.
    """
    # Generamos el catálogo base, sus tres versiones de duraciones y los tres perfiles
    base_resources = generate_base_resources()
    catalogues = {
        name: with_duration(base_resources, name)
        for name in DURATIONS
    }
    profiles = {
        name: make_profile(name)
        for name in PROFILES
    }

    instances = {}
    conditions = []

    def register(instance_id, catalogue_name, profile_name, pair, block, label):
        """Función registrar condición.

        Función usada para añadir una condición del diseño y, si su instancia
        todavía no existe, crearla.

        Args:
            instance_id (str): Identificador de la instancia.
            catalogue_name (str): Nombre del catálogo de duraciones.
            profile_name (str): Nombre del perfil del estudiante.
            pair (tuple): Pareja de diagnósticos.
            block (str): Bloque del diseño (E1, E2 o E3).
            label (str): Descripción de la condición.

        Raises:
            ValueError: Si el estudiante no tiene actividades elegibles.
        """
        if instance_id not in instances:
            student = profiles[profile_name]
            catalogue = catalogues[catalogue_name]
            resources = eligible_resources(catalogue, student)

            if not resources:
                raise ValueError(f"No hay actividades elegibles para {instance_id}")

            instances[instance_id] = {
                "instance_id": instance_id,
                "catalogue_name": catalogue_name,
                "profile_name": profile_name,
                "pair": tuple(pair),
                "student": student,
                "catalogue": catalogue,
                "resources": resources,
            }

        conditions.append({
            "block": block,
            "condition": label,
            "instance_id": instance_id,
        })

    # E1: cambiamos la variedad de las duraciones del catálogo. El estudiante es siempre el de
    # necesidad media: "media" es el perfil, no el catálogo con variedad media
    for duration in DURATIONS:
        instance_id = "control" if duration == REFERENCE_CATALOGUE else f"E1_{duration}"
        register(
            instance_id, duration, "media", CONTROL_PAIR,
            "E1", f"Catálogo con {DURATION_LABELS[duration]}",
        )

    # E2: cambiamos el perfil del estudiante
    for profile in PROFILES:
        instance_id = "control" if profile == "media" else f"E2_{profile}"
        register(
            instance_id, REFERENCE_CATALOGUE, profile, CONTROL_PAIR,
            "E2", f"Perfil {profile}",
        )

    # E3: cambiamos la pareja de diagnósticos, con el catálogo de referencia y el perfil medio
    for pair in combinations(DIAGNOSTICS, 2):
        instance_id = (
            "control"
            if pair == CONTROL_PAIR
            else "E3_" + "_".join(pair)
        )
        register(
            instance_id, REFERENCE_CATALOGUE, "media", pair,
            "E3", "Pareja " + " + ".join(pair),
        )

    if len(conditions) != 12 or len(instances) != 10:
        raise AssertionError("Se esperaban 12 condiciones y 10 instancias únicas")

    return instances, conditions


def build_other_data_instances():
    """Función construir instancias con otros datos.

    Función usada para construir las seis instancias de la comprobación con
    otros datos. Para cada semilla de ``OTHER_DATA_SEEDS`` se genera un
    catálogo base nuevo, con sus duraciones y sus estudiantes, y se crean las
    dos condiciones de ``OTHER_DATA_CONDITIONS``. La pareja de diagnósticos es
    la del caso de referencia.

    Returns:
        dict: Diccionario con las seis instancias.

    Raises:
        ValueError: Si algún estudiante no tiene actividades elegibles.
    """
    instances = {}

    # Para cada réplica generamos un catálogo y unos estudiantes nuevos
    for replicate, data_seed in enumerate(OTHER_DATA_SEEDS, start=1):
        base_resources = generate_base_resources(seed=data_seed)
        profile_seeds = {"media": data_seed + 100_000, "alta": data_seed + 200_000}
        duration_seed = data_seed + 300_000

        for condition, spec in OTHER_DATA_CONDITIONS.items():
            catalogue_name, profile_name = spec["catalogue"], spec["profile"]
            student = make_profile(profile_name, seed=profile_seeds[profile_name])
            catalogue = with_duration(base_resources, catalogue_name, seed=duration_seed)
            resources = eligible_resources(catalogue, student)

            if not resources:
                raise ValueError(
                    f"No hay actividades elegibles: réplica {replicate}, {condition}"
                )

            instance_id = f"R{replicate:02d}_{condition}"
            instances[instance_id] = {
                "instance_id": instance_id,
                "replicate": replicate,
                "data_seed": data_seed,
                "condition": condition,
                "seed_offset": spec["seed_offset"],
                "catalogue_name": catalogue_name,
                "profile_name": profile_name,
                "pair": tuple(CONTROL_PAIR),
                "student": student,
                "catalogue": catalogue,
                "resources": resources,
            }

    return instances


def zero_delta_summary(instance):
    """Función resumen de actividades con Δ = 0.

    Función usada para contar las actividades del curso y el nivel del
    estudiante (Δ = 0) de una instancia y los minutos que suman, comparados
    con el tiempo máximo. Estas actividades aportan lo mismo a los dos
    objetivos, sea cual sea s.

    Args:
        instance (dict): Instancia del experimento.

    Returns:
        dict: Número de actividades elegibles y con Δ = 0, sus minutos y su proporción respecto a T_MAX.
    """
    # Calculamos el desajuste de cada actividad y nos quedamos con las de Δ = 0
    student = instance["student"]
    deltas = [
        resource["course"] - student["course"]
        + resource["level"] - student["L"][resource["area"]]
        for resource in instance["resources"]
    ]
    zero = [r for r, d in zip(instance["resources"], deltas) if d == 0]
    minutes = int(sum(r["time"] for r in zero))

    return {
        "instance_id": instance["instance_id"],
        "eligible_resources": len(instance["resources"]),
        "delta0_resources": len(zero),
        "delta0_minutes": minutes,
        "delta0_minutes_over_T_MAX": minutes / T_MAX,
    }
