"""Generación de catálogos, perfiles e instancias sintéticas."""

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
    ROBUST_CONDITIONS,
    ROBUST_DATA_SEEDS,
    STUDENT_COURSE,
    T_MAX,
    TYPES,
)


def generate_base_resources(seed=1, n_catalogue=N_CATALOGUE):
    """Genera las características sintéticas de las actividades (sin duración)."""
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
    """Añade las duraciones del catálogo ``name`` con cuantiles compartidos.

    Cada actividad recibe un cuantil q en [0, 1) generado con ``seed``. Su
    duración es ``mínimo + floor(q · (máximo - mínimo))``. Con la misma semilla,
    los tres catálogos usan los mismos cuantiles, así que solo cambia la
    amplitud del intervalo.
    """
    if name not in DURATIONS:
        raise ValueError(f"Catálogo de duraciones desconocido: {name}")

    low, high = DURATIONS[name]
    quantiles = np.random.default_rng(seed).random(len(base_resources))
    durations = low + np.floor(quantiles * (high - low)).astype(int)

    return [
        {**resource, "time": int(duration)}
        for resource, duration in zip(base_resources, durations)
    ]


def level_from_evaluation(value):
    """Nivel del estudiante a partir de GE_j: 1 si GE<5, 2 si 5<=GE<10, 3 si GE>=10."""
    return 1 if value <= 4 else 2 if value <= 9 else 3


def make_profile(name, seed=None):
    """Genera un perfil sintético de necesidad baja, media o alta.

    GE_j es la evaluación global del estudiante en cada área (1-15). Un valor
    bajo indica más necesidad de refuerzo. Si no se indica ``seed``, se usa la
    semilla fija del perfil en ``PROFILES``.
    """
    if name not in PROFILES:
        raise ValueError(f"Perfil desconocido: {name}")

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
    """Filtra por nivel mínimo del área y curso actual o siguiente."""
    return [
        resource
        for resource in catalogue
        if resource["level"] >= student["L"][resource["area"]]
        and student["course"] <= resource["course"] <= student["course"] + 1
    ]


def build_main_instances():
    """Construye las doce condiciones y las diez instancias únicas del diseño.

    E1 cambia el catálogo de duraciones, E2 el perfil y E3 la pareja de
    diagnósticos. El caso de referencia (catálogo con mucha variedad, perfil medio y pareja
    AACC-Discalculia) aparece en los tres bloques y se crea una sola vez.
    """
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
        if instance_id not in instances:
            student = profiles[profile_name]
            catalogue = catalogues[catalogue_name]
            resources = eligible_resources(catalogue, student)

            if not resources:
                raise ValueError(f"No hay recursos elegibles para {instance_id}")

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

    # E1: se modifica la variedad de las duraciones del catálogo.
    for duration in DURATIONS:
        instance_id = "control" if duration == REFERENCE_CATALOGUE else f"E1_{duration}"
        register(
            instance_id, duration, "media", CONTROL_PAIR,
            "E1", f"Catálogo con {DURATION_LABELS[duration]}",
        )

    # E2: se modifica el perfil del estudiante.
    for profile in PROFILES:
        instance_id = "control" if profile == "media" else f"E2_{profile}"
        register(
            instance_id, REFERENCE_CATALOGUE, profile, CONTROL_PAIR,
            "E2", f"Perfil {profile}",
        )

    # E3: se modifica la pareja diagnóstica.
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


def build_robust_instances():
    """Construye las seis instancias del bloque de robustez.

    Para cada semilla de ``ROBUST_DATA_SEEDS`` se genera un catálogo base nuevo,
    sus duraciones y perfiles nuevos, y se crean las dos condiciones de
    ``ROBUST_CONDITIONS``. La pareja de diagnósticos es la del control.
    """
    instances = {}

    for replicate, data_seed in enumerate(ROBUST_DATA_SEEDS, start=1):
        base_resources = generate_base_resources(seed=data_seed)
        profile_seeds = {"media": data_seed + 100_000, "alta": data_seed + 200_000}
        duration_seed = data_seed + 300_000

        for condition, spec in ROBUST_CONDITIONS.items():
            catalogue_name, profile_name = spec["catalogue"], spec["profile"]
            student = make_profile(profile_name, seed=profile_seeds[profile_name])
            catalogue = with_duration(base_resources, catalogue_name, seed=duration_seed)
            resources = eligible_resources(catalogue, student)

            if not resources:
                raise ValueError(
                    f"No hay recursos elegibles: réplica {replicate}, {condition}"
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
    """Minutos de actividades con Δ=0 de la instancia, comparados con T_MAX.

    Una actividad con Δ=0 (mismo curso y nivel que el estudiante) aporta lo
    mismo a los dos objetivos, sea cual sea s.
    """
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
