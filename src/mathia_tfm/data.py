"""Generación de catálogos, perfiles e instancias sintéticas."""

from itertools import combinations

import numpy as np

from .config import (
    AREAS,
    CONTROL_PAIR,
    COURSES,
    DIAGNOSTICS,
    DURATIONS,
    LEVELS,
    N_CATALOGUE,
    PROFILES,
    STUDENT_COURSE,
    TYPES,
)


def generate_base_resources(seed=1, n_catalogue=N_CATALOGUE):
    """Genera las características sintéticas de las actividades."""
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


def with_duration(base_resources, name, seed=700):
    """Añade duraciones dentro del intervalo indicado."""
    if name not in DURATIONS:
        raise ValueError(f"Duración desconocida: {name}")

    low, high = DURATIONS[name]
    duration_seed = seed + list(DURATIONS).index(name)
    rng = np.random.default_rng(duration_seed)
    durations = rng.integers(low, high, len(base_resources))

    return [
        {**resource, "time": int(duration)}
        for resource, duration in zip(base_resources, durations)
    ]


def make_profile(name):
    """Genera un perfil sintético fijo de necesidad baja, media o alta."""
    if name not in PROFILES:
        raise ValueError(f"Perfil desconocido: {name}")

    low, high, seed = PROFILES[name]
    rng = np.random.default_rng(seed)
    gaps = {area: int(rng.integers(low, high + 1)) for area in AREAS}
    levels = {
        area: 1 if value <= 4 else 2 if value <= 9 else 3
        for area, value in gaps.items()
    }

    return {
        "profile": name,
        "course": STUDENT_COURSE,
        "GE": gaps,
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
    """Construye las doce condiciones y las diez instancias únicas del diseño."""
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

    # E1: se modifica la duración del catálogo.
    for duration in DURATIONS:
        instance_id = "control" if duration == "medio" else f"E1_{duration}"
        register(
            instance_id, duration, "media", CONTROL_PAIR,
            "E1", f"Duración {duration}",
        )

    # E2: se modifica el perfil del estudiante.
    for profile in PROFILES:
        instance_id = "control" if profile == "media" else f"E2_{profile}"
        register(
            instance_id, "medio", profile, CONTROL_PAIR,
            "E2", f"Perfil {profile}",
        )

    # E3: se modifica la pareja diagnóstica.
    pairs = combinations(DIAGNOSTICS, 2)
    for pair in pairs:
        instance_id = (
            "control"
            if pair == CONTROL_PAIR
            else "E3_" + "_".join(pair)
        )
        register(
            instance_id, "medio", "media", pair,
            "E3", "Pareja " + " + ".join(pair),
        )

    if len(conditions) != 12 or len(instances) != 10:
        raise AssertionError("Se esperaban 12 condiciones y 10 instancias únicas")

    return instances, conditions

