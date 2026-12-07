"""Fichero config.py.

Contiene los parámetros comunes del experimento: diagnósticos y sus factores s,
características del catálogo, límite de tiempo, catálogos de duraciones,
perfiles de los estudiantes, configuración de los algoritmos y semillas.
"""

DIAGNOSTICS = {
    "AACC": 1.0,
    "Dislexia": 0.7,
    "TDAH": 0.6,
    "Discalculia": 0.5,
}

AREAS = ["Numbers", "Algebra", "Geometry", "Statistics", "Functions"]
COURSES = [1, 2, 3, 4]
LEVELS = [1, 2, 3]
TYPES = ["Theory", "Practice"]

N_CATALOGUE = 1000
T_MAX = 8100
STUDENT_COURSE = 2

# Catálogos del bloque E1: intervalos semiabiertos [mínimo, máximo) en minutos,
# con la misma media esperada (149,5) y distinta variedad. A cada actividad se le asigna
# un único número aleatorio entre 0 y 1 (semilla DURATION_SEED), que indica la
# posición de su duración dentro del intervalo y es el mismo en los tres
# catálogos, de modo que entre catálogos solo cambia la amplitud.
DURATIONS = {
    "variedad_baja": (120, 180),
    "variedad_media": (90, 210),
    "variedad_alta": (60, 240),
}
DURATION_LABELS = {
    "variedad_baja": "poca variedad",
    "variedad_media": "variedad media",
    "variedad_alta": "mucha variedad",
}
DURATION_SEED = 700

# Catálogo del caso de referencia (control), que también usan E2 y E3.
REFERENCE_CATALOGUE = "variedad_alta"

# Evaluación global GE_j por área: (mínimo, máximo, semilla). Un GE bajo indica
# más necesidad de refuerzo, de modo que el perfil «alta» tiene los GE más bajos.
PROFILES = {
    "alta": (1, 5, 11),
    "media": (6, 10, 22),
    "baja": (11, 15, 33),
}

ALGORITHMS = ["NSGA-II", "SPEA2", "SMS-EMOA"]
POP_SIZE = 100
MAX_EVALS = 30_000
N_RUNS = 30

# Semilla de cada run del bloque principal: BASE_SEED + 1000 * i + r,
# con i = 0, ..., 9 (orden de las instancias) y r = 1, ..., 30.
BASE_SEED = 2026

P_CROSS = 0.8
P_MUTATION = 1.0
CONTROL_PAIR = ("AACC", "Discalculia")

# Comprobación con otros datos: tres réplicas nuevas de catálogo y perfiles para dos
# condiciones. Semilla de cada run:
# OTHER_DATA_BASE_SEED + 10_000 * réplica + desplazamiento de la condición + r.
OTHER_DATA_SEEDS = [81001, 81002, 81003]
OTHER_DATA_CONDITIONS = {
    "control": {"catalogue": "variedad_alta", "profile": "media", "seed_offset": 0},
    "E2_alta": {"catalogue": "variedad_alta", "profile": "alta", "seed_offset": 1_000},
}
OTHER_DATA_RUNS = 10
OTHER_DATA_BASE_SEED = 910_000
