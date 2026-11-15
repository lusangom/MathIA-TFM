"""Parámetros compartidos del experimento del TFM."""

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

DURATIONS = {
    "corto": (60, 120),
    "medio": (120, 180),
    "largo": (180, 240),
}

PROFILES = {
    "alta": (1, 5, 11),
    "media": (6, 10, 22),
    "baja": (11, 15, 33),
}

ALGORITHMS = ["NSGA-II", "SPEA2", "SMS-EMOA"]
POP_SIZE = 100
MAX_EVALS = 30_000
N_RUNS = 30
BASE_SEED = 2026

P_CROSS = 0.8
P_MUTATION = 1.0
CONTROL_PAIR = ("AACC", "Discalculia")
