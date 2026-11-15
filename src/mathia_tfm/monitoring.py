import numpy as np
from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV


class HVProgressCallback(Callback):
    """Guarda el hipervolumen del frente encontrado en cada iteración."""

    def __init__(self, reference_point):
        super().__init__()
        self.reference_point = np.asarray(reference_point, dtype=float)
        self.indicator = HV(ref_point=self.reference_point)
        self.records = []

    def notify(self, algorithm):
        front = algorithm.opt

        if front is None or len(front) == 0:
            hv_value = np.nan
        else:
            objectives = np.atleast_2d(
                np.asarray(front.get("F"), dtype=float)
            )
            objectives = objectives[
                np.all(np.isfinite(objectives), axis=1)
            ]

            if len(objectives) == 0:
                hv_value = np.nan
            else:
                hv_value = float(self.indicator(objectives))

        self.records.append(
            {
                "iteration": int(algorithm.n_gen),
                "evaluations": int(algorithm.evaluator.n_eval),
                "HV": hv_value,
            }
        )