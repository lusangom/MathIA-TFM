"""Seguimiento del hipervolumen durante la búsqueda."""

import numpy as np
from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV


class HVProgressCallback(Callback):
    """Guarda el hipervolumen del frente encontrado durante la búsqueda.

    El HV se calcula sobre ``F = -utilidad`` con el punto de referencia
    ``[0, 0]``: es una medida de seguimiento en la escala original, distinta del
    HV normalizado que se usa en la comparación final.

    Para no calcular el HV miles de veces en algoritmos de estado estacionario
    (SMS-EMOA genera un único descendiente por iteración), se registra como
    mucho una vez cada ``record_every`` evaluaciones. El registro no influye en
    la búsqueda.
    """

    def __init__(self, reference_point, record_every=100):
        super().__init__()
        self.reference_point = np.asarray(reference_point, dtype=float)
        self.indicator = HV(ref_point=self.reference_point)
        self.record_every = int(record_every)
        self.records = []
        self._last_recorded = None

    def _current_hv(self, algorithm):
        front = algorithm.opt

        if front is None or len(front) == 0:
            return np.nan

        objectives = np.atleast_2d(np.asarray(front.get("F"), dtype=float))
        objectives = objectives[np.all(np.isfinite(objectives), axis=1)]

        if len(objectives) == 0:
            return np.nan

        return float(self.indicator(objectives))

    def notify(self, algorithm):
        evaluations = int(algorithm.evaluator.n_eval)

        if (
            self._last_recorded is not None
            and evaluations - self._last_recorded < self.record_every
        ):
            return

        self._last_recorded = evaluations
        self.records.append(
            {
                "iteration": int(algorithm.n_gen),
                "evaluations": evaluations,
                "HV": self._current_hv(algorithm),
            }
        )

    def finalize(self, algorithm):
        """Añade el último estado si no quedó registrado."""
        evaluations = int(algorithm.evaluator.n_eval)

        if self._last_recorded != evaluations:
            self._last_recorded = evaluations
            self.records.append(
                {
                    "iteration": int(algorithm.n_gen),
                    "evaluations": evaluations,
                    "HV": self._current_hv(algorithm),
                }
            )
