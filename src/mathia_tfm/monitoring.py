"""Fichero monitoring.py.

Contiene el registro del hipervolumen durante la búsqueda, que se usa para
dibujar las curvas de convergencia.
"""

import numpy as np
from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV


class HVProgressCallback(Callback):
    """Clase registro del hipervolumen.

    Clase usada para guardar cómo evoluciona el hipervolumen del frente
    encontrado durante la búsqueda. El HV se calcula sobre ``F = -utilidad``
    con el punto de referencia ``[0, 0]``: es una medida de seguimiento en la
    escala original, distinta del HV normalizado que se usa en la comparación
    final.

    Para no calcular el HV miles de veces en SMS-EMOA, que genera un único
    descendiente por iteración, se registra como mucho una vez cada
    ``record_every`` evaluaciones. El registro no influye en la búsqueda.
    """

    def __init__(self, reference_point, record_every=100):
        """Inicializa la clase con el punto de referencia y la frecuencia del registro.

        Args:
            reference_point (list): Punto de referencia del hipervolumen.
            record_every (int): Cada cuántas evaluaciones se registra el hipervolumen.
        """
        super().__init__()
        self.reference_point = np.asarray(reference_point, dtype=float)
        self.indicator = HV(ref_point=self.reference_point)
        self.record_every = int(record_every)
        self.records = []
        self._last_recorded = None

    def _current_hv(self, algorithm):
        """Función hipervolumen actual.

        Función usada para calcular el hipervolumen del frente que tiene el
        algoritmo en este momento.

        Args:
            algorithm (Algorithm): Algoritmo de pymoo en ejecución.

        Returns:
            float: Hipervolumen del frente actual, o NaN si todavía no hay frente.
        """
        front = algorithm.opt

        if front is None or len(front) == 0:
            return np.nan

        # Descartamos las soluciones con objetivos no finitos
        objectives = np.atleast_2d(np.asarray(front.get("F"), dtype=float))
        objectives = objectives[np.all(np.isfinite(objectives), axis=1)]

        if len(objectives) == 0:
            return np.nan

        return float(self.indicator(objectives))

    def notify(self, algorithm):
        """Función notificar.

        Función que pymoo llama al final de cada iteración. Guarda el
        hipervolumen si han pasado al menos ``record_every`` evaluaciones desde
        el último registro.

        Args:
            algorithm (Algorithm): Algoritmo de pymoo en ejecución.
        """
        evaluations = int(algorithm.evaluator.n_eval)

        # Si no han pasado suficientes evaluaciones desde el último registro, no hacemos nada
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
        """Función finalizar.

        Función usada al terminar el run para añadir el último estado del
        algoritmo, si no se había registrado ya.

        Args:
            algorithm (Algorithm): Algoritmo de pymoo al terminar el run.
        """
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
