# TFM MathIA

Código y experimentos del Trabajo Fin de Máster sobre selección personalizada de recursos educativos mediante optimización multiobjetivo.

## Objetivo

El proyecto estudia cómo seleccionar actividades educativas para un perfil de estudiante. Cada actividad se describe mediante su curso, área matemática, nivel de dificultad, tipo (teoría o práctica) y duración.

Para cada instancia se consideran dos diagnósticos y se optimizan simultáneamente las utilidades asociadas a ambos. La selección está sujeta a un presupuesto máximo de **8.100 minutos**.

La función objetivo sigue la formulación del código del profesor. Como `pymoo` minimiza por defecto, el problema devuelve el negativo de cada utilidad.

## Estructura del proyecto

- `src/mathia_tfm/`: configuración, generación de datos sintéticos, formulación del problema, algoritmos y seguimiento del hipervolumen.
- `notebooks/01_experimentacion.ipynb`: experimentación y análisis de convergencia.
- `data/`: espacio reservado para datos de entrada o instrucciones de generación.
- `results/`: resultados de las ejecuciones. Los historiales de hipervolumen se guardan comprimidos.
- `docs/`: documentación del protocolo experimental y de las decisiones del proyecto.

## Diseño experimental

El diseño contempla **12 condiciones**, distribuidas en tres bloques:

1. **Duración del catálogo:** corto, medio y largo.
2. **Perfil del estudiante:** necesidad baja, media y alta.
3. **Pareja diagnóstica:** las seis parejas posibles entre AACC, Dislexia, TDAH y Discalculia. El perfil ordinario queda fuera de este bloque.

La condición de control es compartida por los tres bloques. Por ello, las 12 condiciones corresponden a **10 instancias únicas**. El control se ejecuta una sola vez por semilla y sus resultados se vinculan con cada bloque mediante `conditions.csv`.

### Configuración principal

Los parámetros se definen en `src/mathia_tfm/config.py`.

| Parámetro | Valor |
| --- | ---: |
| Recursos sintéticos en el catálogo base | 1.000 |
| Presupuesto temporal | 8.100 minutos |
| Tamaño de población | 100 |
| Máximo de evaluaciones | 30.000 |
| Runs independientes por instancia y algoritmo | 30 |
| Semilla base | 2026 |
| Probabilidad de cruce de dos puntos | 0,8 |
| Probabilidad de mutación por variable | 1 / número de variables |

Se comparan **NSGA-II, SPEA2 y SMS-EMOA**. Para cada instancia y run, los algoritmos parten de la misma población inicial. Cada ejecución conserva su propio frente de Pareto; no se combinan soluciones de runs distintos.

## Ejecución

Abre `notebooks/01_experimentacion.ipynb` en Jupyter o VS Code y selecciona el entorno de Python del proyecto. El notebook añade `src/` a `sys.path` para importar los módulos del repositorio.

La ejecución está desactivada inicialmente:

```python
EJECUTAR_EXPERIMENTO = False
```

El notebook queda preparado para un piloto corto con la instancia de control, un run y 1.000 evaluaciones.

Para ejecutar el diseño completo, configura:

```python
EJECUTAR_EXPERIMENTO = True
INSTANCE_IDS_TO_RUN = None
N_RUNS_TO_EXECUTE = N_RUNS
MAX_EVALS_TO_EXECUTE = MAX_EVALS
```

El experimento completo puede tardar bastante: incluye 10 instancias únicas, 30 runs por instancia y tres algoritmos. Antes de iniciarlo, comprueba que no haya otra ejecución equivalente en marcha y guarda los resultados previos.

## Hipervolumen y resultados

El notebook registra el hipervolumen (HV) en cada iteración mediante un callback de `pymoo`. Como las utilidades se maximizan y el problema devuelve `F = -utilidad`, se utiliza el punto de referencia fijo `[0.0, 0.0]` en la escala original de `pymoo`. El parámetro `verbose=True`, por sí solo, no calcula el hipervolumen.

Cada lanzamiento crea una carpeta con fecha y hora dentro de `results/` y guarda los siguientes archivos:

- `conditions.csv`: relación entre las 12 condiciones y las 10 instancias.
- `run_summary.csv`: una fila por run con la semilla, el número de evaluaciones, el tamaño del frente y el HV final.
- `front_solutions.csv`: puntos de cada frente independiente e identificadores de los recursos seleccionados.
- `hv_history.csv.gz`: historial completo del HV por iteración y run, en formato comprimido.
- `hv_plot.csv`: historial muestreado por número de evaluaciones para facilitar la generación de gráficas.
- `hv_convergencia_por_instancia.png`: curvas de convergencia por instancia. La mediana y el rango intercuartílico resumen los runs sin combinar sus frentes.

## Entorno de Python

El proyecto utiliza Python y los siguientes paquetes:

- `pymoo`
- `numpy`
- `pandas`
- `matplotlib`
- `jupyter`

Todavía no hay un archivo de dependencias con versiones fijadas. Se añadirá cuando se capture la versión del entorno utilizado para los experimentos.
