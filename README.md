# TFM MathIA

CÃ³digo y experimentos del Trabajo Fin de MÃ¡ster sobre selecciÃ³n personalizada de recursos educativos mediante optimizaciÃ³n multiobjetivo.

## Objetivo

El proyecto estudia cÃ³mo seleccionar actividades educativas para un perfil de estudiante. Cada actividad se describe mediante su curso, Ã¡rea matemÃ¡tica, nivel de dificultad, tipo (teorÃ­a o prÃ¡ctica) y duraciÃ³n.

Para cada instancia se consideran dos diagnÃ³sticos y se optimizan simultÃ¡neamente las utilidades asociadas a ambos. La selecciÃ³n estÃ¡ sujeta a un presupuesto mÃ¡ximo de **8.100 minutos**.

La funciÃ³n objetivo sigue la formulaciÃ³n del cÃ³digo del profesor. Como `pymoo` minimiza por defecto, el problema devuelve el negativo de cada utilidad.

## Estructura del proyecto

- `src/mathia_tfm/`: configuraciÃ³n, generaciÃ³n de datos sintÃ©ticos, formulaciÃ³n del problema, algoritmos y seguimiento del hipervolumen.
- `notebooks/01_experimentacion.ipynb`: experimentaciÃ³n y anÃ¡lisis de convergencia.
- `data/`: espacio reservado para datos de entrada o instrucciones de generaciÃ³n.
- `results/`: resultados de las ejecuciones. Los historiales de hipervolumen se guardan comprimidos.
- `docs/`: documentaciÃ³n del protocolo experimental y de las decisiones del proyecto.

## DiseÃ±o experimental

El diseÃ±o contempla **12 condiciones**, distribuidas en tres bloques:

1. **DuraciÃ³n del catÃ¡logo:** corto, medio y largo.
2. **Perfil del estudiante:** necesidad baja, media y alta.
3. **Pareja diagnÃ³stica:** las seis parejas posibles entre AACC, Dislexia, TDAH y Discalculia. El perfil ordinario queda fuera de este bloque.

La condiciÃ³n de control es compartida por los tres bloques. Por ello, las 12 condiciones corresponden a **10 instancias Ãºnicas**. El control se ejecuta una sola vez por semilla y sus resultados se vinculan con cada bloque mediante `conditions.csv`.

### ConfiguraciÃ³n principal

Los parÃ¡metros se definen en `src/mathia_tfm/config.py`.

| ParÃ¡metro | Valor |
| --- | ---: |
| Recursos sintÃ©ticos en el catÃ¡logo base | 1.000 |
| Presupuesto temporal | 8.100 minutos |
| TamaÃ±o de poblaciÃ³n | 100 |
| MÃ¡ximo de evaluaciones | 30.000 |
| Runs independientes por instancia y algoritmo | 30 |
| Semilla base | 2026 |
| Probabilidad de cruce de dos puntos | 0,8 |
| Probabilidad de mutaciÃ³n por variable | 1 / nÃºmero de variables |

Se comparan **NSGA-II, SPEA2 y SMS-EMOA**. Para cada instancia y run, los algoritmos parten de la misma poblaciÃ³n inicial. Cada ejecuciÃ³n conserva su propio frente de Pareto; no se combinan soluciones de runs distintos.

## EjecuciÃ³n

Abre `notebooks/01_experimentacion.ipynb` en Jupyter o VS Code y selecciona el entorno de Python del proyecto. El notebook aÃ±ade `src/` a `sys.path` para importar los mÃ³dulos del repositorio.

La ejecuciÃ³n estÃ¡ desactivada inicialmente:

```python
EJECUTAR_EXPERIMENTO = False
```

El notebook queda preparado para un piloto corto con la instancia de control, un run y 1.000 evaluaciones.

Para ejecutar el diseÃ±o completo, configura:

```python
EJECUTAR_EXPERIMENTO = True
INSTANCE_IDS_TO_RUN = None
N_RUNS_TO_EXECUTE = N_RUNS
MAX_EVALS_TO_EXECUTE = MAX_EVALS
```

El experimento completo puede tardar bastante: incluye 10 instancias Ãºnicas, 30 runs por instancia y tres algoritmos. Antes de iniciarlo, comprueba que no haya otra ejecuciÃ³n equivalente en marcha y guarda los resultados previos.

## Hipervolumen y resultados

El notebook registra el hipervolumen (HV) en cada iteraciÃ³n mediante un callback de `pymoo`. Como las utilidades se maximizan y el problema devuelve `F = -utilidad`, se utiliza el punto de referencia fijo `[0.0, 0.0]` en la escala original de `pymoo`. El parÃ¡metro `verbose=True`, por sÃ­ solo, no calcula el hipervolumen.

Cada lanzamiento crea una carpeta con fecha y hora dentro de `results/` y guarda los siguientes archivos:

- `conditions.csv`: relaciÃ³n entre las 12 condiciones y las 10 instancias.
- `run_summary.csv`: una fila por run con la semilla, el nÃºmero de evaluaciones, el tamaÃ±o del frente y el HV final.
- `front_solutions.csv`: puntos de cada frente independiente e identificadores de los recursos seleccionados.
- `hv_history.csv.gz`: historial completo del HV por iteraciÃ³n y run, en formato comprimido.
- `hv_plot.csv`: historial muestreado por nÃºmero de evaluaciones para facilitar la generaciÃ³n de grÃ¡ficas.
- `hv_convergencia_por_instancia.png`: curvas de convergencia por instancia. La mediana y el rango intercuartÃ­lico resumen los runs sin combinar sus frentes.

## Entorno de Python

El proyecto utiliza Python y los siguientes paquetes:

- `pymoo`
- `numpy`
- `pandas`
- `matplotlib`
- `jupyter`

TodavÃ­a no hay un archivo de dependencias con versiones fijadas. Se aÃ±adirÃ¡ cuando se capture la versiÃ³n del entorno utilizado para los experimentos.

