# TFM MathIA

Código y experimentos del Trabajo Fin de Máster sobre selección personalizada de actividades de refuerzo de Matemáticas mediante optimización multiobjetivo.

## Objetivo

El objetivo del proyecto es diseñar e implementar un sistema que seleccione actividades de refuerzo de Matemáticas adaptadas a estudiantes de Educación Secundaria con dos diagnósticos de necesidades educativas, como altas capacidades y discalculia, y comparar distintos algoritmos evolutivos multiobjetivo en la resolución de este problema. Como en el modelo de Hernández, Franulic y Jiménez (2026), cada actividad tiene un curso, un área matemática (Números, Álgebra, Geometría, Estadística o Funciones), un nivel de dificultad, un tipo (teoría o práctica) y una duración.

Se maximizan a la vez las utilidades de la selección para los dos diagnósticos, con la función objetivo que proponen Hernández, Franulic y Jiménez (2026) para estudiantes con varios diagnósticos ([arXiv:2607.23316](https://arxiv.org/abs/2607.23316)):

```
f_k(x) = Σ_{j∈A} (1 / GE_j) · Σ_{i: a_i = j} s_k / (s_k + (c_i − c) + (ℓ_i − L_j)) · x_i,   k = 1, 2
```

`GE_j` es la evaluación global del estudiante en el área `j` (un valor bajo indica más necesidad), `s_k` el factor del diagnóstico, `c_i` y `ℓ_i` el curso y el nivel de la actividad, y `c` y `L_j` el curso del estudiante y su nivel en el área `j`. La suma `(c_i − c) + (ℓ_i − L_j)` es el desajuste `Δ_i` de la actividad. La selección no puede superar 8.100 minutos. Se comparan tres algoritmos evolutivos multiobjetivo de `pymoo`: NSGA-II, SPEA2 y SMS-EMOA.

## Estructura del proyecto

| Ruta | Contenido |
| --- | --- |
| `notebooks/experimentacion.ipynb` | Notebook del experimento: modelo, algoritmos, ejecución, análisis, propuesta para un estudiante y comprobación con otros datos |
| `src/mathia_tfm/config.py` | Parámetros del experimento, diagnósticos y semillas |
| `src/mathia_tfm/data.py` | Catálogos y perfiles sintéticos, filtro de elegibilidad e instancias |
| `src/mathia_tfm/problem.py` | Objetivos, restricción temporal y reparación |
| `src/mathia_tfm/algorithms.py` | Población inicial, NSGA-II, SPEA2, SMS-EMOA y extracción de frentes |
| `src/mathia_tfm/monitoring.py` | Seguimiento del hipervolumen durante la búsqueda |
| `src/mathia_tfm/metrics.py` | Normalización, IGD+, Wilcoxon y ajuste de Holm |
| `src/mathia_tfm/experiment.py` | Ejecución de los runs y guardado de los resultados en CSV |
| `src/mathia_tfm/analysis.py` | HV e IGD+ por run, medias, contrastes y símbolos a partir de los CSV |
| `results/experimento/` | Resultados del experimento (ver más abajo) |

El notebook importa todo el código de `src/mathia_tfm/` y, en cada apartado, explica qué hace cada función e indica en qué fichero se encuentra.

## Diseño experimental

El diseño contiene 12 condiciones en tres bloques. En cada bloque se cambia un factor y los demás se dejan como en el caso de referencia (catálogo con mucha variedad, perfil medio y pareja AACC–Discalculia):

1. **E1 · Variedad de las duraciones:** catálogos con poca variedad `[120, 180)`, con variedad media `[90, 210)` y con mucha variedad `[60, 240)` minutos, todos con la misma media esperada (149,5 minutos), aunque las medias observadas varían ligeramente (de 149,8 a 150,5 minutos en el catálogo).
2. **E2 · Perfil del estudiante:** necesidad alta (GE 1–5), media (GE 6–10) y baja (GE 11–15).
3. **E3 · Pareja diagnóstica:** las seis parejas entre AACC (1,0), Dislexia (0,7), TDAH (0,6) y Discalculia (0,5).

El caso de referencia es común a los tres bloques, por lo que las 12 condiciones son 10 instancias únicas.

| Parámetro | Valor |
| --- | ---: |
| Actividades del catálogo base | 1.000 |
| Límite de tiempo | 8.100 minutos |
| Tamaño de población | 100 |
| Evaluaciones por run | 30.000 |
| Runs por instancia y algoritmo | 30 (900 en total) |
| Semilla de cada run | `2026 + 1000·i + r` (i = 0…9, r = 1…30) |
| Cruce de dos puntos | probabilidad 0,8 |
| Mutación bit-flip | probabilidad por variable 1/n |

Para cada instancia y run, los tres algoritmos parten de la misma población inicial. Cada run conserva su propio frente y no se combinan soluciones de runs distintos. HV es el indicador principal e IGD+ el complementario. Los algoritmos se comparan con el *Wilcoxon signed-rank test* pareado y la corrección de Holm, por instancia e indicador. Los dos indicadores se calculan con los objetivos normalizados con los límites de cada instancia, que salen de las soluciones factibles de todos sus runs y algoritmos. La referencia del IGD+ son las soluciones no dominadas de ese conjunto, es decir, lo mejor encontrado y no el frente de Pareto verdadero. La corrección de Holm se aplica a las tres comparaciones de cada instancia e indicador, y el símbolo ≈ indica que no se detecta una diferencia significativa, no que los algoritmos sean equivalentes.

Además, se selecciona y describe una propuesta de actividades del caso de referencia (del run de mayor HV entre los runs 1 a 10 del algoritmo con la mejor media de HV en más instancias), y la comprobación con otros datos repite el caso de referencia y `E2_alta` con tres catálogos y estudiantes nuevos (180 runs).

## Ejecución

1. Crea el entorno e instala las dependencias:

   ```powershell
   python -m venv tfmenv
   .\tfmenv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Abre `notebooks/experimentacion.ipynb` en VS Code o Jupyter con ese entorno. El notebook localiza la raíz del repositorio por sí mismo.

3. Elige qué hacer en la celda de configuración (apartado 3.1):

   ```python
   EJECUTAR_EXPERIMENTO = False   # True ejecuta los 900 runs (varias horas)
   EJECUTAR_OTROS_DATOS = False   # True ejecuta los 180 runs de la comprobación con otros datos
   ```

   Con los valores por defecto, el notebook no vuelve a ejecutar el experimento: analiza los resultados guardados en `results/experimento/` y vuelve a escribir en esa carpeta las tablas y figuras del análisis. Si se pone `True` y la carpeta ya tiene resultados, los nuevos se guardan en una carpeta nueva con la fecha y la hora de la ejecución (`results/experimento_AAAAMMDD_HHMMSS/`, y `otros_datos_AAAAMMDD_HHMMSS/` para la comprobación con otros datos), de modo que los anteriores no se borran. Además, los experimentos son reproducibles. Como las semillas están fijadas, con las mismas versiones de Python y de las librerías (`requirements.txt`) se obtienen los mismos resultados que los guardados en `results/experimento/`.

4. Ejecuta las celdas en orden.

## Resultados

Los resultados se guardan en `results/experimento/`:

| Fichero | Contenido |
| --- | --- |
| `conditions.csv`, `instances.csv` | Condiciones, instancias y actividades elegibles |
| `resumen_por_run.csv` | Semilla, evaluaciones, factibilidad y tamaño del frente por run |
| `candidatos_factibles_por_run.csv` | Objetivos y tiempo de cada solución factible de la población final |
| `frentes_independientes_por_run.csv` | Puntos del frente de cada run, con actividades y cromosoma |
| `hv_convergencia_por_run.csv` | HV durante la búsqueda |
| `limites_normalizacion_por_instancia.csv` | Límites usados para normalizar cada instancia |
| `metricas_HV_IGDplus_por_run.csv` | HV e IGD+ por run |
| `medias_HV_IGDplus_por_instancia.csv`, `wilcoxon_holm_por_instancia.csv`, `simbolos_wilcoxon_por_instancia.csv` | Medias de los indicadores, contrastes y su resumen con símbolos |
| `duraciones_E1.png` | Duración de las actividades en los tres catálogos de E1 |
| `distribucion_HV.png`, `distribucion_IGDplus.png`, `convergencia_HV_1.png`, `convergencia_HV_2.png` | Figuras de los indicadores |
| `frentes_caso_referencia.png`, `frentes_mejor_run_HV.png`, `frentes_E1.png`, `frentes_E2.png`, `frentes_E3.png` | Figuras de los frentes de Pareto |
| `propuesta_*.csv`, `propuesta_frente.png`, `propuesta_analisis.png` | Propuesta escogida y su descripción (A1–A6) |
| `otros_datos/` | Resultados de la comprobación con otros datos |

La carpeta del repositorio contiene la ejecución completa (900 runs y 180 de la comprobación con otros datos).

Al leer estos CSV con pandas, usa `mathia_tfm.analysis.read_results_csv` (o `dtype={"chromosome": str, "selected_ids": str}`). Si no, pandas convierte el cromosoma en un número y se pierden los ceros iniciales.

Todos los ficheros de la ejecución están en el repositorio, de modo que el notebook se puede abrir y analizar sin volver a ejecutar los runs.

## Entorno

Python 3.12 con las versiones de `requirements.txt`: `numpy`, `pandas`, `matplotlib`, `scipy`, `pymoo` e `ipykernel`.
