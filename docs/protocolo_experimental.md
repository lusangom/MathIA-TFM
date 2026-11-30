# Protocolo experimental

## Diseño principal

El diseño contiene doce condiciones en tres bloques. En cada bloque se modifica un factor y se mantienen los demás como en el caso de referencia (catálogo con mucha variedad, perfil medio y pareja AACC–Discalculia):

- **E1, variedad de las duraciones:** catálogos con poca variedad `[120, 180)`, con variedad media `[90, 210)` y con mucha variedad `[60, 240)` minutos.
- **E2, perfil del estudiante:** necesidad alta, media y baja.
- **E3, pareja de diagnósticos:** las seis parejas entre AACC, Dislexia, TDAH y Discalculia.

El caso de referencia es común a los tres bloques y se ejecuta una sola vez. Por tanto, se comparan diez instancias únicas.

El catálogo sintético base contiene 1.000 actividades. Para que los tres catálogos de E1 solo se diferencien en la variedad de las duraciones, cada actividad recibe un único número aleatorio `q` entre 0 y 1, que indica la posición de su duración dentro del intervalo y es el mismo en los tres catálogos. Su duración en el intervalo `[a, b)` es `a + ⌊q·(b − a)⌋`. De esta forma, los tres catálogos tienen la misma media teórica (149,5 minutos) y solo se diferencian en la amplitud del intervalo.

Los perfiles tienen el curso 2 y una evaluación global por área GE_j generada al azar dentro de un rango que depende del perfil: GE 1–5 (necesidad alta), 6–10 (media) y 11–15 (baja). Todas las semillas de los datos están en `config.py`. El nivel del estudiante en cada área es 1 si GE_j < 5, 2 si 5 ≤ GE_j < 10 y 3 si GE_j ≥ 10.

Antes de optimizar se descartan las actividades cuyo nivel es inferior al nivel del estudiante en su área o cuyo curso no es el actual ni el siguiente. El límite de tiempo es de 8.100 minutos. Los factores diagnósticos son AACC = 1,0, Dislexia = 0,7, TDAH = 0,6 y Discalculia = 0,5.

## Algoritmos y número de evaluaciones

Se comparan NSGA-II, SPEA2 y SMS-EMOA (este último, de estado estacionario, con un descendiente por iteración). Todos usan representación binaria, cruce de dos puntos con probabilidad 0,8, bit-flip con probabilidad del operador 1,0 y probabilidad por variable 1/n, reparación aleatoria del límite de tiempo y eliminación de duplicados de pymoo, que repite la generación de descendientes hasta 100 veces para completarlos sin repetidos. La población es de 100 individuos y el criterio de parada es un máximo de 30.000 evaluaciones.

Se realizan 30 runs por algoritmo e instancia (900 runs). La semilla de cada run es `2026 + 1000·i + r`, con `i = 0, …, 9` según el orden de las instancias y `r = 1, …, 30`. Para cada par instancia–run, los tres algoritmos parten de la misma población inicial. Los frentes de distintos runs no se unen.

## Indicadores y contraste

Dentro de cada instancia, los objetivos se transforman en pérdidas normalizadas con límites comunes a los tres algoritmos, calculados con los candidatos factibles de todos los runs. HV (con punto de referencia 1,1 en los dos objetivos) es el indicador principal. IGD+ es complementario y se calcula frente a la unión no dominada de los candidatos de la instancia, que solo se usa como referencia de cálculo y no se presenta como frente de ningún run.

La comparación es pareada por instancia y run mediante el *Wilcoxon signed-rank test* bilateral, y la corrección de Holm ajusta las tres comparaciones por pares de cada instancia e indicador, con α = 0,05. Como resumen se calcula la media de HV e IGD+ de cada algoritmo en cada instancia, y los contrastes se resumen con un símbolo por pareja: + si el primer algoritmo es significativamente mejor, − si es peor y ≈ si no hay diferencias significativas. El número de puntos del frente, contado como pares (f1, f2) distintos porque varias selecciones pueden tener los mismos valores, no es una medida de calidad, pero indica si en un run existe intercambio entre los dos objetivos.

## Propuesta de actividades para un estudiante

Se elige el algoritmo con la mejor media de HV en más instancias y, entre los runs 1 a 10 de ese algoritmo en el caso de referencia, el de mayor HV. Sobre su frente se aplica `HighTradeoffPoints` con los objetivos normalizados para escoger una propuesta, que se describe con los análisis A1–A6: cobertura de áreas, niveles, cursos, teoría y práctica, uso del tiempo y aportación de cada área a cada objetivo.

## Comprobación con otros datos

Se repiten el caso de referencia y `E2_alta` con tres réplicas nuevas de datos, generadas con semillas distintas de las del experimento principal (`config.py`): cada réplica tiene su propio catálogo base, sus duraciones y su estudiante. Se ejecutan 10 runs por algoritmo y réplica: 180 ejecuciones. Los resultados se analizan dentro de cada instancia replicada y no se agregan frentes entre ejecuciones.

## Estado

- Bloque principal y comprobación con otros datos ejecutados (`results/experimento/`).
