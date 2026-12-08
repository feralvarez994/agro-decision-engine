# Revisión crítica: devils-advocate y decision-value-reviewer

> **2026-12-08.** Superseded: the year-end diagnostic later counted 50 of 862 windows,
> after excluding an in-progress week. The original text below is kept as written.

> Foto del estado a 982cad9. Algunas cifras fueron corregidas después
> (por ejemplo, las ventanas perdidas por fin de año son 51 de 863);
> ver README para los valores vigentes.

Fecha: 2026-12-03. Estado revisado: commit `982cad9`, rama `fix/audit-findings`.

## Método

- **Dos subagentes, uno después del otro**, los dos en modo solo lectura:
  1. `devils-advocate` pone a prueba las conclusiones. Corrió scripts de solo lectura.
  2. `decision-value-reviewer` evalúa si los resultados sirven para decidir. Solo leyó archivos.
- **Nadie modificó el código, los datos ni `forecasts/`.**
- **Contexto que recibieron:**
  - los modelos no superan al baseline;
  - con costos completos, feedlot da positivo y pasture no se distingue de cero;
  - hay un log de predicciones hacia adelante, todavía vacío.
- **Etiquetas:**
  - **Verified:** hay evidencia directa, sea código ejecutado o líneas exactas leídas.
  - **Conjecture:** es plausible pero no está demostrado. Cada una dice qué análisis la resolvería.
- **Verificación propia:** volví a calcular los 3 hallazgos más importantes con scripts independientes, en el scratchpad de la sesión (`verify/v1_season.py`, `verify/v3_rule.py`). Donde mis números difieren de los de un subagente, gana mi número y la diferencia se anota.
- **No se aplicó ningún cambio.** La lista final de decisiones es para que elijas.

Datos de referencia:
- Heavy steer: 487,7 c/kg, semana del 2026-11-23 (semana ISO 48). Hoy es la semana ISO 49.
- Ese precio está en el percentil 99,8 de las semanas desde 2010.
- Un punto porcentual de cambio de precio vale unos A$29 por animal en feedlot y A$25 en pasture.

---

## Los 3 hallazgos más importantes (verificados por mí)

### 1. Para una decisión de fin de noviembre, la simulación no distingue temporadas y probablemente exagera el valor de esperar. La diferencia estacional no está demostrada.

Fuente: devils-advocate (1) y decision-value-reviewer (4, 5). Datos **Verified**; el signo del efecto es **Conjecture**.

Cambios de 8 semanas del heavy steer desde 2010:

| Ventanas que empiezan en | n | mediana | media | s.d. | P(cambio < 0) |
|---|---|---|---|---|---|
| todas las semanas | 812 | +1,1 % | +1,3 % | 8,0 % | 44 % |
| semanas 46-50 | 80 | -1,7 % | +1,6 % | 10,1 % | 54 % |

- **Diferencia de medianas: -2,7 pp.** Con bootstrap por bloques de año, el intervalo del 90 % va de -4,5 a +1,9 pp. Incluye el 0.
- **Por año:** en 10 de 16 años la mediana de la temporada queda por debajo de la mediana de ese año. La media también es negativa en 10 de 16 años. Dos años, 2014 (+23 %) y 2023 (+24 %), aportan casi toda la subida.
- **Desde 2020 el efecto casi desaparece:** la mediana de la temporada es +0,6 %, contra +1,7 % del total (n=30).

Efecto en la decisión, en mediana A$ por animal:

| Muestra de cambios | Feedlot, solo alimento | Feedlot, costos completos [IC 90 %] | Pasture, solo alimento | Pasture, costos completos [IC 90 %] |
|---|---|---|---|---|
| todas las semanas (lo publicado) | 157 | 106 [79, 133] | 51 | 2 [-22, 23] |
| semanas 46-50 | 78 | 49 [-15, 174] | -17 | -51 [-106, 57] |

Lectura:
- Si el efecto es real, el feedlot se reduce a la mitad y su intervalo cruza 0, y pasture pasa a ser negativo.
- Pero 16 años no alcanzan para demostrarlo.
- devils-advocate da [-16, 160] para el feedlot estacional. La diferencia con mi [-15, 174] viene de la semilla y del método.

### 2. El "feedlot positivo" es sobre todo aritmética del engorde, no comportamiento del precio.

Fuente: devils-advocate (3) y decision-value-reviewer (2). **Verified.**

- **Con un cambio de precio de 0 %**, el margen solo alimento es A$126 en feedlot y A$25 en pasture. Son 112 kg de ganancia valuados al precio completo del indicador, menos A$420 de alimento.
- **Sin la tendencia** (restando la mediana de los cambios), la mediana con costos completos es A$75 en feedlot y A$-25 en pasture.
- **La tendencia aporta unos A$31.** El resto depende de supuestos que el código no pone a prueba:
  - los kilos extra se pagan al precio completo del indicador, aunque las grillas de compra suelen descontar el sobrepeso;
  - los A$7,5 por día son solo el alimento, sin hotelería, veterinario ni flete al feedlot;
  - la ganancia de 2,0 kg por día se sostiene 8 semanas.
- **Flete y comisiones no son neutrales:** esperar en un feedlot agrega un traslado que vender hoy no tiene. El README (Limitations) los trata como una omisión simétrica.
- devils-advocate dio A$127 a cambio 0; mi cálculo da A$126. decision-value-reviewer estimó A$78 sin tendencia; mi cálculo da A$75.

### 3. No hay una regla de decisión, y el único break-even impreso es el de solo alimento.

Fuente: decision-value-reviewer (1, 6). **Verified.**

- **`src/simulation/sell_or_wait.py:426`** imprime solo el break-even de solo alimento. El break-even con costos completos, calculado con la ganancia media del rango, no aparece:

  | | Solo alimento | Costos completos |
  |---|---|---|
  | Feedlot | -4,4 % | -2,7 % |
  | Pasture | -1,0 % | **+1,0 %** |

  En pasture, esperar exige que el precio suba más de 1 % en 8 semanas. La mediana histórica es +1,1 %, así que el margen queda a 0,1 pp del empate.
- **Riesgo con costos completos (feedlot y pasture):**
  - percentil 10: A$-172 y A$-231;
  - pérdida media por debajo del percentil 10: A$-282 y A$-327;
  - media: A$117 y A$10.

  Nada de esto se imprime, y el README solo cita los percentiles 10 de solo alimento (-100 y -170).
- **El intervalo puede leerse mal.** En `sell_or_wait.py:262`, el "90% interval" aparece en la misma línea que la mediana. Mide la incertidumbre de la mediana, no el rango de resultados, y un productor puede tomar "79 a 133" por lo que puede ganar o perder.
- **La salida no admite datos propios:** el productor no puede cargar su peso, su costo de ganancia, su precio ofrecido ni un contrato a término.
- El README dice "should not be read as a recommendation", lo cual es correcto, pero la herramienta no convierte la incertidumbre en una acción condicionada.

---

## La pregunta del patrón estacional alrededor de Navidad

**¿Hay un patrón estacional real?** Hay un patrón, pero no es "de Navidad". Mediana del cambio a 8 semanas según la semana de inicio (heavy steer, desde 2010, mi cálculo):

| Semana de inicio | 36 | 38 | 40 | 42 | 46 | 47 | 48 | 49 | 50 | 51 | 2 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mediana | -2,7 % | -2,0 % | -1,0 % | -4,0 % | -2,3 % | -3,3 % | **-3,0 %** | -1,9 % | +2,3 % | +2,0 % | +2,3 % | +2,9 % | +2,5 % |

- Las semanas 44, 45, 52 y 1 tienen 0 a 3 ventanas, por la pausa de fin de año.
- **La debilidad empieza en septiembre** (primavera austral), dura hasta principios de diciembre y se da vuelta en las ventanas que empiezan desde mediados de diciembre. Se parece más a un ciclo de oferta de primavera que a un efecto del feriado.
- **Esto corrige en parte el README**, que dice que los precios "fall into Christmas and recover in January-February". La recuperación se ve, pero la caída empieza tres meses antes.
- **EYCI:** devils-advocate encontró la misma dirección, más débil (mediana -0,7 % contra +0,8 %).
- Una explicación posible, que requiere confirmación de alguien del sector: la salida de ganado terminado en primavera y el cierre de frigoríficos y remates durante la pausa. **Conjecture.**

**¿Está demostrado?** No:
- El intervalo de la diferencia (-4,5 a +1,9 pp) incluye el 0.
- Los placebos de 6 semanas en otras épocas del año muestran desplazamientos de la mediana con s.d. de unos 2,2 pp, así que -2,7 pp no es llamativo.
- Desde 2020 el efecto casi desaparece.
- **Nota posterior (3 de diciembre de 2026):** con el placebo calibrado de `src/analysis/season_analysis.py`, en las semanas 46-50 el efecto se invierte desde 2020 (mediana +1,0 %, 6 años, contra -3,4 % en 2010-2019), y la lectura "a la baja", elegida después de ver los datos, da p 0,04-0,06 una vez corregida por las 72 variantes probadas.
- El log hacia adelante tampoco podrá resolverlo pronto, porque hay un solo diciembre por año.

**¿Sesga la simulación para la decisión de hoy?** Probablemente sí, hacia esperar:
- La simulación mezcla todas las semanas del año, y la semana 48 cae en el tramo más débil.
- La marca LOW CONFIDENCE no lo detecta. Mide si hay datos de la temporada, no si la temporada es distinta, y la semana 48 sale "normal" porque sus ventanas están completas.

**¿Cómo comunicarlo?** Propuesta de decision-value-reviewer, que comparto:
- dejar como titular el resultado agrupado;
- agregar una prueba de estrés rotulada: "si el patrón estacional es real (mediana -1,7 %)", con sus márgenes;
- incluir una línea que diga que la diferencia no está demostrada (intervalo -4,5 a +1,9 pp, 16 años);
- dar un veredicto de robustez:
  - **feedlot:** sigue positivo en mediana, pero el intervalo estacional cruza 0;
  - **pasture:** pasa de una moneda al aire a negativo, así que vender no deja arrepentimiento.

**El test actual no sirve para esta pregunta.** Mi verificación corrige a devils-advocate:
- `test_media3_season_of_decision_has_same_distribution` (`tests/test_simulation.py:286-292`) hace un Mann-Whitney sobre 80 ventanas solapadas como si fueran independientes. Hoy pasa con p=0,24.
- devils-advocate dice que es "demasiado débil". En realidad está **mal calibrado hacia el otro lado**: en 52 bloques placebo de 6 semanas, el 58 % da p<0,05, cuando lo esperado es el 5 %.
- Que hoy pase es casi casualidad y no indica que la distribución sea la misma.
- Su docstring dice "weeks 45-50", pero la semana 45 no tiene ventanas.
- **Corrección propuesta:** comparar el tamaño del efecto con bootstrap por años y un umbral en A$, más una comparación de dispersión.

---

## Verified (otros hallazgos)

| # | Hallazgo | Fuente | Evidencia | Recomendación (sin aplicar) |
|---|---|---|---|---|
| V1 | El README y los gráficos empiezan por el caso de solo alimento (A$157, A$51, 77 %, 61 %); los gráficos no muestran costos completos | DVR 9 | README, hallazgo 2; título en `sell_or_wait.py:374` | Empezar por costos completos y graficar ese caso |
| V2 | P(esperar gana) trata igual ganar A$1 que ganar A$300; no se informa la media ni la pérdida esperada en la cola | DVR 6 | `sell_or_wait.py:255-264`; mis números en el hallazgo 3 | Agregar la media, la pérdida media por debajo del percentil 10 y P(pérdida > X), con X a definir por el productor |
| V3 | Las bandas logueadas son simétricas (0,1/0,5/0,9) y no reflejan que equivocarse esperando cuesta más que equivocarse vendiendo | DVR 7 | `config/forecast_model.json:27`; `live_model.py:350-366` | Agregar p05 y p25, o un puntaje de arrepentimiento en A$ |
| V4 | El log puntúa el EYCI, pero la decisión usa el heavy steer y no toma ninguna predicción como entrada. El log no cambia ninguna decisión tal como está | DVR 8 | `config/forecast_model.json:6-19`; `sell_or_wait.py` | Fijar ahora un criterio de puntuación y adopción (ver Conjectures C3); agregar una fila "sin cambio" del heavy steer |
| V5 | La banda del heavy steer loguea como `predicted_price` la p50, que incluye la tendencia de +1,1 %, y no hay fila "sin cambio" | DVR 8 | `live_model.py:362-366` | Agregar una fila naive. Cambiar `live_model.py` cambia las dos `model_version`, así que conviene hacerlo antes de la primera corrida |
| V6 | La fecha de inicio de la historia está duplicada (`HISTORY_START` y `history_start` del config) y puede divergir sin aviso | DVR 10 | `sell_or_wait.py:57`; `config/forecast_model.json:26` | Una sola fuente, o un test que exija que coincidan |
| V7 | La semana de decisión es la última semana completa de precios (48), no la de hoy (49) | DVR 4 | `sell_or_wait.py` (`main`, `last_week`); mi verificación | Decir en la salida qué semana se evalúa |
| V8 | La exclusión de los tres feriados atípicos que cita el README no está en el código; viene de un diagnóstico del scratchpad | DVR (reglas implícitas) | README, Limitations; `diag_media9.py` fuera del repo | Llevar el diagnóstico a un script versionado o citarlo como análisis puntual |
| V9 | Precio en el percentil 99,8 desde 2010. Las 82 ventanas con nivel por encima del percentil 90 vienen de solo 7 años. La volatilidad por año va de 3,9 % (2018) a 14,7 % (2023) | DA 4 | `a1.py`/`a2.py` de devils-advocate; el percentil lo verifiqué | Mostrar los márgenes antes y después de 2020, y sin tendencia, en una sola tabla |
| V10 | `test_media3_price_level...` (`tests/test_simulation.py:296-303`) tiene el mismo problema de ventanas solapadas. El nivel actual (+8,8 % sobre la media de 52 semanas) queda bajo su umbral (+15,1 %), así que no cubre el régimen de hoy | DA 2 | líneas citadas; números de devils-advocate | Rehacerlo como el test estacional |
| V11 | La comparación con el EYCI usa un rendimiento de 52 %; para novillos terminados suele ser 55-58 %. Las unidades son consistentes y no hay error de fórmula | DA 8 | `sell_or_wait_compare.py:98-103` | Documentarlo como aproximación, o volver el rendimiento un parámetro |
| V12 | El escenario pasture mezcla fuentes: la ganancia sale de estudios de pastoreo del norte en temporada húmeda, el costo de un informe de heno. Ninguna fuente dice "A$2 de heno por día da 0,5 kg por día" | DVR 3 | `sell_or_wait.py:27-33, 70-75` | Pedir región y temporada como datos de entrada, o aclararlo en el README |

DA = devils-advocate, DVR = decision-value-reviewer.

## Conjecture

| # | Hipótesis | Fuente | Qué la resolvería |
|---|---|---|---|
| C1 | El patrón de primavera es real y se debe a la oferta estacional y al cierre de fin de año | DA 1, 5; DVR 5 | Desglose por año con 10 o más años de acuerdo sobre 16, más la misma prueba en otros indicadores (EYCI, vaquillonas) y confirmación de alguien del sector |
| C2 | La tendencia nominal de 2010-2026 no va a continuar desde un precio récord | DA 4 | Ajustar con 2010-2019 y medir la cobertura de la banda 10-90 en 2020-2026; repetir con cambios sin tendencia (mediana móvil de 3 años) |
| C3 | El log no podrá distinguir modelos en un plazo razonable: hay unas 6 a 13 metas independientes por año, y mejoras menores al 10-15 % del RMSE no se distinguen en 2 años | DA 6; DVR 8 | Test Diebold-Mariano con Newey-West (rezago 7) sobre los errores históricos y cálculo del n necesario. Registrar antes de la primera fila una regla de adopción, por ejemplo: mejora de MAE ≥10 % con intervalo que excluye 0, y que la política basada en el modelo supere a "vender siempre" en A$ por animal, tras 2 años |
| C4 | Faltan baselines naive justas: una mediana estacional y una tendencia móvil | DA 7 | Agregarlas a la evaluación por año |
| C5 | La especificación de peso del heavy steer se ajusta a 480 kg hoy pero quizá no a 592 kg en 8 semanas | DVR 2 | Revisar la definición del indicador en MLA |
| C6 | Achicar el efecto estacional hacia el agrupado (con un prior de s.d. de 1 pp) daría unos -0,6 pp, es decir, cerca de A$-15 a -17 por animal | DVR 5 | El prior es un supuesto. Decidir si se prefiere esto o mostrar los dos casos |
| C7 | El bootstrap agrega poco a la regla determinística "esperar si ganancia × precio > costos" más allá de la dispersión | DA 3 | Comparar las dos reglas con una evaluación por años en A$ por animal |

## Correcciones a lo que dijeron los subagentes

- **El problema de `test_media3` es otro.** devils-advocate dice que el test es demasiado débil. En realidad es anticonservador: el 58 % de los placebos da p<0,05. Su conclusión práctica (que no demuestra igualdad) se mantiene.
- **La caída de diciembre empieza antes.** devils-advocate habla de debilidad gradual de "otoño-invierno". En el hemisferio sur, las semanas 36-49 son primavera.
- **Cifras ajustadas por mi verificación:**
  - intervalo del feedlot estacional: [-15, 174], no [-16, 160];
  - feedlot sin tendencia con costos completos: A$75, no A$78.
- **Semanas marcadas:** decision-value-reviewer no pudo confirmar cuáles se marcan con LOW CONFIDENCE. Lo confirmé yo: son las semanas 42-47 y 50-2.

## Reglas implícitas que necesitan aprobación de alguien del sector

Las listó decision-value-reviewer; todas están en el código:
- **Decisión:** horizonte fijo de 8 semanas, sin venta parcial. Peso de 480 kg y animal valuado al heavy steer del último día de la semana.
- **Costos:** alimento y ganancia de cada escenario; rango de ganancia uniforme; interés del 7 % fijo; mortalidad del 1 % como promedio; sin flete ni comisiones.
- **Historia:** desde 2010, con la tendencia nominal incluida. Se descartan las semanas con menos de 7 días, y todas las semanas se mezclan sin distinguir temporada.
- **Incertidumbre y log:** intervalo del 90 % con 1.000 réplicas; umbral de temporada de ±2 semanas con un 0,8; cuantiles del log 0,1/0,5/0,9; antigüedad máxima de los datos de 14 días.

## Lista para decidir (nada aplicado)

1. **Estacionalidad en la salida.** Mostrar junto al resultado agrupado el caso "ventanas de semana ±2" con su intervalo, rotulado como prueba de estrés no demostrada. Va en `sell_or_wait.py`; no cambia `model_version`.
2. **Regla de decisión y break-even con costos completos.** Imprimir "esperar solo si esperás una suba mayor a X %", con X de costos completos, más A$ por punto porcentual y el costo de ganancia contra el precio por kg.
3. **Métricas de riesgo.** Agregar la media, el percentil 10 con costos completos, la pérdida media en la cola y P(pérdida > X). Rotular el intervalo como "incertidumbre de la mediana".
4. **Orden del README y de los gráficos.** Empezar por costos completos.
5. **Rehacer `test_media3`**, los dos tests, con tamaño de efecto por años en lugar de Mann-Whitney.
6. **Antes de la primera corrida del log, porque cambia `model_version`:**
   - agregar una fila naive del heavy steer;
   - agregar p05 y p25;
   - decidir si `predicted_price` del heavy steer debe ser la p50 con tendencia.
7. **Registrar el criterio de puntuación y adopción del log** en el README o en el config, antes de que exista la primera fila.
8. **Unificar la fecha de inicio de la historia**, o agregar un test que exija que coincidan.
9. **Análisis opcionales:** márgenes sin tendencia y antes/después de 2020 en una tabla; baselines naive estacional y de tendencia.
