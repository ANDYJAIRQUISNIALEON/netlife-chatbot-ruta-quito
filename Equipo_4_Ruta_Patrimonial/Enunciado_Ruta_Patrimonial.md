# 🏛️ Equipo 4 — Ruta Patrimonial Quito: Guía Turístico con Agentes LangChain + Gemini

**Ruta Patrimonial Quito** es una operadora de turismo del Centro Histórico. Sus guías reciben a diario turistas con poco tiempo y muchas preguntas:

> *"Tengo 4 horas, me gusta el arte colonial y quiero probar comida típica: ¿qué visito?"*
> *"Le tomé foto a esta placa, ¿qué lugar es? ¿Me da tiempo de entrar?"*
> *"¿El museo abre los lunes? ¿Cuánto cuesta la entrada?"*

Tu equipo fue contratado para **implementar IA en la atención al turista**. Deben construir un asistente conversacional con **LangChain** y **Google Gemini** que recomiende lugares según los gustos del turista, arme un itinerario a pie que quepa en su tiempo y responda con la guía operativa de la empresa.

---

## 1. Agentes a construir

| # | Agente | Qué hace | Base / tecnología |
|---|---|---|---|
| 1 | 🧠 **Normativa** | Responde sobre duraciones de visita, precios de entrada, reglas del itinerario y recomendaciones | `base_conocimiento/*.txt` → Chroma (chunk por sección) |
| 2 | 📍 **Lugares y recomendación** | Recomienda lugares comparando los gustos del turista con la descripción de cada atractivo | `datos_mapa/fichas_atractivos_turisticos.txt` (117 atractivos activos, 42 en el Centro Histórico) → Chroma |
| 3 | 🗺️ **Rutas (itinerario)** | Elige y ordena las visitas para maximizar el interés sin pasarse del tiempo | `@tool` + grafo peatonal + algoritmo propio |
| 4 | 🖼️ **Multimodal** | Identifica el lugar a partir de una foto de su placa o fachada | Gemini visión → `imagenes/placa_compania_de_jesus.png` |
| 5 | ✍️ **Acción** | Reserva el itinerario en `registro_itinerarios.txt` | `@tool` + sistema de control |
| ⭐ | **Orquestador** | Actúa como guía quiteño y coordina a los demás | `create_agent` + `InMemorySaver` |

> Obligatorios: 1, 2, 3 y el orquestador. De los agentes 4 y 5, al menos uno.

## 2. Materiales entregados

| Archivo | Contenido |
|---|---|
| `base_conocimiento/01_Guia_Operativa_Visitas_Centro_Historico.txt` | Velocidad a pie, duración por tipo de lugar, precios referenciales, puntaje de interés, reglas del itinerario, El Panecillo, lunes, datos obligatorios |
| `base_conocimiento/02_Recomendaciones_al_Visitante.txt` | Altura, clima, vestimenta, fotos, seguridad, accesibilidad, mascotas, comida típica, placas |
| `datos_mapa/fichas_atractivos_turisticos.txt` | Atractivos activos con **descripción**, dirección, **horario**, si admiten mascotas y coordenadas (Geoportal de Quito) |
| `imagenes/placa_compania_de_jesus.png` | Placa patrimonial para el agente multimodal |

**Capas originales (Geoportal de Quito):**
- [atractivo_turismo_p.rar](https://geoportal.quito.gob.ec/geoportal/Descargas/EPMGDT/atractivo_turismo_p.rar): 222 atractivos, incluidos los inactivos y campos como "cómo llegar" y contacto.
- [zet_centro_historico_a.rar](https://geoportal.quito.gob.ec/geoportal/Descargas/EPMGDT/zet_centro_historico_a.rar): polígono de la zona turística del Centro Histórico, útil para recortar el área.

Para dibujar los puntos y la ruta, ver la sección 9 de los lineamientos.

**Grafo peatonal (incluido):** `datos_mapa/grafo_centro_historico_walk.graphml`, con 8 362 intersecciones y 22 884 tramos peatonales, descargado de OpenStreetMap el 01/12/2026. Cubre 1,8 km alrededor de la Plaza Grande, incluido El Panecillo. Se carga con `G = ox.load_graphml("datos_mapa/grafo_centro_historico_walk.graphml")`.

## 3. La tool de rutas

**Problema:** de orientación (*Orienteering Problem*). No es un TSP, porque no hay tiempo para visitarlo todo: hay que **elegir** qué lugares visitar y en qué orden para **maximizar el interés total** sin superar el tiempo disponible.

- El **interés** de cada lugar es la similitud coseno entre los gustos del turista y la descripción del lugar (sección 5 de la guía; menos de 0,35 no se recomienda). Esto conecta directamente con la Práctica 4 (recomendación por similitud).
- El **costo** de cada lugar es el tiempo de caminata (grafo peatonal) más la duración de la visita (sección 3 de la guía).

```python
@tool
def planificar_itinerario(inicio: dict, candidatos: list[dict], hora_inicio: str,
                          minutos_disponibles: int, fecha: str) -> str:
    """candidatos: [{"nombre": ..., "lat": ..., "lon": ..., "interes": 0.71,
                    "duracion_min": 30, "horario": "Martes a Sábado 09:00 a 17:00"}, ...]"""
```

Debe devolver: lugares en orden con hora estimada de llegada y salida, interés total, minutos usados, costo total de entradas y los candidatos que quedaron fuera (y por qué).

**Restricciones que debe respetar:** horarios de apertura según el día (los lunes cierran muchos museos), almuerzo entre 13:00 y 14:30, máximo 2 museos grandes seguidos, y El Panecillo en taxi.

**Comparación obligatoria:** una heurística voraz (mayor interés por minuto) contra la solución exacta por fuerza bruta sobre los 8–10 mejores candidatos.

> 💡 Los horarios de las fichas vienen en texto libre ("Martes a Sábado 09:00 a 17:00", "Abierta todos los días…"). Convertirlos a un formato que la tool entienda es parte del trabajo: pueden usar el LLM con Few Shot y salida JSON (Clase 3).

## 4. Sistema de control

- **Rutas:** descarta lugares cerrados a la hora prevista de llegada y avisa si los lugares que pidió el turista no caben, proponiendo cuáles quitar (los de menor interés).
- **Lugares:** si el turista pide algo que no está en las fichas, lo dice en vez de inventar un lugar.
- **Acción:** no reserva si falta alguno de los datos obligatorios de la sección 9 de la guía.

## 5. Escenario de prueba (debe aparecer en el video)

> **Usuario:** Hola, estoy en la Plaza Grande. Es miércoles y son las 10:00. Tengo 4 horas, me encanta la historia colonial y el arte religioso, quiero probar comida típica y no me interesan los teatros.
> **Asistente:** *(rol de guía quiteño)* Según tus gustos, los lugares con mayor afinidad son … Te propongo: …, almuerzo en el Mercado Central a las 13:00…
> **Usuario:** *(sube `placa_compania_de_jesus.png`)* ¿Y esto? ¿Lo puedo agregar?
> **Asistente:** Es la Iglesia de la Compañía de Jesús (1605–1765), barroco quiteño. Agregarla cuesta 30 minutos más la caminata; para que quepa propongo quitar …, que tenía menor interés. Itinerario nuevo: … Entradas: USD __.

**Casos de control que también deben mostrar:**
1. *"¿Puedo usar flash dentro de la iglesia?"* → no, citando la sección 4 de las recomendaciones.
2. *"¿Cuál es el mejor hotel del centro?"* → "No tengo esa información".
3. El mismo pedido un **lunes** → el itinerario cambia porque varios museos cierran.
4. Un turista en silla de ruedas → el asistente aplica la sección 6 de recomendaciones (evitar La Ronda y San Juan).
5. Pedir la reserva sin indicar el número de personas → el sistema de control lo pide.

## 6. Retos extra (bonus)

- Ajustar el itinerario si llueve (priorizar lugares cerrados).
- Dibujar en `folium` cada parada con su hora y un enlace a su ficha.
- Trazas en Phoenix y evaluación LLM-as-Judge de 10 conversaciones.
