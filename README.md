# 🏛️ Ruta Patrimonial Quito — Guía turístico con agentes (Equipo ?)

Asistente turístico para el **Centro Histórico de Quito**. El turista dice dónde está, cuánto tiempo tiene y qué le gusta, y el asistente le arma un recorrido a pie, resuelve sus dudas, identifica un lugar por la foto de una placa y registra la reserva.

Construido con **LangChain + Gemini** (solo por API, sin modelos locales).

## 🎥 Despliege en WEB streamlit
https://chatbot-ruta-patrimonial-quito.streamlit.app/#guia-quiteno-ruta-patrimonial-quito

## 🎥 Video del proyecto
https://drive.google.com/drive/folders/1TVisz3qhUFsjOKLJXVteUab-znzXAyEz?usp=sharing

## 👥 Integrantes
- ANDY QUISNIA LEON

## 🧠 Cómo funciona

Un **orquestador** (el "guía quiteño") habla con el turista, decide qué agente llamar y recuerda la conversación (`create_agent` + `InMemorySaver`).

| # | Agente | Qué hace |
|---|---|---|
| 1 | Normativa | RAG sobre las dos guías (Chroma). Responde citando la sección |
| 2 | Lugares y recomendación | Similitud coseno entre los gustos y las fichas (umbral 0,52) |
| 3 | Rutas | Grafo peatonal (osmnx/networkx) + algoritmo de orientación. Compara voraz vs exacto |
| 4 | Multimodal | Identifica un lugar a partir de la foto de una placa |
| 5 | Acción | Reserva el itinerario en `registro_itinerarios.txt`, con sistema de control de datos faltantes |

Extras: mapa interactivo con `folium`, filtros de solo lugares gratis y viaje con mascota, y una interfaz web con Gradio (chat, mapa y reservas).

## 📁 Estructura

```
├── Proyecto.ipynb               # Notebook principal
├── requirements.txt
├── base_conocimiento/           # Guía operativa y recomendaciones (.txt)
├── datos_mapa/                  # Fichas de atractivos y grafo peatonal
├── imagenes/                    # Placa de la Compañía de Jesús
└── registro_itinerarios.txt     # Se crea al reservar
```

## ▶️ Cómo ejecutarlo

**Requisitos:** Python 3.12 o 3.13 (con 3.14 pueden fallar algunas librerías), VS Code con la extensión de Jupyter, y una API key gratuita de Gemini.

1. **Clonar el repositorio**
   ```
   git clone https://github.com/ANDYJAIRQUISNIALEON/netlife-chatbot-ruta-quito.git
   ```
2. **Crear un entorno virtual e instalar dependencias**
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (en Mac/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. **Obtener una API key de Gemini** en https://aistudio.google.com/apikey
4. **Abrir `Proyecto.ipynb` en VS Code**, elegir el entorno `.venv` como kernel y ejecutar **todas las celdas en orden** (Run All).
   - Al llegar a la celda de la clave, pega tu `GOOGLE_API_KEY` cuando la pida.
   - La **primera ejecución tarda varios minutos**: indexa 135 textos y la capa gratuita de Gemini permite 100 peticiones de embeddings por minuto, así que el notebook espera y reintenta solo. Se guarda en la carpeta `chroma_db`, y las siguientes ejecuciones son rápidas.
5. **Probar el asistente:** la última celda abre la interfaz web en `http://127.0.0.1:7860`, con tres pestañas: Asistente, Mapa y Reservas.

### Escenario de prueba
- *"Estoy en la Plaza Grande, es miércoles 10:00, tengo 4 horas. Me gusta la historia colonial, el arte religioso y la comida típica. No quiero teatros."*
- Subir `imagenes/placa_compania_de_jesus.png` y preguntar *"¿Y esto? ¿Lo puedo agregar?"*
- *"Quiero reservar a nombre de [Nombre]"* → el sistema pide el número de personas.

### Si algo falla
- **Error 429 / RESOURCE_EXHAUSTED:** es el límite gratuito de Gemini. Espera 1 minuto y vuelve a ejecutar la celda.
- **Error al instalar librerías:** usa Python 3.12 o 3.13.
- **Cambiaste las fichas o las guías:** borra la carpeta `chroma_db` y reinicia el kernel.

## 🔒 Seguridad
El prompt del orquestador incluye reglas contra cambio de rol, filtración de instrucciones y temas ajenos al turismo (hardening, práctica 7).

## 📚 Fuentes de datos
Fichas: Geoportal del Municipio de Quito (atractivo_turismo_p). Guías: material del curso.