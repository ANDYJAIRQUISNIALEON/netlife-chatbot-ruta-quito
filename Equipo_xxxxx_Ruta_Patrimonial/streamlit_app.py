"""Interfaz web (Streamlit) de Ruta Patrimonial Quito.
La lógica (RAG, rutas, agentes, orquestador) está en nucleo.py; aquí solo está la pantalla."""
import os
import uuid
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Guía quiteño — Ruta Patrimonial Quito", page_icon="🧭", layout="wide")

# 1) La API key viene de los Secrets de Streamlit (en la nube) o de la variable de entorno (en tu PC).
try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass    # sin secrets.toml: se usa la variable de entorno GOOGLE_API_KEY

if not os.environ.get("GOOGLE_API_KEY"):
    st.error("Falta la GOOGLE_API_KEY. En Streamlit Cloud: Settings > Secrets. En tu PC: variable de entorno.")
    st.stop()


# 2) Cargar el núcleo UNA sola vez. Streamlit vuelve a ejecutar este archivo en cada mensaje,
#    pero con cache_resource lo pesado (índice, mapa de calles, agentes) no se repite.
@st.cache_resource(show_spinner="Cargando guías, fichas y mapa... (la primera vez tarda un par de minutos)")
def cargar_nucleo():
    import nucleo
    return nucleo


nucleo = cargar_nucleo()

# 3) Estado de ESTA sesión: su hilo de conversación (memoria del agente) y los mensajes en pantalla
if "hilo" not in st.session_state:
    st.session_state.hilo = "web-" + uuid.uuid4().hex[:8]
    st.session_state.mensajes = []

EJEMPLOS = [
    "Estoy en la Plaza Grande, es miércoles 10:00, tengo 4 horas. Me gusta la historia colonial y la comida típica. No quiero teatros.",
    "¿Puedo usar flash dentro de la iglesia?",
    "¿Cuál es el mejor hotel del centro?",
]

st.title("🧭 Guía quiteño — Ruta Patrimonial Quito")
st.caption("Centro Histórico de Quito")

with st.sidebar:
    st.subheader("Opciones")
    if st.button("🗑️ Nueva conversación"):
        st.session_state.hilo = "web-" + uuid.uuid4().hex[:8]
        st.session_state.mensajes = []
        st.rerun()
    st.caption("Ejemplos para probar:")
    ejemplo = None
    for i, e in enumerate(EJEMPLOS):
        if st.button(e[:60] + ("..." if len(e) > 60 else ""), key=f"ej{i}"):
            ejemplo = e

# La caja de texto va fuera de las pestañas: queda fija abajo de la página
entrada = st.chat_input("Escribe aquí o adjunta una foto de una placa...",
                        accept_file=True, file_type=["png", "jpg", "jpeg", "webp"])

tab_chat, tab_mapa, tab_reservas = st.tabs(["💬 Asistente", "🗺️ Mapa del itinerario", "📒 Reservas"])

# ---------------------------------------------------------------- Pestaña 1: el chat
with tab_chat:
    for m in st.session_state.mensajes:
        with st.chat_message(m["rol"]):
            if m.get("imagen"):
                st.image(m["imagen"], width=220)
            st.markdown(m["texto"])

    texto, archivo = None, None
    if entrada:                                   # el turista escribió (y quizá adjuntó una foto)
        texto = (entrada.text or "").strip()
        archivo = entrada.files[0] if entrada.files else None
    elif ejemplo:                                 # tocó un botón de ejemplo
        texto = ejemplo

    if texto or archivo:
        ruta_imagen = None
        if archivo is not None:                   # guardamos la foto en un archivo temporal para la herramienta de visión
            sufijo = Path(archivo.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=sufijo) as tmp:
                tmp.write(archivo.getvalue())
                ruta_imagen = tmp.name
            if not texto:
                texto = "¿Qué lugar es este? ¿Lo puedo agregar a mi itinerario?"

        with st.chat_message("user"):
            if archivo is not None:
                st.image(archivo, width=220)
            st.markdown(texto)

        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                try:
                    respuesta = nucleo.chat(texto, imagen=ruta_imagen, hilo=st.session_state.hilo)
                except Exception as e:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        respuesta = "Se alcanzó el límite de la API de Gemini. Espera un minuto y vuelve a intentarlo."
                    else:
                        respuesta = f"Ocurrió un error: {str(e)[:300]}"
            st.markdown(respuesta)

        st.session_state.mensajes.append({"rol": "user", "texto": texto,
                                          "imagen": archivo.getvalue() if archivo is not None else None})
        st.session_state.mensajes.append({"rol": "assistant", "texto": respuesta})

# ---------------------------------------------------------------- Pestaña 2: el mapa
# (se dibuja después del chat, así ya incluye el itinerario recién armado)
with tab_mapa:
    mapa = nucleo.mapa_itinerario()
    if mapa is None:
        st.info("Todavía no hay un itinerario. Pídele uno al asistente y vuelve a esta pestaña.")
    else:
        html_mapa = mapa.get_root().render()
        if hasattr(st, "iframe"):                 # Streamlit reciente
            st.iframe(html_mapa, height=580)
        else:                                     # versiones antiguas
            components.html(html_mapa, height=580)

# ---------------------------------------------------------------- Pestaña 3: las reservas
with tab_reservas:
    st.dataframe(nucleo.leer_reservas(), hide_index=True)
