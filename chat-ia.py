# =============================================================================
# 0. IMPORTACIÓN DE LIBRERÍAS
# streamlit : framework web interactivo
# chromadb   : base de datos vectorial para búsqueda semántica de logs
# ollama     : cliente para inferencia local con modelos LLM (gemma4)
# time       : timestamps para filtros de ventana temporal
# datetime   : formato legible de fecha/hora para el prompt del LLM
# =============================================================================
import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from ollama import Client
import time
from datetime import datetime

# =============================================================================
# 1. CONFIGURACIÓN INICIAL DE LA PÁGINA
# Define el título de la pestaña, elimina el ícono de página, usa layout ancho
# y mantiene la barra lateral expandida por defecto.
# =============================================================================
st.set_page_config(
    page_title="RAG Log Analyzer | IA sin Reglas",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# 2. INYECCIÓN DE CSS PERSONALIZADO
# Carga Font Awesome para íconos vectoriales y define estilos premium para
# toda la interfaz: fondo degradado, tipografía Inter, sidebar con tarjetas,
# burbujas de chat, input flotante, acordeón, sliders y botones.
# Todo el CSS se inyecta via st.markdown con unsafe_allow_html=True.
# =============================================================================
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
    /* 1. TIPOGRAFÍA Y FONDO PREMIUM (Gris azulado muy suave) */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%) !important;
        color: #0f172a;
    }
    
    /* Layout ultra-compacto y denso */
    [data-testid="block-container"] {
        padding: 1.5rem 2.5rem !important;
        max-width: 100%; 
    }
    
    /* FIX: OCULTAR UI NATIVA SIN ROMPER LA SIDEBAR */
    #MainMenu, footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background-color: rgba(0,0,0,0) !important;
    }
    button[kind="headerNoPadding"] {
        visibility: visible !important;
        color: #234a84 !important;
    }

    /* 2. HEADER TIPO VERCEL/STRIPE */
    .saas-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 16px;
        margin-bottom: 20px;
        border-bottom: 1px solid rgba(203, 213, 225, 0.6);
    }
    .header-brand {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .brand-logo {
        background: #234a84;
        color: #ffffff;
        width: 36px; height: 36px;
        border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        font-size: 16px;
        box-shadow: 0 2px 8px rgba(35, 74, 132, 0.2);
    }
    .brand-text h1 {
        font-size: 1.25rem; font-weight: 700; margin: 0; color: #0f172a; letter-spacing: -0.02em;
    }
    .brand-text p {
        font-size: 0.8rem; color: #64748b; margin: 0; font-weight: 500;
    }
    
    /* Badges Pill-shape */
    .badge-container { display: flex; gap: 8px; }
    .v-badge {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 4px 12px; border-radius: 999px;
        font-size: 0.7rem; font-weight: 600;
        background: #ffffff; border: 1px solid #e2e8f0;
        color: #475569; letter-spacing: 0.02em;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
    }
    .status-dot { width: 6px; height: 6px; border-radius: 50%; }
    .dot-active { background-color: #10b981; box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.15); }
    .dot-ai { background-color: #8b5cf6; }

    /* 3. CARDS PREMIUM */
    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }
    .glass-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.02);
        transition: all 0.2s ease;
        display: flex; flex-direction: column; gap: 4px;
    }
    .glass-card:hover {
        box-shadow: 0 4px 10px rgba(15, 23, 42, 0.06), 0 2px 4px rgba(15, 23, 42, 0.03);
        border-color: #cbd5e1; transform: translateY(-1px);
    }
    .card-title { font-size: 0.75rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; display: flex; align-items: center; gap: 6px;}
    .card-value { font-family: 'JetBrains Mono', monospace; font-size: 1.5rem; font-weight: 700; color: #0f172a; }
    .card-sub { font-size: 0.75rem; color: #10b981; font-weight: 500;}

    /* 4. SIDEBAR */
    [data-testid="stSidebar"] {
        background-color: #f8fafc !important;
        border-right: 1px solid #e2e8f0;
    }
    .side-header { font-size: 0.7rem; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; margin: 28px 0 14px 4px; }
    .side-item {
        display: flex; justify-content: space-between; align-items: center;
        padding: 10px 14px; background: #ffffff;
        border: 1px solid #e2e8f0; border-radius: 6px;
        margin-bottom: 10px; font-size: 0.8rem; color: #334155; font-weight: 500;
        box-shadow: 0 1px 2px rgba(15,23,42,0.01); transition: all 0.2s ease;
        gap: 8px;
    }
    .side-item > div:last-child {
        text-align: right; word-break: break-all;
    }
    .side-icon { width: 18px; color: #64748b; }

    /* 5. CHAT UI */
    [data-testid="stChatMessage"] {
        padding: 1.25rem; border-radius: 12px; margin-bottom: 0.75rem; line-height: 1.6;
    }
    [data-testid="chatAvatarIcon-user"] { background-color: #e2e8f0; color: #475569; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background-color: transparent; border-left: 3px solid #cbd5e1; padding-left: 1rem;
    }
    
    [data-testid="chatAvatarIcon-assistant"] { background-color: #234a84; color: white; }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background-color: #ffffff; border: 1px solid rgba(226, 232, 240, 0.9);
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    
    /* 6. INPUT PRINCIPAL */
    div[data-testid="stChatInput"] {
        background: #ffffff;
        border: 1px solid #cbd5e1 !important;
        border-radius: 14px;
        box-shadow: inset 0 2px 4px rgba(15, 23, 42, 0.02), 0 4px 12px rgba(15, 23, 42, 0.04) !important;
        padding: 4px 8px !important; transition: all 0.2s ease;
    }
    div[data-testid="stChatInput"]:focus-within {
        border-color: #234a84 !important;
        box-shadow: 0 0 0 3px rgba(35, 74, 132, 0.1), 0 4px 12px rgba(15, 23, 42, 0.06) !important;
    }
    
    /* 7. ACORDEÓN REFINADO */
    [data-testid="stExpander"] {
        border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02); margin-top: 10px;
    }
    code { font-family: 'JetBrains Mono', monospace !important; font-size: 0.75rem !important; color: #334155 !important; background: #f8fafc !important;}

    /* 8. SIDEBAR WIDGETS — encuadrados como side-item */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > [data-testid="element-container"] {
        margin-bottom: 0;
    }

    [data-testid="stSidebar"] .stSlider {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 14px 16px 18px !important;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }
    [data-testid="stSidebar"] .stSlider label {
        font-size: 0.78rem !important; font-weight: 600 !important;
        color: #334155 !important; font-family: 'Inter', sans-serif !important;
        padding-bottom: 2px;
    }
    [data-testid="stSidebar"] div[data-baseweb="slider"] {
        margin-top: 6px; padding: 0 4px;
    }
    [data-testid="stSidebar"] div[role="slider"] {
        background-color: #234a84 !important;
        box-shadow: 0 2px 4px rgba(35, 74, 132, 0.2) !important;
        border: none !important;
    }
    [data-testid="stSidebar"] div[role="slider"]:focus {
        box-shadow: 0 0 0 4px rgba(35, 74, 132, 0.15) !important;
    }
    [data-testid="stSidebar"] .stSlider [data-testid="stTickBarMin"],
    [data-testid="stSidebar"] .stSlider [data-testid="stTickBarMax"] {
        font-size: 0.65rem !important; color: #94a3b8 !important;
    }
    [data-testid="stSidebar"] .stSlider .st-at {
        background: #e2e8f0 !important;
    }

    [data-testid="stSidebar"] div.stButton {
        margin-bottom: 10px;
    }
    [data-testid="stSidebar"] div.stButton > button {
        background: #ffffff; border: 1px solid #e2e8f0;
        border-radius: 8px; color: #334155; font-weight: 600;
        font-size: 0.8rem; padding: 10px 16px;
        transition: all 0.2s ease;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stSidebar"] div.stButton > button:hover {
        border-color: #234a84; color: #234a84;
        box-shadow: 0 2px 8px rgba(35, 74, 132, 0.1);
    }
    [data-testid="stSidebar"] div.stButton > button:active {
        background: #f8fafc;
    }

    [data-testid="stSidebar"] .stAlert {
        border-radius: 8px; font-size: 0.78rem; padding: 6px 12px;
    }

    [data-testid="stSidebar"] hr {
        border-color: #e2e8f0 !important;
        margin: 14px 0 !important;
    }

    .side-caption {
        font-size: 0.72rem; color: #64748b;
        margin: -2px 0 10px 6px;
    }

</style>
""", unsafe_allow_html=True)

# =============================================================================
# 3. CONEXIÓN A CHROMADB Y OLLAMA (CACHEADA)
# @st.cache_resource evita reconectar en cada rerun de Streamlit.
# La función get_clients():
#   1. Se conecta a ChromaDB remoto via HTTPS (mabubuntu.space:443)
#   2. Define embedding function usando Ollama (nomic-embed-text)
#   3. Obtiene la colección "diagnostico_caos" donde están los logs
#   4. Conecta con Ollama local en puerto 11434
# Si algo falla, devuelve (None, None, None) y la app muestra error.
# =============================================================================
@st.cache_resource
def get_clients():
    try:
        chroma = chromadb.HttpClient(host="chromadb.mabubuntu.space", port=443, ssl=True)
        ollama_ef = embedding_functions.OllamaEmbeddingFunction(
            url="http://localhost:11434/api/embeddings",
            model_name="nomic-embed-text",
        )
        collection = chroma.get_collection(
            name="diagnostico_caos",
            embedding_function=ollama_ef,
        )
        ollama = Client(host='http://localhost:11434')
        return chroma, collection, ollama
    except Exception as e:
        return None, None, None

chroma_client, collection, ollama_client = get_clients()
modelo = "gemma4:31b-cloud"

# =============================================================================
# 4. CONTEO DE DOCUMENTOS Y HEALTH CHECKS
# Si la conexión fue exitosa, cuenta cuántos documentos hay en ChromaDB
# y verifica individualmente que ChromaDB y Ollama respondan.
# Estas variables se usan en el sidebar y las cards del dashboard.
# =============================================================================
if chroma_client:
    try:
        doc_count = collection.count()
    except:
        doc_count = None
else:
    doc_count = None

chroma_ok = False
ollama_ok = False
if chroma_client:
    try:
        chroma_client.heartbeat()
        chroma_ok = True
    except:
        pass
    try:
        ollama_client.list()
        ollama_ok = True
    except:
        pass

# =============================================================================
# 5. BARRA LATERAL (SIDEBAR)
# Muestra tres secciones:
#   - Infraestructura Base: estado de ChromaDB y Ollama (OK/Error con íconos)
#   - Configuración: sliders dentro de un popover para cantidad de logs y
#     ventana de tiempo (horas) usada en las consultas RAG
#   - Acciones: botón para borrar el historial de chat y otro que ejecuta
#     un conteo de documentos en ChromaDB
# =============================================================================
with st.sidebar:
    st.markdown("""
        <div style="display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 1rem; color: #0f172a; margin-bottom: 5px;">
            <i class="fa-solid fa-sliders" style="color: #234a84;"></i> Panel de Control
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-header">Infraestructura Base</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="side-item">
        <div><i class="fa-solid fa-database side-icon"></i> ChromaDB</div>
        <div style="color: {'#10b981' if chroma_ok else '#ef4444'}; font-size: 0.7rem;">
            <i class="fa-solid fa-{'circle-check' if chroma_ok else 'circle-exclamation'}"></i> {'OK' if chroma_ok else 'Error'}
        </div>
    </div>
    <div class="side-item">
        <div><i class="fa-solid fa-microchip side-icon"></i> Ollama</div>
        <div style="color: {'#10b981' if ollama_ok else '#ef4444'}; font-size: 0.7rem;">
            <i class="fa-solid fa-{'circle-check' if ollama_ok else 'circle-exclamation'}"></i> {'OK' if ollama_ok else 'Error'}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-header">Configuración</div>', unsafe_allow_html=True)

    with st.popover("⚙️ Ajustes de búsqueda", use_container_width=True):
        num_results = st.slider("Logs de contexto", 5, 50, 15)
        horas = st.slider("Ventana de tiempo (horas)", 1, 24, 1)

    st.markdown('<div class="side-header">Acciones</div>', unsafe_allow_html=True)

    if st.button("🗑️ Borrar Historial", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("📊 Contar documentos", use_container_width=True):
        try:
            total = collection.count()
            st.success(f"Total en ChromaDB: {total} documentos")
        except Exception as e:
            st.error(f"Error: {e}")

# =============================================================================
# 6. CUERPO PRINCIPAL - HEADER SAAS Y MÉTRICAS
# Inicializa el estado de sesión (historial de chat) si no existe.
# Renderiza un header tipo PulseOps/Vercel con:
#   - Logo, título del sistema y badges con servidor / logs / horas
# Si chroma_client está vivo, muestra tres tarjetas (métricas):
#   - Vectores indexados en ChromaDB
#   - Modelo LLM usado (gemma4:31b-cloud)
#   - Modelo de embedding (nomic-embed-text)
# Si no hay conexión, muestra error y detiene la ejecución.
# =============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Sistema RAG iniciado. Conectado al servidor remoto. ¿Qué anomalía analizamos hoy?"}
    ]

st.markdown(f"""
    <div class="saas-header">
        <div class="header-brand">
            <div class="brand-logo"><i class="fa-solid fa-wave-square"></i></div>
            <div class="brand-text">
                <h1>Sistema de Consulta de Logs</h1>
                <p>Inteligencia de Observabilidad &amp; RAG Pipeline</p>
            </div>
        </div>
        <div class="badge-container">
            <div class="v-badge"><i class="fa-solid fa-server" style="color:#234a84"></i> mabubuntu.space</div>
            <div class="v-badge"><i class="fa-solid fa-list" style="color:#475569"></i> {num_results} logs</div>
            <div class="v-badge"><i class="fa-solid fa-clock" style="color:#475569"></i> {horas}h</div>
        </div>
    </div>
""", unsafe_allow_html=True)

if chroma_client:
    st.markdown(f"""
        <div class="metrics-grid">
            <div class="glass-card">
                <div class="card-title"><i class="fa-solid fa-cube"></i> Vectores Indexados</div>
                <div class="card-value">{doc_count if doc_count is not None else '—'}</div>
                <div class="card-sub"><i class="fa-solid fa-arrow-trend-up"></i> ChromaDB remoto</div>
            </div>
            <div class="glass-card">
                <div class="card-title"><i class="fa-solid fa-microchip"></i> Modelo LLM</div>
                <div class="card-value" style="font-size:1.1rem;">{modelo}</div>
                <div class="card-sub" style="color:#64748b;"><i class="fa-solid fa-server"></i> Inferencia local</div>
            </div>
            <div class="glass-card">
                <div class="card-title"><i class="fa-solid fa-arrow-up-wide-short"></i> Modelo de Embedding</div>
                <div class="card-value" style="font-size:1.1rem;">nomic-embed-text</div>
                <div class="card-sub" style="color:#64748b;"><i class="fa-solid fa-microchip"></i> Vectorizacion local</div>
            </div>
        </div>
    """, unsafe_allow_html=True)
else:
    st.error("Sistema no disponible: Sin conexion a ChromaDB u Ollama.")
    st.stop()

# =============================================================================
# 7. CHAT + GRAFANA CON TOGGLE
# Ofrece dos vistas intercambiables mediante botones toggle:
#   - Diagnóstico IA: chat con RAG y búsqueda semántica en ChromaDB
#   - Monitor en Vivo: dashboard de Grafana embebido para métricas
# El estado show_grafana persiste en st.session_state.
# =============================================================================

if "show_grafana" not in st.session_state:
    st.session_state.show_grafana = False

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("💬 Diagnostico IA", use_container_width=True,
                 type="primary" if not st.session_state.show_grafana else "secondary"):
        st.session_state.show_grafana = False
        st.rerun()
with col2:
    if st.button("📊 Monitor en Vivo (Grafana)", use_container_width=True,
                 type="primary" if st.session_state.show_grafana else "secondary"):
        st.session_state.show_grafana = True
        st.rerun()

st.divider()

if st.session_state.show_grafana:
    st.markdown(
        '<iframe src="http://grafana.mabubuntu.space/public-dashboards/7f7764de7d8c4e92a71bb1245b5ac046" '
        'width="100%" height="800" frameborder="0" style="border-radius: 8px;"></iframe>',
        unsafe_allow_html=True,
    )
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # =============================================================================
    # 8. INPUT DE CHAT Y PROCESAMIENTO DE CONSULTA RAG
    # st.chat_input captura la consulta del usuario.
    # Flujo:
    #   1. Guarda el mensaje del usuario en sesión y lo muestra
    #   2. Detecta si la consulta menciona palabras clave de error (falla, crash,
    #      500, kill, etc.) para activar búsquedas adicionales
    #   3. Construye el filtro temporal: solo logs de las últimas N horas
    #   4. Ejecuta la query principal de similitud en ChromaDB
    #   5. Si hay mención de error, ejecuta tres queries extra:
    #       - logs con level=ERROR
    #       - eventos de contenedores (excepto sistema-vps)
    #       - eventos de sistema-vps
    #      y combina los resultados sin duplicados
    #   6. Arma un contexto crudo plano como string para el LLM
    #   7. Llama a Ollama (gemma4:31b-cloud) con el prompt enriquecido
    #   8. Muestra la respuesta y un expander con el contexto crudo
    # =============================================================================
    if prompt_usuario := st.chat_input("Escribe tu consulta sobre los logs en mabubuntu.space..."):

        st.session_state.messages.append({"role": "user", "content": prompt_usuario})
        with st.chat_message("user"):
            st.markdown(prompt_usuario)

        with st.chat_message("assistant"):
            with st.spinner("La IA esta analizando los registros crudos..."):
                try:
                    palabras_error = ["error", "kill", "falla", "caida", "cayo", "muerto", "crash", "500", "dio", "sano", "salud", "estado", "activo", "funcionando"]
                    menciona_error = any(p in prompt_usuario.lower() for p in palabras_error)
                    corte = time.time() - (horas * 3600)

                    results = collection.query(
                        query_texts=[prompt_usuario], n_results=num_results,
                        where={"timestamp": {"$gte": corte}}
                    )

                    if menciona_error:
                        filtro_error = collection.query(
                            query_texts=["error kill die caida contenedor problema falla crash"],
                            n_results=num_results,
                            where={"$and": [{"level": {"$eq": "ERROR"}}, {"timestamp": {"$gte": corte}}]}
                        )
                        filtro_docker = collection.query(
                            query_texts=["docker container kill stop die evento contenedor"],
                            n_results=num_results // 2,
                            where={"$and": [{"container": {"$ne": "sistema-vps"}}, {"timestamp": {"$gte": corte}}]}
                        )
                        filtro_eventos = collection.query(
                            query_texts=["docker container kill stop die evento contenedor"],
                            n_results=num_results // 2,
                            where={"$and": [{"container": {"$eq": "sistema-vps"}}, {"timestamp": {"$gte": corte}}]}
                        )
                        docs_extra = []
                        for r in [filtro_error, filtro_docker, filtro_eventos]:
                            if r['documents'] and r['documents'][0]:
                                docs_extra.extend(r['documents'][0])
                        docs_propios = results['documents'][0] if results['documents'] and results['documents'][0] else []
                        combinados = list(dict.fromkeys(docs_propios + docs_extra))[:num_results * 2]
                        contexto_crudo = "\n".join(combinados) if combinados else "No hay logs disponibles."
                    else:
                        if results['documents'] and results['documents'][0]:
                            contexto_crudo = "\n".join(results['documents'][0])
                        else:
                            contexto_crudo = "No hay logs disponibles en la base de datos en este momento."

                    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    prompt_final = f"Contexto tecnico (logs):\n{contexto_crudo}\n\nMomento actual: {ahora}\n\nPregunta: {prompt_usuario}"

                    response = ollama_client.chat(
                        model=modelo,
                        messages=[{'role': 'user', 'content': prompt_final}]
                    )
                    respuesta_ia = response['message']['content']

                    st.markdown(respuesta_ia)

                    with st.expander("Ver contexto crudo enviado a la IA"):
                        st.code(contexto_crudo, language="log")

                except Exception as e:
                    respuesta_ia = f"Error en el procesamiento: {e}"
                    st.error(respuesta_ia)

        st.session_state.messages.append({"role": "assistant", "content": respuesta_ia})
