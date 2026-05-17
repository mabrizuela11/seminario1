# ============================================================
# API de ingesta de logs: FastAPI + Uvicorn
# Rol en el pipeline: Vector  ->  FastAPI  ->  ChromaDB
# Recibe logs clasificados por Vector y los guarda en ChromaDB
# para que la IA (Ollama + Streamlit) pueda consultarlos.
# ============================================================

# --- Importaciones ---
from fastapi import FastAPI, Request       # Framework web para crear la API
from typing import List                     # Tipado para los datos de entrada
import chromadb                             # Cliente para conectarse a ChromaDB
from chromadb.utils import embedding_functions  # Para generar embeddings con Ollama
from datetime import datetime               # Manejo de fechas y horas
import pytz                                 # Zona horaria de Argentina
import hashlib                              # Para generar IDs únicos por hash
from dateutil import parser                 # Para parsear fechas en distintos formatos

# --- Inicialización de FastAPI ---
app = FastAPI()  # Crea la aplicación FastAPI. Uvicorn ejecutará esta app.
ZONA_HORARIA = pytz.timezone("America/Argentina/La_Rioja")  # Zona horaria local

# --- Conexión a ChromaDB ---
# Se conecta a la base de datos vectorial que corre en el VPS.
client = chromadb.HttpClient(host="chromadb.mabubuntu.space", port=443, ssl=True)

# Define la función de embedding usando Ollama (modelo nomic-embed-text).
# Convierte cada texto en un vector numérico que ChromaDB usa para búsquedas semánticas.
ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text",
)

# Obtiene o crea la colección "diagnostico_caos" donde se almacenan todos los logs.
collection = client.get_or_create_collection(name="diagnostico_caos", embedding_function=ollama_ef)


# ============================================================
# Endpoint principal: POST /ingest
# Recibe logs desde Vector en formato JSON.
# ============================================================
@app.post("/ingest")
async def ingest_log(request: Request):
    """
    Recibe un log o una lista de logs desde Vector.
    Por cada uno: extrae datos, genera un ID único, y lo guarda en ChromaDB.
    """
    try:
        # --- Obtener los datos enviados por Vector ---
        # Vector envía un JSON. Puede ser un solo objeto o una lista.
        data = await request.json()          # await = no bloquea el servidor
        items = data if isinstance(data, list) else [data]  # Normaliza a lista
        
        # --- Procesar cada log ---
        for item in items:
            # --- 1. Extraer los campos básicos del log ---
            # Vector envía: message, container, level, timestamp
            # Si falta algún campo, se usa un valor por defecto para no romper el pipeline.
            msg = item.get("message") or item.get("msg") or "Sin mensaje"
            container = item.get("container") or item.get("container_name") or "vps-sistema"
            level = item.get("level") or "INFO"   # ERROR, WARN o INFO
            
            # --- 2. Procesar la fecha y hora ---
            # Vector puede enviar la hora en varios formatos. Intentamos todos.
            ts_raw = item.get("timestamp") or item.get("@timestamp") or item.get("time")
            try:
                if not ts_raw:
                    # Si no hay timestamp, usamos la hora actual
                    dt_obj = datetime.now(pytz.utc)
                elif isinstance(ts_raw, (int, float)):
                    # Si es número, es un timestamp UNIX (segundos desde 1970)
                    dt_obj = datetime.fromtimestamp(float(ts_raw), pytz.utc)
                else:
                    # Si es string, intentamos parsearlo como ISO 8601
                    dt_obj = parser.isoparse(str(ts_raw))
                
                # Convertimos a la hora local de Argentina y formateamos legible
                fecha_hora_legible = dt_obj.astimezone(ZONA_HORARIA).strftime('%Y-%m-%d %H:%M:%S')
            except Exception:
                # Si falla el parseo, usamos la hora actual
                dt_obj = datetime.now(pytz.utc)
                fecha_hora_legible = dt_obj.astimezone(ZONA_HORARIA).strftime('%Y-%m-%d %H:%M:%S')

            # --- 3. Generar un ID único para este log ---
            # Combinamos contenedor + fecha + mensaje y lo convertimos en hash MD5.
            # Si el mismo log llega dos veces, el hash es idéntico → ChromaDB lo detecta como duplicado y lo ignora.
            texto_base = f"{container}{fecha_hora_legible}{msg}"
            content_hash = hashlib.md5(texto_base.encode('utf-8')).hexdigest()
            log_id = f"{container}_{content_hash}"
            
            # --- 4. Guardar en ChromaDB ---
            # Documents: el texto completo del log (lo que buscará la IA)
            # Metadatas: datos adicionales para filtrar (nivel, contenedor, fecha)
            # ChromaDB genera automáticamente el embedding usando el modelo de Ollama.
            collection.add(
                ids=[log_id],                                          # ID único
                documents=[f"[{fecha_hora_legible}] {msg}"],           # Texto del log
                metadatas=[{
                    "fecha_completa": fecha_hora_legible,              # Fecha legible
                    "container": container,                            # Nombre del contenedor
                    "level": level,                                    # ERROR / WARN / INFO
                    "timestamp": dt_obj.timestamp()                    # Timestamp UNIX para ordenar
                }]
            )
            print(f"OK Guardado en Chroma: [{fecha_hora_legible}] {container}: {msg}")

        # --- Responder a Vector ---
        return {"status": "ok"}
    
    except Exception as e:
        # Si algo falla, lo registramos pero no detenemos el servidor.
        print(f"Error en la ingesta: {e}")
        return {"status": "error"}
