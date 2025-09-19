# -*- coding: utf-8 -*-
"""
Script unificado: JSON + embeddings + pipeline DICOM (descarga, anonimización, compresión)

Incluye:
- SELECT con JOIN a informes e informes.token (y enlacedicom para DICOM)
- Limpia HTML de 'presentacion'
- Guarda JSON en processed_json_v3/{id_caso}__schema3.json
- (Opcional) Genera embeddings con OpenAI
- Descarga ZIP DICOM (Dropbox/S3), extrae, anonimiza campos DICOM, fija tags OHIF críticos,
  vuelve a comprimir y borra temporales.

Configurable mediante .env y banderas internas.

Autor: Yago + ChatGPT
Versión: 2.0 unificada
"""

import os
import re
import json
import time
import uuid
import shutil
import zipfile
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List

import mysql.connector
import requests

# ---- Intenta cargar pydicom (necesario para la parte DICOM) ----
try:
    import pydicom
except Exception as _e:
    pydicom = None  # Si no está instalado, lo avisamos en runtime

from dotenv import load_dotenv

# (Opcional) OpenAI embeddings
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# =============================
# ENTORNO Y LOGGING
# =============================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
print("DEBUG __file__:", __file__)
print("DEBUG SCRIPT_DIR:", SCRIPT_DIR)

# Carga .env desde la carpeta del script
load_dotenv(dotenv_path=os.path.join(SCRIPT_DIR, ".env"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(SCRIPT_DIR, "process.log"), encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logging.info(f"Script dir: {SCRIPT_DIR}")
logging.info(f"CWD: {os.getcwd()}")
logging.info(f"Python: {os.sys.executable}")

# =============================
# BANDERAS DE FUNCIÓN
# =============================
# Activa/desactiva cada pipeline
GENERAR_JSON = True
GENERAR_EMBEDDING = True          # Si no quieres embeddings: False
PROCESAR_DICOM = True             # Si no quieres tratar DICOM: False

# =============================
# CONFIG (.env + defaults)
# =============================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = None
if GENERAR_EMBEDDING:
    if OpenAI is None:
        raise RuntimeError("La librería openai no está disponible. Instálala con `pip install openai` o desactiva GENERAR_EMBEDDING.")
    if not OPENAI_API_KEY:
        raise RuntimeError("Falta OPENAI_API_KEY en .env (OPENAI_API_KEY=sk-...)")
    client = OpenAI(api_key=OPENAI_API_KEY)

# Filtro de fecha (cadena 'YYYY-MM-DD') o None para modo automático (ayer / finde si lunes)
FECHA_PRUEBA = os.getenv("FECHA_PRUEBA") or "2025-09-03"   # pon None para modo automático

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASS", ""),
    "database": os.getenv("DB_NAME", "test"),
}

# Carpetas de salida
JSON_FOLDER = os.path.join(SCRIPT_DIR, "processed_json_v3")
DOWNLOAD_FOLDER = os.path.join(SCRIPT_DIR, "temp_downloads")
PROCESSED_FOLDER = os.path.join(SCRIPT_DIR, "processed_dicom")

for folder in (JSON_FOLDER, DOWNLOAD_FOLDER, PROCESSED_FOLDER):
    os.makedirs(folder, exist_ok=True)
print("DEBUG JSON_FOLDER:", JSON_FOLDER)
print("DEBUG DOWNLOAD_FOLDER:", DOWNLOAD_FOLDER)
print("DEBUG PROCESSED_FOLDER:", PROCESSED_FOLDER)

# =============================
# UTILIDADES TEXTO
# =============================
def quitar_html(texto: Optional[str]) -> str:
    """Elimina tags HTML y normaliza entidades básicas."""
    t = re.sub(r"<[^>]+>", "", texto or "")
    replacements = {
        "&nbsp;": " ", "&ntilde;": "ñ", "&aacute;": "á", "&eacute;": "é", "&iacute;": "í",
        "&oacute;": "ó", "&uacute;": "ú", "&amp;": "&", "&quot;": '"', "&#39;": "'",
        "&Ntilde;": "Ñ", "&Aacute;": "Á", "&Eacute;": "É", "&Iacute;": "Í",
        "&Oacute;": "Ó", "&Uacute;": "Ú",
    }
    for k, v in replacements.items():
        t = t.replace(k, v)
    return re.sub(r"\r?\n\s*\r?\n", "\n\n", t).strip()

def is_on(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v == 1
    if isinstance(v, str):
        return v.strip() == "1"
    return False

def regiones_texto(record: Dict[str, Any]) -> str:
    partes = []
    if is_on(record.get("craneo")):              partes.append("Cráneo")
    if is_on(record.get("cuello")):              partes.append("Cuello")
    if is_on(record.get("torax")):               partes.append("Tórax")
    if is_on(record.get("abdomen")):             partes.append("Abdomen")
    if is_on(record.get("cervicotoracica")):     partes.append("Columna cérvico-torácica")
    if is_on(record.get("toracolumbosacra")):    partes.append("Columna tóraco-lumbosacra")
    if is_on(record.get("codosyhombros")):       partes.append("Codos y hombros")
    if is_on(record.get("otrasarticulaciones")): partes.append("Otras articulaciones")
    return ", ".join(partes)

def construir_texto_embedding(record: Dict[str, Any]) -> str:
    """Texto rico para el embedding."""
    return (
        f"Tipo de prueba: {record.get('tipo_locale', '')}\n"
        f"Especie: {record.get('especie', '')}\n"
        f"Raza: {record.get('raza', '')}\n"
        f"Género: {record.get('genero', '')}\n"
        f"Peso: {record.get('peso', '')}\n"
        f"Motivo de consulta: {quitar_html(record.get('presentacion'))}\n"
        f"Regiones: {regiones_texto(record)}\n"
        f"Edad: {record.get('edad', '')}"
    ).strip()

def crear_embedding(texto: str, max_retries: int = 3, backoff: float = 2.0) -> List[float]:
    """Crea embedding con reintentos. Si GENERAR_EMBEDDING=False, devuelve []."""
    if not GENERAR_EMBEDDING:
        return []
    for intento in range(1, max_retries + 1):
        try:
            resp = client.embeddings.create(model="text-embedding-3-small", input=texto)
            vec = resp.data[0].embedding
            if not isinstance(vec, list) or not vec:
                raise RuntimeError("Embedding vacío o con formato inesperado.")
            return vec
        except Exception as e:
            logging.warning(f"Error creando embedding (intento {intento}/{max_retries}): {e}")
            if intento == max_retries:
                raise
            time.sleep(backoff ** (intento - 1))

# =============================
# DB: SELECT (UNIFICADO)
# =============================
def get_records() -> List[Dict[str, Any]]:
    """
    SELECT unificado para ambos pipelines:
      - JSON/embedding: necesita presentacion, tipo_locale, especie, etc.
      - DICOM: necesita enlacedicom
    """
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor(dictionary=True)
    today = datetime.now()

    base_select = """
        SELECT
            casostac.id_caso,
            casostac.enlacedicom,
            casostac.craneo,
            casostac.cuello,
            casostac.torax,
            casostac.abdomen,
            casostac.cervicotoracica,
            casostac.toracolumbosacra,
            casostac.codosyhombros,
            casostac.otrasarticulaciones,
            casos.presentacion,
            casos.tipo_locale,
            casos.especie,
            casos.raza,
            casos.edad,
            casos.genero,
            casos.peso,
            informes.token AS token
        FROM casostac
        JOIN casos    ON casostac.id_caso = casos.id_caso
        JOIN informes ON informes.caso_id = casostac.id_caso
    """

    if FECHA_PRUEBA:
        query = base_select + " WHERE DATE(casostac.created_at) = %s"
        params = (FECHA_PRUEBA,)
    else:
        if today.weekday() == 0:  # Lunes → viernes a domingo
            friday = (today - timedelta(days=3)).strftime("%Y-%m-%d")
            sunday = (today - timedelta(days=1)).strftime("%Y-%m-%d")
            query = base_select + " WHERE DATE(casostac.created_at) BETWEEN %s AND %s"
            params = (friday, sunday)
        else:
            yesterday = (today - timedelta(days=1)).strftime("%Y-%m-%d")
            query = base_select + " WHERE DATE(casostac.created_at) = %s"
            params = (yesterday,)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    logging.info(f"Registros obtenidos: {len(rows)}")
    return rows

# =============================
# JSON
# =============================
def construir_salida_json(record: Dict[str, Any], texto: str, embedding: List[float]) -> Dict[str, Any]:
    """Estructura de salida EXACTA del JSON."""
    return {
        "caso": str(record.get("id_caso", "")),
        "texto": quitar_html(record.get("presentacion")),
        "prueba": record.get("tipo_locale", ""),
        "especie": record.get("especie", ""),
        "raza": record.get("raza", ""),
        "edad": record.get("edad", ""),
        "genero": record.get("genero", ""),
        "peso": record.get("peso", ""),
        "pdf": record.get("token", ""),
        "regiones": regiones_texto(record),
        "texto_formateado": texto,
        "embedding": embedding
    }

def guardar_json(case_id: Any, data: Dict[str, Any]) -> str:
    path = os.path.join(JSON_FOLDER, f"{case_id}__schema3.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    logging.info(f"JSON guardado: {path}")
    return os.path.abspath(path)

# =============================
# DICOM: Descarga / Extracción / Anonimización / Compresión
# =============================
def download_file(url: str, destination_folder: str) -> Optional[str]:
    """Descarga un ZIP desde Dropbox/S3 con nombre aleatorio."""
    # Normaliza Dropbox
    if "dropbox.com" in url and "dl=0" in url:
        url = url.replace("dl=0", "dl=1")

    filename = str(uuid.uuid4()) + ".zip"
    filepath = os.path.join(destination_folder, filename)

    try:
        with requests.get(url, stream=True, timeout=60) as response:
            if response.status_code == 200:
                with open(filepath, "wb") as file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file.write(chunk)
                logging.info(f"Archivo descargado: {filepath}")
                return filepath
            else:
                logging.error(f"Error HTTP {response.status_code} al descargar {url}")
                return None
    except Exception as e:
        logging.error(f"Excepción descargando {url}: {e}")
        return None

def extract_zip(zip_path: str, extract_folder: str) -> None:
    """Extrae ZIP y renombra los archivos con UUIDs."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            for member in zip_ref.namelist():
                # Omitir directorios
                if member.endswith("/"):
                    continue
                file_extension = os.path.splitext(member)[-1]
                new_name = str(uuid.uuid4()) + file_extension
                target_path = os.path.join(extract_folder, new_name)
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                with zip_ref.open(member) as source, open(target_path, 'wb') as target:
                    shutil.copyfileobj(source, target)
        logging.info(f"ZIP extraído en {extract_folder}")
    except zipfile.BadZipFile:
        logging.error(f"Archivo ZIP inválido: {zip_path}")

def anonymize_and_fix_dicom(dicom_folder: str) -> None:
    """Anonimiza y repara campos críticos para OHIF."""
    if pydicom is None:
        logging.error("pydicom no está instalado; no se puede anonimizar DICOM. Instala con `pip install pydicom`.")
        return

    DEFAULTS = {
        "BitsAllocated": 16,
        "BitsStored": 12,
        "HighBit": 11,
        "SamplesPerPixel": 1,
        "PhotometricInterpretation": "MONOCHROME2"
    }

    for root, _, files in os.walk(dicom_folder):
        for file in files:
            if not file.lower().endswith(".dcm"):
                continue

            file_path = os.path.join(root, file)
            try:
                ds = pydicom.dcmread(file_path)
                modified = False

                # Anonimización básica
                if "PatientName" in ds:
                    ds.PatientName = "ANON"
                    modified = True
                if "PatientID" in ds:
                    ds.PatientID = "000000"
                    modified = True
                if "InstitutionName" in ds:
                    ds.InstitutionName = "ANONYMIZED"
                    modified = True

                # Eliminar/limpiar campos sensibles comunes
                for tag in [
                    "OtherPatientIDs", "OtherPatientNames", "ReferringPhysicianName",
                    "StudyID", "AccessionNumber"
                ]:
                    if tag in ds:
                        try:
                            del ds[tag]
                        except Exception:
                            setattr(ds, tag, "")
                        modified = True

                # Verificación PixelData
                if "PixelData" not in ds or not getattr(ds, "PixelData", None):
                    logging.warning(f"{file} no tiene PixelData. Se omite reparación estructural.")
                    # Guardar igualmente cambios de anonimización, si hubo
                    if modified:
                        ds.save_as(file_path)
                    continue

                # Añadir campos por defecto si faltan
                for tag, value in DEFAULTS.items():
                    if not hasattr(ds, tag) or getattr(ds, tag) in [None, '']:
                        setattr(ds, tag, value)
                        logging.info(f"Añadido {tag} = {value} en {file}")
                        modified = True

                # Inferir Rows/Columns si faltan (aprox cuadrado)
                if not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
                    try:
                        bits = int(getattr(ds, "BitsAllocated", 16))
                        spp = int(getattr(ds, "SamplesPerPixel", 1))
                        total_pixels = len(ds.PixelData) * 8 // (bits * max(spp, 1))
                        size = max(1, int(total_pixels ** 0.5))
                        if not hasattr(ds, "Rows") or int(getattr(ds, "Rows", 0) or 0) == 0:
                            ds.Rows = size
                            logging.info(f"Inferido Rows = {size} en {file}")
                            modified = True
                        if not hasattr(ds, "Columns") or int(getattr(ds, "Columns", 0) or 0) == 0:
                            ds.Columns = size
                            logging.info(f"Inferido Columns = {size} en {file}")
                            modified = True
                    except Exception as e:
                        logging.error(f"No se pudieron inferir Rows/Columns en {file}: {e}")

                if modified:
                    ds.save_as(file_path)
                    logging.info(f"Guardado: {file_path}")

            except Exception as e:
                logging.error(f"Error procesando {file_path}: {e}")

def compress_dicom_folder(folder_path: str) -> str:
    """Comprime los archivos en un ZIP y borra la carpeta original. Devuelve ruta del ZIP."""
    zip_filename = f"{folder_path}.zip"
    with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                zipf.write(file_path, os.path.relpath(file_path, folder_path))
    shutil.rmtree(folder_path)
    logging.info(f"Carpeta comprimida y eliminada: {zip_filename}")
    return zip_filename

def enlacedicom_valido(url: Optional[str]) -> bool:
    if not url:
        return False
    return (
        url.startswith("https://www.dropbox") or
        "dropbox.com" in url or
        url.startswith("https://vetoclock-dicom-files.s3.amazonaws.com/")
    )

# =============================
# PIPELINE UNIFICADO POR CASO
# =============================
def procesar_caso(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Procesa un caso:
      - JSON/embedding si GENERAR_JSON
      - DICOM (download/extract/anon/zip) si PROCESAR_DICOM y enlacedicom válido
    Devuelve un dict con resultados parciales y flags de éxito.
    """
    case_id = record.get("id_caso")
    res = {
        "id_caso": case_id,
        "json_ok": False,
        "json_path": None,
        "dicom_ok": False,
        "dicom_zip": None,
        "dicom_source": None,
        "errors": []
    }

    # ---- Parte JSON/Embedding ----
    if GENERAR_JSON:
        try:
            texto = construir_texto_embedding(record)
            embedding = crear_embedding(texto)
            data_final = construir_salida_json(record, texto, embedding)
            out_path = guardar_json(case_id, data_final)
            res["json_ok"] = True
            res["json_path"] = out_path
        except Exception as e:
            logging.error(f"[JSON] Error en caso {case_id}: {e}")
            res["errors"].append(f"JSON: {e}")

    # ---- Parte DICOM ----
    if PROCESAR_DICOM:
        url = record.get("enlacedicom")
        if not enlacedicom_valido(url):
            logging.warning(f"[DICOM] Caso {case_id}: enlacedicom no válido o ausente ({url})")
        else:
            source = "Dropbox" if "dropbox.com" in url else ("S3" if "s3.amazonaws.com" in url else "Desconocida")
            res["dicom_source"] = source
            logging.info(f"[DICOM] Caso {case_id} - Fuente: {source}")

            zip_path = download_file(url, DOWNLOAD_FOLDER)
            if zip_path:
                extract_folder = os.path.join(PROCESSED_FOLDER, str(case_id))
                os.makedirs(extract_folder, exist_ok=True)
                try:
                    extract_zip(zip_path, extract_folder)
                    anonymize_and_fix_dicom(extract_folder)
                    zip_result = compress_dicom_folder(extract_folder)
                    res["dicom_ok"] = True
                    res["dicom_zip"] = zip_result
                except Exception as e:
                    logging.error(f"[DICOM] Error procesando ZIP del caso {case_id}: {e}")
                    res["errors"].append(f"DICOM: {e}")
                finally:
                    try:
                        os.remove(zip_path)
                        logging.info(f"[DICOM] ZIP temporal eliminado: {zip_path}")
                    except Exception:
                        pass

    return res

# =============================
# EJECUCIÓN GLOBAL
# =============================
def process_records():
    records = get_records()
    total = len(records)
    json_ok = dicom_ok = 0
    ignorados = 0

    for record in records:
        case_id = record.get("id_caso")
        logging.info(f"=== Procesando caso {case_id} ===")
        res = procesar_caso(record)

        if res["json_ok"]:
            json_ok += 1
        if res["dicom_ok"]:
            dicom_ok += 1
        if (GENERAR_JSON and not res["json_ok"]) and (PROCESAR_DICOM and not res["dicom_ok"]):
            ignorados += 1

        # Resumen por caso
        logging.info(f"[Caso {case_id}] JSON_OK={res['json_ok']}  DICOM_OK={res['dicom_ok']}")
        if res["json_path"]:
            logging.info(f"[Caso {case_id}] JSON -> {res['json_path']}")
        if res["dicom_zip"]:
            logging.info(f"[Caso {case_id}] DICOM_ZIP -> {res['dicom_zip']}")
        if res["errors"]:
            for err in res["errors"]:
                logging.error(f"[Caso {case_id}] {err}")

    # Resumen final
    logging.info("\n===== RESUMEN =====")
    logging.info(f"Casos totales: {total}")
    if GENERAR_JSON:
        logging.info(f"JSON generados OK: {json_ok}")
    if PROCESAR_DICOM:
        logging.info(f"DICOM procesados OK: {dicom_ok}")
    logging.info(f"Casos sin éxito en ninguna parte: {ignorados}")

if __name__ == "__main__":
    # Validación rápida del modelo si usas embeddings
    if GENERAR_EMBEDDING:
        try:
            _ = client.embeddings.create(model="text-embedding-3-small", input="ping")
            logging.info("Modelo de embeddings OK")
        except Exception as e:
            logging.error(f"No se pudo validar el modelo de embeddings: {e}")
            raise
    process_records()
