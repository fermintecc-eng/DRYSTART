"""Automated Dry Start v0.15: Windows/Linux controller with a ROS 2 observation API.
Run: python drive_start.py
Read README.md before migrating private images and logs.
"""

import base64
import csv
import hashlib
import io
import json
import sys
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import urllib.request
import webbrowser
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, session
from werkzeug.serving import make_server
from ads.integration import IntegrationState

try:
    import pyrealsense2 as rs
except (ImportError, OSError):
    rs = None

# ── Ajustes para pruebas en el habitáculo ──────────────────────────────────
INTERVALO_VIAJE = 5.0           # entre comienzos de verificaciones exitosas; entrega: 120.0
INTERVALOS_MUESTRA = (5, 10, 30, 60, 90, 120)
ESPERA_REINTENTO = 10.0         # desde el aviso hasta el comienzo del siguiente intento
FALLAS_PARA_REVOCAR = 3         # fallas consecutivas; un éxito vuelve el contador a cero
UMBRAL_FIABILIDAD_VIAJE = 25.0  # por debajo de este porcentaje se cierra el programa
AVISO_ANTES_DE_CERRAR_S = 4.0   # tiempo para que el navegador reciba el motivo del cierre
TIEMPO_ESTABLE_VIAJE = 0.5     # evidencia continua que requiere una verificación en viaje
TIEMPO_LIMITE_VIAJE = 2.6       # ventana máxima de un intento en viaje
TIEMPO_ESTABLE = 1.25           # evidencia para la entrada inicial y la reautorización
TIEMPO_LIMITE = 8.0             # ventana máxima para el ingreso y las pruebas manuales

CAMARAS_AUTO = ("l515", "webcam:0", "webcam:1", "webcam:2", "webcam:3")
USAR_INFRARROJO = True
FPS_VISTA = 25.0                # la L515 puede entregar hasta 30 cuadros/s con estos perfiles
ANCHO_VISTA = 960               # máximo ancho del video en el navegador; no modifica la detección
CALIDAD_JPEG_VISTA = 73
FPS_ANALISIS = 10.0             # frecuencia máxima de análisis biométrico, independiente del video
DIST_MIN_M = 0.25              # mínimo nominal de profundidad de la L515
DIST_MAX_M = 2.50              # límite del prototipo; sujeto a calidad RGB/IR y profundidad
ZONA_CONDUCTOR = (0.20, 0.14, 0.80, 0.87)  # x0, y0, x1, y1 en fracciones de la imagen
LUZ_MIN = 38                   # mediana del brillo dentro del rostro RGB
ANCHO_MIN_COLOR = 54            # píxeles en la imagen original
ANCHO_MIN_IR = 34
VALIDOS_MIN = 0.55              # cobertura mínima de profundidad en el interior del rostro
RELIEVE_MIN_MM = 11.0
RELIEVE_MAX_MM = 80.0           # descarta saltos de profundidad por mezcla con el fondo
NARIZ_MIN_MM = 3.5              # nariz adelantada respecto a los ojos, tras corregir la inclinación
UMBRAL = 0.47                   # similitud coseno, color
UMBRAL_IR = 0.48                # similitud coseno, IR; calibrar con la L515
MARGEN = 0.065                  # separación mínima entre las dos identidades mejor puntuadas
MUESTRAS_MINIMAS = 3
EDAD_MAX_CUADRO = 0.85         # segundos de vigencia de una captura

POSES = ("frente", "izquierda", "derecha", "arriba", "abajo", "otra_distancia")
FOTOS_POR_POSE = 3
POSES_MINIMAS = 3               # deben estar completas e incluir la postura inicial
GIRO_REGISTRO = 0.10            # cambio relativo a la pose inicial (distancia entre ojos)
INCLINACION_REGISTRO = 0.055
CAMBIO_DISTANCIA_REGISTRO_M = 0.10
CAMBIO_TAMANO_REGISTRO_RGB = 0.15
GIRO_INICIAL_MAX = 0.35         # admite una vista oblicua con ambos ojos visibles
MAPA_PROFUNDIDAD = cv2.COLORMAP_TURBO
TIEMPO_REGISTRO = 75.0
VENTANA_FOTO_MANUAL_S = 2.5     # ventana para tomar la ráfaga manual
SIM_REGISTRO = 0.31            # asociación al mismo rostro durante cambios de pose
PUERTO = 8000

ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get("ADS_MODEL_DIR", ROOT / "models")).resolve()
DATA = Path(os.environ.get("ADS_DATA_DIR", ROOT / "data" / "private")).resolve()
BASE.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
INTEGRATION = IntegrationState(ROOT / "runtime")
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class DatosCamara:
    registros: Path
    historial: Path
    pruebas: Path
    viajes: Path
    demo_rgb: bool = False


DATOS_L515 = DatosCamara(DATA / "registrados", DATA / "historial.csv",
                        DATA / "pruebas.csv", DATA / "viajes.csv")
DATOS_RGB = DatosCamara(DATA / "registrados_rgb_demo", DATA / "historial_rgb_demo.csv",
                       DATA / "pruebas_rgb_demo.csv", DATA / "viajes_rgb_demo.csv", demo_rgb=True)


def datos_de_camara(estado):
    return DATOS_RGB if estado["demo_rgb"] else DATOS_L515


ESCENARIOS = ("Base (buena luz, de frente)", "Poca luz", "Oscuridad", "Contraluz",
              "Lentes", "Gorra", "Cubrebocas", "Ángulo o distancia",
              "Obstrucción facial parcial", "Obstrucción facial >70 % (estimada)")
TIPOS = {"registrado": "Conductor registrado", "desconocido": "Persona no registrada",
         "foto": "Fotografía", "video": "Video en pantalla"}
YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
MODELOS = {
    YUNET: ("face_detection_yunet", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    SFACE: ("face_recognition_sface", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}
URL_MODELOS = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
LOG = logging.getLogger("ads")


def sha256(ruta):
    resumen = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            resumen.update(bloque)
    return resumen.hexdigest()


def descargar_modelos():
    for nombre, (carpeta_modelo, esperado) in MODELOS.items():
        ruta = BASE / nombre
        if ruta.is_file() and sha256(ruta) == esperado:
            continue
        print(f"Descargando {nombre}…", flush=True)
        url = f"{URL_MODELOS}/{carpeta_modelo}/{nombre}"
        with tempfile.NamedTemporaryFile(dir=BASE, suffix=".onnx.part", delete=False) as archivo:
            parcial = Path(archivo.name)
        try:
            with urllib.request.urlopen(url, timeout=20) as origen, parcial.open("wb") as destino:
                shutil.copyfileobj(origen, destino)
            if sha256(parcial) != esperado:
                raise ValueError(f"El archivo {nombre} no coincide con el modelo esperado")
            parcial.replace(ruta)
        finally:
            parcial.unlink(missing_ok=True)


def crear_detector():
    return cv2.FaceDetectorYN.create(str(BASE / YUNET), "", (320, 320), 0.78, 0.30, 500)


def crear_reconocedor():
    return cv2.FaceRecognizerSF.create(str(BASE / SFACE), "")


def detectar_rostros(detector, imagen):
    alto, ancho = imagen.shape[:2]
    ancho_deteccion = min(960, max(832, ancho))
    if ancho != ancho_deteccion:
        entrada = cv2.resize(imagen, (ancho_deteccion, round(alto * ancho_deteccion / ancho)))
    else:
        entrada = imagen
    h, w = entrada.shape[:2]
    detector.setInputSize((w, h))
    _, caras = detector.detect(entrada)
    if caras is None:
        return []
    caras[:, :14:2] *= ancho / w
    caras[:, 1:14:2] *= alto / h
    return caras


def vector(reconocedor, alineado):
    v = reconocedor.feature(alineado).ravel().copy()
    norma = float(np.linalg.norm(v))
    return v / norma if np.isfinite(norma) and norma > 0.0 else None


def centro_rostro(rostro, forma):
    x, y, w, h = rostro[:4]
    return (x + w / 2) / forma[1], (y + h / 2) / forma[0]


def en_zona(centro):
    x, y = centro
    x0, y0, x1, y1 = ZONA_CONDUCTOR
    return x0 <= x <= x1 and y0 <= y <= y1


def medir_relieve(prof, rostro):
    """Ajusta profundidad inversa de un plano y contrasta ojos y nariz."""
    medicion = {"distancia_m": None, "relieve_mm": None, "nariz_mm": None}
    if prof is None:
        return medicion
    x, y, w, h = rostro[:4]
    alto, ancho = prof.shape
    x0, x1 = max(0, int(x + w * 0.19)), min(ancho, int(x + w * 0.81))
    y0, y1 = max(0, int(y + h * 0.17)), min(alto, int(y + h * 0.79))
    if min(x1 - x0, y1 - y0) < 12:
        return medicion

    paso = 2 if min(w, h) >= 62 else 1
    zona = prof[y0:y1:paso, x0:x1:paso]
    validos = np.isfinite(zona) & (zona > 0.10)
    if validos.mean() < VALIDOS_MIN:
        return medicion
    z = zona[validos]
    distancia = float(np.median(z))
    medicion["distancia_m"] = distancia
    if not DIST_MIN_M <= distancia <= DIST_MAX_M:
        return medicion

    # Se excluyen píxeles que mezclan cara, huecos de alineación y fondo.
    cerca = np.abs(z - distancia) <= 0.10
    if cerca.mean() < 0.84:
        return medicion
    ys, xs = np.nonzero(validos)
    z = z[cerca]
    a = np.column_stack((xs[cerca], ys[cerca], np.ones_like(xs[cerca]))).astype(np.float32)
    inversa = 1.0 / z
    coef = np.linalg.lstsq(a, inversa, rcond=None)[0]
    error = z - 1.0 / (a @ coef)
    centrales = np.abs(error - np.median(error)) <= max(0.008, 2.6 * np.median(np.abs(error - np.median(error))))
    if centrales.mean() > 0.65:
        coef = np.linalg.lstsq(a[centrales], inversa[centrales], rcond=None)[0]
        error = z - 1.0 / (a @ coef)
    medicion["relieve_mm"] = float(np.ptp(np.percentile(error, [8, 92])) * 1000)

    residuos = []
    radio = max(2, round(min(w, h) * 0.045))
    for u, v in rostro[4:10].reshape(3, 2):
        cx, cy = round(float(u)), round(float(v))
        recorte = prof[max(0, cy-radio):min(alto, cy+radio+1),
                       max(0, cx-radio):min(ancho, cx+radio+1)]
        if not recorte.size:
            return medicion
        cerca = np.abs(recorte - distancia) <= 0.10
        if cerca.mean() < 0.50:
            return medicion
        plano = 1.0 / np.dot(coef, [(u - x0) / paso, (v - y0) / paso, 1.0])
        residuos.append(float(np.median(recorte[cerca]) - plano))
    medicion["nariz_mm"] = ((residuos[0] + residuos[1]) / 2 - residuos[2]) * 1000
    return medicion


def evaluar_vida(medicion):
    if not medicion or medicion["distancia_m"] is None:
        return "sin_profundidad"
    if not DIST_MIN_M <= medicion["distancia_m"] <= DIST_MAX_M:
        return "fuera_de_rango"
    relieve, nariz = medicion["relieve_mm"], medicion["nariz_mm"]
    if relieve is not None and relieve < RELIEVE_MIN_MM:
        return "suplantacion"
    if relieve is None or nariz is None or relieve > RELIEVE_MAX_MM:
        return "profundidad_inestable"
    return "-" if nariz >= NARIZ_MIN_MM else "suplantacion"


class FuenteL515:
    nombre = "RealSense L515"
    profundidad = True
    demo_rgb = False

    def __init__(self):
        if rs is None:
            raise RuntimeError("L515: usa el entorno Python 3.9 x64 de requirements/l515-legacy.txt. Consulta requirements/l515-legacy.txt.")
        self.contexto = rs.context()
        dispositivo = next((d for d in self.contexto.query_devices()
                            if "L515" in d.get_info(rs.camera_info.name).upper()), None)
        if dispositivo is None:
            raise RuntimeError("Conecta la RealSense L515 por USB 3 y cierra RealSense Viewer.")
        serie = dispositivo.get_info(rs.camera_info.serial_number)
        self.pipe = rs.pipeline(self.contexto)
        ultimo_error = None
        for con_ir in ([True, False] if USAR_INFRARROJO else [False]):
            for cw, ch, dw, dh in ((1280, 720, 640, 480), (960, 540, 640, 480),
                                   (1280, 720, 1024, 768), (640, 480, 640, 480),
                                   (0, 0, 0, 0)):
                cfg = rs.config()
                cfg.enable_device(serie)
                cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, 30)
                cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, 30)
                if con_ir:
                    cfg.enable_stream(rs.stream.infrared, dw, dh, rs.format.y8, 30)
                try:
                    perfil = self.pipe.start(cfg)
                except RuntimeError as error:
                    ultimo_error = error
                    continue
                self.infrarrojo = con_ir
                try:
                    self.escala = perfil.get_device().first_depth_sensor().get_depth_scale()
                    self.alinear = rs.align(rs.stream.color)
                except Exception:
                    self.cerrar()
                    raise
                print(f"Cámara L515 lista | infrarrojo {'activo' if con_ir else 'no disponible'}", flush=True)
                return
        raise RuntimeError("La L515 está conectada pero no abrió sus flujos. Revisa USB 3 y Viewer.") from ultimo_error

    def leer(self):
        frames = self.pipe.wait_for_frames(850)
        color, profundidad = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not profundidad:
            return None
        ir_frame = frames.get_infrared_frame() if self.infrarrojo else None
        rgb = cv2.flip(np.asanyarray(color.get_data()), 1)
        prof = cv2.flip(np.asanyarray(profundidad.get_data()), 1)
        ir = cv2.flip(np.asanyarray(ir_frame.get_data()), 1) if ir_frame else None
        if ir is not None and ir.shape != prof.shape:
            ir = None
        return {"color": rgb, "prof": prof, "ir": ir, "escala": self.escala,
                "ids": {"color": color.get_frame_number(),
                        "ir": ir_frame.get_frame_number() if ir is not None else None}}, frames

    def profundidad_alineada(self, frames):
        d = self.alinear.process(frames).get_depth_frame()
        return cv2.flip(np.asanyarray(d.get_data()), 1).astype(np.float32) * self.escala if d else None

    def cerrar(self):
        try:
            self.pipe.stop()
        except RuntimeError:
            pass


class FuenteWebcam:
    profundidad = False
    infrarrojo = False
    demo_rgb = True

    def __init__(self, indice):
        self.n = 0
        if os.name == "nt":
            interfaces = ((cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "Media Foundation"))
        else:
            interfaces = ((cv2.CAP_V4L2, "V4L2"), (cv2.CAP_ANY, "Automatico"))
        for backend, etiqueta in interfaces:
            self.cap = cv2.VideoCapture()
            try:
                if self.cap.open(indice, backend):
                    for _ in range(3):
                        self.primer_cuadro = self._leer_cuadro()
                        if self.primer_cuadro is not None:
                            self.nombre = f"Webcam RGB {indice}"
                            self.controlador = etiqueta
                            return
            except cv2.error:
                LOG.debug("No abrió la webcam %s con %s", indice, etiqueta, exc_info=True)
            self.cerrar()
        raise RuntimeError(f"No hay video en el índice {indice}. Prueba otro índice y cierra las apps que usan la cámara.")

    def _leer_cuadro(self):
        ok, cuadro = self.cap.read()
        if not ok or cuadro is None or not cuadro.size or cuadro.ndim not in (2, 3):
            return None
        if cuadro.ndim == 2 or cuadro.shape[2] == 1:
            return cv2.cvtColor(cuadro, cv2.COLOR_GRAY2BGR)
        if cuadro.shape[2] == 4:
            return cv2.cvtColor(cuadro, cv2.COLOR_BGRA2BGR)
        return cuadro if cuadro.shape[2] == 3 else None

    def leer(self):
        cuadro = self.primer_cuadro
        self.primer_cuadro = None
        if cuadro is None:
            cuadro = self._leer_cuadro()
        if cuadro is None:
            return None
        self.n += 1
        return {"color": cv2.flip(cuadro, 1), "prof": None, "ir": None, "escala": 1.0,
                "ids": {"color": self.n, "ir": None}}, None

    def profundidad_alineada(self, frames):
        return None

    def cerrar(self):
        self.cap.release()


def abrir_fuente(seleccion):
    return FuenteL515() if seleccion == "l515" else FuenteWebcam(int(seleccion.split(":")[1]))


class Camara:
    """Mantiene la vista en vivo independiente del análisis facial."""

    def __init__(self):
        self.cond = threading.Condition()
        self.modelos_listos = threading.Event()
        self.detener = threading.Event()
        self.fuente = None
        self.seleccion = "auto"
        self.seleccion_activa = None
        self.generacion = 0
        self.flujo = 0
        self.crudo = None
        self.frames = None
        self.cuadro = None
        self.n = 0
        self.aviso = "Conectando cámara"
        self.aviso_analisis = "Preparando modelos de reconocimiento"
        self.suscripciones = {}
        self.analisis_activos = 0
        self.jpg = {}
        self.hilos = [
            threading.Thread(target=self._capturar, name="captura-camara", daemon=True),
            threading.Thread(target=self._analizar, name="analisis-facial", daemon=True),
            threading.Thread(target=self._codificar_vistas, name="vista-en-vivo", daemon=True),
        ]
        for hilo in self.hilos:
            hilo.start()

    def _limpiar_cuadros(self):
        self.fuente = self.crudo = self.frames = self.cuadro = None
        self.jpg.clear()

    def seleccionar(self, seleccion):
        with self.cond:
            self.seleccion = seleccion
            self.seleccion_activa = None
            self.generacion += 1
            self._limpiar_cuadros()
            self.aviso = "Conectando cámara…"
            self.cond.notify_all()

    def _cambio_pendiente(self, generacion):
        return self.detener.is_set() or self.generacion != generacion

    def _capturar(self):
        generacion = -1
        while not self.detener.is_set():
            with self.cond:
                seleccion = self.seleccion
                if generacion != self.generacion:
                    generacion = self.generacion
                    candidatas = CAMARAS_AUTO if seleccion == "auto" else (seleccion,)
            fuente = None
            try:
                for candidata in candidatas:
                    if self._cambio_pendiente(generacion):
                        break
                    try:
                        fuente = abrir_fuente(candidata)
                    except (RuntimeError, OSError, cv2.error):
                        if seleccion != "auto" or len(candidatas) == 1:
                            raise
                    else:
                        # Tras elegir una cámara, los reintentos conservan esa fuente.
                        candidatas = (candidata,)
                        break
                with self.cond:
                    if self._cambio_pendiente(generacion):
                        continue
                    if fuente is None:
                        raise RuntimeError("Sin cámara disponible. Conéctala y usa el selector Cámara.")
                    self.seleccion_activa = candidata
                    self.flujo += 1
                    self.fuente, self.aviso = fuente, ""
                self._leer_fuente(fuente, generacion)
            except Exception as error:
                aviso = str(error) if fuente is None else "La cámara dejó de responder. Reintentando conexión."
                with self.cond:
                    if not self._cambio_pendiente(generacion):
                        self.aviso = aviso
                        LOG.warning("%s (%s)", aviso, error)
            finally:
                with self.cond:
                    if self.fuente is fuente:
                        self._limpiar_cuadros()
                        self.cond.notify_all()
                if fuente is not None:
                    fuente.cerrar()
            with self.cond:
                self.cond.wait_for(lambda: self._cambio_pendiente(generacion), timeout=4.0)

    def _leer_fuente(self, fuente, generacion):
        fallos = 0
        while not self._cambio_pendiente(generacion):
            try:
                captura = fuente.leer()
            except (RuntimeError, cv2.error):
                captura = None
            if captura is None:
                fallos += 1
                if fallos >= 4:
                    raise RuntimeError("Flujo de cámara interrumpido")
                self.detener.wait(0.06)
                continue
            fallos = 0
            crudo, frames = captura
            with self.cond:
                if self._cambio_pendiente(generacion):
                    return
                self.n += 1
                crudo.update(n=self.n, t=time.monotonic())
                self.crudo, self.frames = crudo, frames
                self.cond.notify_all()
            # Solo queda pendiente el último conjunto del SDK.
            del captura, frames

    def _analizar(self):
        while not self.detener.is_set():
            try:
                descargar_modelos()
                detector, reconocedor = crear_detector(), crear_reconocedor()
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            except Exception as error:
                LOG.warning("No se pudieron cargar los modelos: %s", error)
                with self.cond:
                    self.aviso_analisis = "No se pudieron cargar los modelos. Revisa la conexión y la carpeta."
                self.detener.wait(4.0)
            else:
                with self.cond:
                    self.aviso_analisis = ""
                    self.modelos_listos.set()
                break

        ultimo = -1
        while not self.detener.is_set():
            with self.cond:
                nuevo = self.cond.wait_for(lambda: self.detener.is_set() or (
                    (self.analisis_activos or self.suscripciones.get("auto"))
                    and self.crudo and self.crudo["n"] > ultimo), timeout=0.4)
                if not nuevo or self.detener.is_set():
                    continue
                crudo, frames, fuente = self.crudo, self.frames, self.fuente
                self.frames = None
                ultimo = crudo["n"]
            inicio = time.monotonic()
            try:
                prof = fuente.profundidad_alineada(frames)
            except (RuntimeError, cv2.error):
                prof = None
            finally:
                # El detector no conserva frames del SDK mientras trabaja.
                del frames

            try:
                rgb, ir, ids = crudo["color"], crudo["ir"], crudo["ids"]
                c = self._observar(detector, reconocedor, rgb, prof, "color", ids["color"],
                                   demo_rgb=fuente.demo_rgb)
                opciones = {"color": c}
                if ir is not None:
                    realzado = cv2.cvtColor(clahe.apply(ir), cv2.COLOR_GRAY2BGR)
                    prof_ir = crudo["prof"].astype(np.float32) * crudo["escala"]
                    opciones["ir"] = self._observar(detector, reconocedor, realzado, prof_ir, "ir", ids["ir"], ir)
                i = opciones.get("ir")
                principal = c
                if i and c["causa"] != "-" and (i["causa"] == "-" or c["rostro"] is None
                                                or c["causa"] in ("poca_luz", "baja_calidad")):
                    principal = i
                bloqueo = ("varios_rostros" if any(o["causa"] == "varios_rostros"
                                                    for o in opciones.values()) else None)
            except (ValueError, cv2.error):
                LOG.exception("No se pudo analizar un cuadro")
                self.detener.wait(0.20)
                continue
            with self.cond:
                if not self.detener.is_set() and self.fuente is fuente:
                    self.cuadro = {"n": ultimo, "t": crudo["t"], "fuente": fuente, "principal": principal,
                                   "opciones": opciones, "bloqueo": bloqueo}
                    self.cond.notify_all()
            self.detener.wait(max(0.0, 1.0 / FPS_ANALISIS - (time.monotonic() - inicio)))

    def suscribir(self, tipo, cambio):
        with self.cond:
            total = self.suscripciones.get(tipo, 0) + cambio
            if total > 0:
                self.suscripciones[tipo] = total
            else:
                self.suscripciones.pop(tipo, None)
                self.jpg.pop(tipo, None)
            self.cond.notify_all()

    @contextmanager
    def solicitar_analisis(self):
        with self.cond:
            self.analisis_activos += 1
            self.cond.notify_all()
        try:
            yield
        finally:
            with self.cond:
                self.analisis_activos -= 1

    def vista_jpeg(self, tipo, anterior):
        def disponible():
            cuadro = self.jpg.get(tipo)
            return cuadro and cuadro[0] > anterior and time.monotonic() - cuadro[1] <= EDAD_MAX_CUADRO

        with self.cond:
            self.cond.wait_for(lambda: self.detener.is_set() or disponible(), timeout=0.20)
            return self.jpg[tipo] if not self.detener.is_set() and disponible() else None

    def _codificar_vistas(self):
        ultimo = -1
        while not self.detener.is_set():
            with self.cond:
                listo = self.cond.wait_for(lambda: self.detener.is_set() or
                                           (self.suscripciones and self.crudo and self.crudo["n"] > ultimo),
                                           timeout=0.4)
                if not listo or self.detener.is_set():
                    continue
                crudo, analisis, fuente = self.crudo, self.vigente(), self.fuente
                tipos = tuple(self.suscripciones)
                ultimo = crudo["n"]
            inicio = time.monotonic()
            if analisis and not 0 <= crudo["t"] - analisis["t"] < 0.45:
                analisis = None
            modo_auto = analisis["principal"]["modo"] if analisis else "color"
            codificadas = {}
            for tipo in tipos:
                modo = modo_auto if tipo == "auto" else tipo
                if modo not in codificadas:
                    observacion = analisis["opciones"].get("ir" if modo == "prof" else modo) if analisis else None
                    try:
                        codificadas[modo] = preparar_jpeg(crudo, modo, observacion)
                    except cv2.error:
                        LOG.exception("No se pudo codificar la vista %s", modo)
                        codificadas[modo] = None
            with self.cond:
                if self.fuente is fuente and self.crudo and not self.detener.is_set():
                    for tipo in tipos:
                        jpeg = codificadas[modo_auto if tipo == "auto" else tipo]
                        if jpeg and tipo in self.suscripciones:
                            self.jpg[tipo] = (ultimo, crudo["t"], jpeg)
                    self.cond.notify_all()
            self.detener.wait(max(0.0, 1.0 / FPS_VISTA - (time.monotonic() - inicio)))

    @staticmethod
    def _observar(detector, reconocedor, imagen, prof, modo, id_sensor, gris_ir=None, *, demo_rgb=False):
        dato = {"imagen": imagen, "prof": prof, "modo": modo, "id": id_sensor,
                "rostro": None, "centro": None, "causa": "sin_rostro", "metr": None,
                "alineado": None, "vector": None, "luz": None}
        rostros = detectar_rostros(detector, imagen)
        elegibles = [r for r in rostros if en_zona(centro_rostro(r, imagen.shape))]
        if len(elegibles) > 1:
            dato["causa"] = "varios_rostros"
            return dato
        if not elegibles:
            dato["causa"] = "fuera_de_zona" if len(rostros) else "sin_rostro"
            return dato

        rostro = elegibles[0]
        dato.update(rostro=rostro, centro=centro_rostro(rostro, imagen.shape))
        x, y, w, h = rostro[:4]
        alto, ancho = imagen.shape[:2]
        margen = 0.06 * min(w, h)
        puntos = rostro[4:14].reshape(5, 2)
        if (x < -margen or y < -margen or x+w > ancho+margen or y+h > alto+margen
                or not np.all((puntos >= 2) & (puntos <= np.array([ancho-2, alto-2])))):
            dato["causa"] = "rostro_recortado"
            return dato
        if not demo_rgb:
            dato["metr"] = medir_relieve(prof, rostro)
        vida = "-" if demo_rgb else evaluar_vida(dato["metr"])
        entre_ojos = float(np.linalg.norm(rostro[4:6] - rostro[6:8]))
        minimo = ANCHO_MIN_IR if modo == "ir" else ANCHO_MIN_COLOR
        if vida != "-":
            dato["causa"] = vida
        elif w < minimo:
            dato["causa"] = "rostro_pequeno"
        elif entre_ojos < minimo * 0.34:
            dato["causa"] = "rasgos_insuficientes"
        else:
            cara = (gris_ir if modo == "ir" else imagen)[int(y+h*.18):int(y+h*.78),
                                                           int(x+w*.18):int(x+w*.82)]
            gris = cara if modo == "ir" else cv2.cvtColor(cara, cv2.COLOR_BGR2GRAY)
            p10, brillo, p90 = np.percentile(gris, [10, 50, 90])
            dato["luz"] = float(brillo)
            if modo == "color" and brillo < LUZ_MIN:
                dato["causa"] = "poca_luz"
            elif p90 - p10 < 12 or cv2.Laplacian(gris, cv2.CV_32F).var() < 8:
                dato["causa"] = "baja_calidad"
            else:
                alineado = reconocedor.alignCrop(imagen, rostro)
                v = vector(reconocedor, alineado)
                dato.update(causa="-" if v is not None else "baja_calidad", alineado=alineado, vector=v)
        return dato

    def vigente(self):
        cuadro = self.cuadro
        return cuadro if cuadro and time.monotonic() - cuadro["t"] <= EDAD_MAX_CUADRO else None

    def nueva(self, anterior):
        with self.cond:
            self.cond.wait_for(lambda: self.detener.is_set()
                               or (self.vigente() is not None and self.cuadro["n"] > anterior),
                               timeout=0.12)
            cuadro = self.vigente()
            return cuadro if not self.detener.is_set() and cuadro and cuadro["n"] > anterior else None

    def resumen(self):
        with self.cond:
            cuadro = self.vigente()
            fuente = self.fuente
            vista = cuadro["principal"] if cuadro else {}
            metr = vista.get("metr") or {}
            distancia, relieve = metr.get("distancia_m"), metr.get("relieve_mm")
            conectada = bool(self.crudo and time.monotonic() - self.crudo["t"] <= EDAD_MAX_CUADRO)
            seleccion = self.seleccion_activa or self.seleccion
            demo_rgb = seleccion.startswith("webcam:")
            nombres = {"auto": "Cámara automática", "l515": "RealSense L515"}
            nombre = f"Webcam RGB {seleccion.split(':')[1]}" if demo_rgb else nombres[seleccion]
            return {"camara": conectada, "fuente": fuente.nombre if fuente else nombre,
                    "seleccion_camara": self.seleccion,
                    "demo_rgb": demo_rgb,
                    "controlador_camara": getattr(fuente, "controlador", ""),
                    "flujo_camara": self.flujo,
                    "profundidad": bool(conectada and fuente.profundidad),
                    "infrarrojo": bool(conectada and self.crudo["ir"] is not None),
                    "analisis_listo": self.modelos_listos.is_set(),
                    "aviso_analisis": self.aviso_analisis,
                    "rostro": vista.get("rostro") is not None,
                    "vision": vista.get("modo", "color"), "aviso": self.aviso,
                    "causa": (cuadro["bloqueo"] or vista.get("causa")) if cuadro else "falla_camara",
                    "distancia_m": None if distancia is None else round(distancia, 2),
                    "relieve_mm": None if relieve is None else round(relieve, 1)}

    def solicitar_cierre(self):
        with self.cond:
            self.detener.set()
            self._limpiar_cuadros()
            self.cond.notify_all()

    def cerrar(self):
        self.solicitar_cierre()
        limite = time.monotonic() + 1.8
        for hilo in self.hilos:
            hilo.join(timeout=max(0.0, limite-time.monotonic()))


def preparar_jpeg(crudo, modo, observacion):
    fuente = crudo[modo]
    if fuente is None:
        return None
    h, w = fuente.shape[:2]
    escala = min(1.0, ANCHO_VISTA / w)
    if escala < 1.0:
        interpolacion = cv2.INTER_NEAREST if modo == "prof" else cv2.INTER_AREA
        fuente = cv2.resize(fuente, (round(w*escala), round(h*escala)), interpolation=interpolacion)
    if modo == "prof":
        metros = fuente.astype(np.float32) * crudo["escala"]
        intensidad = (1-np.clip((metros-DIST_MIN_M)/(DIST_MAX_M-DIST_MIN_M), 0, 1))*255
        imagen = cv2.applyColorMap(intensidad.astype(np.uint8), MAPA_PROFUNDIDAD)
        imagen[fuente == 0] = 0
    elif modo == "ir":
        imagen = cv2.cvtColor(fuente, cv2.COLOR_GRAY2BGR)
    else:
        imagen = fuente if escala < 1.0 else fuente.copy()

    alto, ancho = imagen.shape[:2]
    x0, y0, x1, y1 = ZONA_CONDUCTOR
    cv2.rectangle(imagen, (int(x0*ancho), int(y0*alto)), (int(x1*ancho), int(y1*alto)), (150, 117, 65), 1)
    rostro = observacion["rostro"] if observacion else None
    if rostro is not None:
        x, y, rw, rh = (rostro[:4] * escala).astype(int)
        largo = max(6, int(min(rw, rh) * 0.22))
        color = (204, 233, 92) if observacion["causa"] == "-" else (82, 197, 255)
        for px, py, dx, dy in [(x, y, 1, 1), (x+rw, y, -1, 1),
                               (x, y+rh, 1, -1), (x+rw, y+rh, -1, -1)]:
            cv2.line(imagen, (px, py), (px+dx*largo, py), color, 2, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG_VISTA])
    return jpg.tobytes() if ok else None


# ── Plantillas y coincidencia ─────────────────────────────────────────────
LOCK_BANCO = threading.RLock()
_banco_cache = {}


def limpiar_nombre(nombre):
    limpio = re.sub(r"[^\w\- ]", "", str(nombre or "")).strip(" _")
    limpio = re.sub(r"\s+", " ", limpio)[:30].rstrip()
    if re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])", limpio):
        return ""
    return limpio


def lista_personas(datos):
    with LOCK_BANCO:
        carpeta = datos.registros
        if not carpeta.is_dir():
            return []
        return sorted({p.name if p.is_dir() else p.stem for p in carpeta.iterdir()
                       if not p.name.startswith("_") and not p.is_symlink()
                       and (p.is_dir() or p.suffix.lower() == ".jpg")}, key=str.casefold)


def archivos_persona(datos, nombre):
    carpeta = datos.registros / nombre
    salida = []
    alineado = (carpeta / "_sface_alineado_v1").is_file()
    if carpeta.is_dir():
        for ruta in sorted(carpeta.iterdir()):
            m = re.fullmatch(r"(color|ir)_([\w-]+)\.(jpg|png)", ruta.name, re.IGNORECASE)
            if m and ruta.is_file():
                salida.append((m[1].lower(), ruta, alineado))
    vieja = datos.registros / f"{nombre}.jpg"
    if not alineado and vieja.is_file():
        salida.append(("color", vieja, False))
    return salida


def leer_imagen(ruta, modo):
    try:
        return cv2.imdecode(np.frombuffer(ruta.read_bytes(), dtype=np.uint8), modo)
    except (OSError, cv2.error):
        return None


def guardar_imagen(ruta, imagen):
    ok, codificada = cv2.imencode(ruta.suffix, imagen)
    if not ok:
        raise OSError("No se pudo codificar la captura")
    ruta.write_bytes(codificada.tobytes())


def cargar_banco(datos):
    if not cam.modelos_listos.is_set():
        return {}
    with LOCK_BANCO:
        if datos in _banco_cache:
            return _banco_cache[datos]
        banco = {}
        nombres = lista_personas(datos)
        if nombres:
            detector, reconocedor = crear_detector(), crear_reconocedor()
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            for nombre in nombres:
                plantillas = {"color": [], "ir": []}
                for modo, ruta, alineada in archivos_persona(datos, nombre):
                    lectura = cv2.IMREAD_GRAYSCALE if modo == "ir" and not alineada else cv2.IMREAD_COLOR
                    imagen = leer_imagen(ruta, lectura)
                    if imagen is None:
                        continue
                    if not alineada:
                        if modo == "ir":
                            imagen = cv2.cvtColor(clahe.apply(imagen), cv2.COLOR_GRAY2BGR)
                        rostros = detectar_rostros(detector, imagen)
                        if len(rostros) != 1:
                            continue
                        imagen = reconocedor.alignCrop(imagen, rostros[0])
                    elif imagen.shape[:2] != (112, 112):
                        continue
                    v = vector(reconocedor, imagen)
                    if v is not None:
                        plantillas[modo].append(v)
                if any(plantillas.values()):
                    banco[nombre] = {m: np.stack(vs) for m, vs in plantillas.items() if vs}
        _banco_cache[datos] = banco
        return banco


def comparar(banco, modo, v):
    puntuaciones = []
    for nombre, plantillas in banco.items():
        if modo in plantillas:
            valores = plantillas[modo] @ v
            # Dos plantillas reducen la influencia de una sola captura atípica.
            mejores = np.sort(valores)[-2:]
            puntuaciones.append((float(mejores.mean()), nombre))
    puntuaciones.sort(reverse=True)
    if not puntuaciones:
        return None, 0.0, 0.0, "sin_plantillas"
    mejor, persona = puntuaciones[0]
    segundo = puntuaciones[1][0] if len(puntuaciones) > 1 else 0.0
    if mejor < (UMBRAL_IR if modo == "ir" else UMBRAL):
        return None, mejor, segundo, "desconocido"
    if len(puntuaciones) > 1 and mejor - segundo < MARGEN:
        return None, mejor, segundo, "ambiguo"
    return persona, mejor, segundo, "-"


def resultado_verificacion(inicio, estado="denegado", causa="sin_rostro", persona=None,
                           modo="color", similitud=0.0, segundo=0.0, metr=None):
    metr = metr or {}
    relieve, distancia = metr.get("relieve_mm"), metr.get("distancia_m")
    return {"autorizado": estado == "autorizado", "estado": estado,
            "persona": persona or "desconocido", "causa": causa, "modo": modo,
            "confianza": round(float(similitud), 3), "segundo": round(float(segundo), 3),
            "similitud_raw": float(similitud), "segundo_raw": float(segundo),
            "code_sha256": CODE_SHA256,
            "relieve_mm": None if relieve is None else round(relieve, 1),
            "distancia_m": None if distancia is None else round(distancia, 2),
            "tiempo_s": round(time.monotonic() - inicio, 2),
            "hora": datetime.now().strftime("%H:%M:%S")}


def verificar_ingreso(banco, tiempo_estable=TIEMPO_ESTABLE, tiempo_limite=TIEMPO_LIMITE,
                      esperado=None, cancelar=None, *, demo_rgb=False):
    inicio = time.monotonic()
    ultimo = -1
    ids = {}
    fuente_anterior = None
    evidencia = None
    muestras = 0
    desde = anterior = 0.0
    centro_anterior = None
    causa_final = "falla_camara"
    modo, similitud, segundo, metr = "color", 0.0, 0.0, None
    if not banco:
        return resultado_verificacion(inicio, causa="sin_registros")
    if esperado is not None and esperado not in banco:
        return resultado_verificacion(inicio, causa="registro_eliminado")
    with cam.solicitar_analisis():
        while time.monotonic() < inicio + tiempo_limite:
            if cancelar is not None and cancelar.is_set():
                return resultado_verificacion(inicio, "cancelado", "cancelado")
            cuadro = cam.nueva(ultimo)
            if cuadro is None:
                time.sleep(0.02)
                continue
            ultimo = cuadro["n"]
            if not inicio <= cuadro["t"] < inicio + tiempo_limite:
                continue
            fuente = cuadro["fuente"]
            if fuente.demo_rgb != demo_rgb:
                return resultado_verificacion(inicio, "falla", "falla_camara")
            if fuente is not fuente_anterior:
                ids.clear()
                evidencia, muestras, centro_anterior = None, 0, None
                fuente_anterior = fuente
            vista = cuadro["principal"]
            modo = vista["modo"]
            causa = cuadro["bloqueo"] or vista["causa"]
            persona, similitud, segundo = None, 0.0, 0.0
            if causa == "-":
                persona, similitud, segundo, causa = comparar(banco, modo, vista["vector"])
                ir = cuadro["opciones"].get("ir")
                if modo == "color" and ir and ir["causa"] == "-" and misma_cara(vista, ir):
                    nombre_ir, sim_ir, segundo_ir, causa_ir = comparar(banco, "ir", ir["vector"])
                    if persona and nombre_ir and persona != nombre_ir:
                        persona, causa = None, "ambiguo"
                    elif causa in ("desconocido", "sin_plantillas") and nombre_ir and "color" not in banco[nombre_ir]:
                        vista, modo = ir, "ir"
                        persona, similitud, segundo, causa = nombre_ir, sim_ir, segundo_ir, causa_ir
                if persona and esperado is not None and persona != esperado:
                    causa, persona = "otro_conductor", None
            if modo in ids and vista["id"] == ids[modo]:
                continue
            ids[modo] = vista["id"]
            metr = vista["metr"]

            marca = cuadro["t"]
            if causa == "sin_rostro" or causa == "fuera_de_zona":
                evidencia, muestras = None, 0
                causa_final = causa
                continue
            clave = (persona, causa, modo)
            centro = vista["centro"]
            salto = (centro and centro_anterior and
                     np.hypot(centro[0] - centro_anterior[0], centro[1] - centro_anterior[1]) > 0.16)
            if clave != evidencia or marca - anterior > EDAD_MAX_CUADRO or salto:
                evidencia, desde, muestras = clave, marca, 0
            centro_anterior = centro
            anterior = marca
            muestras += 1
            causa_final = causa if causa != "-" else "inestable"
            if muestras >= MUESTRAS_MINIMAS and marca - desde >= tiempo_estable:
                estado = "autorizado" if persona else "denegado"
                with cam.cond:
                    if cam.fuente is fuente and cam.vigente() is not None:
                        return resultado_verificacion(inicio, estado, causa, persona, modo, similitud, segundo, metr)

    if not cam.resumen()["camara"]:
        causa_final = "falla_camara"
    estado = {"falla_camara": "falla", "sin_rostro": "sin_rostro"}.get(causa_final, "denegado")
    return resultado_verificacion(inicio, estado, causa_final, modo=modo,
                                 similitud=similitud, segundo=segundo, metr=metr)

# ── Evidencia y exportación ──────────────────────────────────────────────
CAMPOS_HISTORIAL = ("fecha", "hora", "resultado", "persona", "confianza", "tiempo_s")
CAMPOS_VIAJE = ("viaje", "fecha", "hora", "segundo_viaje", "n", "resultado", "persona", "causa",
                "modo", "similitud", "relieve_mm", "tiempo_s")
CAMPOS_PRUEBA = ("n", "fecha", "hora", "camara", "escenario", "tipo", "esperado", "resultado",
                 "detectado", "causa", "correcto", "error", "modo", "similitud", "segundo",
                 "relieve_mm", "distancia_m", "tiempo_s", "similitud_raw", "segundo_raw", "code_sha256")
LOCK_CSV = threading.RLock()


def fecha():
    return datetime.now().strftime("%Y-%m-%d")


def leer_csv(ruta):
    with LOCK_CSV:
        if not ruta.is_file():
            return []
        with ruta.open(encoding="utf-8-sig", newline="") as archivo:
            return list(csv.DictReader(archivo))


def guardar_fila(ruta, campos, fila):
    with LOCK_CSV:
        nuevo = not ruta.is_file() or ruta.stat().st_size == 0
        with ruta.open("a", encoding="utf-8", newline="") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=campos)
            if nuevo:
                escritor.writeheader()
            escritor.writerow(fila)


def respaldar_pruebas(ruta, motivo):
    if ruta.is_file():
        marca = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        ruta.rename(ruta.with_name(f"{ruta.stem}_{motivo}_{marca}.csv"))


def preparar_archivo_pruebas(ruta):
    if ruta.is_file() and ruta.stat().st_size:
        with ruta.open(encoding="utf-8-sig", newline="") as archivo:
            encabezado = next(csv.reader(archivo), [])
        if tuple(encabezado) != CAMPOS_PRUEBA:
            respaldar_pruebas(ruta, "anterior")


def guardar_historial(datos, msg):
    guardar_fila(datos.historial, CAMPOS_HISTORIAL, {
        "fecha": fecha(), "hora": msg["hora"], "resultado": msg["estado"],
        "persona": msg["persona"], "confianza": msg["confianza"], "tiempo_s": msg["tiempo_s"],
    })


def exportar_csv(ruta, campos, nombre):
    # Construye un archivo válido incluso con cero filas y compatible con Excel.
    memoria = io.StringIO(newline="")
    escritor = csv.DictWriter(memoria, fieldnames=campos, extrasaction="ignore")
    escritor.writeheader()
    for fila in leer_csv(ruta):
        for campo in ("persona", "esperado", "detectado"):
            dato = fila.get(campo) or ""
            if dato.startswith(("=", "+", "-", "@", "\t", "\r")):
                fila[campo] = "'" + dato
        escritor.writerow(fila)
    return send_file(io.BytesIO(memoria.getvalue().encode("utf-8-sig")),
                     mimetype="text/csv", as_attachment=True, download_name=nombre, max_age=0)


def publicar_autorizacion(datos, autorizado, persona, causa):
    salida = "DRIVER_AUTH_RGB_DEMO" if datos.demo_rgb else "DRIVER_AUTH"
    print(f"{salida}: {'SI' if autorizado else 'NO'} | persona={persona or '-'} | causa={causa}",
          flush=True)
    if not autorizado:
        INTEGRATION.revoke(causa)


class SesionConductor:
    """Una sesión local. Los intervalos se miden con reloj monotónico."""

    def __init__(self, al_apagar):
        self.cond = threading.Condition()
        self.al_apagar = al_apagar
        self.cerrando = False
        self.apagado = None
        self.datos = DATOS_L515
        self.dueno = None
        self.conductor = None
        self.id_sesion = None
        self.id_viaje = None
        self.fase = "inicio"
        self.siguiente = None
        self.intervalo = INTERVALO_VIAJE
        self.autorizado = False
        self.cancelar = threading.Event()
        self.ultimo = None
        self.inicio = 0.0
        self.verificaciones = self.fallas = self.fallas_seguidas = 0
        self.retomar_tras_prueba = False
        self.mensaje = self._mensaje(False, None, "en_espera")
        self.hilo = threading.Thread(target=self._loop, name="verificacion-continua", daemon=True)
        self.hilo.start()

    def iniciar(self, cliente, datos):
        with self.cond:
            if self.cerrando or self.fase not in ("inicio", "denegado"):
                return False
            INTEGRATION.clear()
            self.cancelar = threading.Event()
            self.datos = datos
            self.mensaje = self._mensaje(False, None, "en_espera")
            self.dueno, self.fase = cliente, "ingresando"
            self.conductor = self.id_viaje = self.ultimo = None
            self.id_sesion = secrets.token_hex(8)
            self.inicio = 0.0
            self.intervalo = INTERVALO_VIAJE
            self.verificaciones = self.fallas = self.fallas_seguidas = 0
            self.retomar_tras_prueba = False
            self.siguiente = time.monotonic()
            self.cond.notify_all()
            return True

    def cambiar_camara(self, seleccion):
        with self.cond:
            if self.cerrando or self.fase not in ("inicio", "denegado"):
                return False
            if self.fase == "denegado":
                self._salir("cambio_camara")
            cam.seleccionar(seleccion)
            return True

    def _salir(self, causa):
        self.cancelar.set()
        INTEGRATION.revoke(causa)
        if self.mensaje["autorizado"]:
            self._publicar(False, self.conductor, causa)
        self.autorizado = False
        self.dueno = self.conductor = self.siguiente = None
        self.fase = "inicio"
        self.cond.notify_all()

    def salir(self, cliente):
        with self.cond:
            if self.cerrando or not cliente or cliente != self.dueno:
                return False
            self._salir("sesion_terminada")
            return True

    def retirar_persona(self, nombre):
        with self.cond:
            if not self.cerrando and nombre == self.conductor:
                self._salir("registro_eliminado")

    def _publicar(self, autorizado, persona, causa):
        self.mensaje = self._mensaje(autorizado, persona, causa)
        publicar_autorizacion(self.datos, autorizado, persona, causa)

    def _mensaje(self, autorizado, persona, causa):
        topico = "/dms/driver_auth_rgb_demo" if self.datos.demo_rgb else "/dms/driver_auth"
        return {"topic": topico, "autorizado": autorizado, "persona": persona, "causa": causa}

    def _fiabilidad(self):
        if self.verificaciones:
            return round(100 * (self.verificaciones-self.fallas) / self.verificaciones, 1)
        return None

    def _apagar(self, causa):
        if self.apagado is not None:
            return self.apagado
        self.apagado = {"causa": causa, "fiabilidad": self._fiabilidad(),
                        "umbral": UMBRAL_FIABILIDAD_VIAJE, "verificaciones": self.verificaciones,
                        "aciertos": self.verificaciones-self.fallas}
        self.cerrando = True
        self._salir(causa)
        self.fase = "apagado"
        self.al_apagar()
        return self.apagado

    def apagar(self):
        with self.cond:
            return self._apagar("cierre_manual")

    def estado_cierre(self):
        with self.cond:
            return self.apagado

    def cerrar(self):
        with self.cond:
            self.cerrando = True
            if self.apagado is None:
                self._salir("aplicacion_cerrada")
        self.hilo.join(timeout=1.5)

    def datos_panel(self, cliente):
        with self.cond:
            return self.datos if cliente and cliente == self.dueno and self.autorizado else None

    def permite_panel(self, cliente):
        return self.datos_panel(cliente) is not None

    def cambiar_intervalo(self, cliente, intervalo):
        with self.cond:
            if self.cerrando or not self.permite_panel(cliente):
                return False
            self.intervalo = intervalo
            if self.fase in ("pendiente", "verificado"):
                self.siguiente = time.monotonic() + intervalo
                self.cond.notify_all()
            return True

    def iniciar_viaje(self, cliente, intervalo):
        with self.cond:
            if self.cerrando or not self.permite_panel(cliente) or self.fase != "listo":
                return False
            self.cancelar = threading.Event()
            self.intervalo = intervalo
            self.id_viaje = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
            self.inicio = time.monotonic()
            self.verificaciones = self.fallas = self.fallas_seguidas = 0
            self.fase, self.siguiente = "pendiente", self.inicio + intervalo
            self.cond.notify_all()
            return True

    def detener_viaje(self, cliente):
        with self.cond:
            if (self.cerrando or not self.permite_panel(cliente)
                    or self.fase not in ("pendiente", "verificado", "comprobando", "aviso", "pausado", "retomando")):
                return False
            self.cancelar.set()
            if self.mensaje["autorizado"]:
                self._publicar(False, self.conductor, "viaje_detenido")
            self.fase, self.siguiente, self.inicio = "listo", None, 0.0
            self.cond.notify_all()
            return True

    def pausar_para_prueba(self, cliente):
        with self.cond:
            if (self.cerrando or not self.permite_panel(cliente)
                    or self.fase not in ("listo", "pendiente", "verificado", "comprobando", "aviso", "pausado")):
                return False
            self.retomar_tras_prueba = self.fase != "listo"
            self.cancelar.set()
            self.fase, self.siguiente = "prueba", None
            if self.mensaje["autorizado"]:
                self._publicar(False, self.conductor, "prueba_en_curso")
            self.cond.notify_all()
            return True

    def prueba_finalizada(self, cliente):
        with self.cond:
            if cliente == self.dueno and self.fase == "prueba":
                self.fase = "pausado" if self.retomar_tras_prueba else "listo"

    def reanudar(self, cliente):
        with self.cond:
            if self.cerrando or not self.permite_panel(cliente) or self.fase != "pausado":
                return False
            self.cancelar = threading.Event()
            self.fase, self.siguiente = "retomando", time.monotonic()
            self.cond.notify_all()
            return True

    def resumen(self, cliente):
        with self.cond:
            if self.dueno != cliente or self.fase == "inicio":
                otra = self.fase not in ("inicio", "denegado")
                return {"fase": "ocupada" if otra else "inicio", "autorizado": False}
            ahora = time.monotonic()
            n = self.verificaciones
            return {"fase": self.fase, "autorizado": self.autorizado, "conductor": self.conductor,
                    "id": self.id_viaje, "id_sesion": self.id_sesion,
                    "ultimo": self.ultimo, "intervalo": self.intervalo,
                    "restante_ms": None if self.siguiente is None else max(0, round((self.siguiente-ahora)*1000)),
                    "verificaciones": n, "fallas": self.fallas, "fallas_seguidas": self.fallas_seguidas,
                    "exito": self._fiabilidad(), "mensaje": self.mensaje,
                    "duracion_s": round(ahora-self.inicio) if self.inicio else 0}

    def _loop(self):
        while True:
            with self.cond:
                while not self.cerrando:
                    if self.siguiente is None:
                        self.cond.wait()
                    else:
                        resta = self.siguiente - time.monotonic()
                        if resta <= 0:
                            break
                        self.cond.wait(timeout=resta)
                if self.cerrando:
                    return
                fase, esperado, evento, datos = self.fase, self.conductor, self.cancelar, self.datos
                es_periodico = fase in ("pendiente", "verificado", "aviso")
                if es_periodico:
                    self.fase = "comprobando"
                elif fase == "revocado":
                    self.fase = "reingresando"
                self.siguiente = None

            comienzo = time.monotonic()
            try:
                estado = cam.resumen()
                if not cam.modelos_listos.is_set() or not estado["camara"] or estado["demo_rgb"] != datos.demo_rgb:
                    msg = resultado_verificacion(comienzo, "falla", "falla_camara")
                else:
                    banco = cargar_banco(datos)
                    comienzo = time.monotonic()
                    if es_periodico:
                        msg = verificar_ingreso(banco, TIEMPO_ESTABLE_VIAJE, TIEMPO_LIMITE_VIAJE,
                                                esperado, evento, demo_rgb=datos.demo_rgb)
                    else:
                        msg = verificar_ingreso(banco, esperado=esperado, cancelar=evento, demo_rgb=datos.demo_rgb)
            except Exception:
                LOG.exception("Error al verificar la sesión")
                msg = resultado_verificacion(comienzo, "falla", "error_proceso")

            with self.cond:
                if evento.is_set():
                    continue
                if msg["autorizado"] and msg["persona"] not in lista_personas(datos):
                    msg = resultado_verificacion(comienzo, causa="registro_eliminado")
                self._aplicar(fase, es_periodico, msg, comienzo)

    def _aplicar(self, fase, es_periodico, msg, comienzo):
        ahora = time.monotonic()
        self.ultimo = msg
        # Only initial, successful session authentication may request virtual start.
        # Periodic monitoring cannot create another start request.
        INTEGRATION.record(msg, demo_rgb=self.datos.demo_rgb, source="session",
                           eligible=(fase == "ingresando" and msg["autorizado"]))
        if es_periodico:
            self.verificaciones += 1
            if msg["autorizado"]:
                self.fallas_seguidas = 0
                self.fase, self.siguiente = "verificado", max(ahora, comienzo + self.intervalo)
                if not self.mensaje["autorizado"]:
                    self._publicar(True, self.conductor, "viaje_confirmado")
                resultado = "ok"
            else:
                self.fallas += 1
                self.fallas_seguidas += 1
                if 100 * (self.verificaciones-self.fallas) < UMBRAL_FIABILIDAD_VIAJE * self.verificaciones:
                    self._guardar_viaje("interrumpido_fiabilidad", msg, ahora)
                    self._apagar("fiabilidad_baja")
                    return
                self.fase, self.siguiente = "aviso", ahora + ESPERA_REINTENTO
                resultado = "falla"
                if self.fallas_seguidas >= FALLAS_PARA_REVOCAR:
                    self.fase, self.autorizado, resultado = "revocado", False, "revocado"
                    self._publicar(False, self.conductor, msg["causa"])
            self._guardar_viaje(resultado, msg, ahora)
            return

        self._guardar_historial(msg)
        if msg["autorizado"]:
            self.conductor = msg["persona"]
            self.autorizado = True
            if fase == "ingresando":
                self.fase, self.siguiente = "listo", None
                return
            self.fase = "verificado"
            self.siguiente = ahora + self.intervalo
            self.fallas_seguidas = 0
            retomando = fase == "retomando"
            self._guardar_viaje("reanudado" if retomando else "reautorizado", msg, ahora)
            self._publicar(True, self.conductor, "viaje_reanudado" if retomando else "reingreso")
        elif fase == "revocado":
            self.fase, self.siguiente = "revocado", ahora + ESPERA_REINTENTO
            self._guardar_viaje("reingreso_denegado", msg, ahora)
        elif fase == "retomando":
            self.fase = "pausado"
        else:
            self.fase = "denegado"
            self._publicar(False, None, msg["causa"])

    def _guardar_historial(self, msg):
        try:
            guardar_historial(self.datos, msg)
        except OSError:
            LOG.exception("No se pudo guardar historial.csv")

    def _guardar_viaje(self, resultado, msg, ahora):
        fila = {"viaje": self.id_viaje, "fecha": fecha(), "hora": msg["hora"],
                "segundo_viaje": round(ahora-self.inicio, 2), "n": self.verificaciones,
                "resultado": resultado, "persona": self.conductor, "causa": msg["causa"],
                "modo": msg["modo"], "similitud": msg["confianza"], "relieve_mm": msg["relieve_mm"],
                "tiempo_s": msg["tiempo_s"]}
        print(f"VIAJE {self.id_viaje} | {resultado} | {msg['causa']}", flush=True)
        try:
            guardar_fila(self.datos.viajes, CAMPOS_VIAJE, fila)
        except OSError:
            LOG.exception("No se pudo guardar viajes.csv")


# ── Registro guiado ──────────────────────────────────────────────────────
LOCK_MANUAL = threading.Lock()
LOCK_REGISTRO = threading.RLock()
registro_actual = None
CAPTURANDO = ("capturando", "cancelando", "guardando")


def estimar_pose(rostro):
    ojo1, ojo2, nariz = rostro[4:10].reshape(3, 2)
    centro = (ojo1 + ojo2) / 2
    eje = ojo2 - ojo1
    if eje[0] < 0:
        eje = -eje
    d = float(np.linalg.norm(eje))
    if d < 1.0:
        return None
    horizontal = eje / d
    vertical = np.array([-horizontal[1], horizontal[0]])
    return float((nariz-centro) @ horizontal / d), float((nariz-centro) @ vertical / d)


def pose_actual(giro, incl, base, hechas, distancia=None, distancia_base=None,
                cambio_distancia=CAMBIO_DISTANCIA_REGISTRO_M):
    if "frente" not in hechas:
        return "frente" if abs(giro) <= GIRO_INICIAL_MAX else None
    delta_giro, delta_incl = giro-base[0], incl-base[1]
    horizontal = abs(delta_giro) / GIRO_REGISTRO
    vertical = abs(delta_incl) / INCLINACION_REGISTRO
    opciones = {}
    if horizontal >= 1:
        opciones["izquierda" if delta_giro < 0 else "derecha"] = horizontal
    if vertical >= 1:
        opciones["arriba" if delta_incl < 0 else "abajo"] = vertical
    if (distancia is not None and distancia_base is not None and max(horizontal, vertical) <= 1.5
            and abs(distancia-distancia_base) >= cambio_distancia):
        opciones["otra_distancia"] = abs(distancia-distancia_base) / cambio_distancia
    objetivo = next((p for p in POSES if p not in hechas), None)
    if objetivo in opciones:
        return objetivo
    return max((p for p in opciones if p not in hechas), key=opciones.get, default=None)


GUIA_POSES = {
    "frente": "Mira al frente desde la distancia que quieras registrar y mantén la cabeza quieta.",
    "izquierda": "Gira un poco a tu izquierda y sostén la posición.",
    "derecha": "Pasa por el centro y gira un poco a tu derecha.",
    "arriba": "Vuelve a tu postura inicial y levanta un poco la barbilla.",
    "abajo": "Desde el centro, baja un poco la barbilla.",
    "otra_distancia": "Mira al frente desde una distancia distinta a la inicial y mantén la postura.",
}


def misma_cara(a, b):
    if a is b:
        return True
    distancia_centros = np.hypot(a["centro"][0]-b["centro"][0], a["centro"][1]-b["centro"][1])
    return distancia_centros <= 0.17 and abs(a["metr"]["distancia_m"]-b["metr"]["distancia_m"]) <= 0.15


def registro_resumen(cliente):
    with LOCK_REGISTRO:
        r = registro_actual
        if r is None or r["dueno"] != cliente:
            return None
        objetivo = next((p for p in POSES if p not in r["miniaturas"]), None)
        foto = r["foto"]
        return {"id": r["id"], "nombre": r["nombre"], "hechas": list(r["miniaturas"]),
                "capturas": r["capturas"], "instruccion": GUIA_POSES.get(objetivo, "Capturas completas."),
                "objetivo": objetivo, "causa": r["causa"], "fase": r["fase"],
                "restante": max(0, round(r["fin"]-time.monotonic())),
                "puede_guardar": len(r["miniaturas"]) >= POSES_MINIMAS and r["fase"] == "capturando",
                "resultado": r["resultado"],
                "foto": None if foto is None else {k: foto[k] for k in ("estado", "pose", "causa", "cuadros")}}


def guardar_registro(datos, nombre, capturas):
    carpeta = datos.registros
    carpeta.mkdir(parents=True, exist_ok=True)
    temporal = Path(tempfile.mkdtemp(prefix="_captura_", dir=carpeta))
    anterior = carpeta / ("_anterior_" + secrets.token_hex(8))
    destino = carpeta / nombre
    conteo = {"color": 0, "ir": 0}
    try:
        for pose, fotos in capturas.items():
            for i, foto in enumerate(fotos, start=1):
                for modo, imagen in foto.items():
                    ext = "png" if modo == "ir" else "jpg"
                    guardar_imagen(temporal / f"{modo}_{pose}-{i}.{ext}", imagen)
                    conteo[modo] += 1
        frontal = capturas["frente"][0]
        guardar_imagen(temporal / "_foto.jpg", frontal.get("color", frontal.get("ir")))
        (temporal / "_sface_alineado_v1").touch()
        with LOCK_BANCO:
            if destino.is_dir():
                destino.replace(anterior)
            try:
                temporal.replace(destino)
            except OSError:
                if anterior.is_dir():
                    anterior.replace(destino)
                raise
            _banco_cache.pop(datos, None)
            shutil.rmtree(anterior, ignore_errors=True)
    finally:
        shutil.rmtree(temporal, ignore_errors=True)
    return conteo


def hacer_registro(r):
    demo_rgb = r["datos"].demo_rgb
    capturas = {}
    anclas = {}
    ids = {}
    fuente_anterior = None
    neutras = []
    base = (0.0, 0.0)
    distancia_base = None
    ultimo = -1
    ultima_foto = 0.0
    ids_fotos = {}
    candidata = None
    pose_estable = None
    marca_anterior = 0.0
    desde = 0.0
    causa = "sin_rostro"
    inicio = time.monotonic()
    while time.monotonic() < r["fin"] and len(r["miniaturas"]) < len(POSES):
        if r["cancelar"].is_set() or r["guardar"].is_set():
            break
        with LOCK_REGISTRO:
            foto = r["foto"]
            if foto and foto["estado"] == "esperando" and time.monotonic() >= foto["hasta"]:
                foto.update(estado="agotada", causa=r["causa"])
        cuadro = cam.nueva(ultimo)
        if cuadro is None:
            if not cam.resumen()["camara"]:
                with LOCK_REGISTRO:
                    r["causa"] = "falla_camara"
            if r["cancelar"].wait(0.02):
                break
            continue
        ultimo = cuadro["n"]
        if cuadro["t"] < inicio:
            continue
        fuente = cuadro["fuente"]
        if fuente.demo_rgb != demo_rgb or (fuente_anterior is not None and fuente is not fuente_anterior):
            return {"ok": False, "causa": "falla_camara", "error": "Vuelve a iniciar el registro."}
        fuente_anterior = fuente
        vista = cuadro["principal"]
        modo = vista["modo"]
        if modo in ids and vista["id"] == ids[modo]:
            continue
        ids[modo] = vista["id"]
        causa = cuadro["bloqueo"] or vista["causa"]
        opciones = {m: o for m, o in cuadro["opciones"].items()
                    if o["causa"] == "-" and misma_cara(vista, o)} if causa == "-" else {}

        # Tras la primera toma frontal, al menos un modo debe reconocer al mismo sujeto.
        if opciones and anclas:
            coinciden = {m: o for m, o in opciones.items() if m in anclas
                         and max(float(a @ o["vector"]) for a in anclas[m]) >= SIM_REGISTRO}
            if not coinciden:
                opciones, causa = {}, "persona_cambio"
            else:
                opciones = {m: o for m, o in opciones.items() if m not in anclas or m in coinciden}
        pose = estimar_pose(vista["rostro"]) if opciones else None
        medida, referencia, cambio_distancia = None, distancia_base, CAMBIO_DISTANCIA_REGISTRO_M
        if pose is not None:
            if demo_rgb:
                # El tamaño aparente permite guiar la pose sin estimar metros.
                ancho = float(vista["rostro"][2])
                medida = ancho
                if distancia_base is not None:
                    medida, referencia = ancho / distancia_base, 1.0
                cambio_distancia = CAMBIO_TAMANO_REGISTRO_RGB
            else:
                medida = vista["metr"]["distancia_m"]
        hechas = set(r["miniaturas"])
        p = pose_actual(*pose, base, hechas, medida, referencia, cambio_distancia) if pose else None
        with LOCK_REGISTRO:
            foto = r["foto"]
            manual = bool(foto and foto["estado"] == "esperando")
            r["causa"] = ("pose_inicial_oblicua" if not manual and pose and not p and "frente" not in hechas
                          else causa)

        ahora = cuadro["t"]
        if manual:
            if not pose or not foto["desde"] < ahora <= foto["hasta"]:
                continue
            p = foto["pose"]
        cambio = (pose is not None and pose_estable is not None
                  and np.hypot(pose[0]-pose_estable[0], pose[1]-pose_estable[1]) > 0.065)
        if p != candidata or cambio or ahora-marca_anterior > EDAD_MAX_CUADRO:
            candidata, desde, pose_estable = p, ahora, pose
        marca_anterior = ahora
        separacion = 0.15 if manual else 0.28
        if p is None or ahora-ultima_foto < separacion or (not manual and ahora-desde < 0.22):
            continue

        opciones = {m: o for m, o in opciones.items() if o["id"] != ids_fotos.get(m)}
        if not opciones:
            continue
        with LOCK_REGISTRO:
            if r["cancelar"].is_set():
                break
            if not manual and r["foto"] and r["foto"]["estado"] == "esperando":
                continue
            ids_fotos.update({m: o["id"] for m, o in opciones.items()})
            if p == "frente":
                neutras.append((*pose, medida))
            for m, o in opciones.items():
                if p == "frente" or m not in anclas:
                    anclas.setdefault(m, []).append(o["vector"])
            imagenes = {m: o["alineado"] for m, o in opciones.items()}
            capturas.setdefault(p, []).append(imagenes)
            ultima_foto = ahora
            if manual:
                r["foto"]["cuadros"] = len(capturas[p])
            if len(capturas[p]) >= FOTOS_POR_POSE:
                if p == "frente":
                    giro, inclinacion, distancia_base = np.median(neutras, axis=0)
                    base = (giro, inclinacion)
                ok, jpg = cv2.imencode(".jpg", imagenes.get("color", imagenes.get("ir")))
                if not ok:
                    raise OSError("No se pudo preparar la miniatura")
                r["miniaturas"][p] = jpg.tobytes()
                if manual:
                    r["foto"].update(estado="tomada", causa="-")
            r["capturas"] = sum(len(l) for l in capturas.values())

    with LOCK_REGISTRO:
        if r["cancelar"].is_set():
            return {"ok": False, "cancelado": True}
        completas = {p: capturas[p] for p in r["miniaturas"]}
        if "frente" not in completas or len(completas) < POSES_MINIMAS:
            return {"ok": False, "causa": r["causa"],
                    "error": f"Completa al menos {POSES_MINIMAS} poses, incluida la postura inicial."}
        r["fase"] = "guardando"

    conteo = guardar_registro(r["datos"], r["nombre"], completas)
    return {"ok": True, "nombre": r["nombre"], "poses": list(completas), **conteo}


def ejecutar_registro(r):
    try:
        with cam.solicitar_analisis():
            resultado = hacer_registro(r)
    except Exception:
        LOG.exception("Falló el registro")
        resultado = {"ok": False, "error": "Falló el registro. Revisa la cámara y la carpeta del programa."}
    with LOCK_REGISTRO:
        r["resultado"] = resultado
        if resultado.get("cancelado"):
            r["fase"] = "cancelado"
            r["capturas"] = 0
            r["miniaturas"].clear()
        else:
            r["fase"] = "guardado" if resultado["ok"] else "error"
        LOCK_MANUAL.release()


def cancelar_registro_activo():
    with LOCK_REGISTRO:
        if registro_actual and registro_actual["fase"] == "capturando":
            registro_actual["fase"] = "cancelando"
            registro_actual["cancelar"].set()


# ── Servidor local ───────────────────────────────────────────────────────
app = Flask(__name__)
app.config.update(SECRET_KEY=secrets.token_hex(32), SESSION_COOKIE_HTTPONLY=True,
                  SESSION_COOKIE_SAMESITE="Strict", PERMANENT_SESSION_LIFETIME=timedelta(hours=24),
                  SESSION_REFRESH_EACH_REQUEST=False, MAX_CONTENT_LENGTH=16 * 1024)
logging.getLogger("werkzeug").setLevel(logging.ERROR)
cam = sesion = None
CLIENTE_EXTERNO = "integracion-ros"


@app.before_request
def peticion_local():
    if request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        abort(400)
    origen = request.headers.get("Origin")
    if request.method == "POST" and origen and origen != request.host_url.rstrip("/"):
        abort(403)
    if (request.method == "POST" and sesion is not None and sesion.apagado
            and request.endpoint != "api_sistema_cerrar"):
        return jsonify(ok=False, error="El sistema se está cerrando."), 409


def cliente():
    return session.get("cliente")


def exigir_panel():
    datos = sesion.datos_panel(cliente())
    if datos is None:
        abort(403)
    return datos


@app.get("/")
def inicio():
    if not cliente():
        session.permanent = True
        session["cliente"] = secrets.token_hex(16)
    return Response(PAGINA, mimetype="text/html", headers={"Cache-Control": "no-store"})


@app.get("/recursos/<nombre>")
def recurso(nombre):
    if nombre not in RECURSOS:
        abort(404)
    tipo, _ = RECURSOS[nombre]
    return Response(bytes_recurso(nombre), mimetype=tipo,
                    headers={"Cache-Control": "private, max-age=3600"})


@lru_cache(maxsize=6)
def bytes_recurso(nombre):
    return base64.b64decode(RECURSOS[nombre][1])


@app.get("/api/estado")
def api_estado():
    if not cliente():
        abort(403)
    datos = cam.resumen()
    return jsonify(**datos, sesion=sesion.resumen(cliente()), registro=registro_resumen(cliente()),
                   cierre=sesion.estado_cierre(), umbral_viaje=UMBRAL_FIABILIDAD_VIAJE,
                   prueba=resumen_prueba(cliente()), intervalos=INTERVALOS_MUESTRA,
                   registrados=len(lista_personas(datos_de_camara(datos))), intervalo=INTERVALO_VIAJE,
                   espera=ESPERA_REINTENTO, max_fallas=FALLAS_PARA_REVOCAR,
                   distancia_min=DIST_MIN_M, distancia_max=DIST_MAX_M,
                   poses_min=POSES_MINIMAS, fotos_por_pose=FOTOS_POR_POSE)


def exigir_token_integracion():
    token = request.headers.get("X-ADS-Token", "")
    if not secrets.compare_digest(token.encode(), INTEGRATION.token.encode()):
        abort(403)


@app.get("/api/integracion/estado")
def api_integracion_estado():
    exigir_token_integracion()
    if sesion is None:
        return jsonify(INTEGRATION.snapshot(False, True))
    with sesion.cond:
        estado = cam.resumen()
        snapshot = INTEGRATION.snapshot(estado["camara"], sesion.cerrando)
        snapshot["phase"] = sesion.fase
    return jsonify(snapshot)


@app.post("/api/integracion/solicitud")
def api_integracion_solicitud():
    exigir_token_integracion()
    datos = request.get_json(silent=True)
    if not isinstance(datos, dict) or type(datos.get("active")) is not bool:
        return jsonify(ok=False, error="Envía active como booleano."), 400
    if sesion is None:
        return jsonify(ok=False, error="El controlador aún no está listo."), 503
    if datos["active"]:
        return solicitar_ingreso(CLIENTE_EXTERNO)
    with sesion.cond:
        if sesion.dueno is None:
            return jsonify(ok=True)
        if sesion.salir(CLIENTE_EXTERNO):
            return jsonify(ok=True)
    return jsonify(ok=False, error="Finaliza la sesión desde el panel que la inició.")


@app.get("/api/integracion/rgb.jpg")
def api_integracion_rgb():
    exigir_token_integracion()
    # Opt-in raw BGR frame, without mirror flip, for a future behavior module.
    # No metric depth is transmitted by this JPEG endpoint.
    if os.environ.get("ADS_ENABLE_FRAME_API") != "1":
        abort(404)
    with cam.cond:
        raw = cam.crudo
        if raw is None or time.monotonic()-raw["t"] > EDAD_MAX_CUADRO:
            abort(503)
        image = cv2.flip(raw["color"], 1)
        age = time.monotonic()-raw["t"]
        frame_id = str(raw["n"])
    ok, jpg = cv2.imencode(".jpg", image)
    if not ok:
        abort(503)
    return Response(jpg.tobytes(), mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-ADS-Frame-ID": frame_id,
                             "X-ADS-Capture-Unix": str(time.time()-age)})


@app.post("/api/camara")
def api_camara():
    if not cliente():
        abort(403)
    datos = request.get_json(silent=True)
    seleccion = datos.get("seleccion") if isinstance(datos, dict) else None
    if not isinstance(seleccion, str) or not re.fullmatch(r"auto|l515|webcam:(?:[0-9]|[1-9][0-9])", seleccion):
        return jsonify(ok=False, error="Selecciona RealSense, automática o una webcam con índice de 0 a 99.")
    if not LOCK_MANUAL.acquire(blocking=False):
        return jsonify(ok=False, error="Termina la captura o prueba antes de cambiar de cámara.")
    try:
        if not sesion.cambiar_camara(seleccion):
            return jsonify(ok=False, error="Finaliza la sesión o cancela la verificación para cambiar de cámara.")
        return jsonify(ok=True)
    finally:
        LOCK_MANUAL.release()


def _stream(tipo):
    if not cliente():
        abort(403)

    def generar():
        anterior = -1
        ultima = time.monotonic()
        cam.suscribir(tipo, 1)
        try:
            while not sesion.apagado:
                cuadro = cam.vista_jpeg(tipo, anterior)
                if cuadro is None:
                    if time.monotonic() - ultima > 2.0:
                        return
                    continue
                anterior, _, jpeg = cuadro
                ultima = time.monotonic()
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n")
        finally:
            cam.suscribir(tipo, -1)

    return Response(generar(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.get("/video")
def video():
    return _stream("auto")


@app.get("/video_rgb")
def video_rgb():
    return _stream("color")


@app.get("/video_ir")
def video_ir():
    return _stream("ir")


@app.get("/video_prof")
def video_prof():
    return _stream("prof")


@app.post("/api/acceso/iniciar")
def api_acceso_iniciar():
    if not cliente():
        abort(403)
    return solicitar_ingreso(cliente())


def solicitar_ingreso(dueno):
    if not LOCK_MANUAL.acquire(blocking=False):
        return jsonify(ok=False, error="Espera a que termine la operación manual actual.")
    try:
        estado = cam.resumen()
        datos = datos_de_camara(estado)
        if not estado["camara"]:
            return jsonify(ok=False, error=estado["aviso"] or "La cámara aún no está lista.")
        if not cam.modelos_listos.is_set():
            return jsonify(ok=False, error="El reconocimiento facial todavía está cargando.")
        if not lista_personas(datos):
            return jsonify(ok=False, error="Registra a una persona con el modo de cámara seleccionado.")
        if not sesion.iniciar(dueno, datos):
            return jsonify(ok=False, error="Ya hay una verificación o sesión activa.")
        return jsonify(ok=True)
    finally:
        LOCK_MANUAL.release()


@app.post("/api/acceso/salir")
def api_acceso_salir():
    dueno = cliente()
    ok = sesion.salir(dueno)
    if ok:
        cancelar_prueba_activa(dueno)
    return jsonify(ok=ok)

@app.post("/api/viaje/iniciar")
def api_viaje_iniciar():
    exigir_panel()
    intervalo = (request.get_json(silent=True) or {}).get("intervalo")
    if type(intervalo) is not int or intervalo not in INTERVALOS_MUESTRA:
        return jsonify(ok=False, error="Selecciona uno de los intervalos disponibles.")
    if not sesion.iniciar_viaje(cliente(), intervalo):
        return jsonify(ok=False, error="La sesión aún no está lista para iniciar un viaje.")
    return jsonify(ok=True)


@app.post("/api/viaje/terminar")
def api_viaje_terminar():
    exigir_panel()
    return jsonify(ok=sesion.detener_viaje(cliente()))


@app.post("/api/viaje/intervalo")
def api_viaje_intervalo():
    exigir_panel()
    intervalo = (request.get_json(silent=True) or {}).get("intervalo")
    if type(intervalo) is not int or intervalo not in INTERVALOS_MUESTRA:
        return jsonify(ok=False, error="Selecciona uno de los intervalos disponibles.")
    return jsonify(ok=sesion.cambiar_intervalo(cliente(), intervalo))


@app.post("/api/viaje/reanudar")
def api_viaje_reanudar():
    exigir_panel()
    if not sesion.reanudar(cliente()):
        return jsonify(ok=False, error="Detén la prueba antes de reanudar el viaje.")
    return jsonify(ok=True)


@app.post("/api/sistema/cerrar")
def api_sistema_cerrar():
    if not cliente():
        abort(403)
    return jsonify(ok=True, cierre=sesion.apagar())


@app.post("/api/registrar")
def api_registrar():
    global registro_actual
    dueno = cliente()
    if not dueno:
        abort(403)
    datos = request.get_json(silent=True) or {}
    nombre = limpiar_nombre(datos.get("nombre", ""))
    id_reg = str(datos.get("id") or "")
    if not nombre or not re.fullmatch(r"[a-f0-9-]{16,48}", id_reg):
        return jsonify(ok=False, error="Escribe un nombre válido para el registro.")
    if not LOCK_MANUAL.acquire(blocking=False):
        return jsonify(ok=False, error="Espera a que termine la operación manual actual.")
    arranco = False
    try:
        estado = cam.resumen()
        if not estado["camara"]:
            return jsonify(ok=False, error="Conecta y selecciona una cámara antes de registrar.")
        if not cam.modelos_listos.is_set():
            return jsonify(ok=False, error="El reconocimiento facial todavía está cargando.")
        datos = datos_de_camara(estado)
        nombre = next((n for n in lista_personas(datos) if n.casefold() == nombre.casefold()), nombre)
        r = {"dueno": dueno, "id": id_reg, "nombre": nombre, "datos": datos,
             "fin": time.monotonic() + TIEMPO_REGISTRO,
             "miniaturas": {}, "capturas": 0, "causa": "-", "fase": "capturando", "resultado": None,
             "foto": None,
             "cancelar": threading.Event(), "guardar": threading.Event()}
        hilo = threading.Thread(target=ejecutar_registro, args=(r,), name="registro-facial", daemon=True)
        with LOCK_REGISTRO:
            if sesion.apagado:
                return jsonify(ok=False, error="El sistema se está cerrando.")
            registro_actual = r
            hilo.start()
            arranco = True
        return jsonify(ok=True, id=id_reg)
    except Exception:
        LOG.exception("Error al iniciar el registro")
        with LOCK_REGISTRO:
            registro_actual = None
        return jsonify(ok=False, error="No se pudo iniciar el registro.")
    finally:
        if not arranco:
            LOCK_MANUAL.release()


@app.post("/api/registro/<accion>")
def api_registro_accion(accion):
    if accion not in ("cancelar", "guardar", "foto"):
        abort(404)
    with LOCK_REGISTRO:
        r = registro_actual
        datos = request.get_json(silent=True) or {}
        if r is None or r["dueno"] != cliente() or r["id"] != datos.get("id") or r["fase"] != "capturando":
            return jsonify(ok=False, error="El registro ya terminó.")
        if accion == "foto":
            if r["guardar"].is_set() or (r["foto"] and r["foto"]["estado"] == "esperando"):
                return jsonify(ok=False, error="Ya hay una captura solicitada.")
            pose = next((p for p in POSES if p not in r["miniaturas"]), None)
            if pose is None:
                return jsonify(ok=False, error="Las capturas ya están completas.")
            ahora = time.monotonic()
            r["foto"] = {"estado": "esperando", "pose": pose, "causa": "-", "cuadros": 0,
                         "desde": ahora, "hasta": ahora + VENTANA_FOTO_MANUAL_S}
            return jsonify(ok=True)
        if accion == "guardar" and len(r["miniaturas"]) < POSES_MINIMAS:
            return jsonify(ok=False, error=f"Completa {POSES_MINIMAS} poses para guardar.")
        r[accion].set()
        if accion == "cancelar":
            r["fase"] = "cancelando"
    return jsonify(ok=True)


@app.get("/api/registro/pose/<id_reg>/<pose>")
def api_registro_pose(id_reg, pose):
    with LOCK_REGISTRO:
        r = registro_actual
        if r is None or r["dueno"] != cliente() or r["id"] != id_reg or pose not in r["miniaturas"]:
            abort(404)
        return Response(r["miniaturas"][pose], mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/banco")
def api_banco():
    datos = exigir_panel()
    personas = []
    with LOCK_BANCO:
        for nombre in lista_personas(datos):
            archivos = archivos_persona(datos, nombre)
            if archivos:
                t = max(ruta.stat().st_mtime for _, ruta, _ in archivos)
                personas.append({"nombre": nombre, "fecha": datetime.fromtimestamp(t).strftime("%d/%m/%Y"),
                                 "color": sum(m == "color" for m, _, _ in archivos),
                                 "ir": sum(m == "ir" for m, _, _ in archivos), "v": int(t)})
    return jsonify(personas)


@app.get("/foto/<nombre>")
def foto(nombre):
    datos = exigir_panel()
    carpeta = datos.registros
    with LOCK_BANCO:
        if nombre not in lista_personas(datos):
            abort(404)
        archivos = archivos_persona(datos, nombre)
        rutas = [carpeta / nombre / "_foto.jpg", carpeta / "_mini" / f"{nombre}.jpg"]
        rutas.extend(ruta for _, ruta, _ in archivos)
        for ruta in rutas:
            if ruta.is_file():
                return send_file(io.BytesIO(ruta.read_bytes()), mimetype="image/png" if ruta.suffix == ".png" else "image/jpeg",
                                 max_age=0)
    abort(404)


@app.post("/api/borrar")
def api_borrar():
    exigir_panel()
    nombre = limpiar_nombre((request.get_json(silent=True) or {}).get("nombre", ""))
    if not LOCK_MANUAL.acquire(blocking=False):
        return jsonify(ok=False, error="Espera a que termine la operación manual.")
    try:
        datos = exigir_panel()
        carpeta = datos.registros
        with LOCK_BANCO:
            if nombre not in lista_personas(datos):
                return jsonify(ok=False, error="No se encontró a esa persona.")
            rutas = (carpeta / nombre, carpeta / f"{nombre}.jpg", carpeta / "_mini" / f"{nombre}.jpg")
            temporal = Path(tempfile.mkdtemp(prefix="_borrado_", dir=carpeta))
            movidas = []
            try:
                for i, ruta in enumerate(rutas):
                    if ruta.exists():
                        copia = temporal / str(i)
                        ruta.replace(copia)
                        movidas.append((copia, ruta))
            except OSError:
                for copia, ruta in reversed(movidas):
                    copia.replace(ruta)
                temporal.rmdir()
                raise
            _banco_cache.pop(datos, None)
        sesion.retirar_persona(nombre)
        shutil.rmtree(temporal, ignore_errors=True)
        return jsonify(ok=True)
    except OSError:
        return jsonify(ok=False, error="No se pudo eliminar el registro completo.")
    finally:
        LOCK_MANUAL.release()


@app.get("/api/historial")
def api_historial():
    datos = exigir_panel()
    return jsonify(leer_csv(datos.historial)[-30:][::-1])


@app.post("/api/ingreso")
def api_ingreso():
    exigir_panel()
    if not LOCK_MANUAL.acquire(blocking=False):
        return jsonify(ok=False, error="Hay otra operación manual en curso.")
    try:
        datos = exigir_panel()
        msg = verificar_ingreso(cargar_banco(datos), demo_rgb=datos.demo_rgb)
        guardar_historial(datos, msg)
        return jsonify(ok=True, **msg)
    finally:
        LOCK_MANUAL.release()


def evaluar(tipo, esperado, msg):
    if msg["estado"] == "falla":
        return 0, "falla_camara"
    if tipo == "registrado":
        if msg["autorizado"] and msg["persona"] == esperado:
            return 1, "-"
        return 0, "confusion" if msg["autorizado"] else "falso_rechazo"
    if msg["autorizado"]:
        return 0, "suplantacion" if tipo in ("foto", "video") else "falsa_aceptacion"
    return 1, "-"


def wilson(aciertos, n, z=1.96):
    if n == 0:
        return None, None
    p = aciertos/n
    div = 1 + z*z/n
    centro = (p + z*z/(2*n))/div
    radio = z * (p*(1-p)/n + z*z/(4*n*n))**0.5/div
    return round(max(0, centro-radio)*100, 1), round(min(1, centro+radio)*100, 1)


def resumir(filas):
    n = len(filas)
    aciertos = sum(f["correcto"] == "1" for f in filas)
    tiempos = [float(f["tiempo_s"]) for f in filas if f["resultado"] in ("autorizado", "denegado") and f["tiempo_s"]]
    lo, hi = wilson(aciertos, n)

    def tasa(tipos, errores):
        sub = [f for f in filas if f["tipo"] in tipos and f["error"] != "falla_camara"]
        return round(100*sum(f["error"] in errores for f in sub)/len(sub), 1) if sub else None

    return {"n": n, "aciertos": aciertos, "exactitud": round(100*aciertos/n, 1) if n else None,
            "ic_bajo": lo, "ic_alto": hi,
            "frr": tasa(("registrado",), ("falso_rechazo",)),
            "confusion": tasa(("registrado",), ("confusion",)),
            "far": tasa(("desconocido",), ("falsa_aceptacion",)),
            "suplantacion": tasa(("foto", "video"), ("suplantacion",)),
            "tiempo_prom": round(sum(tiempos)/len(tiempos), 2) if tiempos else None}


LOCK_PRUEBA = threading.Lock()
prueba_actual = None
PRUEBA_ACTIVA = ("esperando", "verificando", "deteniendo")


def resumen_prueba(dueno):
    with LOCK_PRUEBA:
        p = prueba_actual
        if not p or p["dueno"] != dueno:
            return None
        proximo = p["siguiente"]
        return {k: p[k] for k in ("id", "fase", "muestras", "aciertos", "ultimo", "intervalo", "error")} | {
            "restante_ms": None if proximo is None else max(0, round((proximo-time.monotonic())*1000))}


def cancelar_prueba_activa(dueno=None):
    with LOCK_PRUEBA:
        p = prueba_actual
        if not p or (dueno is not None and p["dueno"] != dueno) or p["fase"] not in PRUEBA_ACTIVA:
            return False
        p.update(fase="deteniendo", siguiente=None)
        p["cancelar"].set()
        return True


def guardar_muestra_prueba(p, msg):
    correcto, error = evaluar(p["tipo"], p["esperado"], msg)
    fila = {"n": p["n_csv"] + 1, "fecha": fecha(), "hora": msg["hora"],
            "camara": cam.resumen()["fuente"], "escenario": p["escenario"], "tipo": p["tipo"],
            "esperado": p["esperado"], "resultado": msg["estado"], "detectado": msg["persona"],
            "causa": msg["causa"], "correcto": correcto, "error": error, "modo": msg["modo"],
            "similitud": msg["confianza"], "segundo": msg["segundo"], "relieve_mm": msg["relieve_mm"],
            "distancia_m": msg["distancia_m"], "tiempo_s": msg["tiempo_s"],
            "similitud_raw": msg["similitud_raw"], "segundo_raw": msg["segundo_raw"],
            "code_sha256": msg["code_sha256"]}
    guardar_fila(p["datos"].pruebas, CAMPOS_PRUEBA, fila)
    p["n_csv"] += 1
    p["muestras"] += 1
    p["aciertos"] += correcto
    p["ultimo"] = {"correcto": bool(correcto), "error": error, **msg}


def ejecutar_prueba_continua(p, banco):
    cancelar = p["cancelar"]
    proximo = time.monotonic()
    error = None
    try:
        while not cancelar.wait(max(0.0, proximo-time.monotonic())):
            with LOCK_PRUEBA:
                if cancelar.is_set():
                    break
                p.update(fase="verificando", siguiente=None)
            comienzo = time.monotonic()
            msg = verificar_ingreso(banco, TIEMPO_ESTABLE_VIAJE, TIEMPO_LIMITE_VIAJE, cancelar=cancelar,
                                    demo_rgb=p["datos"].demo_rgb)
            with LOCK_PRUEBA:
                if cancelar.is_set():
                    break
                guardar_muestra_prueba(p, msg)
                proximo = max(time.monotonic(), comienzo + p["intervalo"])
                p.update(fase="esperando", siguiente=proximo)
    except Exception:
        LOG.exception("Falló la prueba continua")
        error = "La prueba se detuvo por un error. Revisa la conexión y el archivo pruebas.csv."
    finally:
        sesion.prueba_finalizada(p["dueno"])
        with LOCK_PRUEBA:
            p.update(fase="detenida", siguiente=None, error=error)
        LOCK_MANUAL.release()


@app.post("/api/prueba")
@app.post("/api/prueba/iniciar")
def api_prueba():
    global prueba_actual
    exigir_panel()
    dueno = cliente()
    datos = request.get_json(silent=True) or {}
    escenario, tipo = datos.get("escenario", ""), datos.get("tipo", "")
    esperado = "desconocido" if tipo == "desconocido" else limpiar_nombre(datos.get("esperado", ""))
    intervalo = datos.get("intervalo")
    if escenario not in ESCENARIOS or tipo not in TIPOS or not esperado:
        return jsonify(ok=False, error="Selecciona escenario, tipo y persona.")
    if type(intervalo) is not int or intervalo not in INTERVALOS_MUESTRA:
        return jsonify(ok=False, error="Selecciona el intervalo entre muestras.")
    if not LOCK_MANUAL.acquire(blocking=False):
        return jsonify(ok=False, error="Hay otra captura o prueba en curso.")
    arranco = pausado = False
    try:
        banco_datos = sesion.datos_panel(dueno)
        if banco_datos is None:
            return jsonify(ok=False, error="La sesión ya terminó.")
        banco = cargar_banco(banco_datos)
        if not banco or (tipo != "desconocido" and esperado not in banco):
            return jsonify(ok=False, error="Selecciona un registro válido del banco.")
        p = {"dueno": dueno, "id": secrets.token_hex(8), "fase": "esperando",
             "escenario": escenario, "tipo": tipo, "esperado": esperado, "intervalo": intervalo,
             "datos": banco_datos,
             "cancelar": threading.Event(), "siguiente": time.monotonic(), "ultimo": None,
             "muestras": 0, "aciertos": 0, "n_csv": len(leer_csv(banco_datos.pruebas)), "error": None}
        hilo = threading.Thread(target=ejecutar_prueba_continua, args=(p, banco),
                                name="prueba-continua", daemon=True)
        with sesion.cond:
            pausado = sesion.pausar_para_prueba(dueno)
            if not pausado:
                return jsonify(ok=False, error="La sesión no está lista para iniciar una prueba.")
            with LOCK_PRUEBA:
                prueba_actual = p
                hilo.start()
                arranco = True
        return jsonify(ok=True, id=p["id"])
    except Exception:
        LOG.exception("No se pudo iniciar la prueba continua")
        with LOCK_PRUEBA:
            prueba_actual = None
        return jsonify(ok=False, error="No se pudo iniciar la prueba continua.")
    finally:
        if not arranco:
            if pausado:
                sesion.prueba_finalizada(dueno)
            LOCK_MANUAL.release()


@app.post("/api/prueba/parar")
def api_parar_prueba():
    exigir_panel()
    return jsonify(ok=cancelar_prueba_activa(cliente()))


@app.get("/api/metricas")
def api_metricas():
    datos = exigir_panel()
    filas = leer_csv(datos.pruebas)
    por_escenario = [{"escenario": e, **resumir(sub)} for e in ESCENARIOS
                     if (sub := [f for f in filas if f["escenario"] == e])]
    return jsonify(total=resumir(filas), escenarios=por_escenario,
                   opciones={"escenarios": ESCENARIOS, "tipos": TIPOS})


@app.get("/pruebas.csv")
def descargar_pruebas():
    datos = exigir_panel()
    nombre = "pruebas_rgb_demo.csv" if datos.demo_rgb else "pruebas_drive_start.csv"
    return exportar_csv(datos.pruebas, CAMPOS_PRUEBA, nombre)


@app.get("/historial.csv")
def descargar_historial():
    datos = exigir_panel()
    nombre = "historial_rgb_demo.csv" if datos.demo_rgb else "historial_drive_start.csv"
    return exportar_csv(datos.historial, CAMPOS_HISTORIAL, nombre)


@app.get("/viajes.csv")
def descargar_viajes():
    datos = exigir_panel()
    nombre = "viajes_rgb_demo.csv" if datos.demo_rgb else "viajes_drive_start.csv"
    return exportar_csv(datos.viajes, CAMPOS_VIAJE, nombre)


@app.post("/api/pruebas/reiniciar")
def reiniciar_pruebas():
    global prueba_actual
    exigir_panel()
    if not LOCK_MANUAL.acquire(blocking=False):
        return jsonify(ok=False, error="Detén la prueba en curso antes de reiniciar.")
    try:
        datos = exigir_panel()
        with LOCK_CSV:
            respaldar_pruebas(datos.pruebas, "respaldo")
        with LOCK_PRUEBA:
            prueba_actual = None
        return jsonify(ok=True)
    finally:
        LOCK_MANUAL.release()


# ── Interfaz de navegador ─────────────────────────────────────────────
PAGINA = r"""<!doctype html>
<html lang="es-MX">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#090d16">
<title>El Fantástico · Automated Dry Start</title>
<link rel="preload" href="/recursos/frente.webp" as="image">
<style>
@font-face{font-family:"Barlow Condensed";src:url("/recursos/barlow.woff2") format("woff2");font-weight:600;font-display:swap}
@font-face{font-family:"DM Sans";src:url("/recursos/dm-sans.woff2") format("woff2");font-weight:100 1000;font-display:swap}
/* Cambia aquí la paleta de la interfaz. La cámara se configura por separado. */
:root{
  color-scheme:dark;
  --bg:#080f1c; --surface:#111d31; --surface2:#17263e; --line:#2a405e;
  --text:#f2f7ff; --muted:#aebfda; --quiet:#869cbb;
  --blue:#5498ff; --blue-dark:#315edb; --ice:#91d9ff; --verde:#73e5bc;
  --green:var(--verde); --amber:#ffd087; --red:#ff9ea4; --radius:18px;
}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;min-width:300px;background:var(--bg);color:var(--text);font:15px/1.5 "DM Sans",system-ui,sans-serif}
button,input,select{font:inherit}
button,a{touch-action:manipulation}
button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #a8ccff;outline-offset:4px}
button:disabled{opacity:.45;cursor:default}
h1,h2,h3,p{margin:0}
h2{font-size:20px;letter-spacing:-.02em}
a{color:inherit}
.weak{color:var(--muted)}
.mono{font-variant-numeric:tabular-nums}
.top{height:72px;border-bottom:1px solid #202b3e;position:relative;z-index:1;background:color-mix(in srgb,var(--bg) 86%,#1d2e49)}
.top-actions{display:flex;align-items:center;gap:10px}
.top-inner{max-width:1520px;margin:auto;padding:0 clamp(18px,4vw,62px);height:100%;display:flex;align-items:center;justify-content:space-between;gap:16px}
.brand{display:flex;align-items:center;gap:12px;font-weight:700;letter-spacing:-.02em}
.brand-icon{width:37px;height:37px;display:grid;place-items:center;border:1px solid #4564a0;border-radius:12px;background:linear-gradient(145deg,#223d74,#132247);box-shadow:0 0 21px #3b78ff24;color:#c4dfff}
.brand-icon::after{content:"";width:11px;height:11px;border:2px solid currentColor;border-radius:3px;transform:rotate(45deg);box-shadow:0 0 10px #93c7ff81}
.chip{display:inline-flex;align-items:center;gap:8px;border:1px solid #30405a;border-radius:999px;padding:7px 12px;color:#d4dff1;background:#131b2b;font-size:12px;font-weight:650;white-space:nowrap}
.dot{width:7px;height:7px;border-radius:50%;background:var(--quiet);flex:none}
.chip[data-tone="good"] .dot{background:var(--green);box-shadow:0 0 10px #70e6bb85}
.chip[data-tone="warn"] .dot{background:var(--amber);box-shadow:0 0 10px #ffca7963}
.chip[data-tone="busy"] .dot{background:var(--ice);box-shadow:0 0 10px #8cc9ff85}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:9px;min-height:42px;padding:9px 16px;border:1px solid #384963;border-radius:10px;background:#161f30;color:#e5eeff;text-decoration:none;font-weight:700;font-size:13px;white-space:nowrap;cursor:pointer;transition:background .18s,border-color .18s,box-shadow .18s,transform .18s}
.btn:hover:not(:disabled){background:#22324d;border-color:#6b8abb}
.btn:active:not(:disabled){transform:translateY(1px)}
.btn.primary{border-color:#7a9fff;background:linear-gradient(135deg,var(--blue),var(--blue-dark));color:white;box-shadow:0 5px 22px #386cff33}
.btn.primary:hover:not(:disabled){filter:brightness(1.13);background:linear-gradient(135deg,var(--blue),var(--blue-dark));box-shadow:0 7px 26px #386cff50}
.btn.danger{color:#ffb7bd;border-color:#6a3f50;background:#281b28}
.btn.danger:hover:not(:disabled){background:#3f2434;border-color:#d37b88}
.btn.quiet{background:transparent;color:#b3c1d7}
.btn-icon{font-size:16px;line-height:1}
.landing{position:relative;isolation:isolate;display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:calc(100svh - 72px);padding:32px 0 32px;overflow:hidden;background:radial-gradient(ellipse 66% 64% at 50% 42%,#1b355c 0%,#0e1b32 51%,var(--bg) 87%)}
.title-block{z-index:2;text-align:center;padding:0 18px}
.title-block h1{font:600 clamp(66px,9.8vw,142px)/.81 "Barlow Condensed","Arial Narrow",sans-serif;letter-spacing:-.038em;color:#f5f8ff;text-shadow:0 12px 60px #548cff29}
.title-block p{margin-top:18px;font-size:clamp(13px,1.4vw,17px);font-weight:550;color:#b0c1dc}
.stage{width:min(1210px,100%);height:clamp(255px,48svh,515px);position:relative;display:grid;place-items:center;margin:4px auto 13px;isolation:isolate}
.stage::before{content:"";position:absolute;inset:10% 8%;background:radial-gradient(ellipse at center,#345a9c55,transparent 70%);pointer-events:none}
.car-frame{position:relative;width:min(74vw,720px,66svh)}
.car-frame img{display:block;width:100%;height:auto;user-select:none;pointer-events:none}
.landing-actions{width:min(1320px,100%);padding:0 clamp(18px,4vw,56px);margin-top:-1px;display:grid;grid-template-columns:1fr minmax(175px,450px) 1fr;gap:12px;align-items:end;z-index:4}
.ajuste-camara{grid-column:1;max-width:270px;display:grid;gap:7px}
.ajuste-camara small{color:var(--muted);font-size:12px}
.start-center{grid-column:2;text-align:center;display:grid;justify-items:center;gap:10px}
.start-center .start{padding:13px 29px;min-height:54px;border-radius:12px;min-width:176px;font-size:16px}
#entrada-registrar{grid-column:3;justify-self:end;align-self:start;margin-top:6px;background:#111c31d9}
#entrada-registrar:hover{background:#233453}
#entrada-estado{min-height:24px;color:#b5c6e0;font-size:13px}
#entrada-estado[data-tone="warn"]{color:var(--amber)}
#entrada-estado[data-tone="good"]{color:var(--green)}
#entrada-estado[data-tone="bad"]{color:var(--red)}
.panel{max-width:1430px;margin:auto;padding:34px clamp(18px,4vw,58px) 65px}
.panel-title,.card-heading,.dialog-top,.flex-between{display:flex;align-items:center;justify-content:space-between;gap:12px}
.panel-title{margin-bottom:24px}
.panel-title h1{font-size:clamp(27px,4vw,41px);letter-spacing:-.055em;line-height:1.09;margin-top:7px}
.eyebrow{color:var(--ice);font-size:13px;font-weight:750}
.console-grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(300px,1fr);gap:18px;align-items:start}
#pruebas{grid-column:1/-1}
.panel-bottom{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.18fr);gap:18px;margin-top:18px}
.panel-bottom .table-wrap{max-height:284px}
@media(min-width:901px){
  #pruebas .table-wrap{max-height:255px}
  #pruebas .form-line{grid-template-columns:repeat(4,minmax(0,1fr))}
}
.shutdown{min-height:calc(100svh - 72px);display:grid;place-items:center;padding:25px;background:radial-gradient(ellipse 67% 70% at 50% 46%,#1a3659,var(--bg) 75%)}
.shutdown-card{text-align:center;width:min(520px,100%);padding:25px}
.shutdown-card h1{font-size:clamp(25px,5vw,35px);line-height:1.15;letter-spacing:-.035em}
.shutdown-card p{margin-top:12px;color:var(--muted)}
.shutdown-card #cierre-detalle{color:var(--amber);font-weight:700}
.card{min-width:0;border:1px solid var(--line);background:var(--surface);border-radius:var(--radius);padding:19px}
.card-heading{margin-bottom:14px}
.view{position:relative;display:grid;place-items:center;aspect-ratio:16/7.6;background:radial-gradient(ellipse at 50% 52%,#182947,#080e1a 70%);border:1px solid #25334b;border-radius:12px;overflow:hidden;isolation:isolate}
.view::after{content:"";position:absolute;inset:12% 19%;border:1px solid #7c9ac240;pointer-events:none;z-index:-1}
.view img{width:100%;height:100%;inset:0;object-fit:contain;position:absolute;display:block}
.view img:not([src]){display:none}
.view .placeholder{z-index:2;text-align:center;color:#b3c5e1;font-size:13px;padding:12px 15px;background:#0d1525db;border-radius:8px;max-width:80%}
.seg{display:flex;gap:3px;background:#0b1220;border:1px solid #26344c;border-radius:9px;padding:3px}
.seg button{border:0;background:transparent;color:var(--muted);border-radius:6px;padding:5px 9px;font-size:12px;font-weight:700;cursor:pointer}
.seg button[aria-pressed="true"]{color:#e9f0ff;background:#243657}
.readouts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:12px}
.readout{border:1px solid #273449;border-radius:9px;padding:8px 10px;background:#0e1625}
.readout span{display:block;color:var(--muted);font-size:11px}
.readout strong{font-size:14px;white-space:nowrap}
.continuity{position:relative;overflow:hidden}
.timer-row{display:grid;grid-template-columns:1fr auto;gap:14px;align-items:center;margin:7px 0 12px}
.timer{font:600 clamp(44px,6vw,76px)/.8 "Barlow Condensed","Arial Narrow",sans-serif;letter-spacing:-.02em;color:#e9f3ff;text-align:right}
.timer small{font:650 16px "DM Sans",sans-serif;color:var(--muted);margin-left:4px}
.alert{background:#2f261d;color:#ffd698;border:1px solid #6b5434;border-radius:9px;padding:9px 11px;font-size:13px;margin:0 0 10px}
.ultima-lectura{display:flex;align-items:center;justify-content:space-between;gap:12px;color:var(--muted);font-size:12px;margin-top:14px}
.ultima-lectura strong{color:#dce8ff;font-weight:650;text-align:right}
.manual-result{margin-top:10px;color:var(--muted);font-size:13px}
.manual-result[data-tone="good"]{color:var(--green)}
.manual-result[data-tone="bad"]{color:var(--red)}
.actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.form-line{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px;align-items:end}
.form-line .actions{grid-column:1/-1}
.ajuste-viaje{display:grid;grid-template-columns:minmax(110px,1fr) auto;align-items:end;gap:8px;margin:11px 0}
.ajuste-viaje .actions{justify-content:flex-end}
.ajuste-viaje label{min-width:min(160px,100%)}
.ajuste-viaje select{height:36px}
.muestras-prueba{margin-top:11px;display:flex;flex-wrap:wrap;gap:6px 15px;justify-content:space-between;
  border:1px solid var(--line);background:#101c30;border-radius:9px;padding:9px 11px;color:var(--muted);font-size:13px}
.muestras-prueba strong{color:var(--text)}
.muestras-prueba[data-tone="busy"]{border-color:#4973ab}
.registro-foto{margin:0 0 8px;color:var(--muted);font-size:12px}
.registro-foto[data-tone="good"]{color:var(--green)}
.registro-foto[data-tone="bad"]{color:var(--red)}
#form-registro .actions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
#tomar-foto{border-color:#527bb9;background:#223b5d;color:#d2e8ff}
#tomar-foto:hover:not(:disabled){background:#2b4c76;border-color:#82a8e6}
.view{contain:paint}
label.field{display:grid;gap:5px;font-size:12px;font-weight:700;color:#bbc8de}
input,select{min-width:0;width:100%;height:42px;padding:7px 10px;border:1px solid #33445f;border-radius:9px;background:#0c1423;color:var(--text)}
input::placeholder{color:#8b9ab5}
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin-top:13px}
.kpis .readout strong{font-size:22px;color:#dceaff}
.table-wrap{overflow:auto;margin-top:13px}
table{width:100%;border-collapse:collapse;text-align:left;white-space:nowrap;font-size:13px}
th,td{padding:9px 10px;border-bottom:1px solid #28354a}
th{color:#bac9e0;font-weight:700;font-size:12px}
td{color:#e2eaf9}
td.empty{white-space:normal;color:var(--muted);padding:16px 10px}
#personas{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}
.persona{display:grid;grid-template-columns:51px 1fr auto;gap:11px;align-items:center;border:1px solid #30415a;border-radius:11px;padding:10px;background:#0d1625}
.persona strong,.persona small{display:block;overflow-wrap:anywhere}
.persona small{color:var(--muted);font-size:11px}
.persona img{width:51px;height:51px;border-radius:8px;object-fit:cover;background:#202e46}
.persona button{min-height:32px;padding:5px 8px;font-size:11px}
dialog{border:1px solid #435b80;border-radius:20px;padding:22px;background:linear-gradient(145deg,#172338,#101725 70%);color:var(--text);width:min(960px,calc(100% - 30px));max-height:calc(100svh - 36px);overflow:auto;box-shadow:0 26px 120px #000a}
dialog::backdrop{background:#050a14ba}
.dialog-top{margin-bottom:15px}
.dialog-top h2{font-size:25px}
.dialog-top p{font-size:13px;color:var(--muted);margin-top:3px}
.dialog-grid{display:grid;grid-template-columns:1.1fr 1fr;gap:16px;align-items:start}
.dialog-grid .view{aspect-ratio:4/3}
.dialog-form{margin-bottom:10px}
.poses{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;margin:12px 0}
.pose{display:grid;place-items:center;gap:3px;min-height:62px;border:1px solid #314363;border-radius:8px;padding:4px;color:#b4c3db;background:#111b2d;font-size:10px;font-weight:700;text-align:center}
.pose i{font:700 19px/1 "DM Sans",sans-serif;color:#85a7e2}
.pose.objetivo{border-color:#729de7;background:#1c3152;color:#e1efff}
.reg-medicion{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:9px}
.reg-medicion strong{font-variant-numeric:tabular-nums}
.pose.done{color:#a3f3d2;border-color:#3d9e82;background:#17302f}
.pose img{width:31px;height:31px;object-fit:cover;border-radius:5px}
.progress{height:7px;border-radius:20px;background:#293951;overflow:hidden;margin:8px 0}
.progress span{display:block;height:100%;width:0;background:linear-gradient(90deg,#598eff,#79dfc6);transition:width .2s}
#registro-mensaje{font-size:13px;min-height:40px;color:#c9daef}
#registro-mensaje[data-tone="bad"]{color:var(--red)}
#registro-mensaje[data-tone="good"]{color:var(--green)}
.toast{position:fixed;z-index:7;right:20px;bottom:20px;background:#1a2941;border:1px solid #536e98;color:#edf4ff;border-radius:10px;padding:11px 15px;max-width:min(460px,calc(100vw - 40px));box-shadow:0 9px 27px #0008}
.toast[data-tone="bad"]{background:#352334;border-color:#7b4a5d}
@media(max-width:900px){
  .console-grid{grid-template-columns:1fr}
  .panel-bottom{grid-template-columns:1fr}
  .form-line{grid-template-columns:repeat(2,minmax(0,1fr))}
  .car-frame{width:min(80vw,670px)}
}
@media(max-width:620px){
  .top{height:62px}.top-inner{padding:0 14px}.brand{font-size:13px;gap:8px}.brand-icon{width:30px;height:30px}
  .top .chip{padding:5px 6px;font-size:10px}.top-actions{gap:5px}#cerrar-sistema{font-size:11px;min-height:33px;padding:4px 7px}.shutdown{min-height:calc(100svh - 62px)}
  .landing{min-height:calc(100svh - 62px);padding:32px 0 25px}
  .title-block h1{font-size:clamp(61px,15vw,91px)}
  .title-block p{margin-top:13px}
  .stage{height:clamp(202px,40svh,340px);margin:0 auto 4px}.car-frame{width:92vw}
  .landing-actions{grid-template-columns:1fr;gap:10px}.start-center,#entrada-registrar{grid-column:1}
  .ajuste-camara{justify-self:center;width:min(270px,100%)}
  #entrada-registrar{justify-self:end;margin-top:0}
  .panel{padding-top:24px}.panel-title{align-items:start}.panel-title .btn{padding:8px 10px}
  .dialog-grid,.ajuste-viaje{grid-template-columns:1fr}.card{padding:14px}.seg button{padding:5px 5px}.ajuste-viaje .actions{justify-content:flex-start}
  .dialog-grid .view{aspect-ratio:16/8.8}
  .form-line,.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
  .actions .btn{padding:7px 10px;min-height:37px}
  dialog{padding:15px}
}
@media(prefers-reduced-motion:reduce){
  *,*::after,*::before{animation-duration:.01ms!important;animation-delay:0ms!important;transition:none!important}
}
</style>
</head>
<body>
<header class="top">
  <div class="top-inner">
    <div class="brand"><span class="brand-icon" aria-hidden="true"></span>Automated Dry Start</div>
    <div class="top-actions">
      <span id="sensor" class="chip" data-tone="busy"><span class="dot" aria-hidden="true"></span><span id="sensor-text">Conectando cámara</span></span>
      <button id="cerrar-sistema" type="button" class="btn quiet">Cerrar sistema</button>
    </div>
  </div>
</header>
<main>
  <section id="entrada" class="landing" aria-labelledby="titulo">
    <div class="title-block">
      <h1 id="titulo">El Fantástico</h1>
      <p>Acceso del conductor</p>
    </div>
    <div class="stage">
      <div class="car-frame">
        <img class="car" src="/recursos/frente.webp" alt="Vista frontal de El Fantástico con su wrap de circuitos azules">
      </div>
    </div>
    <div class="landing-actions">
      <div class="ajuste-camara">
        <label class="field">Cámara
          <select id="fuente-camara" aria-describedby="camara-detalle" disabled>
            <option value="auto">Automática</option>
            <option value="l515">RealSense L515</option>
            <option value="webcam">Webcam RGB</option>
          </select>
        </label>
        <label id="campo-indice-camara" class="field" hidden>Índice de webcam
          <input id="indice-camara" type="number" min="0" max="99" step="1" value="0" inputmode="numeric">
          <span>Prueba 0, 1 o 2 según el orden de tu equipo.</span>
        </label>
        <small id="camara-detalle">Automática busca la L515 y después una webcam.</small>
      </div>
      <div class="start-center">
        <button id="iniciar" class="btn primary start" type="button" disabled><span class="btn-icon" aria-hidden="true">▸</span><span>Iniciar</span></button>
        <button id="cancelar-reinicio" class="btn quiet" type="button" hidden>Cancelar verificación</button>
        <p id="entrada-estado" role="status" aria-live="polite">Buscando una cámara disponible…</p>
      </div>
      <button id="entrada-registrar" class="btn" type="button" disabled><span class="btn-icon" aria-hidden="true">＋</span> Registrar persona</button>
    </div>
  </section>

  <section id="panel" class="panel" aria-labelledby="conductor-titulo" hidden>
    <div class="panel-title">
      <div><p class="eyebrow">El Fantástico</p><h1 id="conductor-titulo" tabindex="-1">Sesión del conductor</h1>
        <p id="modo-panel-rgb" class="weak" hidden>Demo RGB · Reconocimiento 2D. La comprobación de relieve requiere la L515.</p>
      </div>
      <button id="salir" class="btn quiet" type="button">Finalizar sesión <span aria-hidden="true">→</span></button>
    </div>
    <div class="console-grid">
      <section class="card" aria-labelledby="vision-titulo">
        <div class="card-heading">
          <h2 id="vision-titulo">Cámara de cabina</h2>
          <div class="seg" aria-label="Vista de la cámara">
            <button id="vision-normal" aria-pressed="true" type="button">Color RGB</button>
            <button id="vision-ir" aria-pressed="false" type="button">IR</button>
            <button id="vision-profundidad" aria-pressed="false" type="button">Profundidad</button>
          </div>
        </div>
        <div class="view">
          <img id="video-panel" alt="Vista en vivo del área del conductor">
          <span id="video-aviso" class="placeholder">Conectando cámara</span>
        </div>
        <div class="readouts">
          <div class="readout"><span>Sensor de imagen</span><strong id="vision">—</strong></div>
          <div class="readout"><span>Distancia facial</span><strong id="distancia">—</strong></div>
          <div class="readout"><span>Relieve facial</span><strong id="relieve">—</strong></div>
        </div>
      </section>
      <section class="card continuity" aria-labelledby="continuidad-titulo">
        <div class="card-heading">
          <h2 id="continuidad-titulo">Verificación continua</h2>
          <span id="ver-chip" class="chip" data-tone=""><span class="dot" aria-hidden="true"></span><span id="ver-chip-text">Listo</span></span>
        </div>
        <p id="aviso-viaje" class="alert" role="status" hidden></p>
        <div class="timer-row">
          <div><p id="timer-etiqueta">Viaje sin iniciar</p><p class="weak" id="intervalos"></p></div>
          <div class="timer mono" aria-hidden="true"><span id="cuenta">—</span><small id="cuenta-unidad">s</small></div>
        </div>
        <div class="ajuste-viaje">
          <label class="field">Intervalo del viaje <select id="intervalo-viaje"></select></label>
          <div class="actions">
            <button id="iniciar-viaje" class="btn primary" type="button">Iniciar viaje · 5 s</button>
            <button id="reanudar-viaje" class="btn primary" type="button" hidden>Reanudar viaje</button>
            <button id="detener-viaje" class="btn quiet" type="button" hidden>Detener viaje</button>
          </div>
        </div>
        <div class="readouts">
          <div class="readout"><span>Verificaciones</span><strong id="n-ver">0</strong></div>
          <div class="readout"><span>Fallas seguidas</span><strong id="n-falla">0</strong></div>
          <div class="readout"><span>Fiabilidad del viaje</span><strong id="n-exito">—</strong></div>
        </div>
        <div class="ultima-lectura"><span>Última lectura</span><strong id="ultima-lectura">—</strong></div>
      </section>
      <section id="pruebas" class="card" aria-labelledby="pruebas-titulo">
        <div class="card-heading">
          <h2 id="pruebas-titulo">Pruebas de fiabilidad</h2>
          <div class="actions">
            <a class="btn" href="/pruebas.csv"><span aria-hidden="true">↓</span> Descargar CSV</a>
            <button id="reiniciar-pruebas" class="btn quiet" type="button">Reiniciar</button>
          </div>
        </div>
        <form id="form-prueba" class="form-line">
          <label class="field">Escenario <select id="escenario" required></select></label>
          <label class="field">Tipo <select id="tipo" required></select></label>
          <label class="field" id="persona-esperada-label">Persona esperada <select id="persona-esperada" required></select></label>
          <label class="field">Intervalo de prueba <select id="intervalo-prueba" required></select></label>
          <div class="actions">
            <button id="ejecutar-prueba" class="btn primary" type="submit">Iniciar prueba continua</button>
            <button id="detener-prueba" class="btn danger" type="button" disabled>Detener prueba</button>
          </div>
        </form>
        <div class="muestras-prueba mono" id="prueba-sesion" hidden>
          <strong id="prueba-fase"></strong><span id="prueba-muestras"></span>
        </div>
        <p id="prueba-resultado" class="manual-result" role="status" hidden></p>
        <div id="kpis" class="kpis"></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Escenario</th><th>Pruebas</th><th>Exactitud</th><th>Falso rechazo</th><th>Falsa aceptación</th><th>Suplantación</th><th>Tiempo medio</th></tr></thead>
            <tbody id="tabla-pruebas"><tr><td colspan="7" class="empty">Sin pruebas registradas.</td></tr></tbody>
          </table>
        </div>
      </section>
    </div>
    <div class="panel-bottom">
      <section id="banco" class="card" aria-labelledby="banco-titulo">
        <div class="card-heading"><h2 id="banco-titulo">Banco de conductores</h2><button id="panel-registrar" class="btn primary" type="button">＋ Registrar persona</button></div>
        <div id="personas"></div>
      </section>

      <section id="historial" class="card" aria-labelledby="historial-titulo">
        <div class="card-heading">
          <h2 id="historial-titulo">Historial de acceso</h2>
          <div class="actions"><a class="btn" href="/historial.csv">↓ CSV de ingresos</a><a class="btn" href="/viajes.csv">↓ CSV de viajes</a></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Fecha y hora</th><th>Resultado</th><th>Persona</th><th>Similitud</th><th>Duración</th></tr></thead>
            <tbody id="tabla-historial"><tr><td colspan="5" class="empty">Aún no hay ingresos.</td></tr></tbody>
          </table>
        </div>
      </section>
    </div>
  </section>

  <section id="cierre" class="shutdown" aria-labelledby="cierre-titulo" hidden>
    <div class="card shutdown-card">
      <h1 id="cierre-titulo" tabindex="-1">Sistema detenido</h1>
      <p id="cierre-detalle" role="alert"></p>
      <p>Vuelve a ejecutar el comando en la terminal para arrancar la cámara y abrir el sistema.</p>
    </div>
  </section>
</main>

<dialog id="registro" aria-labelledby="registro-titulo">
  <div class="dialog-top">
    <div><h2 id="registro-titulo">Registrar persona</h2><p id="rango">Mantén el rostro dentro de la guía. Puedes empezar cerca o desde el asiento.</p></div>
    <button id="cerrar-registro" class="btn quiet" type="button" aria-label="Cerrar registro">✕</button>
  </div>
  <div class="dialog-grid">
    <div>
      <div class="view">
        <img id="video-registro" alt="Vista para el registro de rostro">
        <span id="registro-video-aviso" class="placeholder">Conectando cámara</span>
      </div>
      <div class="reg-medicion">
        <div class="readout"><span>Distancia facial</span><strong id="registro-distancia">—</strong></div>
        <div class="readout"><span>Rango configurado</span><strong id="registro-rango">—</strong></div>
      </div>
    </div>
    <div>
      <form id="form-registro">
        <div class="dialog-form">
          <label class="field">Nombre <input id="nombre" placeholder="Nombre de la persona" maxlength="30" autocomplete="off" required></label>
        </div>
        <div class="actions">
          <button id="registrar" class="btn primary" type="submit">Iniciar captura</button>
          <button id="tomar-foto" class="btn" type="button" disabled>Tomar foto</button>
          <button id="parar-registro" class="btn danger" type="button" disabled>Cancelar registro</button>
          <button id="guardar-registro" class="btn" type="button" disabled>Guardar poses</button>
        </div>
      </form>
      <div id="poses" class="poses" aria-label="Poses capturadas"></div>
      <div class="flex-between">
        <span class="weak mono" id="progreso-registro">0 de 6 poses</span>
        <span class="weak mono" id="tiempo-registro"></span>
      </div>
      <div class="progress" aria-hidden="true"><span id="barra-registro"></span></div>
      <p id="registro-mensaje" role="status">Mira al frente desde tu postura habitual para iniciar.</p>
      <p id="registro-foto" class="registro-foto" role="status" hidden></p>
    </div>
  </div>
</dialog>
<div id="toast" class="toast" role="status" hidden></div>
<script>
"use strict";
const $ = id => document.getElementById(id);
const nombresPose = [
  ["frente","◎","Inicial"],["izquierda","←","Izquierda"],["derecha","→","Derecha"],
  ["arriba","↑","Arriba"],["abajo","↓","Abajo"],["otra_distancia","↔","Otra distancia"]
];
const vistas = {rgb:"/video_rgb", ir:"/video_ir", prof:"/video_prof"};
const causas = {
  sin_rostro:"No se ve el rostro.", fuera_de_zona:"Coloca el rostro en el área del conductor.",
  fuera_de_rango:"El rostro está fuera del intervalo de distancia.",
  rostro_recortado:"Mueve el rostro un poco hacia atrás o al centro para encuadrarlo completo.",
  rasgos_insuficientes:"Deja visibles los ojos y la nariz para comprobar la identidad.",
  rostro_pequeno:"El rostro tiene pocos píxeles a esta distancia.",
  varios_rostros:"Hay varios rostros en la zona del conductor.",
  poca_luz:"Hay poca luz para el reconocimiento.",
  baja_calidad:"La imagen facial tiene poco detalle. Mantén el rostro estable.",
  sin_profundidad:"Faltan datos de profundidad en el rostro.",
  profundidad_inestable:"Asegura que la cámara pueda ver los ojos y la nariz con relieve.",
  suplantacion:"El relieve facial parece plano o inconsistente.",
  sin_plantillas:"No hay plantillas para el sensor de imagen actual.",
  desconocido:"El rostro no coincide con el banco de personas.",
  ambiguo:"La coincidencia entre identidades es ambigua.",
  otro_conductor:"El rostro pertenece a otro conductor registrado.",
  pose_inicial_oblicua:"Gira un poco hacia la cámara hasta que se vean ambos ojos.",
  persona_cambio:"Vuelve a mostrar el mismo rostro del comienzo del registro.",
  falla_camara:"La cámara seleccionada no está disponible.",
  sin_registros:"No hay plantillas utilizables. Registra a una persona.",
  registro_eliminado:"El registro de esa persona se eliminó.",
  inestable:"No hubo suficientes cuadros consecutivos.",
  error_proceso:"La verificación no pudo completarse."
};
const erroresPrueba = {
  falso_rechazo:"Falso rechazo", confusion:"Identidad incorrecta", falla_camara:"Falla de cámara",
  falsa_aceptacion:"Falsa aceptación", suplantacion:"Suplantación aceptada"
};
const estados = {autorizado:"Autorizado",denegado:"Denegado",sin_rostro:"Sin rostro",falla:"Falla de cámara"};
const esc = valor => String(valor ?? "").replace(/[&<>"']/g, x => ({
  "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
})[x]);
const txt = (id, t) => {if ($(id).textContent !== String(t)) $(id).textContent = t;};
const pct = t => t === null || t === undefined ? "—" : `${t} %`;
const descripcion = causa => causas[causa] || "No se pudo confirmar la identidad.";
const nombreIntervalo = segundos => ({60:"1 min",90:"1 min 30 s",120:"2 min"})[segundos] || segundos + " s";
const cantidad = (n, unidad) => `${n} ${unidad}${n === 1 ? "" : "s"}`;
const fasesPrueba = ["verificando","esperando","deteniendo"];
let datos = null;
let accionAcceso = false;
let accionCamara = false;
let textoEntrada = "";
let tonoEntrada = "bad";
let vistaPanel = "rgb";
let sistemaDetenido = false;
let sesionPanel = null;
let accionPrueba = false;
let accionIntervalo = false;
let accionViaje = false;
let audioInicio = null;
let ultimaMuestra = "";
let fotoSolicitada = false;
let idRegistro = null;
let esperandoAccionRegistro = false;
let altaEnCurso = null;
let cerrarAlCancelar = false;
let poseRender = "";
let miniaturaRegistro = new Map();
let avisoTimer;

async function api(ruta, cuerpo){
  const opciones = {cache:"no-store"};
  if (cuerpo !== undefined){
    opciones.method = "POST";
    opciones.headers = {"Content-Type":"application/json"};
    opciones.body = JSON.stringify(cuerpo);
  }
  const r = await fetch(ruta, opciones);
  if (!r.ok) throw Error(r.status === 403 ? "El panel requiere una sesión autorizada." : "El servidor no pudo completar la solicitud.");
  return r.json();
}
function toast(mensaje, malo=false){
  clearTimeout(avisoTimer);
  $("toast").hidden = false;
  $("toast").dataset.tone = malo ? "bad" : "good";
  txt("toast", mensaje);
  avisoTimer = setTimeout(() => $("toast").hidden = true, 4600);
}
function reporte(id, texto, tono){
  $(id).hidden = !texto;
  $(id).dataset.tone = tono;
  txt(id, texto);
}
function prepararSonido(){
  const Contexto = window.AudioContext || window.webkitAudioContext;
  if (!Contexto) return Promise.resolve(null);
  try{
    audioInicio ||= new Contexto();
    return audioInicio.resume().then(() => audioInicio, () => null);
  }catch(_){
    return Promise.resolve(null);
  }
}
function sonarArranque(contexto){
  if (!contexto || contexto.state !== "running") return;
  const t = contexto.currentTime + .02;
  const salida = contexto.createGain();
  const filtro = contexto.createBiquadFilter();
  filtro.type = "lowpass";
  filtro.frequency.setValueAtTime(420,t);
  filtro.frequency.exponentialRampToValueAtTime(1160,t+.42);
  filtro.frequency.exponentialRampToValueAtTime(380,t+.72);
  filtro.connect(salida);
  salida.connect(contexto.destination);
  salida.gain.setValueAtTime(0,t);
  salida.gain.linearRampToValueAtTime(.14,t+.13);
  salida.gain.linearRampToValueAtTime(.10,t+.45);
  salida.gain.exponentialRampToValueAtTime(.0001,t+.73);
  for (const [factor, volumen, forma] of [[1,.62,"sine"],[2.06,.26,"triangle"],[3.92,.12,"sine"]]){
    const oscilador = contexto.createOscillator();
    const ganancia = contexto.createGain();
    oscilador.type = forma;
    ganancia.gain.value = volumen;
    oscilador.frequency.setValueAtTime(67*factor,t);
    oscilador.frequency.exponentialRampToValueAtTime(156*factor,t+.46);
    oscilador.frequency.exponentialRampToValueAtTime(115*factor,t+.73);
    oscilador.connect(ganancia).connect(filtro);
    oscilador.onended = () => { oscilador.disconnect(); ganancia.disconnect(); };
    oscilador.start(t);
    oscilador.stop(t+.74);
    if (factor === 1) oscilador.addEventListener("ended", () => { filtro.disconnect(); salida.disconnect(); }, {once:true});
  }
}
function fuenteImg(id, ruta, flujo){
  const img = $(id);
  const origen = ruta ? ruta + "?flujo=" + flujo : "";
  if (img.dataset.ruta === origen) return;
  img.dataset.ruta = origen;
  if (origen) img.src = origen + "&vista=" + Date.now();
  else img.removeAttribute("src");
}
function cambiarVistas(){
  const disponible = !sistemaDetenido && Boolean(datos?.camara);
  const enRegistro = $("registro").open;
  const enPanel = !$("panel").hidden;
  const objetivo = disponible && enRegistro ? "registro" : disponible && enPanel ? vistaPanel : "";
  fuenteImg("video-panel", vistas[objetivo], datos?.flujo_camara);
  fuenteImg("video-registro", objetivo === "registro" ? "/video" : "", datos?.flujo_camara);
  for (const id of ["video-aviso", "registro-video-aviso"]){
    $(id).hidden = disponible;
    if (!disponible) txt(id, datos?.aviso || "Conectando cámara");
  }
}
function actualizarSensor(){
  const e = datos;
  $("sensor").dataset.tone = e.camara && e.profundidad ? "good" : e.camara ? "warn" : "busy";
  txt("sensor-text", e.camara ? (e.demo_rgb ? e.fuente + " · Demo" : e.fuente) : "Cámara en espera");
  $("sensor").title = e.controlador_camara || e.fuente;
  txt("vision", e.vision === "ir" ? "Infrarrojo" : "Color RGB");
  const distancia = e.distancia_m === null ? "—" : `${e.distancia_m.toFixed(2)} m`;
  txt("distancia", distancia);
  txt("registro-distancia", distancia);
  txt("registro-rango", e.demo_rgb ? "Sin profundidad" : `${e.distancia_min.toFixed(2)}–${e.distancia_max.toFixed(2)} m`);
  txt("relieve", e.relieve_mm === null ? "—" : `${e.relieve_mm.toFixed(1)} mm`);
  $("modo-panel-rgb").hidden = !e.demo_rgb;
  $("vision-ir").disabled = !e.infrarrojo;
  $("vision-profundidad").disabled = !e.profundidad;
  if ((vistaPanel === "ir" && !e.infrarrojo) || (vistaPanel === "prof" && !e.profundidad)){
    seleccionarVista("rgb");
  }
}
function actualizarSelector(e){
  const tipo = $("fuente-camara");
  const indice = $("indice-camara");
  const bloqueado = accionCamara || accionAcceso || $("registro").open
    || !["inicio","denegado"].includes(e.sesion.fase);
  tipo.disabled = bloqueado;
  indice.disabled = bloqueado;
  if (!accionCamara){
    const [fuente, numero] = e.seleccion_camara.split(":");
    tipo.value = fuente;
    if (numero !== undefined) indice.defaultValue = numero;
    if (document.activeElement !== indice) indice.value = indice.defaultValue;
    $("campo-indice-camara").hidden = fuente !== "webcam";
  }
  const modo = e.demo_rgb ? "Demo RGB. Usa luz suficiente y registra a la persona en este modo."
    : tipo.value === "auto" ? "Automática busca la L515 y después una webcam." : "Modo de profundidad RealSense.";
  txt("camara-detalle", modo);
}
async function seleccionarCamara(){
  if (accionCamara) return;
  const tipo = $("fuente-camara").value;
  const indice = $("indice-camara");
  if (tipo === "webcam" && (!indice.value || !indice.checkValidity())){
    indice.reportValidity();
    indice.value = indice.defaultValue;
    return;
  }
  const seleccion = tipo === "webcam" ? "webcam:" + Number(indice.value) : tipo;
  accionCamara = true;
  textoEntrada = "";
  $("campo-indice-camara").hidden = tipo !== "webcam";
  for (const id of ["fuente-camara","indice-camara","iniciar","entrada-registrar"]) $(id).disabled = true;
  txt("entrada-estado", "Conectando cámara…");
  try{
    const r = await api("/api/camara",{seleccion});
    if (!r.ok) toast(r.error,true);
  }catch(e){ toast(e.message,true); }
  finally{ accionCamara = false; }
}
function seleccionarVista(vista){
  vistaPanel = vista;
  $("vision-normal").setAttribute("aria-pressed", vista === "rgb");
  $("vision-ir").setAttribute("aria-pressed", vista === "ir");
  $("vision-profundidad").setAttribute("aria-pressed", vista === "prof");
  cambiarVistas();
}
function mostrarPantalla(s, entrar){
  if (entrar && $("panel").hidden){
    $("entrada").hidden = true;
    $("panel").hidden = false;
    if (sesionPanel !== s.id_sesion){
      sesionPanel = s.id_sesion;
      reporte("prueba-resultado","","");
    }
    cargarPanel();
    if (!$("registro").open) $("conductor-titulo").focus({preventScroll:true});
  } else if (!entrar && !$("panel").hidden){
    $("panel").hidden = true;
    $("entrada").hidden = false;
    window.scrollTo(0, 0);
  }
  cambiarVistas();
}
function actualizarIntervalos(e, s){
  for (const id of ["intervalo-viaje","intervalo-prueba"]){
    if (!$(id).options.length){
      opciones(id, e.intervalos.map(segundos => [String(segundos), nombreIntervalo(segundos)]));
      if (e.intervalos.includes(s.intervalo)) $(id).value = String(s.intervalo);
    }
  }
  if (!accionIntervalo && e.intervalos.includes(s.intervalo)){
    $("intervalo-viaje").value = String(s.intervalo);
  }
}
function actualizarViaje(s, e, segundos){
  txt("conductor-titulo", `Hola, ${s.conductor}`);
  actualizarIntervalos(e, s);
  const fase = s.fase;
  const listo = fase === "listo";
  const prueba = fase === "prueba";
  const pausa = fase === "pausado";
  const retomando = fase === "retomando";
  const escaneando = fase === "comprobando" || retomando;
  const aviso = !listo && !prueba && !pausa && !retomando && s.fallas_seguidas > 0;
  const etiqueta = {
    listo:"Listo", pendiente:"Viaje iniciado", prueba:"En prueba", pausado:"En pausa",
    retomando:"Verificando", comprobando:"Verificando", verificado:"Verificado", aviso:"No verificado"
  };
  $("ver-chip").dataset.tone = aviso || pausa ? "warn" : escaneando || prueba || fase === "pendiente" ? "busy"
    : fase === "verificado" ? "good" : "";
  txt("ver-chip-text", aviso ? "No verificado" : etiqueta[fase] || "Listo");
  const reanudacionFallida = pausa && s.ultimo && !s.ultimo.autorizado;
  reporte("aviso-viaje", aviso ? `Aviso de identidad no verificada. ${descripcion(s.ultimo?.causa)}`
    : reanudacionFallida ? "Para reanudar, vuelve a presentar al conductor. " + descripcion(s.ultimo.causa) : "", "warn");
  txt("cuenta", segundos === null ? (escaneando ? "…" : "—") : segundos);
  $("cuenta-unidad").hidden = segundos === null;
  const timer = {listo:"Viaje sin iniciar", pendiente:"Primera verificación", prueba:"Prueba continua en curso",
    pausado:"Viaje en pausa", retomando:"Confirmando identidad", comprobando:"Comprobando identidad", aviso:"Reintento automático"};
  txt("timer-etiqueta", timer[fase] || "Próxima verificación");
  txt("intervalos", listo ? "Elige el intervalo e inicia el viaje."
    : `Cada ${nombreIntervalo(s.intervalo)} · Reintento en ${e.espera} s · Corte bajo ${e.umbral_viaje} %`);
  $("intervalo-viaje").disabled = accionIntervalo || accionViaje;
  $("iniciar-viaje").hidden = !listo;
  $("reanudar-viaje").hidden = !pausa;
  $("detener-viaje").hidden = listo || prueba;
  const ocupado = accionViaje || fasesPrueba.includes(e.prueba?.fase);
  for (const id of ["iniciar-viaje","reanudar-viaje","detener-viaje"]) $(id).disabled = ocupado;
  txt("iniciar-viaje", `Iniciar viaje · ${nombreIntervalo(s.intervalo)}`);
  txt("n-ver", s.verificaciones);
  txt("n-falla", `${s.fallas_seguidas}/${e.max_fallas}`);
  txt("n-exito", pct(s.exito));
  txt("ultima-lectura", s.ultimo ? `${s.ultimo.hora} · ${s.ultimo.modo === "ir" ? "IR" : "RGB"} · ${s.ultimo.tiempo_s} s` : "—");
}
async function cambiarIntervaloViaje(){
  if (accionIntervalo) return;
  accionIntervalo = true;
  $("intervalo-viaje").disabled = true;
  try{
    const r = await api("/api/viaje/intervalo",{intervalo:Number($("intervalo-viaje").value)});
    if (!r.ok) toast(r.error || "No se pudo cambiar el intervalo.",true);
  }catch(e){ toast(e.message,true); }
  finally{ accionIntervalo = false; }
}
async function operarViaje(accion){
  if (accionViaje) return;
  accionViaje = true;
  for (const id of ["iniciar-viaje","reanudar-viaje","detener-viaje"]) $(id).disabled = true;
  const audio = accion === "terminar" ? null : prepararSonido();
  try{
    const cuerpo = accion === "iniciar" ? {intervalo:Number($("intervalo-viaje").value)} : {};
    const r = await api("/api/viaje/"+accion,cuerpo);
    if (!r.ok) toast(r.error || "No se pudo cambiar el estado del viaje.",true);
    else if (audio) audio.then(sonarArranque).catch(()=>{});
  }catch(e){ toast(e.message,true); }
  finally{ accionViaje = false; }
}
function actualizarEntrada(s, e, segundos){
  let mensaje = textoEntrada;
  let tono = textoEntrada ? tonoEntrada : "";
  let bloqueado = false;
  const enCurso = ["ingresando","revocado","reingresando"].includes(s.fase);
  $("cancelar-reinicio").hidden = !enCurso;
  if (s.fase === "ingresando"){
    mensaje = "Buscando un conductor registrado…"; tono = ""; bloqueado = true;
  } else if (s.fase === "revocado"){
    mensaje = `Acceso retirado. La verificación se reiniciará en ${segundos ?? e.espera} s.`;
    tono = "warn"; bloqueado = true;
  } else if (s.fase === "reingresando"){
    mensaje = "Reiniciando la verificación de identidad…"; tono = "warn"; bloqueado = true;
  } else if (s.fase === "denegado"){
    mensaje = descripcion(s.ultimo?.causa); tono = "bad";
  } else if (s.fase === "ocupada"){
    mensaje = "Hay otra sesión abierta en este equipo."; tono = "warn"; bloqueado = true;
  } else if (s.autorizado){
    mensaje = "Identidad verificada"; tono = "good"; bloqueado = true;
  } else if (!mensaje){
    mensaje = !e.camara ? (e.aviso || "Conectando cámara…")
      : e.analisis_listo === false ? (e.aviso_analisis || "Preparando el reconocimiento facial…")
      : e.registrados ? "Colócate frente a la cámara." : "Registra a una persona para iniciar.";
  }
  const lista = e.camara && e.analisis_listo && !accionCamara;
  $("iniciar").disabled = bloqueado || accionAcceso || !lista || !e.registrados;
  $("entrada-registrar").disabled = bloqueado || accionAcceso || !lista;
  $("iniciar").hidden = enCurso;
  $("entrada-estado").dataset.tone = tono;
  txt("entrada-estado", accionCamara ? "Conectando cámara…" : mensaje);
}
function procesarEstado(e){
  if (sistemaDetenido) return;
  datos = e;
  if (e.cierre){
    mostrarCierre(e.cierre);
    return;
  }
  const s = e.sesion;
  const segundos = s.restante_ms === null || s.restante_ms === undefined ? null : Math.ceil(s.restante_ms / 1000);
  actualizarSensor();
  actualizarSelector(e);
  mostrarPantalla(s, s.autorizado && !accionAcceso);
  actualizarEntrada(s, e, segundos);
  if (s.autorizado){
    actualizarViaje(s, e, segundos);
    actualizarPrueba(e.prueba);
  }
  if ($("registro").open) actualizarRegistro(e.registro);
}
async function vigilar(){
  if (sistemaDetenido) return;
  try { procesarEstado(await api("/api/estado")); }
  catch (error){
    if (sistemaDetenido) return;
    if (datos){
      datos.camara = false;
      cambiarVistas();
    }
    $("sensor").dataset.tone = "warn";
    txt("sensor-text", "Sin conexión");
    if (!$("panel").hidden) reporte("aviso-viaje", "Se perdió la conexión con el servidor.", "warn");
    else txt("entrada-estado", "Se perdió la conexión con el servidor. Revisa PowerShell.");
  }
  if (!sistemaDetenido) setTimeout(vigilar, 350);
}
async function iniciar(){
  if (accionAcceso) return;
  accionAcceso = true;
  textoEntrada = "Iniciando verificación…";
  tonoEntrada = "";
  $("iniciar").disabled = true;
  $("entrada-estado").dataset.tone = "";
  txt("entrada-estado", textoEntrada);
  try{
    const r = await api("/api/acceso/iniciar", {});
    textoEntrada = r.ok ? "" : r.error;
    tonoEntrada = r.ok ? "" : "bad";
  }catch(e){ textoEntrada=e.message; tonoEntrada="bad"; }
  finally { accionAcceso = false; }
}
async function salir(){
  if (accionAcceso) return;
  accionAcceso = true;
  try{
    const r = await api("/api/acceso/salir", {});
    if (r.ok){
      textoEntrada = datos?.sesion?.autorizado ? "Sesión finalizada." : "Verificación cancelada.";
      tonoEntrada = "";
      }
  }catch(e){ toast(e.message,true); }
  finally { accionAcceso = false; }
}
function mostrarCierre(cierre){
  if (sistemaDetenido) return;
  sistemaDetenido = true;
  if ($("registro").open) $("registro").close();
  $("entrada").hidden = true;
  $("panel").hidden = true;
  $("cierre").hidden = false;
  $("cerrar-sistema").hidden = true;
  $("sensor").dataset.tone = "warn";
  txt("sensor-text", "Cámara detenida");
  const porFiabilidad = cierre.causa === "fiabilidad_baja";
  txt("cierre-titulo", porFiabilidad ? "Viaje interrumpido" : "Sistema detenido");
  const intentos = cierre.verificaciones === 1 ? "intento" : "intentos";
  txt("cierre-detalle", porFiabilidad
    ? `Fiabilidad de ${cierre.fiabilidad}\u00a0% con ${cierre.aciertos} aciertos en ${cierre.verificaciones} ${intentos}. El mínimo es ${cierre.umbral}\u00a0%.`
    : "Se cerró la sesión y se detuvo la cámara.");
  cambiarVistas();
  window.scrollTo(0,0);
  $("cierre-titulo").focus({preventScroll:true});
}
async function cerrarSistema(){
  if (sistemaDetenido || $("cerrar-sistema").disabled) return;
  $("cerrar-sistema").disabled = true;
  try{
    const r = await api("/api/sistema/cerrar", {});
    mostrarCierre(r.cierre);
  }catch(e){
    if (!sistemaDetenido) toast(e.message,true);
  }finally{ $("cerrar-sistema").disabled = sistemaDetenido; }
}
function mostrarPoses(hechas, capturas=0, objetivo="frente"){
  const marca = hechas.join(",")+"|"+(objetivo ?? "");
  if (marca !== poseRender || !$("poses").children.length){
    poseRender = marca;
    $("poses").replaceChildren(...nombresPose.map(([id, icono, nombre]) => {
      const done = hechas.includes(id);
      const celda = document.createElement("div");
      celda.className = "pose" + (done ? " done" : id === objetivo ? " objetivo" : "");
      const mini = miniaturaRegistro.get(id);
      if (done && mini) celda.append(mini);
      else{
        const i = document.createElement("i");
        i.setAttribute("aria-hidden", "true");
        i.textContent = done ? "✓" : icono;
        celda.append(i);
      }
      const etiqueta = document.createElement("span");
      etiqueta.textContent = nombre;
      celda.append(etiqueta);
      return celda;
    }));
  }
  txt("progreso-registro", `${hechas.length} de ${nombresPose.length} poses · ${cantidad(capturas,"captura")}`);
  $("barra-registro").style.width = `${hechas.length / nombresPose.length * 100}%`;
}
function controlesRegistro(r=null){
  const activo = Boolean(idRegistro);
  for (const id of ["nombre","registrar"]) $(id).disabled = activo;
  const finalizando = r?.fase === "guardando" || r?.fase === "cancelando";
  const enFoto = fotoSolicitada || r?.foto?.estado === "esperando";
  $("tomar-foto").disabled = !activo || esperandoAccionRegistro || finalizando || enFoto;
  $("parar-registro").disabled = !activo || esperandoAccionRegistro || finalizando;
  $("guardar-registro").disabled = !activo || esperandoAccionRegistro || enFoto || !r?.puede_guardar;
  $("cerrar-registro").disabled = finalizando;
}
function terminarRegistro(r){
  idRegistro = null;
  fotoSolicitada = false;
  esperandoAccionRegistro = false;
  reporte("registro-foto","","");
  txt("tiempo-registro","");
  controlesRegistro();
  if (r.ok){
    const fotos = r.ir ? `${r.color} fotos RGB y ${r.ir} IR` : `${r.color} fotos RGB`;
    reporte("registro-mensaje", `${r.nombre} · ${r.poses.length} poses guardadas · ${fotos}.`, "good");
    if (!$("panel").hidden) cargarBanco().catch(()=>{});
  }else if (r.cancelado){
    miniaturaRegistro = new Map();
    mostrarPoses([]);
    reporte("registro-mensaje","Registro cancelado. Se descartaron las capturas.","");
    if (cerrarAlCancelar && $("registro").open) $("registro").close();
  }else{
    reporte("registro-mensaje",r.error + (r.causa && r.causa !== "-" ? " " + descripcion(r.causa) : ""),"bad");
  }
  cerrarAlCancelar = false;
}
function actualizarRegistro(r){
  if (!r || r.id !== idRegistro) return;
  for (const pose of r.hechas){
    if (!miniaturaRegistro.has(pose)){
      const img = new Image();
      img.alt = "";
      img.addEventListener("error", () => {
        const check = document.createElement("i"); check.textContent = "✓"; check.setAttribute("aria-hidden","true");
        if (img.isConnected) img.replaceWith(check);
        miniaturaRegistro.set(pose, check);
      }, {once:true});
      img.src = "/api/registro/pose/" + encodeURIComponent(r.id) + "/" + encodeURIComponent(pose);
      miniaturaRegistro.set(pose, img);
    }
  }
  mostrarPoses(r.hechas, r.capturas, r.objetivo);
  if (r.resultado){
    terminarRegistro(r.resultado);
    return;
  }
  controlesRegistro(r);
  const foto = r.foto;
  if (fotoSolicitada || foto?.estado === "esperando"){
    reporte("registro-foto",`Captura manual · ${foto?.cuadros ?? 0}/${datos?.fotos_por_pose ?? 3} cuadros.`,"");
  }else if (foto?.estado === "tomada"){
    reporte("registro-foto","Captura completa. Pasa a la posición sugerida.","good");
  }else if (foto?.estado === "agotada"){
    const motivo = foto.causa && foto.causa !== "-" ? " " + descripcion(foto.causa) : "";
    reporte("registro-foto",`Se reunieron ${foto.cuadros}/${datos?.fotos_por_pose ?? 3} cuadros. Pulsa Tomar foto de nuevo.` + motivo,"bad");
  }else{
    reporte("registro-foto","Puedes usar Tomar foto si la captura automática tarda.","");
  }
  txt("tiempo-registro", `${r.restante} s`);
  const mensaje = r.fase === "guardando" ? "Guardando capturas…" : r.fase === "cancelando" ? "Cancelando captura…"
    : r.causa === "-" ? r.instruccion : descripcion(r.causa);
  if (!esperandoAccionRegistro || r.fase !== "capturando") reporte("registro-mensaje", mensaje, "");
}
function abrirRegistro(){
  if ($("registro").open) return;
  if (!idRegistro){
    $("form-registro").reset();
    miniaturaRegistro = new Map();
    mostrarPoses([]);
    txt("tiempo-registro","");
    reporte("registro-mensaje","Mira al frente desde tu postura habitual para iniciar.","");
    reporte("registro-foto","","");
    const r = datos?.registro;
    if (r && !r.resultado){
      idRegistro = r.id;
      $("nombre").value = r.nombre;
      actualizarRegistro(r);
    }
  }
  $("registro").showModal();
  cambiarVistas();
  if (!idRegistro) $("nombre").focus();
}
function cerrarRegistro(){
  if (idRegistro){
    cerrarAlCancelar = true;
    accionRegistro("cancelar");
  }else $("registro").close();
}
async function registrar(evento){
  evento.preventDefault();
  if (idRegistro) return;
  const nombre = $("nombre").value.trim();
  const id = globalThis.crypto?.randomUUID?.() || (Date.now().toString(16)+Math.random().toString(16).slice(2));
  idRegistro = id;
  miniaturaRegistro = new Map();
  mostrarPoses([]);
  controlesRegistro();
  reporte("registro-mensaje","Preparando captura…","");
  reporte("registro-foto","","");
  altaEnCurso = api("/api/registrar", {nombre, id});
  try{
    const r = await altaEnCurso;
    if (!r.ok && idRegistro === id) terminarRegistro(r);
  }catch(e){
    if (idRegistro === id) terminarRegistro({ok:false,error:e.message});
  }finally{ altaEnCurso = null; }
}
async function accionRegistro(accion){
  const id = idRegistro;
  if (!id || esperandoAccionRegistro) return;
  esperandoAccionRegistro = true;
  controlesRegistro();
  reporte("registro-mensaje", accion === "cancelar" ? "Cancelando captura…" : "Guardando poses…", "");
  try{
    if (altaEnCurso && !(await altaEnCurso).ok) return;
    if (id !== idRegistro) return;
    const r = await api("/api/registro/"+accion, {id});
    if (!r.ok && id === idRegistro){
      esperandoAccionRegistro = false;
      cerrarAlCancelar = false;
      reporte("registro-mensaje",r.error,"bad");
    }
  }catch(e){
    esperandoAccionRegistro = false;
    cerrarAlCancelar = false;
    if (id === idRegistro) reporte("registro-mensaje",e.message,"bad");
  }
}
async function tomarFoto(){
  const id = idRegistro;
  if (!id || fotoSolicitada || esperandoAccionRegistro) return;
  fotoSolicitada = true;
  controlesRegistro(datos?.registro);
  reporte("registro-foto","Buscando un cuadro válido para la foto…","");
  try{
    if (altaEnCurso && !(await altaEnCurso).ok) return;
    if (id !== idRegistro || esperandoAccionRegistro) return;
    const r = await api("/api/registro/foto",{id});
    if (!r.ok && id === idRegistro) toast(r.error,true);
  }catch(e){ if (id === idRegistro) toast(e.message,true); }
  finally{ fotoSolicitada = false; }
}
function opciones(id, valores){
  const actual = $(id).value;
  $(id).replaceChildren(...valores.map(([v,t]) => new Option(t,v)));
  if (valores.some(([v]) => v === actual)) $(id).value = actual;
}
function mostrarEsperado(){
  const necesita = $("tipo").value !== "desconocido";
  $("persona-esperada-label").hidden = !necesita;
  $("persona-esperada").required = necesita;
}
async function cargarBanco(){
  const personas = await api("/api/banco");
  opciones("persona-esperada", [["","Selecciona a la persona"], ...personas.map(p=>[p.nombre,p.nombre])]);
  const tarjetas = personas.map(p => {
    const article = document.createElement("article");
    article.className = "persona";
    const img = new Image();
    img.loading = "lazy";
    img.alt = "";
    img.src = "/foto/" + encodeURIComponent(p.nombre) + "?v=" + p.v;
    const datos = document.createElement("div");
    const nombre = document.createElement("strong");
    nombre.textContent = p.nombre;
    const detalle = document.createElement("small");
    detalle.textContent = `${p.color} RGB · ${p.ir} IR · ${p.fecha}`;
    datos.append(nombre, detalle);
    const quitar = document.createElement("button");
    quitar.type = "button";
    quitar.className = "btn danger";
    quitar.textContent = "Eliminar";
    quitar.setAttribute("aria-label","Eliminar a " + p.nombre);
    quitar.onclick = async () => {
      if (!confirm("¿Eliminar el registro facial de " + p.nombre + "?")) return;
      try{
        const r = await api("/api/borrar", {nombre:p.nombre});
        if (!r.ok) return toast(r.error,true);
        toast("Registro eliminado.");
        if (p.nombre !== datosSesion()) await cargarBanco();
      }catch(e){ toast(e.message,true); }
    };
    article.append(img, datos, quitar);
    return article;
  });
  if (tarjetas.length) $("personas").replaceChildren(...tarjetas);
  else $("personas").textContent = "Todavía no hay registros en el banco.";
}
function datosSesion(){ return datos?.sesion?.conductor; }
async function cargarHistorial(){
  const filas = await api("/api/historial");
  $("tabla-historial").innerHTML = filas.length ? filas.map(f =>
    `<tr><td>${esc(f.fecha)} ${esc(f.hora)}</td><td>${esc(estados[f.resultado] || f.resultado)}</td><td>${esc(f.persona)}</td><td>${esc(f.confianza)}</td><td>${esc(f.tiempo_s)} s</td></tr>`
  ).join("") : '<tr><td colspan="5" class="empty">Aún no hay ingresos.</td></tr>';
}
async function cargarMetricas(){
  const m = await api("/api/metricas");
  opciones("escenario", m.opciones.escenarios.map(e => [e,e]));
  opciones("tipo", Object.entries(m.opciones.tipos).sort((a,b) =>
    ["registrado","desconocido","foto","video"].indexOf(a[0]) - ["registrado","desconocido","foto","video"].indexOf(b[0])));
  mostrarEsperado();
  const t = m.total;
  $("kpis").innerHTML = [["Pruebas",t.n],["Exactitud",pct(t.exactitud)],["Falso rechazo",pct(t.frr)],
    ["Falsa aceptación",pct(t.far)],["Suplantación",pct(t.suplantacion)]].map(([k,v])=>
      `<div class="readout"><span>${k}</span><strong>${v}</strong></div>`).join("");
  $("tabla-pruebas").innerHTML = m.escenarios.length ? m.escenarios.map(e =>
    `<tr><td>${esc(e.escenario)}</td><td>${e.n}</td><td>${pct(e.exactitud)}</td><td>${pct(e.frr)}</td>
    <td>${pct(e.far)}</td><td>${pct(e.suplantacion)}</td><td>${e.tiempo_prom === null ? "—" : e.tiempo_prom+" s"}</td></tr>`
  ).join("") : '<tr><td colspan="7" class="empty">Sin pruebas registradas.</td></tr>';
}
async function cargarPanel(){
  try { await Promise.all([cargarBanco(), cargarHistorial(), cargarMetricas()]); }
  catch(e){ if (!$("panel").hidden) toast(e.message,true); }
}
function controlesPrueba(p=datos?.prueba){
  const activa = fasesPrueba.includes(p?.fase);
  const bloqueado = accionPrueba || activa;
  for (const id of ["escenario","tipo","persona-esperada","intervalo-prueba","ejecutar-prueba"]) $(id).disabled = bloqueado;
  $("detener-prueba").disabled = !activa || accionPrueba || p.fase === "deteniendo";
  $("reiniciar-pruebas").disabled = bloqueado;
}
function actualizarPrueba(p){
  controlesPrueba(p);
  $("prueba-sesion").hidden = !p;
  if (!p) return;
  const activa = fasesPrueba.includes(p.fase);
  const segundos = p.restante_ms === null ? null : Math.ceil(p.restante_ms/1000);
  const fase = p.fase === "verificando" ? "Tomando muestra…" : p.fase === "deteniendo" ? "Deteniendo prueba…"
    : activa ? `Siguiente muestra en ${segundos ?? 0} s` : "Prueba detenida";
  $("prueba-sesion").dataset.tone = activa ? "busy" : "";
  txt("prueba-fase", fase);
  txt("prueba-muestras", `${cantidad(p.muestras,"muestra")} · ${cantidad(p.aciertos,"acierto")} · Cada ${nombreIntervalo(p.intervalo)}`);
  const clave = p.id + "/" + p.muestras;
  if (p.ultimo && clave !== ultimaMuestra){
    ultimaMuestra = clave;
    const r = p.ultimo;
    const tipo = r.correcto ? "Resultado esperado" : (erroresPrueba[r.error] || r.error);
    reporte("prueba-resultado",tipo+" · "+resultadoTexto(r),r.correcto ? "good" : "bad");
    if (!$("panel").hidden) cargarMetricas().catch(()=>{});
  }
  if (p.error) reporte("prueba-resultado",p.error,"bad");
}
function resultadoTexto(r){
  const detalle = r.autorizado ? r.persona : descripcion(r.causa);
  return `${estados[r.estado] || r.estado} · ${detalle} · ${r.tiempo_s} s`;
}
async function pruebaFiabilidad(ev){
  ev.preventDefault();
  if (accionPrueba || fasesPrueba.includes(datos?.prueba?.fase)) return;
  accionPrueba = true;
  controlesPrueba();
  reporte("prueba-resultado","Iniciando prueba continua…","");
  const audio = prepararSonido();
  try{
    const r = await api("/api/prueba/iniciar",{escenario:$("escenario").value, tipo:$("tipo").value,
      esperado:$("persona-esperada").value, intervalo:Number($("intervalo-prueba").value)});
    if (!r.ok) reporte("prueba-resultado",r.error,"bad");
    else{
      audio.then(sonarArranque).catch(()=>{});
      if (datos?.prueba?.id !== r.id) reporte("prueba-resultado","Esperando la primera muestra…","");
    }
  }catch(e){ reporte("prueba-resultado",e.message,"bad"); }
  finally{ accionPrueba = false; }
}
async function detenerPrueba(){
  if (accionPrueba || !fasesPrueba.includes(datos?.prueba?.fase)) return;
  accionPrueba = true;
  controlesPrueba();
  try{
    const r = await api("/api/prueba/parar",{});
    if (!r.ok) toast("La prueba ya se detuvo.",true);
  }catch(e){ toast(e.message,true); }
  finally{ accionPrueba = false; }
}
async function reiniciarPruebas(){
  if (accionPrueba || fasesPrueba.includes(datos?.prueba?.fase)
      || !confirm("¿Reiniciar las pruebas? El CSV actual se guardará como respaldo.")) return;
  accionPrueba = true;
  controlesPrueba();
  try{
    const r = await api("/api/pruebas/reiniciar",{});
    if (r.ok){
      reporte("prueba-resultado","","");
      await cargarMetricas();
      toast("Pruebas reiniciadas.");
    } else toast(r.error,true);
  }catch(e){ toast(e.message,true); }
  finally{ accionPrueba = false; }
}
$("iniciar").onclick = iniciar;
$("fuente-camara").onchange = seleccionarCamara;
$("indice-camara").onchange = seleccionarCamara;
$("salir").onclick = $("cancelar-reinicio").onclick = salir;
$("entrada-registrar").onclick = $("panel-registrar").onclick = abrirRegistro;
$("cerrar-registro").onclick = cerrarRegistro;
$("cerrar-sistema").onclick = cerrarSistema;
$("registro").addEventListener("close", cambiarVistas);
$("registro").addEventListener("cancel", e => {
  if (idRegistro){ e.preventDefault(); cerrarRegistro(); }
});
$("form-registro").addEventListener("submit", registrar);
$("parar-registro").onclick = () => accionRegistro("cancelar");
$("guardar-registro").onclick = () => accionRegistro("guardar");
$("tomar-foto").onclick = tomarFoto;
$("vision-normal").onclick = () => seleccionarVista("rgb");
$("vision-ir").onclick = () => seleccionarVista("ir");
$("vision-profundidad").onclick = () => seleccionarVista("prof");
$("intervalo-viaje").onchange = cambiarIntervaloViaje;
$("iniciar-viaje").onclick = () => operarViaje("iniciar");
$("reanudar-viaje").onclick = () => operarViaje("reanudar");
$("detener-viaje").onclick = () => operarViaje("terminar");
$("detener-prueba").onclick = detenerPrueba;
$("form-prueba").addEventListener("submit", pruebaFiabilidad);
$("tipo").onchange = mostrarEsperado;
$("reiniciar-pruebas").onclick = reiniciarPruebas;
mostrarPoses([]);
vigilar();
</script>
</body>
</html>
"""

# ── Recursos locales de la interfaz ──────────────────────────────────
# Vistas derivadas de Fantastico.glb, entregado con el proyecto.
# Barlow Condensed y DM Sans se distribuyen bajo la SIL Open Font License.
#
# Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-ThinItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-ExtraLight.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-ExtraLightItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-Light.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-LightItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-Regular.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-Italic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-Medium.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-MediumItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-SemiBold.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-SemiBoldItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-Bold.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-BoldItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-ExtraBold.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-ExtraBoldItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-Black.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow) BarlowCondensed-BlackItalic.ttf: Copyright 2017 The Barlow Project Authors (https://github.com/jpt/barlow)
# 
# This Font Software is licensed under the SIL Open Font License, Version 1.1.
# This license is copied below, and is also available with a FAQ at:
# http://scripts.sil.org/OFL
# 
# 
# -----------------------------------------------------------
# SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
# -----------------------------------------------------------
# 
# PREAMBLE
# The goals of the Open Font License (OFL) are to stimulate worldwide
# development of collaborative font projects, to support the font creation
# efforts of academic and linguistic communities, and to provide a free and
# open framework in which fonts may be shared and improved in partnership
# with others.
# 
# The OFL allows the licensed fonts to be used, studied, modified and
# redistributed freely as long as they are not sold by themselves. The
# fonts, including any derivative works, can be bundled, embedded,
# redistributed and/or sold with any software provided that any reserved
# names are not used by derivative works. The fonts and derivatives,
# however, cannot be released under any other type of license. The
# requirement for fonts to remain under this license does not apply
# to any document created using the fonts or their derivatives.
# 
# DEFINITIONS
# "Font Software" refers to the set of files released by the Copyright
# Holder(s) under this license and clearly marked as such. This may
# include source files, build scripts and documentation.
# 
# "Reserved Font Name" refers to any names specified as such after the
# copyright statement(s).
# 
# "Original Version" refers to the collection of Font Software components as
# distributed by the Copyright Holder(s).
# 
# "Modified Version" refers to any derivative made by adding to, deleting,
# or substituting -- in part or in whole -- any of the components of the
# Original Version, by changing formats or by porting the Font Software to a
# new environment.
# 
# "Author" refers to any designer, engineer, programmer, technical
# writer or other person who contributed to the Font Software.
# 
# PERMISSION & CONDITIONS
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of the Font Software, to use, study, copy, merge, embed, modify,
# redistribute, and sell modified and unmodified copies of the Font
# Software, subject to the following conditions:
# 
# 1) Neither the Font Software nor any of its individual components,
# in Original or Modified Versions, may be sold by itself.
# 
# 2) Original or Modified Versions of the Font Software may be bundled,
# redistributed and/or sold with any software, provided that each copy
# contains the above copyright notice and this license. These can be
# included either as stand-alone text files, human-readable headers or
# in the appropriate machine-readable metadata fields within text or
# binary files as long as those fields can be easily viewed by the user.
# 
# 3) No Modified Version of the Font Software may use the Reserved Font
# Name(s) unless explicit written permission is granted by the corresponding
# Copyright Holder. This restriction only applies to the primary font name as
# presented to the users.
# 
# 4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
# Software shall not be used to promote, endorse or advertise any
# Modified Version, except to acknowledge the contribution(s) of the
# Copyright Holder(s) and the Author(s) or with their explicit written
# permission.
# 
# 5) The Font Software, modified or unmodified, in part or in whole,
# must be distributed entirely under this license, and must not be
# distributed under any other license. The requirement for fonts to
# remain under this license does not apply to any document created
# using the Font Software.
# 
# TERMINATION
# This license becomes null and void if any of the above conditions are
# not met.
# 
# DISCLAIMER
# THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
# OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
# INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
# DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
# OTHER DEALINGS IN THE FONT SOFTWARE.
#
# Copyright 2014 The DM Sans Project Authors (https://github.com/googlefonts/dm-fonts) DMSans-Italic[opsz,wght].ttf: Copyright 2014 The DM Sans Project Authors (https://github.com/googlefonts/dm-fonts)
# 
# This Font Software is licensed under the SIL Open Font License, Version 1.1.
# This license is copied below, and is also available with a FAQ at:
# http://scripts.sil.org/OFL
# 
# 
# -----------------------------------------------------------
# SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
# -----------------------------------------------------------
# 
# PREAMBLE
# The goals of the Open Font License (OFL) are to stimulate worldwide
# development of collaborative font projects, to support the font creation
# efforts of academic and linguistic communities, and to provide a free and
# open framework in which fonts may be shared and improved in partnership
# with others.
# 
# The OFL allows the licensed fonts to be used, studied, modified and
# redistributed freely as long as they are not sold by themselves. The
# fonts, including any derivative works, can be bundled, embedded,
# redistributed and/or sold with any software provided that any reserved
# names are not used by derivative works. The fonts and derivatives,
# however, cannot be released under any other type of license. The
# requirement for fonts to remain under this license does not apply
# to any document created using the fonts or their derivatives.
# 
# DEFINITIONS
# "Font Software" refers to the set of files released by the Copyright
# Holder(s) under this license and clearly marked as such. This may
# include source files, build scripts and documentation.
# 
# "Reserved Font Name" refers to any names specified as such after the
# copyright statement(s).
# 
# "Original Version" refers to the collection of Font Software components as
# distributed by the Copyright Holder(s).
# 
# "Modified Version" refers to any derivative made by adding to, deleting,
# or substituting -- in part or in whole -- any of the components of the
# Original Version, by changing formats or by porting the Font Software to a
# new environment.
# 
# "Author" refers to any designer, engineer, programmer, technical
# writer or other person who contributed to the Font Software.
# 
# PERMISSION & CONDITIONS
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of the Font Software, to use, study, copy, merge, embed, modify,
# redistribute, and sell modified and unmodified copies of the Font
# Software, subject to the following conditions:
# 
# 1) Neither the Font Software nor any of its individual components,
# in Original or Modified Versions, may be sold by itself.
# 
# 2) Original or Modified Versions of the Font Software may be bundled,
# redistributed and/or sold with any software, provided that each copy
# contains the above copyright notice and this license. These can be
# included either as stand-alone text files, human-readable headers or
# in the appropriate machine-readable metadata fields within text or
# binary files as long as those fields can be easily viewed by the user.
# 
# 3) No Modified Version of the Font Software may use the Reserved Font
# Name(s) unless explicit written permission is granted by the corresponding
# Copyright Holder. This restriction only applies to the primary font name as
# presented to the users.
# 
# 4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
# Software shall not be used to promote, endorse or advertise any
# Modified Version, except to acknowledge the contribution(s) of the
# Copyright Holder(s) and the Author(s) or with their explicit written
# permission.
# 
# 5) The Font Software, modified or unmodified, in part or in whole,
# must be distributed entirely under this license, and must not be
# distributed under any other license. The requirement for fonts to
# remain under this license does not apply to any document created
# using the Font Software.
# 
# TERMINATION
# This license becomes null and void if any of the above conditions are
# not met.
# 
# DISCLAIMER
# THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
# OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
# INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
# DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
# OTHER DEALINGS IN THE FONT SOFTWARE.

RECURSOS = {
    'frente.webp': ('image/webp',
        'UklGRrScAQBXRUJQVlA4WAoAAAAQAAAAiAMAjgIAQUxQSDsrAAABEUduGzkSbNds9Pz/wZ178i2i/xOA3i8Ato10Xbo22bnm'
        'PxDNLZIQ3x4aZkvovyGM8DDWV3kYNhS9PAHabIBzBGkAJWY8BUjWkfNEJC5kqeIghNO6rdpTRVRImgoRBU2H+GTs+RAb4maQ'
        '+Gi4mZUAs5vwNkCAD58344NCxAaUAeazC/3dy5I0aDCFcSSpjZhFKP+cz4LcNyImwP5091A8C1Q0foYs3L3/amZOqnKxRGVl'
        'ypLRghnnV6cIkgKeuK0hCQbhqyqjd1BIfFRpNEPq8TAit2Noq81sENx9kD6OjolBj6iPw0BmNspVI+gGDfCsFtHKRrR/rbKi'
        'to2k8gc9AMav2TNiAibA17Zta9tq23acst3guJh5ivn6A8z8D5iZmZmZKR2MxWuM0tWrzBjGOgx24shiOuG4oFfiLDplRz5m'
        'ImICfG3btrattm37ceqUZEvmOA63wSYNJ4WUG4YxRkaZMWW4mPmaum5mZqY5Zr7vH8H3JDMVEtvRefNdW7ZrHcdMREwAZdu2'
        '1bbSOZcsMAgCD///z6gqYJKtRPfqNmvUUku9iJgAz5Jtu3Zj21bBHJVzNoIdgW4Rw8gZWq+V1Vrm1oesL1t/sJI6L7NaixAT'
        'ywaWdRg6iAaiDiBBrUCxVERMgG5JklxLkiQxNfdz742MLDAYz///F57CVRE37jnHTe0hoqrB08DdiJgASm4kSZIkEfOs/z84'
        'y00OmTW9d88xIiYg4/v///v/ETGaiOxtzjE7iuUGKd5qF0vF4m4gUTJs+/JqbXn9+vZnz3/+1Z/+2e1Pr3OMc/Kf/nK3AXIX'
        'Hg5a5eLuzt9vOys1f7Ueuh7nHBUiwzYpFbORULW+75/8977qd5+3z/X0uI414qiwWtL/9EcvGx3q+ehmPO6+0qXYrk52cM4h'
        '4jU3rATVNcuthGGUSCURAQzVVmRndWq3rnwI26/NQ9Mfmp1trmU5lTIWk+cZ2l431ia7QTnp/ts/lBD8n6J/UzTxgQzZ2dER'
        'AbLCIzzksW/qdDD2a4clr9mlY7Qr6HGaWOOI7m7LUeqgVAT9QUNAA0ET/ZssJ79xp9dHybZ29C5tl1QHIJR2hBBhSfAC8MT0'
        'LbFqmTXbXRBJCbsWDBmuo6JWyxD2u2b7pWm7+vAYTD11Mpf3Iros507MzY8hGlK9QrPeNmfsQyNeahub6+royucKLZmc0US6'
        'bpXXuF7XVXleL5eLpS9XXj1iux2XUTddvG5bD3k7ktGka9t+ydQbKy5rxvW+1qdz3faOeJ1ncGppLTt2PerkVfF25vnLuPM4'
        'dUI9XubuOh3Vo+alPn3+av/kWAGIlcy2rchSxZJSBjfA8IxuvgOMiAGUUDDeYxcTwDgZHhoodDl+xtW7RsEYWDzmsm1P109/'
        '8aef/vIvv/xi/vnzc4ypqHmfWrdfLr6N3R1x++mp97odWbfiMRV12/u4jv3cVOenU17b4Xs+Lkt7Xc7n16dIX05vlzPPYBx5'
        '2Z3zvKweR+7X+3UuQ66xffM5Qa/Zl8fm86o3ZfQa7svB0Pl4Oq4Lhn1+Oo8Rca4tGKdnZe7zfk1ebg7W6K7xpqIvx3kO1yxd'
        'ekzNzP3luuUONPLzUfOei1vNM+OIGsXJqKfXz3scn/ZW9Onn4/FD+dv799//x0/f/PDzN/t6vEX1fyOJDnLMy9Ptq7/4k7//'
        'x/nn88+fJ1/2mjXi2NRx+bFv59N5xqyda8XwOZWsc03VfFz2Tz8/3Z9P3RWfjnH0dfX+fC7dXseK7LmzxTzSpe2by/Xc5Nqn'
        'Y3vra+yjp2Ms1UGmL6uVK47w0zFevrrbF5nHVf30ek7i5annEZcVpdPXtc9RMWq427lvn76/nsPjuN23jti35nJwTLTi7bOD'
        '8/j6fqsjtl+uo4/06FWxPaQhnTVz2SNct1e28LkRnFv0Xco4tcWjb97nui4fj+v++M4/fvvDv3/7bz/98PL6WlX0f7Mgg+GO'
        'boKcl9vlL//qq7/4m7/+/KefvurrPJ+/f+q4+MyuGK3S4+k8tnWJxzw1X56NailNrOk4rgdbH7d9O5lYL890bcfaVCrRrY5K'
        'ipiPqFuccw+uuzf1Gpyjzq1Cs2PlnuvSh+yb2XaCPCc1+pHonLGe9nmfaqrPL1+7p4e1rvd5jHXdM8+6aP50s3p/WjqHj6vW'
        '9rJJD3KyHhtjXV4vFaPUsl6ebt9+PiO3o8OEXiejy2M+hqTlt/FcjznOeb+065pVPc71xQPNe23RQ3Vk9MrHw2+v33/zzb/8'
        '27fff/f6eLjU/xSZAGxjsN1k30jnF+PxH//0L3/+Z3/6d3/+9V98GbeN4zJynXKMjjqfzjy2yorup7uKp59u9rjcz5uO7aE4'
        'x/aWt5fn+8jzeDrrUtFzn+fUioTlyz5b5JIjHHlq/9R5ZD1Zj+tiYDo5mYVYYtrjbeAY58BkzUd6tsODSp255spoPM55Jh06'
        'tupcWbmEClEJcca2xsnairWt4YAQvZTsOqf2+vyyf7E0+THPL99G1thzrWmYvHx5REk133IN9Xlzscj5uJSKGKsu7OtpfXqr'
        'PJ/vx1/8PF8v41x5ebutOI9rv/Tb/afv/uWbBdN5ypMf1c3NpcmZeoztB+R2DB6c7vj3IAjCa3VfjkeuS9yvu44ZntnHuH8S'
        'nORYR40cx+XI6h6LsZL7F2u/PZ6O1qX3rJn50OUc58YavfV5WSFLK2NlgyqrJcAyAmvJwwgMxyYjyx2yAAsLsOBMWXBOLGMR'
        'gZHFx92yLCyrOwKH5QSwLIMHgBHu5GPXBGu/rAzYJ+0ozTP7bZ5qtM+V+9bs2fLzL9HXI7vCQx7X7y5R6eN5jdUoebllveQl'
        'qX6MMeqrzn1rJwOjaBSAKRnVRi6dvbEatRV4vccXW18FBv/35fOgPH19eT5W1KYYj/n2VPnolMbSG7NBOi49OGKW41Zz1UbU'
        'ZGWAtQTCemzION2D3+h3wDnfGWGxX2jCAgswiFJgYX2wT2G0hpFlQQfgcOIIHAFYRjQlOYiODqDD4kxhEFjnBANi9YQzGBYW'
        'FhbWGpRoj4qO83LCaoV9fdvHdrSzUmtEVeayLNYVtp+uD0ZW6xglSox7duYVNowQLA0dOV3m2B6gCqfXu8p4o/b+GB6P6z4d'
        'XF8ua13q8khbuUuK6MtCECk5jXi/pBWkLVm2AGFkEA6rZX0ElRYfGxXZDQg+QBawX6DDAiqtDj5c0hq8X0ImHDKiA9Z4J8sC'
        'mgAjPrYssHgHa1hUcgxZFhY0tM6JxYeVsAYWgBGVvHeF9nnKdb1HzWpvB779XF90Rec5oa/7p8fIpWcNfp+8enLX2TXM/+yh'
        'C6e28ea9v4lz1vWQeLtknbf7GNvRudWQB0ZgZFlG7VxaG1R2gD2w1gB3IH51DWuNNdZwBwhrDYtfX4PKjwCB1TTi4w4WkmXC'
        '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'
        'bc5NwxXgqd1kG98Ptnj+SHMtdi/gC8n7sWYazXSBL6p3TjTT4rfKjAHZB14TbaYdnFGvHW2eebcC1oD0E69pdqgVvJEWjzbL'
        'vLvgjrkP+U2ywz57wOJJaoolrwb8wX+SaoodTYE/0vwxaoIlbxsGgdQHUs0vOuaAQ9Kp080v7x54ZOJhutlFp4hJ4PS8anIl'
        'bhsukXieoqYWLRTBJen4gmlqpW6CT3rPs02thW1Ggbn5ZlbmCjhl4uPZ5hWd3mUVEP26vm2Vvg5mee7IttXyS24R/NHZpsqe'
        'A7fEy8fU9tRSiV2A31fflspdAsO8tl81oejkDscI/mw1JYK4GELRKHQoKEiVcB5LlNWTuWE4Bl44UEWKbNvVsXVdcFaVHxzg'
        'VsHahZNQll3bNl/apq+222JnCUqqQyVxZJvlG0MFu0ro9A5YZvJXqhKrc+/Y8J6kTr24jtVL5/2833/85Yfv/8Os2o4fJLx5'
        'UyDPKmQGCz+/fu0PReWciDj57zz6lc8PWVWRuWp4BlzJVIXVe35eYRsANL/eUWkseRQ56yvLK6uzy44rhGymlONlurqHBxLd'
        'r16WSl7+7wOf/YV1qobVF2CawWo1WO/cKQGI/bcKyjgplJ1KeXpmdj2Kmh6ykumegeHBnP1vOwGq1hn5pgNUudz7YJsfbKmC'
        '2UuoZpF4tfmxycm5SiJVk+Ll+kcmuvL/9jpA1Q99xK3cCfDNmTWqmPs8qKqbi9BZGL08NFeTjYZuHzwykwi2EVI6PVKx7HXG'
        '4T3JVmygAyFV6K2PnlvsijUOOnNwc/BVGWFuqxidKjMOHF6rlBoth+Wm6md/8wcv5nVDoKfOH91G2K0xVaHsDcM53Ke5CmEs'
        'CBWk9l//4T/4qjm77hVf8M7nKEi/8fQtooUXYJ2z71JljCeydAFI7P/4z37HpKprhZ6P7gc99ha2JnELvNN73FYZ1gsaVB2P'
        'fvZZup51fPNHz9BEB2zt2r8zDzqwoSvTxTQAoP9rvuzXr9KHPloETRYLW9K6aZgHnPvZyhRBk/6z53bdeuZHOw1dKNhKWiqC'
        'e6rD56giUhdwH4zVK+M1TwNdopRbkbsI/mlvFSqBQhvYu0x1qvgiQxsMYQtpaZuBYPYsVYAp1IYza9cpeALoU2xF7iI4qPOo'
        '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'
    ),
    'barlow.woff2': ('font/woff2',
        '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'
        'WwE6JgY3bq/wvi+xIdZEjhzB2SJfPKWtce9eZVguK1JemzIekN+5u9Mp0C48vO94jjyS6TSHmAmUODm76b43M/XY0DIPWJta'
        'Vt3ffGb6Ax8MVK32fh/BxOwWnsCVJXsjRDvEtJAoYspLDubQOQGDpFYCfzqSrSwB5GrIYC9KWXFSfEHOFauD/Y7sp0RHZRIZ'
        'qWbvviErxpImZTVYdLMRiUFj3rbwlrKy1WLSEwF3lj77nRHL3LgmBmeFtbnve0AGqcU5J+PRaC4z9HQmGGOCEm3yImTOM3CN'
        'NeFK0QtGcRIXP1M+IjRSDKQlbpQjSiPV+DUcEjiyeokxSLNgHYJolziDdMvzHHuOf1cEjQyDaIlb40jSyDSqmAUXJ/LG2oI1'
        'WJSwYg0WNdqwBosWjx0yJY/2XfnkxcksgQFYPqaeroAzpr4NQTQrkBcFaF1PNQ2bQGEbqNgxeoO9dkMHBeiowDydrYNzYHAJ'
        'DK6BwU1j6K4APRSYT2g9vAKHd+DwCRy+GkM/BQj5G4Xk/sB7/kX3njPVNYqZojEv1lhVN2XmhEJ/v3xk37XCZhD2hMOAzA6o'
        'FZp3bblPgZV3JcDoZFC/Imy4NoHy+arVRYSCDCSKQ4LM1anvy4wsYn1dWY00vdzeYGRlYpEf7gB1Q2Tv5V6xjJX3ZF/u2qQf'
        'oHRFtiLd+2U/sf6cgs1JBJAehS9+sWGmrjstV8L42iFwhVw+PVZOJ/1ph0FLe7ewvtLD1hq/8tIzq+YWeUOW472qWI1OMO6o'
        'VtfshYrSZIwrbbIl1xVfXlqWGXeuw5a8k2VPifeeslYcedJSIqaqTNe76i5yI6WaYV3FFveVZNpFMmmacdvz2ceqL2UtTWFM'
        '1VsQVxSarjY9TXdx+TrStYirjRujm+m+q9mRpnU0y0uPD9NNrNpRsUhVZCar3zAsZixW7j9nXFQdjixLvWUZDKRc4fmRrXxx'
        'eU+BOmcqq1RqTrWvKpWSD7WZIvtPpSkjjkWubPVUFsNfUlJgBaXCmN9bEFZVtfuNPmTYB11AoAjGQNKEAIciUUh047RpoKGs'
        'ENzqBeGzlFOesyGCrH2CKjGm70CeWcWlxD5jN04/mY97WTmYeUh+eP/PoQKSIBLPLhE4CvcEZSiNk0/MQ4F4B+0qXIDzki9p'
        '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'
    ),
    'dm-sans.woff2': ('font/woff2',
        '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'
    ),
}





def main():
    global cam, sesion
    from ads.audit import collect_environment
    (ROOT / "runtime" / "environment.json").write_text(
        json.dumps(collect_environment(ROOT), ensure_ascii=False, indent=2), encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    cv2.setNumThreads(max(1, min(3, (os.cpu_count() or 2) - 1)))
    for datos in (DATOS_L515, DATOS_RGB):
        preparar_archivo_pruebas(datos.pruebas)
    servidor = make_server("127.0.0.1", PUERTO, app, threaded=True)
    cam = Camara()

    def apagar_programa():
        cancelar_prueba_activa()
        cancelar_registro_activo()
        cam.solicitar_cierre()
        apagar = threading.Timer(AVISO_ANTES_DE_CERRAR_S, servidor.shutdown)
        apagar.daemon = True
        apagar.start()

    sesion = SesionConductor(apagar_programa)
    url = f"http://127.0.0.1:{PUERTO}"
    print(f"\nAutomated Dry Start | {url}\n"
          "Cerrar sistema en el navegador o Ctrl+C en la terminal.\n", flush=True)
    print(f"Token local para el adaptador: {INTEGRATION.token_path}", flush=True)
    abrir = threading.Timer(1.0, webbrowser.open, args=(url,))
    abrir.daemon = True
    if os.environ.get("ADS_NO_BROWSER") != "1":
        abrir.start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        abrir.cancel()
        sesion.cerrar()
        cancelar_prueba_activa()
        cancelar_registro_activo()
        cam.cerrar()
        servidor.server_close()


if __name__ == "__main__":
    main()
