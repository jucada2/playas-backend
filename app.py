import base64
import io
import datetime
from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError
import uvicorn
from ultralytics import YOLO
import json
# --- 1. CONFIGURACIÓN DE BASE DE DATOS (SQLite) ---
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy import func, desc
from datetime import timedelta
import cv2 # Para RTSP
from fastapi.responses import StreamingResponse # Para video en vivo

SQLALCHEMY_DATABASE_URL = "sqlite:///./detecciones.db" # Se creará un archivo local
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Definición de la Tabla
class DetectionDB(Base):
    __tablename__ = "detections"
    id = Column(Integer, primary_key=True, index=True)
    camera_name = Column(String)      # Ej: "Seccion 1"
    model_type = Column(String)       # Ej: "botella"
    label = Column(String)            # Ej: "bottle"
    confidence = Column(Float)        # Ej: 0.85
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    image_base64 = Column(Text)       # Guardamos la foto (Nota: En prod idealmente guardarías ruta de archivo)

    box_json = Column(Text)       # Guardaremos "[x1, y1, x2, y2]" como texto
    resolution = Column(String)

# Crear tablas
Base.metadata.create_all(bind=engine)

# Dependencia para obtener la DB
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- 2. CONFIGURACIÓN DE MODELOS ---
app = FastAPI()

origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Diccionario de configuración de modelos
# Aquí definimos qué archivo usar y qué clases filtrar para cada uno
MODEL_CONFIG = {
    "bolsa": {
        "model": YOLO("modelo.pt"), # Asegúrate de tener este archivo
        "classes": [0]  # Usualmente los custom training usan clase 0
    },
    "botella": {
        "model": YOLO("modelo2.pt"),       # Usamos el standard para botellas
        "classes": [39] # 39 es 'bottle' en COCO dataset
    }
}

# --- 3. SCHEMAS (Pydantic) ---
class Frame(BaseModel):
    imageBase64: str

class CaptureData(BaseModel):
    camera_name: str
    model_type: str
    image_base64: str
    label: str
    confidence: float
    bbox: list = []     # [x1, y1, x2, y2]
    width: int = 640
    height: int = 480

# --- 4. ENDPOINTS ---

@app.post("/detect/{model_type}")
def detect(model_type: str, frame: Frame):
    if model_type not in MODEL_CONFIG:
        return {"error": "Modelo no encontrado", "detections": []}

    config = MODEL_CONFIG[model_type]
    model = config["model"]
    filter_classes = config["classes"]

    try:
        if not frame.imageBase64: return {"detections": []}
        
        # Decodificación segura
        img_data = frame.imageBase64.split(",")[1]
        img_bytes = base64.b64decode(img_data)
        try:
            img = Image.open(io.BytesIO(img_bytes))
            img.verify()
            img = Image.open(io.BytesIO(img_bytes))
        except Exception:
            return {"detections": []}

        # INFERENCIA CON FILTRO DE CLASES
        # Aquí es donde le decimos a YOLO: "Solo mira la clase 39"
        result = model(img, conf=0.4, classes=filter_classes)[0]
        
        detections = []
        for box in result.boxes:
            x1,y1,x2,y2 = box.xyxy[0]
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = result.names[cls]
            detections.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "label": name,
                "confidence": conf,
            })

        return {"detections": detections}

    except Exception as e:
        print(f"Error: {e}")
        return {"detections": []}

# NUEVO ENDPOINT PARA GUARDAR EN BDD
@app.post("/save_capture")
def save_capture(data: CaptureData, db: Session = Depends(get_db)):
    try:
        bbox_str = json.dumps(data.bbox)
        res_str = f"{data.width}x{data.height}"

        new_detection = DetectionDB(
            camera_name=data.camera_name,
            model_type=data.model_type,
            label=data.label,
            confidence=data.confidence,
            image_base64=data.image_base64,
            timestamp=datetime.datetime.now(),
            box_json=bbox_str,   # <--- GUARDANDO COORDENADAS
            resolution=res_str
        )
        db.add(new_detection)
        db.commit()
        db.refresh(new_detection)
        return {"status": "ok", "id": new_detection.id}
    except Exception as e:
        print(f"Error guardando en DB: {e}")
        return {"status": "error"}

@app.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    try:
        # 1️⃣ POR ZONA (Cámara)
        # SELECT camera_name, COUNT(*) FROM detections GROUP BY camera_name
        zona_query = db.query(
            DetectionDB.camera_name, 
            func.count(DetectionDB.id)
        ).group_by(DetectionDB.camera_name).all()
        
        # Formateamos para el frontend: {"Zona A": 10, "Zona B": 5}
        stats_zona = {name: count for name, count in zona_query}

        # 2️⃣ POR TIPO (Etiqueta: botella, bolsa, etc.)
        tipo_query = db.query(
            DetectionDB.label, 
            func.count(DetectionDB.id)
        ).group_by(DetectionDB.label).all()
        
        stats_tipo = {label: count for label, count in tipo_query}

        # 3️⃣ POR DÍA (Últimos 7 días)
        # Calculamos la fecha de hace 7 días
        seven_days_ago = datetime.datetime.now() - datetime.timedelta(days=7)
        
        # Traemos solo las detecciones recientes
        recent_detections = db.query(DetectionDB.timestamp).filter(
            DetectionDB.timestamp >= seven_days_ago
        ).all()

        # Procesamos en Python para agrupar por nombre de día (Lun, Mar, etc.)
        # Inicializamos un diccionario con 0 para que el gráfico no se rompa si no hay datos
        days_map = {0: "Lun", 1: "Mar", 2: "Mié", 3: "Jue", 4: "Vie", 5: "Sáb", 6: "Dom"}
        stats_semana = {day: 0 for day in days_map.values()} # {'Lun': 0, 'Mar': 0...}

        for det in recent_detections:
            # det.timestamp es un objeto datetime
            weekday_index = det.timestamp.weekday() # 0 = Lunes, 6 = Domingo
            day_name = days_map[weekday_index]
            stats_semana[day_name] += 1

        return {
            "por_zona": stats_zona,
            "por_tipo": stats_tipo,
            "por_semana": stats_semana
        }

    except Exception as e:
        print(f"Error generando stats: {e}")
        return {"error": str(e)}

# 1. ENDPOINT PARA RECUPERAR HISTORIAL
@app.get("/history/{camera_name}")
def get_history(camera_name: str, db: Session = Depends(get_db)):
    # Traemos las últimas 10 detecciones de esta cámara
    detections = db.query(DetectionDB).filter(
        DetectionDB.camera_name == camera_name
    ).order_by(desc(DetectionDB.timestamp)).limit(10).all()

    # Formateamos para que el frontend entienda
    history = []
    for d in detections:
        try:
            real_bbox = json.loads(d.box_json) if d.box_json else [0,0,0,0]
            w, h = map(int, d.resolution.split("x")) if d.resolution else (640, 480)
        except:
            real_bbox = [0,0,0,0]
            w, h = 640, 480

        history.append({
            "id": d.id,
            "time": d.timestamp.strftime("%H:%M:%S"),
            "image": d.image_base64,
            "bestLabel": d.label,
            "bestConf": d.confidence,
            # Simulamos detecciones para que el modo "ver historial" funcione
            # (En un caso real, deberías guardar el JSON completo de bbox en la DB)
            "detections": [{
                "bbox": [0,0,0,0], # Dummy box porque no guardamos coords en DB simple
                "label": d.label,
                "confidence": d.confidence
            }],
            "originalWidth": w,  # <--- IMPORTANTE PARA EL DIBUJO
            "originalHeight": h,
            "type": d.model_type
        })
    return history

# 2. ENDPOINT PARA STREAMING RTSP (Proxy)
def generate_frames(rtsp_url):
    camera = cv2.VideoCapture(rtsp_url)
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Redimensionamos para no saturar la red (opcional)
            frame = cv2.resize(frame, (640, 480))
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            # Formato MJPEG estándar
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.get("/video_feed")
def video_feed(url: str):
    # Uso: http://localhost:8000/video_feed?url=rtsp://admin:1234@192.168.1.50...
    return StreamingResponse(generate_frames(url), media_type="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)