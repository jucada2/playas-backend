from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import os
import base64
import json
import httpx # <--- NECESARIO: Para hablar con el otro contenedor

app = FastAPI()

# Configurar CORS (Importante para que tu Frontend React no te bloquee)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "src/uploads"
DB_FILE = "src/timeline.json" # <--- Aquí guardaremos el historial para el timeline
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Modelo para recibir el JSON
class CaptureRequest(BaseModel):
    cameraId: str
    timestamp: str
    imageBase64: str

def save_to_timeline(entry):
    """Guarda el evento en un JSON simple"""
    data = []
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, 'r') as f:
                data = json.load(f)
        except: pass
    
    data.append(entry)
    # Guardamos solo los últimos 1000 eventos para no llenar disco
    if len(data) > 1000: data = data[-1000:]
    
    with open(DB_FILE, 'w') as f:
        json.dump(data, f)

@app.get("/")
def root():
    return {"status": "ok", "message": "Playas backend funcionando"}

@app.post("/capture")
async def receive_capture(payload: CaptureRequest):
    # 1. Guardar imagen como archivo (Tu código original)
    try:
        image_bytes = base64.b64decode(payload.imageBase64.split(",")[1])
        # Limpiamos el nombre del archivo para evitar errores
        safe_time = payload.timestamp.replace(':','-').replace('.','-')
        filename = f"{payload.cameraId}_{safe_time}.jpg"
        filepath = os.path.join(UPLOAD_DIR, filename)

        with open(filepath, "wb") as f:
            f.write(image_bytes)

        # 2. ENVIAR A LA IA (Nuevo paso)
        # Asumimos que el otro contenedor se llamará "ai_service"
        ai_url = "http://ai_service:8001/predict" 
        detection_data = {}
        has_plastic = False
        
        try:
            # Enviamos el archivo físico, es más eficiente que base64 interno
            files = {'file': (filename, image_bytes, 'image/jpeg')}
            async with httpx.AsyncClient() as client:
                resp = await client.post(ai_url, files=files, timeout=5.0)
                if resp.status_code == 200:
                    detection_data = resp.json()
                    has_plastic = detection_data.get("has_plastic", False)
        except Exception as e:
            print(f"⚠️ Error conectando con IA: {e}")

        # 3. Guardar en TIMELINE (Nuevo paso)
        event = {
            "cameraId": payload.cameraId,
            "timestamp": payload.timestamp,
            "image_path": filename, # Para mostrar la foto luego
            "has_plastic": has_plastic, # Para pintar el punto rojo
            "detections": detection_data.get("detections", [])
        }
        save_to_timeline(event)

        return {
            "status": "saved",
            "file": filename,
            "plastic_detected": has_plastic
        }
    except Exception as e:
        print(e)
        return {"status": "error", "message": str(e)}

# 4. Endpoint para el Frontend (Timeline)
@app.get("/timeline/{camera_id}")
def get_timeline(camera_id: str):
    if not os.path.exists(DB_FILE):
        return []
    with open(DB_FILE, 'r') as f:
        data = json.load(f)
    # Filtramos por cámara
    return [d for d in data if d["cameraId"] == camera_id]
