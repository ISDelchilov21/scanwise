import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response

from src.detection import Detection
router = APIRouter()
detector = Detection()

@router.post("/scan")
def scan(file: UploadFile = File(...)):
    data = np.frombuffer(file.file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="File is not an image")

    flat = detector.scan(image)

    ok, jpg = cv2.imencode(".jpg", flat)
    return Response(content=jpg.tobytes(), media_type="image/jpeg")