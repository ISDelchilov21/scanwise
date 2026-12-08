import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.detection import Detection
from src.lines import DetectLines

router = APIRouter()
detector = Detection()
line_detector_ext = DetectLines()
@router.post("/scan")
def scan(file: UploadFile = File(...)):
    data = np.frombuffer(file.file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="File is not an image")

    flat = detector.scan(image)
    lines = line_detector_ext.det_ext_lines(flat)
    return {"lines": lines}