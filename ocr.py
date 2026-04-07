import easyocr
import numpy as np
reader = easyocr.Reader(['en'])
def recognize_plate(frame, bbox):
    if bbox is None:
        return ''
    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2]
    result = reader.readtext(crop)
    if result:
        return result[0][1]
    return ''
