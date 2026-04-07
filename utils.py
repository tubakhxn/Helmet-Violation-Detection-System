import os
import csv
import cv2
import time

def setup_output_dirs():
    os.makedirs('output/images', exist_ok=True)
    if not os.path.exists('output/logs.csv'):
        with open('output/logs.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'plate', 'frame_id'])

def log_violation(frame_id, plate, frame):
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    with open('output/logs.csv', 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, plate, frame_id])
    img_path = f'output/images/violation_{frame_id}_{plate}.jpg'
    cv2.imwrite(img_path, frame)

def draw_boxes(frame, persons, bikes, helmets, violations):
    out = frame.copy()
    for person in persons:
        x1, y1, x2, y2 = map(int, person.xyxy[0])
        # Default: green (helmet)
        color = (0,255,0)
        label = 'HELMET'
        # If this person is in violations, mark as red and 'NO HELMET'
        for v in violations:
            if v[0] == person:
                color = (0,0,255)
                label = 'NO HELMET'
                cv2.putText(out, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                if v[3]:
                    cv2.putText(out, v[3], (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
                break
        else:
            # Only show 'HELMET' if not in violations
            cv2.putText(out, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    for helmet in helmets:
        x1, y1, x2, y2 = map(int, helmet.xyxy[0])
        # Draw helmet box in green, but thicker for debug
        cv2.rectangle(out, (x1, y1), (x2, y2), (0,255,0), 3)
    for bike in bikes:
        x1, y1, x2, y2 = map(int, bike.xyxy[0])
        cv2.rectangle(out, (x1, y1), (x2, y2), (255,0,0), 2)
    return out

_last_time = time.time()
_last_fps = 0
def get_fps():
    global _last_time, _last_fps
    now = time.time()
    fps = 1.0 / (now - _last_time + 1e-6)
    _last_time = now
    _last_fps = 0.9 * _last_fps + 0.1 * fps
    return int(_last_fps)
