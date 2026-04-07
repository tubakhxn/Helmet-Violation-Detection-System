import cv2
import time
import numpy as np
from tracker import Tracker
from ocr import recognize_plate
from utils import log_violation, draw_boxes, get_fps

class HelmetViolationDetector:
    def __init__(self, source):
        self.source = int(source) if source.isdigit() else source
        self.tracker = Tracker()
        # Load YOLOv8 model (person, bike, helmet, plate)
        from ultralytics import YOLO
        self.model = YOLO('yolov8n.pt')  # Replace with custom model if available
        self.plate_model = YOLO('yolov8n.pt')  # Replace with plate model if available
        self.cap = cv2.VideoCapture(self.source)
        self.frame_id = 0

    def run(self):
        # Prepare video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = self.cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Resize output to 640x360 for speed
        out_width, out_height = 640, 360
        out_video = cv2.VideoWriter('output/result.mp4', fourcc, fps_in if fps_in > 0 else 20, (out_width, out_height))
        last_percent = -1
        frame_skip = 5  # Run detection every 5th frame
        last_persons, last_bikes, last_helmets, last_violations = [], [], [], []
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            self.frame_id += 1
            small_frame = cv2.resize(frame, (out_width, out_height))
            if self.frame_id % frame_skip == 1:
                results = self.model(small_frame)
                persons, bikes, helmets = [], [], []
                for det in results[0].boxes:
                    cls = int(det.cls[0])
                    # Double check class mapping for YOLOv8: 0=person, 1=helmet, 2=plate, 3=bike
                    if cls == 0:
                        persons.append(det)
                    elif cls == 3:
                        bikes.append(det)
                    elif cls == 1:
                        helmets.append(det)
                violations = []
                for person in persons:
                    bike = self._find_nearest_bike(person, bikes)
                    if bike:
                        has_helmet, debug_info = self._check_helmet(person, helmets, debug=True)
                        if not has_helmet:
                            plate_bbox = self._find_plate(small_frame, bike)
                            plate_text = recognize_plate(small_frame, plate_bbox) if plate_bbox else ''
                            if self.tracker.should_log(plate_text):
                                log_violation(self.frame_id, plate_text, small_frame)
                            violations.append((person, bike, plate_bbox, plate_text))
                        # Draw debug head region and helmet boxes
                        px, py, pw, ph = person.xyxy[0]
                        head_h = (ph - py) * 0.5
                        head_region = [int(px - 0.1*(pw-px)), int(py), int(pw + 0.1*(pw-px)), int(py + head_h)]
                        cv2.rectangle(small_frame, (head_region[0], head_region[1]), (head_region[2], head_region[3]), (255,255,0), 2)
                        for hbox in debug_info:
                            cv2.rectangle(small_frame, (hbox[0], hbox[1]), (hbox[2], hbox[3]), (0,255,255), 2)
                last_persons, last_bikes, last_helmets, last_violations = persons, bikes, helmets, violations
            # Draw using last detection results for all frames
            out_frame = draw_boxes(small_frame, last_persons, last_bikes, last_helmets, last_violations)
            fps = get_fps()
            cv2.putText(out_frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
            out_video.write(out_frame)
            # Progress reporting
            if total_frames > 0:
                percent = int(100 * self.frame_id / total_frames)
                if percent // 10 > last_percent // 10:
                    print(f"Progress: {percent}% done")
                    last_percent = percent
        self.cap.release()
        out_video.release()

    def _find_nearest_bike(self, person, bikes):
        # Simple proximity check
        px, py, pw, ph = person.xyxy[0]
        for bike in bikes:
            bx, by, bw, bh = bike.xyxy[0]
            if abs(px-bx) < 100 and abs(py-by) < 100:
                return bike
        return None

    def _check_helmet(self, person, helmets, debug=False):
        px, py, pw, ph = person.xyxy[0]
        # Make head region taller and wider
        head_h = (ph - py) * 0.65
        head_region = [px - 0.18*(pw-px), py, pw + 0.18*(pw-px), py + head_h]
        found = False
        helmet_boxes = []
        for helmet in helmets:
            hx, hy, hw, hh = helmet.xyxy[0]
            helmet_box = [int(hx), int(hy), int(hw), int(hh)]
            helmet_boxes.append(helmet_box)
            # Lower IoU threshold
            if self._iou(head_region, [hx, hy, hw, hh]) > 0.01:
                found = True
            # Fallback: check if helmet center is inside head region
            helmet_cx = (hx + hw) / 2
            helmet_cy = (hy + hh) / 2
            if (head_region[0] <= helmet_cx <= head_region[2]) and (head_region[1] <= helmet_cy <= head_region[3]):
                found = True
        if debug:
            return found, helmet_boxes
        return found

    def _find_plate(self, frame, bike):
        # Use YOLO or fallback to contour
        bx, by, bw, bh = bike.xyxy[0]
        bike_crop = frame[int(by):int(bh), int(bx):int(bw)]
        plate_results = self.plate_model(bike_crop)
        for det in plate_results[0].boxes:
            if int(det.cls[0]) == 2:  # plate class
                x1, y1, x2, y2 = det.xyxy[0]
                return [int(bx+x1), int(by+y1), int(bx+x2), int(by+y2)]
        return None

    def _iou(self, boxA, boxB):
        # Intersection over Union
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou
