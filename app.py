import sys
import os
sys.path.append(os.path.abspath(".."))

import cv2
import torch
import numpy as np
import pandas as pd
import time
from flask import Flask, render_template, Response, jsonify, request, send_file

from sort import Sort
from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes
from utils.torch_utils import select_device

from flow_guardian_engine import FlowGuardianX

# -----------------------------
# INITIALIZE
# -----------------------------
app = Flask(__name__)

guardian = FlowGuardianX("Flow_Guardian_Traffic_Dataset.xlsx")

device = select_device("")
model = DetectMultiBackend("../yolov5m.pt", device=device)

tracker = Sort(max_age=30, min_hits=2, iou_threshold=0.3)

class_map = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

line_position = 350

vehicle_counts = {
    "Car": 0,
    "Motorcycle": 0,
    "Bus": 0,
    "Truck": 0
}

counted_ids = {}
vehicle_log = []

current_vehicle_count = 0
current_status = "Low Traffic"
current_timer = 20


# -----------------------------
# VIDEO STREAM
# -----------------------------
def generate_frames():
    global current_vehicle_count, current_status, current_timer

    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        original = frame.copy()

        # Higher resolution for better bike detection
        img = cv2.resize(frame, (832, 832))
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img = torch.from_numpy(img).to(device)
        img = img.float() / 255.0
        img = img.unsqueeze(0)

        pred = model(img)
        pred = non_max_suppression(pred, 0.15, 0.45)

        detections = []

        for det in pred:
            if len(det):
                det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], original.shape).round()

                for *xyxy, conf, cls in det:
                    cls_id = int(cls)
                    if cls_id in class_map:
                        x1, y1, x2, y2 = map(int, xyxy)
                        detections.append([x1, y1, x2, y2, float(conf), cls_id])

        if len(detections) > 0:
            det_array = np.array([d[:5] for d in detections])
            tracked = tracker.update(det_array)
        else:
            tracked = tracker.update(np.empty((0, 5)))

        cv2.line(original, (0, line_position),
                 (original.shape[1], line_position),
                 (0, 0, 255), 3)

        for obj in tracked:
            x1, y1, x2, y2, obj_id = obj
            obj_id = int(obj_id)

            center_y = int((y1 + y2) / 2)

            # -----------------------------
            # IoU CLASS MATCHING
            # -----------------------------
            best_class = None
            best_iou = 0

            for det in detections:
                dx1, dy1, dx2, dy2, _, cls_id = det

                xx1 = max(x1, dx1)
                yy1 = max(y1, dy1)
                xx2 = min(x2, dx2)
                yy2 = min(y2, dy2)

                inter_area = max(0, xx2 - xx1) * max(0, yy2 - yy1)
                box_area = (x2 - x1) * (y2 - y1)
                det_area = (dx2 - dx1) * (dy2 - dy1)
                union_area = box_area + det_area - inter_area

                iou = inter_area / (union_area + 1e-6)

                if iou > best_iou:
                    best_iou = iou
                    best_class = class_map.get(cls_id)

            if best_class is None:
                continue

            vehicle_type = best_class

            # -----------------------------
            # COUNT WHEN CROSSING LINE
            # -----------------------------
            if obj_id not in counted_ids and center_y > line_position:
                counted_ids[obj_id] = vehicle_type
                vehicle_counts[vehicle_type] += 1

                vehicle_log.append({
                    "Vehicle_ID": obj_id,
                    "Type": vehicle_type,
                    "Time": time.strftime("%Y-%m-%d %H:%M:%S")
                })

                pd.DataFrame(vehicle_log).to_csv("vehicle_log.csv", index=False)

            cv2.rectangle(original,
                          (int(x1), int(y1)),
                          (int(x2), int(y2)),
                          (0, 255, 0), 2)

            cv2.putText(original,
                        f"{vehicle_type} ID:{obj_id}",
                        (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2)

        # -----------------------------
        # TRAFFIC LOGIC
        # -----------------------------
        total = sum(vehicle_counts.values())
        current_vehicle_count = total

        if total > 20:
            current_timer = 60
            current_status = "Heavy Traffic"
        elif total > 10:
            current_timer = 40
            current_status = "Moderate Traffic"
        else:
            current_timer = 20
            current_status = "Low Traffic"

        y_offset = 40
        for vtype, count in vehicle_counts.items():
            cv2.putText(original,
                        f"{vtype}: {count}",
                        (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2)
            y_offset += 35

        cv2.putText(original,
                    f"Signal Timer: {current_timer}s",
                    (20, y_offset + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2)

        ret, buffer = cv2.imencode('.jpg', original)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# -----------------------------
# ROUTES
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/stats')
def stats():
    return jsonify({
        "vehicle_count": current_vehicle_count,
        "status": current_status,
        "timer": current_timer,
        "class_counts": vehicle_counts
    })


@app.route('/download')
def download():
    return send_file("vehicle_log.csv", as_attachment=True)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    return jsonify(guardian.predict(data))


@app.route('/optimize', methods=['POST'])
def optimize():
    routes = request.json["routes"]
    best, scores = guardian.optimize_route(routes)
    return jsonify({
        "Best_Route_Index": int(best),
        "Scores": scores
    })


@app.route('/sensitivity', methods=['POST'])
def sensitivity():
    data = request.json
    return jsonify(guardian.sensitivity_analysis(data))


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True, threaded=True)