import cv2
import numpy as np
import pickle
import pandas as pd
from ultralytics import YOLO

# Load saved rectangles
with open("rectangle_save.pkl", "rb") as f:
    data = pickle.load(f)
    rectangles = data.get('rectangles', [])

# Load COCO class list
with open("coco.txt", "r") as f:
    class_list = f.read().split("\n")

# Initialize YOLO model
model = YOLO('yolov8s.pt')

# Initialize video capture
cap = cv2.VideoCapture('easy1.mp4')

# Initialize count variable
count = 0

# Initialize variables for counting slots
total_slots = len(rectangles)
occupied_slots = 0

# Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Process every 3rd frame
    count += 1
    if count % 3 != 0:
        continue

    frame = cv2.resize(frame, (1020, 500))
    frame_copy = frame.copy()

    # Detect cars
    results = model.predict(frame)
    boxes_data = results[0].boxes.data
    car_positions = []

    # Iterate over detected cars
    for index, row in pd.DataFrame(boxes_data).astype("float").iterrows():
        x1, y1, x2, y2, _, d = row
        if class_list[int(d)] == 'car':
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)  # Ensure coordinates are integers
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            car_positions.append((cx, cy))

    occupied_slots = sum(cv2.pointPolygonTest(rect, car_pos, False) >= 0
                         for rect in rectangles for car_pos in car_positions)

    # Draw rectangles
    for rect in rectangles:
        x1, y1, x2, y2 = rect[0][0], rect[0][1], rect[2][0], rect[2][1]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for car_pos in car_positions:
            cx1, cy1 = car_pos
            if x1 < cx1 < x2 and y1 < cy1 < y2:
                cv2.circle(frame, (cx1, cy1), 1, (255, 0, 0), -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Display slot status
    cv2.putText(frame, f"Total Slots: {total_slots}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Occupied Slots: {occupied_slots}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Available Slots: {total_slots - occupied_slots}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.imshow('FRAME', frame)
    key = cv2.waitKey(100) & 0xFF
    if key == 27:  # Exit on 'ESC' key
        break

cap.release()
cv2.destroyAllWindows()
