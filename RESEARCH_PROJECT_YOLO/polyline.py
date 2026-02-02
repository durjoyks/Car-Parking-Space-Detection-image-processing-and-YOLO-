import cv2
import numpy as np
import pickle

cap = cv2.VideoCapture('easy1.mp4')

drawing = False
points = []
polylines = []

# Load polylines from file
try:
    with open("polyline_save.pkl", "rb") as f:
        data = pickle.load(f)
        polylines = data.get('polylines', [])
except FileNotFoundError:
    polylines = []

def draw(event, x, y, flags, param):
    global points, drawing, polylines

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        points = [(x, y)]
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            points.append((x, y))
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        polylines.append(np.array(points, np.int32))
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Handle right-click to delete a polyline
        for idx, polyline in enumerate(polylines):
            # Check if the click point is inside the polyline
            dist = cv2.pointPolygonTest(polyline, (x, y), False)
            if dist >= 0:  # The point is inside the polyline
                # Remove the polyline using its index
                polylines.pop(idx)
                break

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    frame = cv2.resize(frame, (1020, 500))

    for polyline in polylines:
        cv2.polylines(frame, [polyline], True, (0, 0, 255), 2)

    cv2.imshow('FRAME', frame)
    cv2.setMouseCallback('FRAME', draw)

    key = cv2.waitKey(100) & 0xFF
    if key == ord('s'):
        # Save polylines to file
        with open("polyline_save.pkl", "wb") as f:
            pickle.dump({'polylines': polylines}, f)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


