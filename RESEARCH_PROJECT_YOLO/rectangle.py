import cv2
import numpy as np
import pickle

cap = cv2.VideoCapture('easy1.mp4')

drawing = False
start_point = None
end_point = None
rectangles = []

# Load rectangles from file
try:
    with open("rectangle_save.pkl", "rb") as f:
        data = pickle.load(f)
        rectangles = data.get('rectangles', [])
except FileNotFoundError:
    rectangles = []

def draw(event, x, y, flags, param):
    global drawing, start_point, end_point, rectangles

    if event == cv2.EVENT_LBUTTONDOWN:
        # Record the starting point
        drawing = True
        start_point = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            # Record the end point while drawing
            end_point = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        # Draw the rectangle
        drawing = False
        end_point = (x, y)

        # Calculate the coordinates of the rectangle
        x1, y1 = start_point
        x2, y2 = end_point

        # Draw a rectangle with the captured coordinates
        rectangle = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        rectangles.append(np.array(rectangle, np.int32))
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Handle right-click to delete a rectangle
        for idx, rectangle in enumerate(rectangles):
            # Convert the rectangle to a cv2 contour for easier comparison
            contour = np.array([rectangle])
            # Check if the click point is inside the contour
            dist = cv2.pointPolygonTest(contour, (x, y), False)
            if dist >= 0:
                # If the point is inside the rectangle, remove it
                rectangles.pop(idx)
                break

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    frame = cv2.resize(frame, (1020, 500))

    # Draw rectangles on the frame
    for rectangle in rectangles:
        cv2.polylines(frame, [rectangle], True, (0, 0, 255), 2)

    cv2.imshow('FRAME', frame)
    cv2.setMouseCallback('FRAME', draw)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        # Save rectangles to file
        with open("rectangle_save.pkl", "wb") as f:
            pickle.dump({'rectangles': rectangles}, f)
    if key == 27:  # Exit when 'ESC' is pressed
        break

cap.release()
cv2.destroyAllWindows()

