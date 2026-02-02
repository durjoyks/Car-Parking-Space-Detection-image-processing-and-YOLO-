import cv2
import numpy as np
import pickle

# Initialize video capture
cap = cv2.VideoCapture('easy1.mp4')

# Define variables
points = []
quadrilaterals = []

# Load quadrilaterals from file
try:
    with open("quadrilateral_save.pkl", "rb") as f:
        data = pickle.load(f)
        quadrilaterals = data.get('quadrilaterals', [])
except FileNotFoundError:
    quadrilaterals = []

# Mouse event callback function
def draw(event, x, y, flags, param):
    global points, quadrilaterals

    if event == cv2.EVENT_LBUTTONDOWN:
        # Record point when the left mouse button is clicked
        points.append((x, y))

        # If four points are collected, create a quadrilateral
        if len(points) == 4:
            # Convert the points to a numpy array and add to the list of quadrilaterals
            quadrilaterals.append(np.array(points, np.int32))
            points = []  # Reset points for the next quadrilateral
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Handle right-click to delete a quadrilateral
        for idx, quad in enumerate(quadrilaterals):
            # Convert the quadrilateral to a cv2 contour for easier comparison
            contour = np.array([quad])
            # Check if the click point is inside the contour
            dist = cv2.pointPolygonTest(contour, (x, y), False)
            if dist >= 0:
                # If the point is inside the quadrilateral, remove it
                quadrilaterals.pop(idx)
                break

# Set up the video frame and drawing process
while True:
    # Read a frame from the video
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Resize the frame
    frame = cv2.resize(frame, (1020, 500))

    # Draw the quadrilaterals on the frame
    for quad in quadrilaterals:
        # Draw the quadrilateral on the frame
        cv2.polylines(frame, [quad], True, (0, 0, 255), 2)

    # Display the frame
    cv2.imshow('FRAME', frame)

    # Set the mouse callback for the frame
    cv2.setMouseCallback('FRAME', draw)

    # Check for key events (e.g., exit on 'ESC' or save on 's')
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        # Save quadrilaterals to file
        with open("quadrilateral_save.pkl", "wb") as f:
            pickle.dump({'quadrilaterals': quadrilaterals}, f)
    elif key == 27:  # Exit on 'ESC' key
        break

# Release video capture and close windows
cap.release()
cv2.destroyAllWindows()
