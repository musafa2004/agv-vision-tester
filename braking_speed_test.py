import cv2
import time
import numpy as np

# ==============================
# USER SETTINGS
# ==============================

CAMERA_ID = 1

AGV_MARKER_ID = 6
STOP_MARKER_ID = 5

BRAKE_SPEED_THRESHOLD = 5.0   # cm/s
STOP_SPEED_THRESHOLD = 1.0
STOP_CONFIRM_FRAMES = 10

DISTANCE_FROM_AGVMARKER_TO_AGVFACE = 4.5

# Corner marker IDs (must match your printed markers)
CORNER_IDS = [0, 1, 2, 3]


# Real-world coordinates in CENTIMETERS
# Adjust these values to your actual setup
WORLD_POINTS = {
    0: ((0.0, 0.0), "TL"),        # Top-left
    1: ((156.0, 0.0), "TR"),      # Top-right
    2: ((156.0, 80.0), "BR"),    # Bottom-right
    3: ((0.0, 80.0), "BL")       # Bottom-left
}



# ==============================
# ARUCO SETUP
# ==============================

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

H = None  # Homography matrix (global)

# ==============================
# FUNCTIONS
# ==============================

def detect_corner_markers(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco_detector.detectMarkers(gray)

    if ids is None:
        return None

    pixel_points = {}

    for i, marker_id in enumerate(ids.flatten()):
        if marker_id in CORNER_IDS:
            c = corners[i][0]
            center_x = int(c[:, 0].mean())
            center_y = int(c[:, 1].mean())
            pixel_points[marker_id] = (center_x, center_y)

            cv2.circle(frame, (center_x, center_y), 3, (0, 0, 255), -1)
            cv2.putText(frame, f"ID {marker_id}",
                        (center_x + 5, center_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return pixel_points

def compute_homography(pixel_points):
    img_pts = []
    world_pts = []

    for marker_id in WORLD_POINTS:
        if marker_id not in pixel_points:
            return None

        img_pts.append(pixel_points[marker_id])
        world_pts.append(WORLD_POINTS[marker_id][0])

    img_pts = np.array(img_pts, dtype=np.float32)
    world_pts = np.array(world_pts, dtype=np.float32)

    H, _ = cv2.findHomography(img_pts, world_pts)
    return H

def pixel_to_world(x, y, H):
    pixel = np.array([[x, y, 1]], dtype=np.float32).T
    world = H @ pixel
    world /= world[2]
    return float(world[0, 0]), float(world[1, 0])

def extract_marker_positions(frame, H):
    """
    Detects all ArUco markers in the frame and returns
    their real-world positions in cm as a dictionary.

    Output:
    { marker_id : (X_cm, Y_cm) }
    """

    marker_positions = {}

    if H is None:
        return marker_positions

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = aruco_detector.detectMarkers(gray)

    if ids is None:
        return marker_positions

    for i, marker_id in enumerate(ids.flatten()):
        c = corners[i][0]
        cx = int(c[:, 0].mean())
        cy = int(c[:, 1].mean())

        X, Y = pixel_to_world(cx, cy, H)
        marker_positions[int(marker_id)] = (X, Y)

    return marker_positions

def distance(p1, p2):
    # return np.abs(p1[0] - p2[0])
    return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def init_speed_tracker():
    return {
        "last_pos": None,
        "last_time": None,
        "current_speed": 0.0
    }

def update_speed_tracker(tracker, agv_pos, current_time):
    if agv_pos is None:
        return tracker

    if tracker["last_pos"] is not None:
        dt = current_time - tracker["last_time"]
        if dt > 0:
            tracker["current_speed"] = distance(
                tracker["last_pos"], agv_pos
            ) / dt

    tracker["last_pos"] = agv_pos
    tracker["last_time"] = current_time
    return tracker

def draw_speed(frame, speed, x=50, y=50):
    cv2.putText(frame,
                f"Speed: {speed:.1f} cm/s",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2)


def init_braking_test_state():
    return {
        "brake_detected": False,
        "stopped": False,
        "stop_counter": 0,
        "agv_stop_position": None,
        "braking_error": None
    }

def update_braking_test(state, speed, agv_pos, stop_pos):

    if agv_pos is None:
        return state

    if speed < BRAKE_SPEED_THRESHOLD and not state["brake_detected"]:
        state["brake_detected"] = True
        print("🟡 Braking started")

    if speed < STOP_SPEED_THRESHOLD:
        state["stop_counter"] += 1
    else:
        state["stop_counter"] = 0

    if state["stop_counter"] >= STOP_CONFIRM_FRAMES and not state["stopped"]:
        state["stopped"] = True
        state["agv_stop_position"] = agv_pos
        print(f"🔴 AGV stopped at {agv_pos}")

        if stop_pos is not None:
            state["braking_error"] = distance(agv_pos, stop_pos)
            print(f"obstacle at:  {stop_pos}")
            print(f"📏 Braking error: {state['braking_error']:.1f} cm")

    return state

def draw_braking_info(frame, state, x=50, y=90):
    if state["brake_detected"]:
        cv2.putText(frame, "Braking detected",
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 165, 255), 2)
        y += 30

    if state["braking_error"] is not None:
        cv2.putText(frame,
                    f"Braking error: {state['braking_error']:.1f} cm",
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)


# ==============================
# MAIN LOOP
# ==============================

def main():
    global H
    cap = cv2.VideoCapture(CAMERA_ID)
    cv2.namedWindow("Mapping")

    print("Waiting for 4 corner markers...")

    braking_state = init_braking_test_state()
    speed_tracker = init_speed_tracker()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pixel_points = detect_corner_markers(frame)

        current_time = time.time()

        if pixel_points and len(pixel_points) == 4:
            if H is None:
                H = compute_homography(pixel_points)
                if H is not None:
                    print("Homography computed successfully ✔️")
                    print(H)
                    print("-------------------------------------")
            if H is not None:
                cv2.putText(frame, "HOMOGRAPHY READY",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                marker_positions = extract_marker_positions(frame, H)

                agv_pos = marker_positions.get(AGV_MARKER_ID)
                stop_pos = marker_positions.get(STOP_MARKER_ID)

                speed_tracker = update_speed_tracker(
                    speed_tracker, agv_pos, current_time
                )

                braking_state = update_braking_test(
                    braking_state,
                    speed_tracker["current_speed"],
                    agv_pos,
                    stop_pos
                )

                draw_speed(frame, speed_tracker["current_speed"])
                draw_braking_info(frame, braking_state)


        cv2.imshow("Mapping", frame)

        key = cv2.waitKey(1) & 0xFF   # read the key once per frame
        if key == 27:  # ESC key
            break
        if key in (ord('r'), ord('R')):
            braking_state = init_braking_test_state()


    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
