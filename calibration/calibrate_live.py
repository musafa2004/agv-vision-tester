import cv2
import numpy as np
import os


def camera_calibration(save_file="camera_calibration.npz", board_size=(9, 6), square_size=0.025):
    """
    Calibrate camera using a chessboard pattern.

    Parameters:
        save_file (str): Output file to save calibration data.
        board_size (tuple): Number of inner corners per chessboard row and column (e.g., (9,6)).
        square_size (float): Real size of a square (in meters).
    """

    # Termination criteria for corner refinement
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Prepare 3D points for real-world coordinates
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []  # 3D points in real world
    imgpoints = []  # 2D points in image plane

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    print("\n📸 Press SPACE to capture a calibration image.")
    print("✅ Press ESC when done capturing (recommended: 15–20 images).\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret_corners, corners = cv2.findChessboardCorners(gray, board_size, None)

        if ret_corners:
            cv2.drawChessboardCorners(frame, board_size, corners, ret_corners)

        cv2.imshow("Calibration", frame)
        key = cv2.waitKey(1) & 0xFF

        # SPACE = capture image
        if key == 32 and ret_corners:
            objpoints.append(objp)
            refined_corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(refined_corners)
            print(f"[INFO] Captured image #{len(objpoints)}")

        # ESC = finish calibration
        elif key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(objpoints) < 5:
        print("⚠️ Not enough images for reliable calibration. Capture at least 10.")
        return

    # Perform calibration
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )

    print("\n✅ Calibration completed!")
    print("Camera Matrix:\n", camera_matrix)
    print("Distortion Coefficients:\n", dist_coeffs.ravel())

    # Save results
    np.savez(save_file, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
    print(f"\n💾 Saved calibration data to '{save_file}'")


if __name__ == "__main__":
    camera_calibration()