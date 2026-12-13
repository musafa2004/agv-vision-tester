import cv2
import numpy as np
import glob
import os

def camera_calibration_from_images(
    image_folder="calibration_images",
    board_size=(9, 6),
    square_size=0.025,
    save_file="camera_calibration.npz"
):
    """
    Calibrate camera using a dataset of chessboard images.

    Parameters:
        image_folder (str): Path to folder containing calibration images.
        board_size (tuple): Number of inner corners per chessboard row and column.
        square_size (float): Real-world size of each square (in meters).
        save_file (str): Output file to save calibration results.
    """

    # Prepare object points (0,0,0), (1,0,0), (2,0,0), ...
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []  # 3D points in real world
    imgpoints = []  # 2D points in image plane

    # Get all image paths
    images = glob.glob(os.path.join(image_folder, "*.jpg"))

    if len(images) == 0:
        print(f"❌ No images found in '{image_folder}'.")
        return

    print(f"📸 Found {len(images)} images. Processing...")

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, board_size, None)

        if ret:
            print(f"✅ Detected corners in: {os.path.basename(fname)}")
            objpoints.append(objp)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),criteria)
            imgpoints.append(corners_refined)

            # Optional: Draw corners
            cv2.drawChessboardCorners(img, board_size, corners_refined, ret)
            cv2.imshow('Corners', img)
            cv2.waitKey(300)
        else:
            print(f"⚠️ Chessboard NOT detected in: {os.path.basename(fname)}")

    cv2.destroyAllWindows()

    if len(objpoints) < 10:
        print("⚠️ Not enough valid images for calibration (need at least 10).")
        return

    print("\n🔧 Running camera calibration...")

    ret, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    print("\n✅ Calibration completed!")
    print("Camera Matrix:\n", camera_matrix)
    print("Distortion Coefficients:\n", dist_coeffs.ravel())

    np.savez(save_file, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
    print(f"\n💾 Saved calibration to '{save_file}'")




if __name__ == "__main__":
    camera_calibration_from_images()