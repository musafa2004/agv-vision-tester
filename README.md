# AGV Vision Tester: markers, mapping, speed and braking

Part of the **Machine-Vision-Based AGV Tester (MVAGV-Tester)**, a capstone project (SEEM4723) at Universiti Teknologi Malaysia, 2025/2026, built by a team of four students for the industry partner DF Automation and Robotics. The project won the **Theme Award (Smart Manufacturing)** at the EECS 2026 Capstone Showcase.

The tester uses one overhead camera and ArUco markers to measure how an AGV performs on a test track, without any wiring to the robot. This repository holds **my part of the code**:

- generating printable ArUco markers at a true physical size
- mapping camera pixels to real-world centimetres with a homography
- measuring the AGV's speed
- detecting when the AGV brakes and stops, and how far it stopped from a target marker

The team's combined dashboard (path accuracy, border check, CSV logging) is not in this repository.

![Test setup: overhead camera, track with ArUco markers, line-following test robot and servo barrier](docs/setup.jpg)

## How it works

1. **Markers.** Four markers (IDs 0 to 3) mark the corners of the test area. One marker sits on the AGV and one marks the stop target.
2. **Pixel to world mapping.** When all four corner markers are visible, the program computes a homography from their pixel centres to their known positions on the floor (in cm). After that, every detected marker can be converted to floor coordinates in centimetres. The camera does not need to be calibrated for this, but it must stay fixed.
3. **Speed.** The AGV's speed is the distance its marker moved between two frames divided by the time between them (cm/s).
4. **Braking.** Below 5 cm/s the AGV counts as braking. Once it stays below 1 cm/s for 10 frames in a row, it counts as stopped, and the program reports the distance between the AGV marker and the stop marker as the braking error.

## Files

| File | What it does |
|---|---|
| `generate_markers.py` | Creates A4 pages (300 dpi) of 4x4 ArUco markers at a chosen size, default 9 cm. Print at 100% / actual size. |
| `braking_speed_test.py` | Live test: homography from the corner markers, AGV speed, braking detection and braking error. |
| `calibration/calibrate_live.py` | Chessboard camera calibration from a webcam (press SPACE to capture, ESC to finish). Saves `camera_calibration.npz`. |
| `calibration/calibrate_from_images.py` | The same calibration from a folder of saved chessboard images. |

The calibration scripts come from an earlier approach that estimated marker positions from camera pose. The final test uses the homography instead, so `braking_speed_test.py` does not need a calibration file.

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

`opencv-python` 4.7 or newer is needed (the code uses `cv2.aruco.ArucoDetector`).

## Usage

1. Generate and print the markers:
   ```
   python generate_markers.py
   ```
2. Place markers 0 to 3 at the corners of the test area and measure the real distances between them. Edit `WORLD_POINTS` in `braking_speed_test.py` to match (default: 156 cm x 80 cm).
3. Put marker 6 on the AGV and marker 5 at the stop target, or change `AGV_MARKER_ID` and `STOP_MARKER_ID`.
4. Set `CAMERA_ID` (0 is usually the built-in webcam, 1 an external camera) and run:
   ```
   python braking_speed_test.py
   ```
5. Keys: **R** resets the braking test, **ESC** quits.

## Known limitations

- The homography is computed once, the first time all four corner markers are seen. If the camera moves, restart the program.
- Speed and braking are only updated in frames where all four corner markers are visible.
- The speed is not smoothed, so it is noisy from frame to frame.
- A stationary AGV already counts as braking and stopped. Press **R** after the AGV has started moving, so the test measures the real stop.
- The braking error is measured from the centre of the AGV's marker, not from the front of the AGV.
- If the AGV marker is lost, the last speed value stays on screen.
