import cv2
import numpy as np
import os

dpi = 300 #dpi (int): Print DPI (pixels per inch). Standard = 300.
def cm_to_px(cm, dpi):
    return int((cm / 2.54) * dpi)

def generate_aruco_markers(output_dir="aruco_markers",  num_markers=2, size_cm=10.0, dictionary_name=cv2.aruco.DICT_4X4_50):
    """
    Generate a printable ArUco marker with a real-world physical size.

    Args:
        num_markers (int): Number of ArUco markers to be generated.
        size_cm (float): Marker size in centimeters.
        dictionary_name: ArUco dictionary type.
        output_dir (str): Output image filename.
    """
    global dpi
    # Create output folder if it doesn’t exist
    os.makedirs(output_dir, exist_ok=True)

    # Convert cm → inches → pixels
    size_px = cm_to_px(size_cm, dpi)

    # Load the dictionary
    aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_name)

    for marker_id in range(num_markers):
        # Generate the marker image
        marker_img = np.zeros((size_px, size_px), dtype=np.uint8)
        marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)

        # Save marker image
        filename = os.path.join(output_dir, f"aruco_id_{marker_id}.png")
        cv2.imwrite(filename, marker_img)
        print(f"[INFO] Marker ID {marker_id} saved as {filename}")

    print(f"\n✅ Successfully generated {num_markers} ArUco markers in '{output_dir}' folder.")

def generate_multi_aruco_pages(
        start_id=0,
        num_markers=10,
        marker_size_cm=10,
        spacing_cm=1,
        dictionary=cv2.aruco.DICT_4X4_50):
    global dpi
    # A4 size in cm
    A4_W_CM = 21.0
    A4_H_CM = 29.7

    # Convert to pixels
    A4_W = cm_to_px(A4_W_CM, dpi)
    A4_H = cm_to_px(A4_H_CM, dpi)
    marker_px = cm_to_px(marker_size_cm, dpi)
    spacing_px = cm_to_px(spacing_cm, dpi)

    # ArUco dictionary
    aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary)

    # Compute how many markers fit per row/column
    markers_per_row = (A4_W + spacing_px) // (marker_px + spacing_px)
    markers_per_col = (A4_H + spacing_px) // (marker_px + spacing_px)
    markers_per_page = int(markers_per_row * markers_per_col)
    remaining_space_row = A4_W - (markers_per_row*marker_px) - (spacing_px * (markers_per_row-1))
    remaining_space_col = A4_H - (markers_per_col*marker_px) - (spacing_px * (markers_per_col-1))

    # splitting remaining spaces in the page to the sides
    start_W = (remaining_space_row // 2)
    start_H = (remaining_space_col // 2)


    print(f"Markers per page: {markers_per_page} ({markers_per_row} per row × {markers_per_col} per column)")

    marker_id = start_id
    page = 1

    for batch_start in range(0, num_markers, markers_per_page):
        # Create white A4 page
        a4 = np.ones((A4_H, A4_W), dtype=np.uint8) * 255

        # Markers for this page
        batch_end = min(batch_start + markers_per_page, num_markers)
        batch_count = batch_end - batch_start

        print(f"Creating page {page} with {batch_count} markers...")

        # Place markers row by row
        count = 0
        for r in range(markers_per_col):
            for c in range(markers_per_row):

                if count >= batch_count:
                    break

                # Generate marker
                mark = cv2.aruco.generateImageMarker(
                    aruco_dict, marker_id, marker_px
                )

                # Position
                x = (c * (marker_px + spacing_px)) + start_W
                y = (r * (marker_px + spacing_px)) + start_H


                # Paste onto A4
                a4[y:y + marker_px, x:x + marker_px] = mark

                marker_id += 1
                count += 1

            if count >= batch_count:
                break

        # Save page
        filename = f"aruco_page_{page}.png"
        cv2.imwrite(filename, a4)
        print(f"Saved: {filename}")

        page += 1


if __name__ == "__main__":
    generate_multi_aruco_pages(
        start_id=0,
        num_markers=10,
        marker_size_cm=9)
    # generate 2 markers, can change to any number easily
    # num_marker = int(input("how many markers do you want: "))
    # size_cm = float(input("what is the marker size (cm): "))
    # generate_aruco_markers(num_markers=num_marker, size_cm=size_cm)
