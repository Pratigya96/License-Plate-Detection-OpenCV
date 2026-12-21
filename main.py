
"""
License Plate Detection using Python and OpenCV

Features:
1. Load vehicle image
2. Search for number plate in the lower vehicle region
3. Detect plate-like rectangular shapes
4. Draw green bounding box
5. Save detected result
6. Support webcam detection

Run:
python src/main.py --image sample_images/Car.jpg.png
python src/main.py --camera
"""

import argparse
from pathlib import Path

import cv2


def find_plate_region(image):
    """
    Detect a likely number plate using rectangular shape,
    aspect ratio, size and position.
    """

    height, width = image.shape[:2]
    image_area = height * width

    # Ignore the upper part of the vehicle where the windshield is.
    start_y = int(height * 0.60)
    end_y = int(height * 0.97)

    roi = image[start_y:end_y, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Improve edge detection
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    edges = cv2.Canny(gray, 50, 180)

    # Close small gaps in plate borders
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (5, 3)
    )

    edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        edges.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        approx = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approx) != 4:
            continue

        x, y, w, h = cv2.boundingRect(approx)

        area = w * h
        ratio = w / float(h) if h else 0

        # Convert ROI coordinates to original image coordinates
        original_y = y + start_y

        # Basic number plate shape and size conditions
        if not (
            0.001 * image_area < area < 0.08 * image_area
            and 2.5 <= ratio <= 6.5
            and w >= width * 0.12
            and h >= height * 0.025
        ):
            continue

        # Prefer a plate near the lower centre of the image
        center_x = x + w / 2
        center_y = original_y + h / 2

        horizontal_distance = abs(
            center_x - width / 2
        ) / (width / 2)

        vertical_position = center_y / height

        # Score candidates: higher is better
        ratio_score = 1 - min(
            abs(ratio - 4.0) / 4.0, 1
        )

        center_score = 1 - min(
            horizontal_distance, 1
        )

        lower_position_score = 1 - min(
            abs(vertical_position - 0.82) / 0.30, 1
        )

        size_score = min(
            w / (width * 0.35), 1
        )

        score = (
            ratio_score * 0.40
            + center_score * 0.20
            + lower_position_score * 0.25
            + size_score * 0.15
        )

        candidates.append(
            (score, (x, original_y, w, h))
        )

    if not candidates:
        return None

    # Select the highest scoring plate-like rectangle
    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return candidates[0][1]


def process_image(image, save_path="output/result.jpg"):

    box = find_plate_region(image)

    result = image.copy()

    if box is None:

        print("Number plate not detected.")
        print("Try another clear, front-facing vehicle image.")

    else:

        x, y, w, h = box

        # Draw bounding box around detected plate
        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            result,
            "Number Plate Detected",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        print("Number plate detected successfully!")
        print("Plate coordinates:", box)

    # Create output folder if it does not exist
    Path(save_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(save_path, result)

    print("Result saved:", save_path)

    cv2.imshow("License Plate Detection", result)

    print("Press any key to close the image window.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return box


def run_camera():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to open webcam.")

    print("Webcam started. Press Q to quit.")

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        box = find_plate_region(frame)

        if box is not None:

            x, y, w, h = box

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                "Number Plate Detected",
                (x, max(30, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        cv2.imshow(
            "Live License Plate Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


def main():

    parser = argparse.ArgumentParser(
        description="License Plate Detection using OpenCV"
    )

    parser.add_argument(
        "--image",
        help="Path to vehicle image"
    )

    parser.add_argument(
        "--camera",
        action="store_true",
        help="Use webcam"
    )

    parser.add_argument(
        "--save",
        default="output/result.jpg",
        help="Path to save output image"
    )

    args = parser.parse_args()

    if args.camera:

        run_camera()

    elif args.image:

        image = cv2.imread(args.image)

        if image is None:
            raise FileNotFoundError(
                f"Could not read image: {args.image}"
            )

        process_image(image, args.save)

    else:

        parser.error(
            "Please provide --image IMAGE_PATH or --camera"
        )


if __name__ == "__main__":
    main()
