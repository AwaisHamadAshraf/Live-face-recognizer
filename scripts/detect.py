"""Detect faces in a photo and save a copy with bounding boxes."""

import argparse
from pathlib import Path
import sys

import cv2

from face_utils import PROJECT_ROOT, detect_faces, load_detector, resize_image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image file to process")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output image path (default: <image>_faces.jpg)",
    )
    args = parser.parse_args()

    image_path = args.image
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path
    if not image_path.is_file():
        print(f"Image file not found: {image_path}", file=sys.stderr)
        return 1

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"OpenCV could not read image: {image_path}", file=sys.stderr)
        return 1

    image = resize_image(image)
    try:
        faces = detect_faces(image, load_detector())
    except (FileNotFoundError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1

    face_count = 0 if faces is None else len(faces)
    if faces is not None:
        height, width = image.shape[:2]
        for index, face in enumerate(faces, start=1):
            x, y, box_width, box_height = face[:4]
            top_left = (max(0, int(x)), max(0, int(y)))
            bottom_right = (
                min(width - 1, int(x + box_width)),
                min(height - 1, int(y + box_height)),
            )
            cv2.rectangle(image, top_left, bottom_right, (0, 255, 0), 2)
            cv2.putText(
                image,
                f"Face {index} ({face[-1]:.2f})",
                (top_left[0], max(20, top_left[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    output_path = args.output
    if output_path is None:
        output_path = image_path.with_name(f"{image_path.stem}_faces.jpg")
    elif not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if not cv2.imwrite(str(output_path), image):
        print(f"Could not save result image: {output_path}", file=sys.stderr)
        return 1

    print(f"Faces detected: {face_count}")
    print(f"Saved result: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
