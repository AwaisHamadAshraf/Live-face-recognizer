"""Read a test image, annotate it, and save the result beside the source."""

import argparse
from pathlib import Path
import sys

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image file to annotate")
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

    height, width = image.shape[:2]
    cv2.rectangle(image, (0, 0), (width - 1, height - 1), (0, 255, 0), 3)
    cv2.putText(
        image,
        "Image loaded",
        (10, min(30, height - 1)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    output_path = image_path.with_name(f"{image_path.stem}_demo.jpg")
    if not cv2.imwrite(str(output_path), image):
        print(f"Could not save annotated image: {output_path}", file=sys.stderr)
        return 1

    print(f"Saved annotated image: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
