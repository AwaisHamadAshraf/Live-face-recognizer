"""Compare the faces in two photos using SFace cosine similarity."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from face_utils import (
    PROJECT_ROOT,
    detect_faces,
    load_detector,
    resize_image,
)


RECOGNIZER_MODEL = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"
DEFAULT_THRESHOLD = 0.363


def read_single_face(
    image_path: Path, detector: cv2.FaceDetectorYN
) -> tuple[np.ndarray, np.ndarray]:
    """Read a photo and require exactly one detectable face."""
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    image = resize_image(image)
    faces = detect_faces(image, detector)
    face_count = 0 if faces is None else len(faces)
    if face_count != 1:
        raise ValueError(
            f"Expected exactly one face in {image_path}; detected {face_count}."
        )
    return image, faces[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image1", type=Path, help="First photo")
    parser.add_argument("image2", type=Path, help="Second photo")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Same-person threshold (default: {DEFAULT_THRESHOLD})",
    )
    args = parser.parse_args()

    if not -1.0 <= args.threshold <= 1.0:
        parser.error("threshold must be between -1.0 and 1.0")
    if not RECOGNIZER_MODEL.is_file():
        print(f"Face recognizer model not found: {RECOGNIZER_MODEL}", file=sys.stderr)
        return 1

    try:
        detector = load_detector()
        recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")
        if recognizer is None:
            raise RuntimeError(
                f"OpenCV could not load face recognizer: {RECOGNIZER_MODEL}"
            )

        image1, face1 = read_single_face(args.image1, detector)
        image2, face2 = read_single_face(args.image2, detector)
        aligned1 = recognizer.alignCrop(image1, face1)
        aligned2 = recognizer.alignCrop(image2, face2)
        feature1 = recognizer.feature(aligned1)
        feature2 = recognizer.feature(aligned2)
        score = float(
            recognizer.match(
                feature1,
                feature2,
                cv2.FaceRecognizerSF_FR_COSINE,
            )
        )
    except (FileNotFoundError, RuntimeError, ValueError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1

    verdict = "same person" if score >= args.threshold else "different people"
    print(f"Cosine similarity: {score:.4f}")
    print(f"Result: {verdict} (threshold: {args.threshold:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
