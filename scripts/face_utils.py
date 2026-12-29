"""Shared image and YuNet face-detection helpers."""

from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_MODEL = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
MAX_IMAGE_SIZE = 640


def load_detector() -> cv2.FaceDetectorYN:
    """Load YuNet, reporting a clear error if the model cannot be used."""
    if not DETECTOR_MODEL.is_file():
        raise FileNotFoundError(f"Face detector model not found: {DETECTOR_MODEL}")

    detector = cv2.FaceDetectorYN.create(str(DETECTOR_MODEL), "", (320, 320))
    if detector is None:
        raise RuntimeError(f"OpenCV could not load face detector: {DETECTOR_MODEL}")
    return detector


def resize_image(
    image: np.ndarray, max_size: int = MAX_IMAGE_SIZE
) -> np.ndarray:
    """Shrink an image so its longest side is at most max_size pixels."""
    if max_size <= 0:
        raise ValueError("max_size must be greater than zero")

    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_size:
        return image

    scale = max_size / longest_side
    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )


def detect_faces(
    image: np.ndarray, detector: cv2.FaceDetectorYN
) -> np.ndarray | None:
    """Detect faces in an image already resized to the detector's input size."""
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    return faces


SAME_PERSON_THRESHOLD = 0.363
TOP_MATCHES = 3


def match_score(references: np.ndarray, feature: np.ndarray) -> float:
    """Average the best few cosine scores so one bad photo cannot cause a match.

    Both inputs must already be normalized to unit length.
    """
    scores = np.sort(references @ feature)
    return float(np.mean(scores[-TOP_MATCHES:]))


def find_outliers(references: np.ndarray) -> list[int]:
    """Return indexes of embeddings that do not resemble most of the others."""
    similarities = references @ references.T
    outliers = []
    for index, row in enumerate(similarities):
        if np.median(np.delete(row, index)) < SAME_PERSON_THRESHOLD:
            outliers.append(index)
    return outliers
