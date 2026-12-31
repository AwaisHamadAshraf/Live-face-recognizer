"""Recognize the enrolled person in a webcam stream."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from face_utils import (
    PROJECT_ROOT,
    detect_faces,
    find_outliers,
    load_detector,
    match_score,
    resize_image,
)


EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "person.npy"
RECOGNIZER_MODEL = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"
SHAN_DIR = PROJECT_ROOT / "data" / "shan"
MUNEEB_DIR = PROJECT_ROOT / "data" / "muneeb"
UZAIR_DIR = PROJECT_ROOT / "data" / "uzair"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_THRESHOLD = 0.363
FEATURE_SIZE = 128
MIN_PHOTOS = 10
MAX_PHOTOS = 20


def print_calibration_summary(
    awais_scores: list[float], unknown_scores: list[float]
) -> None:
    """Show observed scores and threshold error rates without saving samples."""
    print(f"Awais samples: {len(awais_scores)}")
    if awais_scores:
        print(
            "Awais score min/median/max: "
            f"{min(awais_scores):.3f} / "
            f"{float(np.median(awais_scores)):.3f} / "
            f"{max(awais_scores):.3f}"
        )

    print(f"Unknown samples: {len(unknown_scores)}")
    if unknown_scores:
        print(
            "Unknown score min/median/max: "
            f"{min(unknown_scores):.3f} / "
            f"{float(np.median(unknown_scores)):.3f} / "
            f"{max(unknown_scores):.3f}"
        )

    if not awais_scores or not unknown_scores:
        print("Collect at least one sample from each group to compare thresholds.")
        return

    print("Threshold | Awais missed | Unknown false matches")
    thresholds = (0.15, 0.18, 0.20, 0.25, 0.30, DEFAULT_THRESHOLD, 0.40, 0.45)
    for threshold in sorted(set(thresholds)):
        missed = sum(score < threshold for score in awais_scores) / len(awais_scores)
        false_matches = (
            sum(score >= threshold for score in unknown_scores) / len(unknown_scores)
        )
        print(f"{threshold:9.3f} | {missed:11.0%} | {false_matches:21.0%}")


def load_reference_embeddings() -> np.ndarray:
    """Load and normalize the saved face embeddings for cosine matching."""
    embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=False)
    if (
        embeddings.ndim != 2
        or not MIN_PHOTOS <= embeddings.shape[0] <= MAX_PHOTOS
        or embeddings.shape[1] != FEATURE_SIZE
        or not np.issubdtype(embeddings.dtype, np.number)
    ):
        raise ValueError(
            f"Expected {MIN_PHOTOS} to {MAX_PHOTOS} numeric embeddings "
            f"of length {FEATURE_SIZE} in {EMBEDDINGS_PATH}."
        )

    embeddings = np.asarray(embeddings, dtype=np.float32)
    if not np.isfinite(embeddings).all():
        raise ValueError(f"Embeddings contain invalid values: {EMBEDDINGS_PATH}")

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError(f"Embeddings contain a zero-length feature: {EMBEDDINGS_PATH}")
    embeddings = embeddings / norms
    if find_outliers(embeddings):
        raise ValueError(
            f"{EMBEDDINGS_PATH} contains more than one person or poor photos. "
            "Run scripts/capture.py, then scripts/enroll.py."
        )
    return embeddings


def load_photo_embeddings(
    folder: Path, detector: cv2.FaceDetectorYN, recognizer: cv2.FaceRecognizerSF
) -> np.ndarray | None:
    """Build normalized embeddings from a folder, or None if it has no photos."""
    if not folder.is_dir():
        return None

    embeddings = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"OpenCV could not read image: {path}")
        image = resize_image(image)
        faces = detect_faces(image, detector)
        face_count = 0 if faces is None else len(faces)
        if face_count != 1:
            raise ValueError(f"Expected one face in {path}; detected {face_count}.")
        feature = recognizer.feature(recognizer.alignCrop(image, faces[0])).reshape(-1)
        embeddings.append(feature / np.linalg.norm(feature))
    return np.stack(embeddings) if embeddings else None


def draw_name_tag(
    image: np.ndarray, face: np.ndarray, scale: float, text: str, matched: bool
) -> None:
    """Draw a box and a filled name tag: green for a match, red for Unknown."""
    height, width = image.shape[:2]
    x, y, box_width, box_height = (face[:4] * scale).astype(int)
    left, top = max(0, x), max(0, y)
    right = min(width - 1, x + box_width)
    bottom = min(height - 1, y + box_height)
    color = (0, 140, 0) if matched else (0, 0, 200)
    cv2.rectangle(image, (left, top), (right, bottom), color, 3)

    font, font_scale, thickness, padding = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2, 10
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    tag_width = text_width + 2 * padding
    tag_height = text_height + baseline + 2 * padding
    # Keep the whole tag on screen, even when the face is near an edge.
    tag_left = max(0, min(left, width - tag_width))
    tag_top = max(0, top - tag_height)
    cv2.rectangle(
        image,
        (tag_left, tag_top),
        (tag_left + tag_width, tag_top + tag_height),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        image,
        text,
        (tag_left + padding, tag_top + padding + text_height),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name",
        default="Awais",
        help="Label to show for a match (default: Awais)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Collect manually labeled live scores in memory for threshold testing",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Same-person threshold (default: {DEFAULT_THRESHOLD})",
    )
    args = parser.parse_args()

    if not -1.0 <= args.threshold <= 1.0:
        parser.error("threshold must be between -1.0 and 1.0")
    if not EMBEDDINGS_PATH.is_file():
        print(f"Enrollment embeddings not found: {EMBEDDINGS_PATH}", file=sys.stderr)
        return 1
    if not RECOGNIZER_MODEL.is_file():
        print(f"Face recognizer model not found: {RECOGNIZER_MODEL}", file=sys.stderr)
        return 1

    try:
        reference_embeddings = load_reference_embeddings()
        detector = load_detector()
        recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")
        if recognizer is None:
            raise RuntimeError(
                f"OpenCV could not load face recognizer: {RECOGNIZER_MODEL}"
            )
        shan_embeddings = load_photo_embeddings(SHAN_DIR, detector, recognizer)
        muneeb_embeddings = load_photo_embeddings(MUNEEB_DIR, detector, recognizer)
        uzair_embeddings = load_photo_embeddings(UZAIR_DIR, detector, recognizer)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        print(
            "Could not open webcam 0. Check the camera connection and app permissions.",
            file=sys.stderr,
        )
        return 1

    print("Webcam started. Press q in the video window to quit.")
    if args.calibrate:
        print(
            "Calibration: show one person at a time, then press "
            "a for Awais or u for a consenting non-Awais volunteer."
        )
        print("Samples stay in memory and are summarized when you quit.")

    awais_scores: list[float] = []
    unknown_scores: list[float] = []
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            # Recognize on a small copy, but draw on the full-size picture.
            display = frame.copy()
            frame = resize_image(frame)
            display_scale = display.shape[1] / frame.shape[1]
            faces = detect_faces(frame, detector)
            frame_scores = []
            if faces is not None:
                for face in faces:
                    aligned_face = recognizer.alignCrop(frame, face)
                    feature = recognizer.feature(aligned_face).reshape(-1)
                    norm = np.linalg.norm(feature)
                    if not np.isfinite(norm) or norm <= 0:
                        print("SFace returned an invalid face embedding.", file=sys.stderr)
                        return 1

                    feature = feature / norm
                    score = match_score(reference_embeddings, feature)
                    frame_scores.append(score)
                    # Calibration keeps using Awais's score; the tag uses the best.
                    best_name = args.name
                    if shan_embeddings is not None:
                        shan_score = match_score(shan_embeddings, feature)
                        if shan_score > score:
                            best_name, score = "Shan", shan_score
                    if muneeb_embeddings is not None:
                        muneeb_score = match_score(muneeb_embeddings, feature)
                        if muneeb_score > score:
                            best_name, score = "Muneeb", muneeb_score
                    if uzair_embeddings is not None:
                        uzair_score = match_score(uzair_embeddings, feature)
                        if uzair_score > score:
                            best_name, score = "Uzair", uzair_score
                    matched = score >= args.threshold
                    label = best_name if matched else "Unknown"
                    draw_name_tag(
                        display, face, display_scale, f"{label} {score:.2f}", matched
                    )

            if args.calibrate:
                cv2.putText(
                    display,
                    "A: record Awais  U: record consenting Unknown",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow("Face recognition", display)
            key = cv2.waitKey(1) & 0xFF
            if args.calibrate and key in (ord("a"), ord("u")):
                if len(frame_scores) != 1:
                    print(
                        "Sample not recorded: show exactly one face at a time.",
                        file=sys.stderr,
                    )
                elif key == ord("a"):
                    awais_scores.append(frame_scores[0])
                    print(f"Recorded Awais score: {frame_scores[0]:.3f}")
                else:
                    unknown_scores.append(frame_scores[0])
                    print(f"Recorded Unknown score: {frame_scores[0]:.3f}")
            if key == ord("q"):
                break
    except cv2.error as error:
        print(f"OpenCV webcam error: {error}", file=sys.stderr)
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()

    if args.calibrate:
        print_calibration_summary(awais_scores, unknown_scores)
    return 0


if __name__ == "__main__":
    sys.exit(main())
