"""Create face embeddings from 10 to 20 enrollment photos."""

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


KNOWN_DIR = PROJECT_ROOT / "data" / "known"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "person.npy"
RECOGNIZER_MODEL = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_PHOTOS = 10
MAX_PHOTOS = 20


def main() -> int:
    if not KNOWN_DIR.is_dir():
        print(f"Enrollment folder not found: {KNOWN_DIR}", file=sys.stderr)
        return 1

    photo_paths = sorted(
        path
        for path in KNOWN_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not MIN_PHOTOS <= len(photo_paths) <= MAX_PHOTOS:
        print(
            f"Expected {MIN_PHOTOS} to {MAX_PHOTOS} photos in {KNOWN_DIR}; "
            f"found {len(photo_paths)} supported image(s). "
            "Use JPG, JPEG, or PNG files.",
            file=sys.stderr,
        )
        return 1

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

        embeddings = []
        for photo_path in photo_paths:
            image = cv2.imread(str(photo_path))
            if image is None:
                raise ValueError(f"OpenCV could not read image: {photo_path}")

            image = resize_image(image)
            faces = detect_faces(image, detector)
            face_count = 0 if faces is None else len(faces)
            if face_count != 1:
                raise ValueError(
                    f"Expected exactly one face in {photo_path}; detected {face_count}."
                )

            aligned_face = recognizer.alignCrop(image, faces[0])
            embedding = recognizer.feature(aligned_face)
            embeddings.append(embedding.reshape(-1))

        embedding_matrix = np.stack(embeddings).astype(np.float32, copy=False)
        references = embedding_matrix / np.linalg.norm(
            embedding_matrix, axis=1, keepdims=True
        )
        outliers = find_outliers(references)
        if outliers:
            names = "\n".join(f"  {photo_paths[index].name}" for index in outliers)
            raise ValueError(
                "Nothing saved: these photos do not match most of the others. "
                "They may show another person or be poor quality. "
                f"Replace them and try again:\n{names}"
            )
        np.save(EMBEDDINGS_PATH, embedding_matrix, allow_pickle=False)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1

    print(f"Enrolled {len(photo_paths)} photos.")
    print(f"Saved embeddings: {EMBEDDINGS_PATH}")
    print(f"Embedding array shape: {embedding_matrix.shape}")

    # Score each photo against the others only, never against itself.
    scores = [
        match_score(np.delete(references, index, axis=0), feature)
        for index, feature in enumerate(references)
    ]
    print(f"Lowest / median self-match: {min(scores):.3f} / {np.median(scores):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
