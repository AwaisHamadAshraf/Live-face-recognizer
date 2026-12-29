"""Verify that the project's pretrained face models load in OpenCV."""

from pathlib import Path
import sys

import cv2


# Resolve model paths from the project root, not from the shell's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_MODEL = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"


def main() -> int:
    missing = [
        path for path in (DETECTOR_MODEL, RECOGNIZER_MODEL) if not path.is_file()
    ]
    if missing:
        print("Missing model file(s):")
        for path in missing:
            print(f"  {path}")
        print("Place both provided ONNX models in the project's models/ folder.")
        return 1

    detector = cv2.FaceDetectorYN.create(str(DETECTOR_MODEL), "", (320, 320))
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")

    if detector is None or recognizer is None:
        print("OpenCV did not create both model objects.")
        return 1

    print(f"YuNet face detector loaded: {DETECTOR_MODEL.name}")
    print(f"SFace face recognizer loaded: {RECOGNIZER_MODEL.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
