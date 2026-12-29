"""Take enrollment photos of one consenting person with the webcam."""

from datetime import datetime
import sys

import cv2

from enroll import IMAGE_EXTENSIONS, KNOWN_DIR
from face_utils import detect_faces, load_detector, resize_image


TARGET_PHOTOS = 15
MIN_FACE_WIDTH = 80  # Pixels, after resizing the frame to 640 px.
MIN_CONFIDENCE = 0.85
POSES = (
    "Look straight at the camera",
    "Turn your head slightly LEFT",
    "Turn your head slightly RIGHT",
    "Tilt your chin slightly UP",
    "Tilt your chin slightly DOWN",
    "Smile",
    "Move a little further back",
    "Change the lighting (face a window or lamp)",
)


def find_problem(faces) -> str | None:
    """Explain why the current frame is unsuitable, or return None if it is good."""
    if faces is None or len(faces) == 0:
        return "No face found"
    if len(faces) > 1:
        return "Only one person may be in view"
    if faces[0][2] < MIN_FACE_WIDTH:
        return "Move closer"
    if faces[0][-1] < MIN_CONFIDENCE:
        return "Face not clear enough"
    return None


def main() -> int:
    KNOWN_DIR.mkdir(parents=True, exist_ok=True)
    count = sum(
        path.suffix.lower() in IMAGE_EXTENSIONS for path in KNOWN_DIR.iterdir()
    )
    if count >= TARGET_PHOTOS:
        print(f"{KNOWN_DIR} already has {count} photos. Run scripts/enroll.py next.")
        return 0

    try:
        detector = load_detector()
    except (FileNotFoundError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        print("Could not open webcam 0. Check app permissions.", file=sys.stderr)
        return 1

    print("Click the video window. SPACE takes a photo, q quits.")
    try:
        while count < TARGET_PHOTOS:
            success, frame = camera.read()
            if not success:
                print("Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            # Draw on a copy so the saved photo stays clean.
            preview = resize_image(frame).copy()
            problem = find_problem(detect_faces(preview, detector))
            message = problem or f"{POSES[count % len(POSES)]}, then press SPACE"
            color = (0, 0, 255) if problem else (0, 255, 0)
            for text, y in ((f"Photo {count + 1}/{TARGET_PHOTOS}", 25), (message, 50)):
                cv2.putText(
                    preview, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA,
                )
            cv2.imshow("Capture enrollment photos", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if problem:
                    print(f"Photo not taken: {problem}.")
                    continue
                name = datetime.now().strftime("webcam_%Y%m%d_%H%M%S_%f.jpg")
                if not cv2.imwrite(str(KNOWN_DIR / name), frame):
                    print(f"Could not save photo: {name}", file=sys.stderr)
                    return 1
                count += 1
                print(f"Saved {count}/{TARGET_PHOTOS}: {name}")
    except cv2.error as error:
        print(f"OpenCV webcam error: {error}", file=sys.stderr)
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"{count} photo(s) in {KNOWN_DIR}. Next: scripts/enroll.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
