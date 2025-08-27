# detect.py
import argparse
import cv2
import numpy as np

# Optional beep (safe fallback if pygame missing)
try:
    import pygame
    pygame.mixer.init()
    _SOUND = True
except Exception:
    _SOUND = False

from model import FaceMaskDetector


def beep():
    if not _SOUND:
        return
    try:
        sr, dur_ms, freq = 22050, 200, 880
        frames = int(sr * dur_ms / 1000)
        t = np.arange(frames)
        wave = (np.sin(2*np.pi*freq*t/sr) * 32767).astype(np.int16)
        pygame.sndarray.make_sound(wave).play()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="Real-time Face Mask Detection")
    ap.add_argument("--model", default="mask_detection_model.h5")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.7,
                    help="Confidence threshold for classification")
    args = ap.parse_args()

    detector = FaceMaskDetector(model_path=args.model)
    if detector.model is None:
        raise SystemExit("Could not load model. Train first or check path.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    print("Press 's' to save a screenshot, 'q' to quit.")
    no_mask_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        # Pass threshold into detect_on_frame
        frame, results = detector.detect_on_frame(frame, threshold=args.threshold)

        # alert if any face is confidently 'No Mask'
        if any(r["class"] == 0 and r["conf"] >= args.threshold for r in results):
            no_mask_frames += 1
            if no_mask_frames % 30 == 0:  # roughly once per second at ~30fps
                beep()
                print("ALERT: No Mask detected.")
        else:
            no_mask_frames = 0

        cv2.putText(frame, f"Faces: {len(results)}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "q: quit  s: screenshot",
                    (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Face Mask Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            import time
            name = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(name, frame)
            print(f"Saved {name}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
