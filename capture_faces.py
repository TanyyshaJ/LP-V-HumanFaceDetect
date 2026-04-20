import argparse
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture face images from webcam into face_db/<name>/."
    )
    parser.add_argument("--name", required=True, help="Person name folder to save images.")
    parser.add_argument(
        "--count", type=int, default=40, help="Number of face images to capture."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    return parser.parse_args()


def main():
    args = parse_args()
    person_dir = Path("face_db") / args.name.strip().lower().replace(" ", "_")
    person_dir.mkdir(parents=True, exist_ok=True)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    saved = 0
    frame_id = 0

    print("Press 'q' to quit early.")
    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 255, 60), 2)

        # Save one sample every few frames to reduce near-duplicates.
        if len(faces) > 0 and frame_id % 5 == 0:
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            face = gray[y : y + h, x : x + w]
            face = cv2.resize(face, (200, 200))
            out_path = person_dir / f"{args.name}_{saved:03d}.jpg"
            cv2.imwrite(str(out_path), face)
            saved += 1

        cv2.putText(
            frame,
            f"Saved: {saved}/{args.count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Capture Faces", frame)
        frame_id += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Saved {saved} face images to: {person_dir}")


if __name__ == "__main__":
    main()
