import json
from pathlib import Path

import cv2


MODEL_PATH = Path("models/lbph_face_model.yml")
LABELS_PATH = Path("models/labels.json")
CONFIDENCE_THRESHOLD = 65.0
CAMERA_INDEX = 0


def load_artifacts():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError(
            "Model files not found. Run train_model.py first to create them."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))

    with LABELS_PATH.open("r", encoding="utf-8") as f:
        label_to_name = {int(k): v for k, v in json.load(f).items()}

    return recognizer, label_to_name


def main():
    recognizer, label_to_name = load_artifacts()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = gray[y : y + h, x : x + w]
            face = cv2.resize(face, (200, 200))

            label, confidence = recognizer.predict(face)
            if confidence <= CONFIDENCE_THRESHOLD:
                name = label_to_name.get(label, "Unknown")
                color = (60, 255, 60)
            else:
                name = "Unknown"
                color = (50, 60, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"{name} ({confidence:.1f})",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

        cv2.imshow("Real-Time Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
