import json
from pathlib import Path

import cv2
import numpy as np


DATASET_DIR = Path("face_db")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "lbph_face_model.yml"
LABELS_PATH = MODEL_DIR / "labels.json"
FACE_SIZE = (200, 200)


def collect_faces(dataset_dir: Path):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = []
    labels = []
    label_to_name = {}
    sample_counts = {}

    label_id = 0
    person_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])

    if not person_dirs:
        raise ValueError(
            f"No person folders found in {dataset_dir}. "
            "Create folders like face_db/alexa, face_db/bran, etc."
        )

    for person_dir in person_dirs:
        person_name = person_dir.name
        label_to_name[label_id] = person_name
        sample_counts[person_name] = 0

        image_files = sorted(
            [
                p
                for p in person_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            ]
        )

        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            detected = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

            if len(detected) == 0:
                continue

            # Use the largest face in each image.
            x, y, w, h = max(detected, key=lambda box: box[2] * box[3])
            face = gray[y : y + h, x : x + w]
            face = cv2.resize(face, FACE_SIZE)

            faces.append(face)
            labels.append(label_id)
            sample_counts[person_name] += 1

        label_id += 1

    return faces, labels, label_to_name, sample_counts


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"{DATASET_DIR} not found. Create it and add person folders with images."
        )

    faces, labels, label_to_name, sample_counts = collect_faces(DATASET_DIR)

    if len(faces) < 2:
        raise ValueError(
            "Not enough training faces found. Add more clear face images in face_db/<name>/."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(str(MODEL_PATH))

    with LABELS_PATH.open("w", encoding="utf-8") as f:
        json.dump(label_to_name, f, indent=2)

    print(f"Training complete. Saved model: {MODEL_PATH}")
    print(f"Saved labels: {LABELS_PATH}")
    print("Samples used:")
    for person_name, count in sample_counts.items():
        print(f"  {person_name}: {count}")


if __name__ == "__main__":
    main()
