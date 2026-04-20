# Real-Time Human Face Recognition (OpenCV + LBPH)

This project trains a face recognizer from your image database and runs real-time recognition using webcam.

## 1) Install dependencies

```bash
pip install opencv-contrib-python numpy
```

## 2) Build your face database

Use this folder layout:

```text
face_db/
  your_name/
    img1.jpg
    img2.jpg
  friend_1/
    img1.jpg
    img2.jpg
```

Option A: Add images manually into each person's folder.  
Option B: Capture with webcam:

```bash
python capture_faces.py --name your_name --count 50
python capture_faces.py --name friend_1 --count 50
```

## 3) Train the recognizer

```bash
python train_model.py
```

This saves:
- `models/lbph_face_model.yml`
- `models/labels.json`

## 4) Run real-time recognition

```bash
python realtime_recognition.py
```

- Green box: recognized person
- Red box: unknown person
- Press `q` to quit

## Tips for better accuracy

- Use 30-80 images per person.
- Include different lighting, angles, and expressions.
- Keep faces clear and not too far from camera.
- Retrain (`train_model.py`) every time you add new images.
