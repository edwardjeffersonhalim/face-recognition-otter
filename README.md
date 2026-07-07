# Otter Face Recognition Clock Demo

Standalone browser demo for comparing a `clock_in` face capture with a `clock_out` face capture.

The app uses:

- Browser camera capture with `getUserMedia`
- OpenCV YuNet (`FaceDetectorYN`) for face detection and 5 landmarks
- OpenCV Zoo YuNet and SFace ONNX models
- ONNX Runtime Web for local browser inference when the available OpenCV.js build does not export `FaceDetectorYN` / `FaceRecognizerSF`

No photos are uploaded or persisted. Processing runs in the browser.

## Setup

```bash
npm install
npm run download:assets
npm start
```

Open `http://127.0.0.1:5178`.

## Expected Assets

The download script writes:

- `public/opencv/opencv.js`
- `public/models/face_detection_yunet_2023mar.onnx`
- `public/models/face_recognition_sface_2021dec.onnx`

`GET /api/health` reports whether these files exist.

The downloaded official OpenCV.js runtime is probed at startup. If it does not expose the face-specific wrappers, the app still runs the same OpenCV Zoo YuNet/SFace models through ONNX Runtime Web.

## Demo Flow

1. Start camera.
2. Capture clock in.
3. Capture clock out.
4. Compare faces.

Each capture is blocked if the face quality gate fails: no face, multiple faces, poor lighting, blur, off-center face, face too close/far, tilted face, side-facing pose, or unclear eye landmarks.

The threshold defaults to `0.55` and can be adjusted in the UI while the raw cosine score remains visible.
