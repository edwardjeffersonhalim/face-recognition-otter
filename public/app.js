const MODEL_PATHS = {
  yunet: "/models/face_detection_yunet_2023mar.onnx",
  sface: "/models/face_recognition_sface_2021dec.onnx"
};

const CONFIG = {
  inputSize: 640,
  sfaceSize: 112,
  detectorScoreThreshold: 0.55,
  detectorNmsThreshold: 0.3,
  maxDetectionsBeforeNms: 300,
  minFaceHeightRatio: 0.16,
  maxFaceHeightRatio: 0.76,
  minSecondaryFaceHeightRatio: 0.2,
  minSecondaryFaceScore: 0.8,
  secondaryFaceScoreRatio: 0.9,
  secondaryFaceMinCenterDistanceRatio: 0.75,
  liveAnalysisIntervalMs: 350,
  maxCenterOffsetRatio: 0.23,
  minBrightness: 55,
  maxBrightness: 225,
  minContrast: 24,
  minSharpness: 16,
  maxRollDegrees: 16,
  maxYawProxyRatio: 0.28,
  minEyeDistanceRatio: 0.22,
  minEyeDarkRatio: 0.025,
  minMouthDarkRatio: 0.015,
  minFeatureContrast: 10,
  minFeatureEdgeDensity: 0.015
};

const state = {
  runtimeReady: false,
  cameraReady: false,
  yunetSession: null,
  sfaceSession: null,
  runtimePath: "-",
  latestGate: null,
  clockIn: null,
  clockOut: null,
  lastResult: null
};

const els = {
  video: document.getElementById("camera"),
  overlay: document.getElementById("overlay"),
  cameraGuide: document.getElementById("cameraGuide"),
  gateInstruction: document.getElementById("gateInstruction"),
  gatePill: document.getElementById("gatePill"),
  runtimeBadge: document.getElementById("runtimeBadge"),
  startCameraBtn: document.getElementById("startCameraBtn"),
  captureInBtn: document.getElementById("captureInBtn"),
  captureOutBtn: document.getElementById("captureOutBtn"),
  compareBtn: document.getElementById("compareBtn"),
  thresholdInput: document.getElementById("thresholdInput"),
  thresholdValue: document.getElementById("thresholdValue"),
  statusText: document.getElementById("statusText"),
  workingCanvas: document.getElementById("workingCanvas"),
  clockInCanvas: document.getElementById("clockInCanvas"),
  clockOutCanvas: document.getElementById("clockOutCanvas"),
  clockInState: document.getElementById("clockInState"),
  clockOutState: document.getElementById("clockOutState"),
  clockInIssues: document.getElementById("clockInIssues"),
  clockOutIssues: document.getElementById("clockOutIssues"),
  finalResult: document.getElementById("finalResult"),
  similarityValue: document.getElementById("similarityValue"),
  distanceValue: document.getElementById("distanceValue"),
  recognitionPath: document.getElementById("recognitionPath"),
  alignedInCanvas: document.getElementById("alignedInCanvas"),
  alignedOutCanvas: document.getElementById("alignedOutCanvas"),
  exportBtn: document.getElementById("exportBtn"),
  debugJson: document.getElementById("debugJson")
};

boot();

async function boot() {
  bindEvents();
  try {
    setStatus("Loading YuNet and SFace models...");
    await loadRuntime();
    state.runtimeReady = true;
    setRuntimeBadge("Models ready", "good");
    setStatus("Start the camera, then capture clock in and clock out.");
    updateControls();
  } catch (error) {
    setRuntimeBadge("Runtime error", "bad");
    setStatus(error.message);
    console.error(error);
  }
}

function bindEvents() {
  els.startCameraBtn.addEventListener("click", startCamera);
  els.captureInBtn.addEventListener("click", () => captureShot("clockIn"));
  els.captureOutBtn.addEventListener("click", () => captureShot("clockOut"));
  els.compareBtn.addEventListener("click", compareFaces);
  els.thresholdInput.addEventListener("input", () => {
    els.thresholdValue.textContent = Number(els.thresholdInput.value).toFixed(2);
    if (state.lastResult) renderResult(state.lastResult);
  });
  els.exportBtn.addEventListener("click", exportDebugJson);
}

async function loadRuntime() {
  if (!window.ort) {
    throw new Error("ONNX Runtime Web did not load. Check /vendor/ort/ort.min.js.");
  }

  ort.env.wasm.wasmPaths = "/vendor/ort/";
  const availableOpenCvApi = await probeOpenCv();
  state.yunetSession = await ort.InferenceSession.create(MODEL_PATHS.yunet, {
    executionProviders: ["wasm"]
  });
  state.sfaceSession = await ort.InferenceSession.create(MODEL_PATHS.sface, {
    executionProviders: ["wasm"]
  });

  state.runtimePath = availableOpenCvApi
    ? "OpenCV.js API probe passed"
    : "ONNX Runtime Web fallback using OpenCV Zoo YuNet + SFace models";
  els.recognitionPath.textContent = state.runtimePath;
}

async function probeOpenCv() {
  try {
    await waitForOpenCv(2500);
    return Boolean(window.cv?.FaceDetectorYN && window.cv?.FaceRecognizerSF);
  } catch (_) {
    return false;
  }
}

function waitForOpenCv(timeoutMs) {
  return new Promise((resolve, reject) => {
    const startedAt = Date.now();
    const timer = setInterval(() => {
      if (window.cv?.Mat) {
        clearInterval(timer);
        resolve();
      } else if (Date.now() - startedAt > timeoutMs) {
        clearInterval(timer);
        reject(new Error("OpenCV not ready"));
      }
    }, 100);
    window.addEventListener("opencv-ready", () => {
      clearInterval(timer);
      resolve();
    }, { once: true });
  });
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 }
      },
      audio: false
    });
    els.video.srcObject = stream;
    await els.video.play();
    state.cameraReady = true;
    updateControls();
    requestAnimationFrame(liveGateLoop);
    setStatus("Camera ready. Position one face clearly inside the frame.");
  } catch (error) {
    setStatus(`Camera permission failed: ${error.message}`);
  }
}

async function liveGateLoop() {
  if (!state.cameraReady || !state.runtimeReady) return;
  if (els.video.readyState >= 2) {
    drawVideoToCanvas(els.workingCanvas);
    const analysis = await analyzeCanvas(els.workingCanvas);
    state.latestGate = analysis;
    renderOverlay(analysis, els.workingCanvas);
    renderGatePill(analysis);
    updateControls();
  }
  setTimeout(() => requestAnimationFrame(liveGateLoop), CONFIG.liveAnalysisIntervalMs);
}

async function captureShot(slot) {
  drawVideoToCanvas(els.workingCanvas);
  const analysis = await analyzeCanvas(els.workingCanvas);
  if (!analysis.canCapture) {
    renderGatePill(analysis);
    setStatus(`${labelForSlot(slot)} needs retake: ${analysis.issues.join(", ")}`);
    return;
  }

  const targetCanvas = slot === "clockIn" ? els.clockInCanvas : els.clockOutCanvas;
  copyCanvas(els.workingCanvas, targetCanvas);
  state[slot] = {
    slot,
    capturedAt: new Date().toISOString(),
    analysis,
    imageDataUrl: targetCanvas.toDataURL("image/jpeg", 0.92)
  };
  renderShot(slot);
  setStatus(`${labelForSlot(slot)} accepted. ${state.clockIn && state.clockOut ? "Ready to compare." : "Capture the other photo."}`);
  updateControls();
}

async function compareFaces() {
  if (!state.clockIn || !state.clockOut) return;

  try {
    const clockIn = await analyzeCanvas(els.clockInCanvas);
    const clockOut = await analyzeCanvas(els.clockOutCanvas);
    const issues = [
      ...clockIn.issues.map((issue) => `clock_in_${issue}`),
      ...clockOut.issues.map((issue) => `clock_out_${issue}`)
    ];

    if (!clockIn.canCapture || !clockOut.canCapture) {
      renderResult({
        status: "REJECTED",
        matched: false,
        similarity: null,
        threshold: getThreshold(),
        issues,
        clockIn,
        clockOut,
        recognitionPath: state.runtimePath
      });
      return;
    }

    const clockInEmbedding = await extractSfaceFeature(els.clockInCanvas, clockIn.face);
    const clockOutEmbedding = await extractSfaceFeature(els.clockOutCanvas, clockOut.face);
    copyCanvas(clockInEmbedding.alignedCanvas, els.alignedInCanvas);
    copyCanvas(clockOutEmbedding.alignedCanvas, els.alignedOutCanvas);
    const clockInVector = normalizeVector(clockInEmbedding.feature);
    const clockOutVector = normalizeVector(clockOutEmbedding.feature);
    const similarity = round(cosineSimilarity(clockInVector, clockOutVector), 4);
    const distance = round(l2Distance(clockInVector, clockOutVector), 4);
    const embeddingDiagnostics = {
      clockIn: vectorStats(clockInEmbedding.feature),
      clockOut: vectorStats(clockOutEmbedding.feature),
      clockInAligned: clockInEmbedding.alignedStats,
      clockOutAligned: clockOutEmbedding.alignedStats
    };
    const decision = decideMatch(similarity, distance, getThreshold(), embeddingDiagnostics);
    renderResult({
      status: decision.status,
      matched: decision.matched,
      similarity,
      distance,
      threshold: getThreshold(),
      issues: decision.issues,
      embeddingDiagnostics,
      clockIn,
      clockOut,
      recognitionPath: state.runtimePath
    });
  } catch (error) {
    renderResult({
      status: "REJECTED",
      matched: false,
      similarity: null,
      threshold: getThreshold(),
      issues: [error.message],
      clockIn: state.clockIn?.analysis ?? null,
      clockOut: state.clockOut?.analysis ?? null,
      recognitionPath: state.runtimePath
    });
  }
}

async function analyzeCanvas(canvas) {
  const imageStats = calculateImageStats(canvas);
  const faces = await detectFacesWithYunet(canvas);
  const primaryFace = faces[0] ?? null;
  const significantFaces = filterSignificantFaces(faces, canvas);
  const issues = [];

  if (imageStats.brightness < CONFIG.minBrightness) issues.push("lighting_too_dark");
  if (imageStats.brightness > CONFIG.maxBrightness) issues.push("lighting_too_bright");
  if (imageStats.contrast < CONFIG.minContrast) issues.push("low_contrast");
  if (imageStats.sharpness < CONFIG.minSharpness) issues.push("image_too_blurry");
  if (!primaryFace) issues.push("no_face");
  if (significantFaces.length > 1) issues.push("multiple_faces");

  const face = primaryFace;
  if (face) {
    const faceHeightRatio = face.height / canvas.height;
    const centerOffsetRatio = centerOffset(face, canvas);
    const landmarkQuality = evaluateLandmarks(face);

    if (faceHeightRatio < CONFIG.minFaceHeightRatio) issues.push("face_too_far");
    if (faceHeightRatio > CONFIG.maxFaceHeightRatio) issues.push("face_too_close");
    if (centerOffsetRatio > CONFIG.maxCenterOffsetRatio) issues.push("face_off_center");
    if (Math.abs(landmarkQuality.rollDegrees) > CONFIG.maxRollDegrees) issues.push("face_too_tilted");
    if (landmarkQuality.yawProxyRatio > CONFIG.maxYawProxyRatio) issues.push("face_side_angle");
    if (landmarkQuality.eyeDistanceRatio < CONFIG.minEyeDistanceRatio) issues.push("eyes_not_clear");

    const occlusion = evaluateFaceOcclusion(canvas, face);
    for (const issue of occlusion.issues) issues.push(issue);
    face.quality = {
      ...landmarkQuality,
      occlusion
    };
  }

  return {
    canCapture: issues.length === 0,
    issues,
    face,
    faces,
    significantFaces,
    stats: imageStats
  };
}

function filterSignificantFaces(faces, canvas) {
  if (faces.length <= 1) return faces;
  const primaryFace = faces[0];
  return faces.filter((face, index) => {
    if (index === 0) return true;
    const heightRatio = face.height / canvas.height;
    const scoreRatio = face.score / Math.max(primaryFace.score, 1e-6);
    const centerDistanceRatio = distance(faceCenter(face), faceCenter(primaryFace)) /
      Math.max(primaryFace.width, primaryFace.height, 1);
    return heightRatio >= CONFIG.minSecondaryFaceHeightRatio &&
      face.score >= CONFIG.minSecondaryFaceScore &&
      scoreRatio >= CONFIG.secondaryFaceScoreRatio &&
      centerDistanceRatio >= CONFIG.secondaryFaceMinCenterDistanceRatio;
  });
}

async function detectFacesWithYunet(canvas) {
  const detectorInput = createLetterboxedCanvas(canvas, CONFIG.inputSize);
  const tensor = canvasToTensor(detectorInput.canvas, CONFIG.inputSize, {
    color: "bgr",
    normalize: "none"
  });
  const outputs = await state.yunetSession.run({ input: tensor });
  const candidates = [];

  for (const stride of [8, 16, 32]) {
    const cls = outputs[`cls_${stride}`].data;
    const obj = outputs[`obj_${stride}`].data;
    const bbox = outputs[`bbox_${stride}`].data;
    const kps = outputs[`kps_${stride}`].data;
    const grid = CONFIG.inputSize / stride;

    for (let index = 0; index < cls.length; index += 1) {
      const score = Math.sqrt(clamp01(cls[index]) * clamp01(obj[index]));
      if (score < CONFIG.detectorScoreThreshold) continue;
      const row = Math.floor(index / grid);
      const col = index % grid;
      const boxOffset = index * 4;
      const kpsOffset = index * 10;
      const cx = (col + bbox[boxOffset]) * stride;
      const cy = (row + bbox[boxOffset + 1]) * stride;
      const width = Math.exp(bbox[boxOffset + 2]) * stride;
      const height = Math.exp(bbox[boxOffset + 3]) * stride;
      const x1 = cx - width / 2;
      const y1 = cy - height / 2;
      const landmarks = [];
      for (let point = 0; point < 5; point += 1) {
        landmarks.push({
          x: (col + kps[kpsOffset + point * 2]) * stride,
          y: (row + kps[kpsOffset + point * 2 + 1]) * stride
        });
      }
      candidates.push(scaleFaceFromDetectorInput({
        x: x1,
        y: y1,
        width,
        height,
        rightEye: landmarks[0],
        leftEye: landmarks[1],
        nose: landmarks[2],
        rightMouth: landmarks[3],
        leftMouth: landmarks[4],
        score
      }, detectorInput));
    }
  }

  return nonMaxSuppression(
    candidates
      .sort((first, second) => second.score - first.score)
      .slice(0, CONFIG.maxDetectionsBeforeNms),
    CONFIG.detectorNmsThreshold
  );
}

function createLetterboxedCanvas(sourceCanvas, size) {
  const target = document.createElement("canvas");
  target.width = size;
  target.height = size;
  const scale = Math.min(size / sourceCanvas.width, size / sourceCanvas.height);
  const width = sourceCanvas.width * scale;
  const height = sourceCanvas.height * scale;
  const padX = (size - width) / 2;
  const padY = (size - height) / 2;
  const ctx = target.getContext("2d");
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(sourceCanvas, padX, padY, width, height);
  return {
    canvas: target,
    scale,
    padX,
    padY,
    sourceWidth: sourceCanvas.width,
    sourceHeight: sourceCanvas.height
  };
}

function scaleFaceFromDetectorInput(face, transform) {
  const unscalePoint = (point) => ({
    x: (point.x - transform.padX) / transform.scale,
    y: (point.y - transform.padY) / transform.scale
  });
  const topLeft = unscalePoint({ x: face.x, y: face.y });
  const width = face.width / transform.scale;
  const height = face.height / transform.scale;
  const scalePoint = (point) => unscalePoint(point);
  return {
    x: topLeft.x,
    y: topLeft.y,
    width,
    height,
    rightEye: scalePoint(face.rightEye),
    leftEye: scalePoint(face.leftEye),
    nose: scalePoint(face.nose),
    rightMouth: scalePoint(face.rightMouth),
    leftMouth: scalePoint(face.leftMouth),
    score: face.score
  };
}

function nonMaxSuppression(faces, threshold) {
  const picked = [];
  for (const face of faces) {
    if (picked.every((selected) => intersectionOverUnion(face, selected) <= threshold)) {
      picked.push(face);
    }
  }
  return picked;
}

async function extractSfaceFeature(canvas, face) {
  const alignment = alignFaceToCanvas(canvas, face);
  const alignedStats = calculateAlignedCropStats(alignment.canvas);
  const tensor = canvasToTensor(alignment.canvas, CONFIG.sfaceSize, {
    color: "rgb",
    normalize: "none"
  });
  const outputs = await state.sfaceSession.run({ data: tensor });
  const feature = Array.from(outputs.fc1?.data ?? []);
  if (feature.length !== 128 || feature.some((value) => !Number.isFinite(value))) {
    throw new Error("invalid_sface_embedding");
  }
  return {
    feature,
    alignedCanvas: alignment.canvas,
    alignedStats: {
      ...alignedStats,
      alignmentError: round(alignment.error, 3)
    }
  };
}

function alignFaceToCanvas(sourceCanvas, face) {
  const target = document.createElement("canvas");
  target.width = CONFIG.sfaceSize;
  target.height = CONFIG.sfaceSize;
  const ctx = target.getContext("2d");
  const matrix = similarityFromPoints(
    [face.rightEye, face.leftEye, face.nose, face.rightMouth, face.leftMouth],
    [
      { x: 38.2946, y: 51.6963 },
      { x: 73.5318, y: 51.5014 },
      { x: 56.0252, y: 71.7366 },
      { x: 41.5493, y: 92.3655 },
      { x: 70.7299, y: 92.2041 }
    ]
  );
  ctx.setTransform(matrix.a, matrix.b, matrix.c, matrix.d, matrix.e, matrix.f);
  ctx.drawImage(sourceCanvas, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  return {
    canvas: target,
    error: landmarkReprojectionError(matrix, [
      face.rightEye,
      face.leftEye,
      face.nose,
      face.rightMouth,
      face.leftMouth
    ], [
      { x: 38.2946, y: 51.6963 },
      { x: 73.5318, y: 51.5014 },
      { x: 56.0252, y: 71.7366 },
      { x: 41.5493, y: 92.3655 },
      { x: 70.7299, y: 92.2041 }
    ])
  };
}

function similarityFromPoints(src, dst) {
  const m = [];
  const b = [];
  for (let index = 0; index < src.length; index += 1) {
    const source = src[index];
    const target = dst[index];
    m.push([source.x, -source.y, 1, 0]);
    b.push(target.x);
    m.push([source.y, source.x, 0, 1]);
    b.push(target.y);
  }
  const solution = solveLeastSquares(m, b);
  const a = solution[0];
  const rotation = solution[1];
  return {
    a,
    b: rotation,
    c: -rotation,
    d: a,
    e: solution[2],
    f: solution[3]
  };
}

function solveLeastSquares(matrix, vector) {
  const cols = matrix[0].length;
  const normal = Array.from({ length: cols }, () => Array(cols).fill(0));
  const rhs = Array(cols).fill(0);
  for (let row = 0; row < matrix.length; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      rhs[col] += matrix[row][col] * vector[row];
      for (let inner = 0; inner < cols; inner += 1) {
        normal[col][inner] += matrix[row][col] * matrix[row][inner];
      }
    }
  }
  return solveLinearSystem(normal, rhs);
}

function solveLinearSystem(matrix, vector) {
  const n = vector.length;
  const a = matrix.map((row, index) => [...row, vector[index]]);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    [a[col], a[pivot]] = [a[pivot], a[col]];
    const divisor = a[col][col] || 1e-12;
    for (let item = col; item <= n; item += 1) a[col][item] /= divisor;
    for (let row = 0; row < n; row += 1) {
      if (row === col) continue;
      const factor = a[row][col];
      for (let item = col; item <= n; item += 1) a[row][item] -= factor * a[col][item];
    }
  }
  return a.map((row) => row[n]);
}

function landmarkReprojectionError(matrix, src, dst) {
  let total = 0;
  for (let index = 0; index < src.length; index += 1) {
    const projected = {
      x: matrix.a * src[index].x + matrix.c * src[index].y + matrix.e,
      y: matrix.b * src[index].x + matrix.d * src[index].y + matrix.f
    };
    total += distance(projected, dst[index]);
  }
  return total / Math.max(src.length, 1);
}

function calculateAlignedCropStats(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  let blackPixels = 0;
  let sum = 0;
  let sumSq = 0;
  const pixelCount = canvas.width * canvas.height;

  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    const offset = pixel * 4;
    const r = data[offset];
    const g = data[offset + 1];
    const b = data[offset + 2];
    const brightness = 0.299 * r + 0.587 * g + 0.114 * b;
    if (r < 8 && g < 8 && b < 8) blackPixels += 1;
    sum += brightness;
    sumSq += brightness * brightness;
  }

  const mean = sum / Math.max(pixelCount, 1);
  const variance = Math.max(sumSq / Math.max(pixelCount, 1) - mean * mean, 0);
  return {
    blackRatio: round(blackPixels / Math.max(pixelCount, 1), 4),
    brightness: round(mean, 2),
    contrast: round(Math.sqrt(variance), 2)
  };
}

function evaluateFaceOcclusion(sourceCanvas, face) {
  const alignment = alignFaceToCanvas(sourceCanvas, face);
  const regions = {
    eyes: featureRegionStats(alignment.canvas, 28, 40, 56, 22),
    nose: featureRegionStats(alignment.canvas, 43, 61, 28, 22),
    mouth: featureRegionStats(alignment.canvas, 34, 82, 44, 18)
  };
  const issues = [];

  if (
    regions.eyes.darkRatio < CONFIG.minEyeDarkRatio ||
    regions.eyes.contrast < CONFIG.minFeatureContrast ||
    regions.eyes.edgeDensity < CONFIG.minFeatureEdgeDensity
  ) {
    issues.push("eyes_occluded");
  }

  if (
    regions.nose.contrast < CONFIG.minFeatureContrast ||
    regions.nose.edgeDensity < CONFIG.minFeatureEdgeDensity
  ) {
    issues.push("nose_occluded");
  }

  if (
    regions.mouth.darkRatio < CONFIG.minMouthDarkRatio ||
    regions.mouth.contrast < CONFIG.minFeatureContrast ||
    regions.mouth.edgeDensity < CONFIG.minFeatureEdgeDensity
  ) {
    issues.push("mouth_occluded");
  }

  return {
    issues,
    regions
  };
}

function featureRegionStats(canvas, x, y, width, height) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const { data } = ctx.getImageData(x, y, width, height);
  const gray = new Float32Array(width * height);
  let sum = 0;
  let sumSq = 0;
  let darkPixels = 0;

  for (let pixel = 0; pixel < gray.length; pixel += 1) {
    const offset = pixel * 4;
    const brightness = 0.299 * data[offset] + 0.587 * data[offset + 1] + 0.114 * data[offset + 2];
    gray[pixel] = brightness;
    sum += brightness;
    sumSq += brightness * brightness;
    if (brightness < 72) darkPixels += 1;
  }

  const mean = sum / Math.max(gray.length, 1);
  const variance = Math.max(sumSq / Math.max(gray.length, 1) - mean * mean, 0);
  return {
    brightness: round(mean, 2),
    contrast: round(Math.sqrt(variance), 2),
    darkRatio: round(darkPixels / Math.max(gray.length, 1), 4),
    edgeDensity: round(calculateEdgeDensity(gray, width, height), 4)
  };
}

function calculateEdgeDensity(gray, width, height) {
  let strongEdges = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const i = y * width + x;
      const dx = gray[i + 1] - gray[i - 1];
      const dy = gray[i + width] - gray[i - width];
      if (Math.hypot(dx, dy) > 18) strongEdges += 1;
      count += 1;
    }
  }
  return strongEdges / Math.max(count, 1);
}

function canvasToTensor(canvas, size, options) {
  const work = document.createElement("canvas");
  work.width = size;
  work.height = size;
  const ctx = work.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(canvas, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  const planeSize = size * size;
  const tensor = new Float32Array(3 * planeSize);

  for (let pixel = 0; pixel < planeSize; pixel += 1) {
    const source = pixel * 4;
    const r = data[source];
    const g = data[source + 1];
    const b = data[source + 2];
    const values = options.color === "bgr" ? [b, g, r] : [r, g, b];
    for (let channel = 0; channel < 3; channel += 1) {
      tensor[channel * planeSize + pixel] = normalizePixel(values[channel], options.normalize);
    }
  }

  return new ort.Tensor("float32", tensor, [1, 3, size, size]);
}

function normalizePixel(value, mode) {
  if (mode === "sface") return (value - 127.5) / 128;
  return value;
}

function evaluateLandmarks(face) {
  const rightEye = face.rightEye;
  const leftEye = face.leftEye;
  const nose = face.nose;
  const eyeDistance = distance(rightEye, leftEye);
  const eyeCenter = {
    x: (rightEye.x + leftEye.x) / 2,
    y: (rightEye.y + leftEye.y) / 2
  };
  const rollDegrees = Math.atan2(leftEye.y - rightEye.y, leftEye.x - rightEye.x) * 180 / Math.PI;
  const yawProxyRatio = Math.abs(nose.x - eyeCenter.x) / Math.max(eyeDistance, 1);
  return {
    eyeDistanceRatio: eyeDistance / Math.max(face.width, 1),
    rollDegrees,
    yawProxyRatio
  };
}

function calculateImageStats(canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const gray = new Float32Array(width * height);
  let sum = 0;
  let sumSq = 0;

  for (let pixel = 0; pixel < gray.length; pixel += 1) {
    const offset = pixel * 4;
    const brightness = 0.299 * data[offset] + 0.587 * data[offset + 1] + 0.114 * data[offset + 2];
    gray[pixel] = brightness;
    sum += brightness;
    sumSq += brightness * brightness;
  }

  const brightness = sum / gray.length;
  const variance = Math.max(sumSq / gray.length - brightness * brightness, 0);
  return {
    brightness: round(brightness),
    contrast: round(Math.sqrt(variance)),
    sharpness: round(calculateSharpness(gray, width, height)),
    canvasWidth: canvas.width,
    canvasHeight: canvas.height
  };
}

function calculateSharpness(gray, width, height) {
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y += 2) {
    for (let x = 1; x < width - 1; x += 2) {
      const i = y * width + x;
      const lap =
        -4 * gray[i] +
        gray[i - 1] +
        gray[i + 1] +
        gray[i - width] +
        gray[i + width];
      sum += lap;
      sumSq += lap * lap;
      count += 1;
    }
  }
  const mean = sum / Math.max(count, 1);
  return sumSq / Math.max(count, 1) - mean * mean;
}

function drawVideoToCanvas(canvas) {
  const width = els.video.videoWidth || 960;
  const height = els.video.videoHeight || 540;
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(els.video, 0, 0, width, height);
}

function copyCanvas(source, target) {
  target.width = source.width;
  target.height = source.height;
  target.getContext("2d").drawImage(source, 0, 0);
}

function renderOverlay(analysis, sourceCanvas) {
  const canvas = els.overlay;
  const rect = els.video.getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!analysis.face) return;

  const scaleX = canvas.width / sourceCanvas.width;
  const scaleY = canvas.height / sourceCanvas.height;
  const face = analysis.face;
  ctx.strokeStyle = analysis.canCapture ? "#22c55e" : "#ef4444";
  ctx.lineWidth = 3;
  ctx.strokeRect(face.x * scaleX, face.y * scaleY, face.width * scaleX, face.height * scaleY);
  ctx.fillStyle = "#facc15";
  for (const point of [face.rightEye, face.leftEye, face.nose, face.rightMouth, face.leftMouth]) {
    ctx.beginPath();
    ctx.arc(point.x * scaleX, point.y * scaleY, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function renderGatePill(analysis) {
  const instruction = getCaptureInstruction(analysis);
  els.cameraGuide.classList.toggle("guide-ready", analysis.canCapture);
  els.cameraGuide.classList.toggle("guide-blocked", !analysis.canCapture);
  els.cameraGuide.classList.toggle("guide-wait", false);
  els.gateInstruction.classList.toggle("good", analysis.canCapture);
  els.gateInstruction.classList.toggle("bad", !analysis.canCapture);
  els.gateInstruction.textContent = instruction;
  els.gatePill.classList.toggle("good", analysis.canCapture);
  els.gatePill.classList.toggle("bad", !analysis.canCapture);
  els.gatePill.textContent = analysis.canCapture
    ? "Face quality ready"
    : `Blocked: ${analysis.issues.join(", ")}`;
}

function renderShot(slot) {
  const capture = state[slot];
  const stateEl = slot === "clockIn" ? els.clockInState : els.clockOutState;
  const issuesEl = slot === "clockIn" ? els.clockInIssues : els.clockOutIssues;
  stateEl.textContent = capture.analysis.canCapture ? "Accepted" : "Rejected";
  renderIssues(issuesEl, capture.analysis.issues, capture.analysis.stats);
}

function renderIssues(container, issues, stats) {
  container.innerHTML = "";
  const summary = document.createElement("li");
  summary.textContent = `brightness ${stats.brightness}, contrast ${stats.contrast}, sharpness ${stats.sharpness}`;
  container.append(summary);
  for (const issue of issues.length ? issues : ["quality_passed"]) {
    const item = document.createElement("li");
    item.textContent = issue;
    container.append(item);
  }
}

function renderResult(result) {
  const threshold = getThreshold();
  if (result.similarity != null) {
    result.threshold = threshold;
    const decision = decideMatch(
      result.similarity,
      result.distance,
      threshold,
      result.embeddingDiagnostics
    );
    result.matched = decision.matched;
    result.status = decision.status;
    result.issues = decision.issues;
  }
  state.lastResult = result;
  els.finalResult.textContent = result.status;
  els.finalResult.className = `final-result ${result.status.toLowerCase()}`;
  els.similarityValue.textContent = result.similarity == null ? "-" : result.similarity.toFixed(4);
  els.distanceValue.textContent = result.distance == null ? "-" : result.distance.toFixed(4);
  els.recognitionPath.textContent = result.recognitionPath || "-";
  els.debugJson.textContent = JSON.stringify(sanitizeResult(result), null, 2);
  els.exportBtn.disabled = false;
  setStatus(result.status === "REJECTED" ? `Rejected: ${result.issues.join(", ")}` : `Comparison complete: ${result.status}`);
}

function sanitizeResult(result) {
  return {
    status: result.status,
    matched: result.matched,
    similarity: result.similarity,
    distance: result.distance,
    threshold: result.threshold,
    recognitionPath: result.recognitionPath,
    issues: result.issues,
    embeddingDiagnostics: result.embeddingDiagnostics,
    clockIn: sanitizeAnalysis(result.clockIn),
    clockOut: sanitizeAnalysis(result.clockOut)
  };
}

function sanitizeAnalysis(analysis) {
  if (!analysis) return null;
  const faceHeightRatio = analysis.face
    ? round(analysis.face.height / Math.max(analysis.stats?.canvasHeight ?? 1, 1), 3)
    : null;
  return {
    canCapture: analysis.canCapture,
    issues: analysis.issues,
    stats: analysis.stats,
    candidates: analysis.faces?.length ?? 0,
    significantCandidates: analysis.significantFaces?.length ?? 0,
    faceHeightRatio,
    face: analysis.face
      ? {
          x: round(analysis.face.x),
          y: round(analysis.face.y),
          width: round(analysis.face.width),
          height: round(analysis.face.height),
          score: round(analysis.face.score, 4),
          quality: analysis.face.quality
        }
      : null
  };
}

function exportDebugJson() {
  if (!state.lastResult) return;
  const blob = new Blob([JSON.stringify(sanitizeResult(state.lastResult), null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `face-clock-debug-${Date.now()}.json`;
  link.click();
  URL.revokeObjectURL(url);
}

function updateControls() {
  const ready = state.runtimeReady && state.cameraReady;
  const captureReady = ready && Boolean(state.latestGate?.canCapture);
  els.captureInBtn.disabled = !captureReady;
  els.captureOutBtn.disabled = !captureReady;
  els.compareBtn.disabled = !(state.clockIn && state.clockOut);
}

function setRuntimeBadge(text, kind) {
  els.runtimeBadge.textContent = text;
  els.runtimeBadge.className = `badge badge-${kind}`;
}

function setStatus(text) {
  els.statusText.textContent = text;
}

function getThreshold() {
  return Number(els.thresholdInput.value);
}

function labelForSlot(slot) {
  return slot === "clockIn" ? "Clock in" : "Clock out";
}

function getCaptureInstruction(analysis) {
  if (!analysis.face) return "Place one face inside the guide";
  const issueMessages = [
    ["multiple_faces", "Only one face in frame"],
    ["face_too_far", "Move closer"],
    ["face_too_close", "Move back"],
    ["face_off_center", "Center your face in the oval"],
    ["face_too_tilted", "Keep your face straight"],
    ["face_side_angle", "Face the camera directly"],
    ["eyes_occluded", "Keep both eyes visible"],
    ["nose_occluded", "Keep your nose visible"],
    ["mouth_occluded", "Keep your mouth visible"],
    ["eyes_not_clear", "Keep both eyes visible"],
    ["lighting_too_dark", "Improve lighting"],
    ["lighting_too_bright", "Reduce bright backlight"],
    ["low_contrast", "Improve lighting contrast"],
    ["image_too_blurry", "Hold still"]
  ];
  for (const [issue, message] of issueMessages) {
    if (analysis.issues.includes(issue)) return message;
  }
  return "Ready - hold still";
}

function centerOffset(face, canvas) {
  const imageCenter = {
    x: canvas.width / 2,
    y: canvas.height / 2
  };
  const diagonal = Math.sqrt(canvas.width * canvas.width + canvas.height * canvas.height);
  return distance(faceCenter(face), imageCenter) / diagonal;
}

function faceCenter(face) {
  return {
    x: face.x + face.width / 2,
    y: face.y + face.height / 2
  };
}

function distance(first, second) {
  return Math.hypot(first.x - second.x, first.y - second.y);
}

function cosineSimilarity(first, second) {
  let dot = 0;
  let firstNorm = 0;
  let secondNorm = 0;
  const length = Math.min(first.length, second.length);
  for (let i = 0; i < length; i += 1) {
    dot += first[i] * second[i];
    firstNorm += first[i] * first[i];
    secondNorm += second[i] * second[i];
  }
  return dot / (Math.sqrt(firstNorm) * Math.sqrt(secondNorm));
}

function normalizeVector(vector) {
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)) || 1;
  return vector.map((value) => value / norm);
}

function l2Distance(first, second) {
  const length = Math.min(first.length, second.length);
  let sum = 0;
  for (let index = 0; index < length; index += 1) {
    const delta = first[index] - second[index];
    sum += delta * delta;
  }
  return Math.sqrt(sum);
}

function decideMatch(similarity, distanceValue, threshold, embeddingDiagnostics) {
  const matched = similarity >= threshold;
  return {
    status: matched ? "MATCH" : "MISMATCH",
    matched,
    issues: matched ? [] : ["below_similarity_threshold"]
  };
}

function vectorStats(vector) {
  const length = vector.length || 1;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumSq = 0;
  for (const value of vector) {
    min = Math.min(min, value);
    max = Math.max(max, value);
    sum += value;
    sumSq += value * value;
  }
  const mean = sum / length;
  const variance = Math.max(sumSq / length - mean * mean, 0);
  return {
    length: vector.length,
    norm: round(Math.sqrt(sumSq), 4),
    mean: round(mean, 4),
    stdDev: round(Math.sqrt(variance), 4),
    min: round(min, 4),
    max: round(max, 4)
  };
}

function intersectionOverUnion(first, second) {
  const x1 = Math.max(first.x, second.x);
  const y1 = Math.max(first.y, second.y);
  const x2 = Math.min(first.x + first.width, second.x + second.width);
  const y2 = Math.min(first.y + first.height, second.y + second.height);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const firstArea = first.width * first.height;
  const secondArea = second.width * second.height;
  return intersection / Math.max(firstArea + secondArea - intersection, 1);
}

function clamp01(value) {
  return Math.min(Math.max(value, 0), 1);
}

function round(value, decimals = 2) {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}
