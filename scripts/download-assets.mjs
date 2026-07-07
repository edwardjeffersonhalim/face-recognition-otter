import fs from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname, "..");

const assets = [
  {
    name: "OpenCV.js runtime",
    url: "https://docs.opencv.org/4.x/opencv.js",
    output: join(rootDir, "public", "opencv", "opencv.js")
  },
  {
    name: "YuNet face detector",
    url: "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    output: join(rootDir, "public", "models", "face_detection_yunet_2023mar.onnx")
  },
  {
    name: "SFace face recognizer",
    url: "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    output: join(rootDir, "public", "models", "face_recognition_sface_2021dec.onnx")
  }
];

async function download(asset) {
  fs.mkdirSync(dirname(asset.output), { recursive: true });
  const response = await fetch(asset.url);
  if (!response.ok) {
    throw new Error(`${asset.name} download failed: ${response.status} ${response.statusText}`);
  }

  const tmpPath = `${asset.output}.tmp`;
  const file = fs.createWriteStream(tmpPath);
  await new Promise((resolve, reject) => {
    response.body.pipeTo(
      new WritableStream({
        write(chunk) {
          file.write(Buffer.from(chunk));
        },
        close() {
          file.end(resolve);
        },
        abort(error) {
          file.destroy(error);
          reject(error);
        }
      })
    ).catch(reject);
  });
  fs.renameSync(tmpPath, asset.output);
  const descriptor = fs.openSync(asset.output, "r");
  const headerBuffer = Buffer.alloc(128);
  const bytesRead = fs.readSync(descriptor, headerBuffer, 0, headerBuffer.length, 0);
  fs.closeSync(descriptor);
  const content = headerBuffer.subarray(0, bytesRead).toString("utf8");
  if (content.startsWith("version https://git-lfs.github.com/spec/")) {
    throw new Error(`${asset.name} resolved to a Git LFS pointer instead of the binary model`);
  }
  const sizeMb = (fs.statSync(asset.output).size / 1024 / 1024).toFixed(2);
  console.log(`Downloaded ${asset.name} -> ${asset.output} (${sizeMb} MB)`);
}

for (const asset of assets) {
  await download(asset);
}
