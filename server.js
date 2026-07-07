import express from "express";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const publicDir = path.join(__dirname, "public");
const ortDistDir = path.join(__dirname, "node_modules", "onnxruntime-web", "dist");
const app = express();
const port = Number(process.env.PORT || 5178);
const host = process.env.HOST || "127.0.0.1";

const requiredAssets = {
  opencv: "/opencv/opencv.js",
  yunet: "/models/face_detection_yunet_2023mar.onnx",
  sface: "/models/face_recognition_sface_2021dec.onnx"
};

app.disable("x-powered-by");
app.use(
  express.static(publicDir, {
    etag: true,
    maxAge: "1h"
  })
);
app.use(
  "/vendor/ort",
  express.static(ortDistDir, {
    etag: true,
    maxAge: "1h"
  })
);

app.get("/api/health", (_req, res) => {
  const assets = Object.fromEntries(
    Object.entries(requiredAssets).map(([key, routePath]) => {
      const filePath = path.join(publicDir, routePath);
      const exists = fs.existsSync(filePath);
      const stat = exists ? fs.statSync(filePath) : null;
      return [
        key,
        {
          path: routePath,
          exists,
          size: stat?.size ?? 0
        }
      ];
    })
  );
  assets.ort = {
    path: "/vendor/ort/ort.min.js",
    exists: fs.existsSync(path.join(ortDistDir, "ort.min.js")),
    size: fs.existsSync(path.join(ortDistDir, "ort.min.js"))
      ? fs.statSync(path.join(ortDistDir, "ort.min.js")).size
      : 0
  };

  res.json({
    ok: Object.values(assets).every((asset) => asset.exists && asset.size > 0),
    runtime: "browser-opencv-yunet-sface",
    assets
  });
});

app.get("*", (_req, res) => {
  res.sendFile(path.join(publicDir, "index.html"));
});

app.listen(port, host, () => {
  const displayHost = host === "0.0.0.0" ? "localhost" : host;
  console.log(`Face recognition demo running at http://${displayHost}:${port}`);
  if (host === "0.0.0.0") {
    console.log("LAN access enabled. Open this server with your machine's local IP address.");
  }
});
