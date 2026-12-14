import fs from "node:fs";
import path from "node:path";

const ASSETS = [
  {
    dest: "public/models/cctv_yolo11.onnx",
    url: "https://drive.usercontent.google.com/download?id=1zPfhBlNUUY3tGlF5RgcO-qxGKw0QkpTk&export=download&confirm=t",
    minBytes: 5_000_000,
  },
  {
    dest: "public/models/cctv_yolo11s_v5_960.onnx",
    url: "https://drive.usercontent.google.com/download?id=1DhHEesDFYxbXBeschI9Im64oucBCm51h&export=download&confirm=t",
    minBytes: 20_000_000,
  },
  {
    dest: "public/models/cctv_yolo11m_v6_832.onnx",
    url: "https://drive.usercontent.google.com/download?id=1of1VPMzcGYF1uWO1ay9lgpYdwyTvfVKw&export=download&confirm=t",
    minBytes: 50_000_000,
  },
  {
    dest: "public/models/cctv_yolo11s_v6fast_640.onnx",
    url: "https://drive.usercontent.google.com/download?id=1ay1VVRwRDaJqK6K1NtyH0D0-hH17osxh&export=download&confirm=t",
    minBytes: 25_000_000,
  },
  {
    dest: "public/samples/cctv-highway-cars.mp4",
    url: "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4",
    minBytes: 1_000_000,
  },
  {
    dest: "public/samples/cctv-street-mixed.mp4",
    url: "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4",
    minBytes: 1_000_000,
  },
];

async function downloadFile(url, destPath, minBytes) {
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  const res = await fetch(url, {
    redirect: "follow",
    headers: { "User-Agent": "Mozilla/5.0" },
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.length < minBytes) {
    const preview = buf.subarray(0, 200).toString("utf8");
    throw new Error(
      `Downloaded file too small (${buf.length} bytes < ${minBytes}) for ${destPath}. Preview: ${preview}`
    );
  }
  fs.writeFileSync(destPath, buf);
  console.log(
    `[fetch-assets] Downloaded ${destPath} (${(buf.length / 1e6).toFixed(2)} MB)`
  );
}

function copyOrtWasmAssets() {
  const ortDist = path.resolve(process.cwd(), "node_modules/onnxruntime-web/dist");
  const ortPublic = path.resolve(process.cwd(), "public/ort");
  if (!fs.existsSync(ortDist)) {
    throw new Error(`Missing onnxruntime-web dist folder at ${ortDist}`);
  }
  fs.mkdirSync(ortPublic, { recursive: true });
  const files = fs
    .readdirSync(ortDist)
    .filter((f) => f.startsWith("ort-wasm-") && (f.endsWith(".wasm") || f.endsWith(".mjs")));
  for (const file of files) {
    fs.copyFileSync(path.join(ortDist, file), path.join(ortPublic, file));
  }
  console.log(`[fetch-assets] Copied ${files.length} matching ORT WASM runtime files to public/ort/`);
}

async function main() {
  copyOrtWasmAssets();
  for (const asset of ASSETS) {
    const fullPath = path.resolve(process.cwd(), asset.dest);
    if (fs.existsSync(fullPath) && fs.statSync(fullPath).size >= asset.minBytes) {
      console.log(`[fetch-assets] Exists: ${asset.dest}`);
      continue;
    }
    console.log(`[fetch-assets] Fetching ${asset.dest}...`);
    await downloadFile(asset.url, fullPath, asset.minBytes);
  }
}

main().catch((err) => {
  console.error("[fetch-assets] FAILED:", err);
  process.exit(1);
});
