import * as ort from "onnxruntime-web";

export const CCTV_CLASSES = [
  "person",
  "bicycle",
  "car",
  "motorcycle",
  "bus",
  "truck",
] as const;

export type CCTVClassName = (typeof CCTV_CLASSES)[number];

export const CLASS_COLORS: Record<CCTVClassName, string> = {
  person: "#34d399",     // emerald-400
  bicycle: "#fbbf24",    // amber-400
  car: "#38bdf8",        // sky-400
  motorcycle: "#fb923c", // orange-400
  bus: "#c084fc",        // purple-400
  truck: "#f43f5e",      // rose-500
};

// Vehicle groups that often flicker into each other on rainy/night CCTV frames
const FOUR_WHEEL_CLASSES = new Set<number>([2, 4, 5]); // car, bus, truck
const TWO_WHEEL_CLASSES = new Set<number>([1, 3]);     // bicycle, motorcycle

function areCompatibleClasses(c1: number, c2: number): boolean {
  if (c1 === c2) return true;
  if (FOUR_WHEEL_CLASSES.has(c1) && FOUR_WHEEL_CLASSES.has(c2)) return true;
  if (TWO_WHEEL_CLASSES.has(c1) && TWO_WHEEL_CLASSES.has(c2)) return true;
  return false;
}

function isRiderMotoPair(c1: number, c2: number): boolean {
  return (c1 === 0 && c2 === 3) || (c1 === 3 && c2 === 0);
}

export type NormalizedPoint = [number, number];

export function pointInPolygon(x: number, y: number, poly: NormalizedPoint[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0];
    const yi = poly[i][1];
    const xj = poly[j][0];
    const yj = poly[j][1];
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export interface Detection {
  classId: number;
  label: CCTVClassName;
  confidence: number;
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] in original video pixels
}

export interface TrackedObject extends Detection {
  trackId: number;
  trail: Array<{ x: number; y: number }>;
  crossed: boolean;
  locked: boolean;
}

export interface InferenceResult {
  detections: Detection[];
  inferenceMs: number;
  meanLuma: number;
  nightApplied: boolean;
}

export class YoloOnnxEngine {
  private session: ort.InferenceSession | null = null;
  private inputSize = 960;
  private inputName = "images";
  private outputName = "output0";
  private provider = "WASM";
  private preprocessCanvas: HTMLCanvasElement;
  private preprocessCtx: CanvasRenderingContext2D;
  private tensorBuffer: Float32Array;
  private nightLut: Float32Array;
  // Lightweight 160x90 EMA background model to filter permanent static false positives (kiosks, signs, timestamps)
  private motionCanvas: HTMLCanvasElement;
  private motionCtx: CanvasRenderingContext2D;
  private bgGray: Float32Array;
  private fgMask: Uint8Array;
  private bgFrames = 0;
  private readonly motionW = 160;
  private readonly motionH = 90;

  constructor() {
    this.preprocessCanvas = document.createElement("canvas");
    const ctx = this.preprocessCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new Error("Failed to initialize 2D preprocessing canvas");
    this.preprocessCtx = ctx;
    this.tensorBuffer = new Float32Array(3 * 960 * 960);

    this.motionCanvas = document.createElement("canvas");
    this.motionCanvas.width = this.motionW;
    this.motionCanvas.height = this.motionH;
    const mCtx = this.motionCanvas.getContext("2d", { willReadFrequently: true });
    if (!mCtx) throw new Error("Failed to initialize 2D motion canvas");
    this.motionCtx = mCtx;
    this.bgGray = new Float32Array(this.motionW * this.motionH);
    this.fgMask = new Uint8Array(this.motionW * this.motionH);

    // Precompute low-light Night Vision Gamma + Contrast Stretch LUT (gamma=0.58)
    this.nightLut = new Float32Array(256);
    for (let i = 0; i < 256; i++) {
      const lifted = Math.pow(i / 255.0, 0.58);
      const stretched = Math.max(0, Math.min(1, (lifted - 0.04) * 1.08));
      this.nightLut[i] = stretched;
    }
  }

  resetBackground() {
    this.bgFrames = 0;
    this.bgGray.fill(0);
    this.fgMask.fill(0);
  }

  private updateBackgroundModel(source: HTMLVideoElement | HTMLCanvasElement) {
    const mw = this.motionW;
    const mh = this.motionH;
    this.motionCtx.drawImage(source, 0, 0, mw, mh);
    const rgba = this.motionCtx.getImageData(0, 0, mw, mh).data;
    const n = mw * mh;

    if (this.bgFrames === 0) {
      for (let i = 0; i < n; i++) {
        const px = i * 4;
        this.bgGray[i] = 0.299 * rgba[px] + 0.587 * rgba[px + 1] + 0.114 * rgba[px + 2];
        this.fgMask[i] = 1;
      }
      this.bgFrames = 1;
      return;
    }

    // Slow EMA (~10s half-life at 3 FPS): permanent kiosks/signs blend into bg,
    // while moving vehicles and red-light-stopped vehicles remain foreground.
    const alpha = this.bgFrames < 15 ? 0.12 : 0.03;
    const oneMinus = 1 - alpha;
    for (let i = 0; i < n; i++) {
      const px = i * 4;
      const g = 0.299 * rgba[px] + 0.587 * rgba[px + 1] + 0.114 * rgba[px + 2];
      const diff = Math.abs(g - this.bgGray[i]);
      this.fgMask[i] = diff > 15 ? 1 : 0;
      this.bgGray[i] = this.bgGray[i] * oneMinus + g * alpha;
    }
    this.bgFrames += 1;
  }

  private foregroundRatio(bbox: [number, number, number, number], srcW: number, srcH: number): number {
    if (this.bgFrames < 10) return 1;
    const mw = this.motionW;
    const mh = this.motionH;
    const x1 = Math.max(0, Math.min(mw - 1, Math.floor((bbox[0] / srcW) * mw)));
    const y1 = Math.max(0, Math.min(mh - 1, Math.floor((bbox[1] / srcH) * mh)));
    const x2 = Math.max(x1 + 1, Math.min(mw, Math.ceil((bbox[2] / srcW) * mw)));
    const y2 = Math.max(y1 + 1, Math.min(mh, Math.ceil((bbox[3] / srcH) * mh)));
    let fg = 0;
    let total = 0;
    for (let y = y1; y < y2; y++) {
      const row = y * mw;
      for (let x = x1; x < x2; x++) {
        fg += this.fgMask[row + x];
        total += 1;
      }
    }
    return total > 0 ? fg / total : 1;
  }

  get activeProvider(): string {
    return this.provider;
  }

  get currentInputSize(): number {
    return this.inputSize;
  }

  async load(modelUrl: string, inputSize: number): Promise<string> {
    if (this.session) {
      try {
        await this.session.release();
      } catch {}
      this.session = null;
    }

    this.inputSize = inputSize;
    this.preprocessCanvas.width = inputSize;
    this.preprocessCanvas.height = inputSize;
    this.tensorBuffer = new Float32Array(3 * inputSize * inputSize);

    // Serve exact version-matched ORT WASM/WebGPU binaries from same-origin /ort/
    ort.env.wasm.wasmPaths =
      typeof window !== "undefined" ? `${window.location.origin}/ort/` : "/ort/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
    if (hasWebGpu) {
      try {
        this.session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: ["webgpu", "wasm"],
          graphOptimizationLevel: "all",
        });
        this.provider = "WebGPU";
      } catch {
        this.session = null;
      }
    }

    if (!this.session) {
      this.session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.provider = "WASM SIMD";
    }

    this.inputName = this.session.inputNames[0] || "images";
    this.outputName = this.session.outputNames[0] || "output0";
    return this.provider;
  }

  async detect(
    source: HTMLVideoElement | HTMLCanvasElement,
    confThreshold: number,
    iouThreshold = 0.56,
    nightBoost = false,
    bgFilter = true,
    roiPolygon?: NormalizedPoint[]
  ): Promise<InferenceResult> {
    if (!this.session) {
      return { detections: [], inferenceMs: 0, meanLuma: 128, nightApplied: false };
    }

    const srcW = source instanceof HTMLVideoElement ? source.videoWidth : source.width;
    const srcH = source instanceof HTMLVideoElement ? source.videoHeight : source.height;
    if (!srcW || !srcH) {
      return { detections: [], inferenceMs: 0, meanLuma: 128, nightApplied: false };
    }

    if (bgFilter) {
      this.updateBackgroundModel(source);
    }

    const size = this.inputSize;
    const scale = Math.min(size / srcW, size / srcH);
    const newW = Math.round(srcW * scale);
    const newH = Math.round(srcH * scale);
    const padX = Math.floor((size - newW) / 2);
    const padY = Math.floor((size - newH) / 2);

    this.preprocessCtx.fillStyle = "rgb(114, 114, 114)";
    this.preprocessCtx.fillRect(0, 0, size, size);
    this.preprocessCtx.drawImage(source, 0, 0, srcW, srcH, padX, padY, newW, newH);

    const imageData = this.preprocessCtx.getImageData(0, 0, size, size).data;
    const area = size * size;
    const buf = this.tensorBuffer;

    // Sample average frame luminance inside active image area to auto-disable Night Boost in bright daylight
    let lumaSum = 0;
    let lumaCount = 0;
    const step = 19;
    for (let y = padY; y < padY + newH; y += step) {
      const rowOff = y * size;
      for (let x = padX; x < padX + newW; x += step) {
        const px = (rowOff + x) * 4;
        lumaSum += 0.299 * imageData[px] + 0.587 * imageData[px + 1] + 0.114 * imageData[px + 2];
        lumaCount += 1;
      }
    }
    const meanLuma = lumaCount > 0 ? lumaSum / lumaCount : 128;
    // Apply low-light Gamma LUT only when scene is actually dusk/night (< 72 luma)
    const nightApplied = nightBoost && meanLuma < 72;

    if (nightApplied) {
      const lut = this.nightLut;
      for (let i = 0; i < area; i++) {
        const px = i * 4;
        buf[i] = lut[imageData[px]];
        buf[i + area] = lut[imageData[px + 1]];
        buf[i + area * 2] = lut[imageData[px + 2]];
      }
    } else {
      for (let i = 0; i < area; i++) {
        const px = i * 4;
        buf[i] = imageData[px] / 255.0;
        buf[i + area] = imageData[px + 1] / 255.0;
        buf[i + area * 2] = imageData[px + 2] / 255.0;
      }
    }

    const inputTensor = new ort.Tensor("float32", buf, [1, 3, size, size]);

    const t0 = performance.now();
    const outputs = await this.session.run({ [this.inputName]: inputTensor });
    const inferenceMs = performance.now() - t0;

    const outputTensor = outputs[this.outputName];
    const data = outputTensor.data as Float32Array;
    const dims = outputTensor.dims;
    const numChannels = dims[1];
    const numAnchors = dims[2];
    const numClasses = numChannels - 4;

    const candidates: Detection[] = [];
    // Respect user's confidence threshold cleanly across all 6 classes (Model v6 is already calibrated
    // with 82.7%-90.3% per-class mAP@50 and Road ROI masks roadside clutter).
    const heavyFloor = Math.max(0.24, confThreshold);

    for (let a = 0; a < numAnchors; a++) {
      let bestClass = -1;
      let bestScore = -1;

      for (let c = 0; c < numClasses; c++) {
        const score = data[(4 + c) * numAnchors + a];
        const minThr = c === 4 || c === 5 ? heavyFloor : confThreshold;
        if (score >= minThr && score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }

      if (bestClass < 0 || bestClass >= CCTV_CLASSES.length) continue;

      const cx = data[0 * numAnchors + a];
      const cy = data[1 * numAnchors + a];
      const bw = data[2 * numAnchors + a];
      const bh = data[3 * numAnchors + a];

      const x1 = Math.max(0, Math.min(srcW, (cx - bw / 2 - padX) / scale));
      const y1 = Math.max(0, Math.min(srcH, (cy - bh / 2 - padY) / scale));
      const x2 = Math.max(0, Math.min(srcW, (cx + bw / 2 - padX) / scale));
      const y2 = Math.max(0, Math.min(srcH, (cy + bh / 2 - padY) / scale));

      if (x2 - x1 < 4 || y2 - y1 < 4) continue;

      candidates.push({
        classId: bestClass,
        label: CCTV_CLASSES[bestClass],
        confidence: bestScore,
        bbox: [x1, y1, x2, y2],
      });
    }

    let detections = applySmartNMS(candidates, iouThreshold);

    // Road ROI Polygon Masking (ITS/ETLE standard): discard detections whose ground-contact point
    // falls outside the roadway polygon (eliminates timestamp overlays, roadside kiosks, poles & trees).
    if (roiPolygon && roiPolygon.length >= 3) {
      detections = detections.filter((det) => {
        const cxNorm = ((det.bbox[0] + det.bbox[2]) * 0.5) / srcW;
        const footYNorm = (det.bbox[1] * 0.2 + det.bbox[3] * 0.8) / srcH;
        return pointInPolygon(cxNorm, footYNorm, roiPolygon);
      });
    }

    // Optional static border filter: ONLY filter motionless artifacts pinned to the extreme
    // outer frame edges (timestamp/corner kiosk) — NEVER delete vehicles stopped at red lights!
    if (bgFilter && this.bgFrames >= 10) {
      detections = detections.filter((det) => {
        const fg = this.foregroundRatio(det.bbox, srcW, srcH);
        const onFrameBorder =
          det.bbox[0] < srcW * 0.03 ||
          det.bbox[2] > srcW * 0.97 ||
          det.bbox[1] < srcH * 0.07;
        if (onFrameBorder && fg < 0.06) return false;
        return true;
      });
    }

    return { detections, inferenceMs, meanLuma, nightApplied };
  }
}

function computeIoU(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function computeContainment(
  inner: [number, number, number, number],
  outer: [number, number, number, number]
): number {
  const x1 = Math.max(inner[0], outer[0]);
  const y1 = Math.max(inner[1], outer[1]);
  const x2 = Math.min(inner[2], outer[2]);
  const y2 = Math.min(inner[3], outer[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaInner = Math.max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]));
  return inter / areaInner;
}

/**
 * Class-aware + cross-class vehicle NMS:
 * Prevents a single SUV/car from spawning overlapping "car" + "truck" ghost boxes.
 */
function applySmartNMS(boxes: Detection[], iouThreshold: number): Detection[] {
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: Detection[] = [];

  for (const det of sorted) {
    let suppressed = false;
    for (const prev of kept) {
      const iou = computeIoU(prev.bbox, det.bbox);
      if (prev.classId === det.classId && iou > iouThreshold) {
        suppressed = true;
        break;
      }
      // Suppress duplicate overlapping vehicle labels (e.g. truck box wrapping a car box)
      // Keep threshold slightly looser for dense traffic so adjacent cars/motorcycles survive
      if (areCompatibleClasses(prev.classId, det.classId)) {
        const containA = computeContainment(prev.bbox, det.bbox);
        const containB = computeContainment(det.bbox, prev.bbox);
        if (iou > 0.48 || containA > 0.76 || containB > 0.76) {
          suppressed = true;
          break;
        }
      }
    }
    if (!suppressed) kept.push(det);
    if (kept.length >= 160) break;
  }

  return fuseRiderAndMotorcycle(kept);
}

/**
 * Spatial Rider-on-Motorcycle Fusion:
 * In VisDrone & COCO, a rider on a motorbike produces overlapping "person" + "motorcycle"
 * boxes. Merge the rider box into the motorcycle box so riders are counted as motorcycles
 * instead of standalone pedestrians.
 */
function fuseRiderAndMotorcycle(detections: Detection[]): Detection[] {
  const motos = detections
    .filter((d) => d.classId === 3)
    .map((m) => ({ ...m, bbox: [...m.bbox] as [number, number, number, number] }));
  const persons = detections.filter((d) => d.classId === 0);
  const others = detections.filter((d) => d.classId !== 0 && d.classId !== 3);

  if (motos.length === 0 || persons.length === 0) {
    return detections;
  }

  const keptPersons: Detection[] = [];

  for (const p of persons) {
    let bestMotoIdx = -1;
    let bestLinkScore = 0;

    const pCx = (p.bbox[0] + p.bbox[2]) / 2;
    const pBottom = p.bbox[3];

    for (let i = 0; i < motos.length; i++) {
      const m = motos[i];
      const iou = computeIoU(p.bbox, m.bbox);
      const containP = computeContainment(p.bbox, m.bbox);
      const containM = computeContainment(m.bbox, p.bbox);
      const mW = Math.max(1, m.bbox[2] - m.bbox[0]);
      const mH = Math.max(1, m.bbox[3] - m.bbox[1]);

      const horizAligned =
        pCx >= m.bbox[0] - mW * 0.25 && pCx <= m.bbox[2] + mW * 0.25;
      const vertSeated =
        pBottom >= m.bbox[1] - mH * 0.20 && p.bbox[1] <= m.bbox[3];

      const isRider =
        iou >= 0.18 ||
        containP >= 0.40 ||
        containM >= 0.45 ||
        (horizAligned && vertSeated && iou >= 0.04);

      if (isRider) {
        const linkScore = iou + containP * 0.5 + containM * 0.5;
        if (linkScore > bestLinkScore) {
          bestLinkScore = linkScore;
          bestMotoIdx = i;
        }
      }
    }

    if (bestMotoIdx >= 0) {
      const m = motos[bestMotoIdx];
      // Expand motorcycle box slightly upward/outward to wrap the rider cleanly
      m.bbox = [
        Math.min(m.bbox[0], p.bbox[0]),
        Math.min(m.bbox[1], p.bbox[1]),
        Math.max(m.bbox[2], p.bbox[2]),
        Math.max(m.bbox[3], p.bbox[3]),
      ];
      m.confidence = Math.max(m.confidence, Math.min(0.96, p.confidence * 0.94));
    } else {
      keptPersons.push(p);
    }
  }

  return [...others, ...motos, ...keptPersons].sort((a, b) => b.confidence - a.confidence);
}

interface InternalTrack {
  id: number;
  classId: number;
  label: CCTVClassName;
  classVotes: Record<number, number>;
  hits: number;
  locked: boolean;
  bbox: [number, number, number, number];
  vx: number;
  vy: number;
  speedPxSec: number;
  confidence: number;
  missed: number;
  trail: Array<{ x: number; y: number }>;
  originX: number;
  originY: number;
  prevY: number;
  crossed: boolean;
}

/**
 * Velocity-predicted IoU + Centroid Tracker with Temporal Class Locking:
 * - Predicts next box position using smoothed velocity (keeps IDs locked at 3-15 FPS).
 * - Matches across confusable vehicle classes (car/truck/bus) so IDs never break.
 * - Accumulates confidence-weighted class votes and locks the majority class label.
 */
export class IoUObjectTracker {
  private nextId = 1;
  private tracks: InternalTrack[] = [];
  private crossedCounts: Record<CCTVClassName, number> = {
    person: 0,
    bicycle: 0,
    car: 0,
    motorcycle: 0,
    bus: 0,
    truck: 0,
  };

  reset() {
    this.nextId = 1;
    this.tracks = [];
    this.crossedCounts = {
      person: 0,
      bicycle: 0,
      car: 0,
      motorcycle: 0,
      bus: 0,
      truck: 0,
    };
  }

  getCrossedCounts(): Record<CCTVClassName, number> {
    return { ...this.crossedCounts };
  }

  private predictedBox(tr: InternalTrack): [number, number, number, number] {
    const step = Math.min(tr.missed + 1, 3);
    return [
      tr.bbox[0] + tr.vx * step,
      tr.bbox[1] + tr.vy * step,
      tr.bbox[2] + tr.vx * step,
      tr.bbox[3] + tr.vy * step,
    ];
  }

  update(
    detections: Detection[],
    lineY: number,
    dtSec = 0.25,
    trafficRiderMode = true,
    zoneHalfHeight = 28
  ): TrackedObject[] {
    const safeDt = Math.max(0.04, Math.min(1.5, dtSec));
    const matchedTrackIndices = new Set<number>();
    const matchedDetIndices = new Set<number>();

    // Compute combined association score (predicted IoU + normalized center proximity)
    const pairs: Array<{ tIdx: number; dIdx: number; score: number }> = [];
    for (let t = 0; t < this.tracks.length; t++) {
      const tr = this.tracks[t];
      const predBox = this.predictedBox(tr);
      const predCx = (predBox[0] + predBox[2]) / 2;
      const predCy = (predBox[1] + predBox[3]) / 2;
      const predDiag = Math.max(
        24,
        Math.hypot(predBox[2] - predBox[0], predBox[3] - predBox[1])
      );

      for (let d = 0; d < detections.length; d++) {
        const det = detections[d];
        const compatible = areCompatibleClasses(tr.classId, det.classId);
        const riderPair = isRiderMotoPair(tr.classId, det.classId);
        if (!compatible && !riderPair) continue;

        const iouPred = computeIoU(predBox, det.bbox);
        const iouRaw = computeIoU(tr.bbox, det.bbox);
        const bestIou = Math.max(iouPred, iouRaw);

        // Rider <-> motorcycle cross-matching requires tighter spatial overlap
        if (riderPair && bestIou < 0.26) continue;

        const detCx = (det.bbox[0] + det.bbox[2]) / 2;
        const detCy = (det.bbox[1] + det.bbox[3]) / 2;
        const distRatio = Math.hypot(detCx - predCx, detCy - predCy) / predDiag;

        // Allow match either by strong IoU or by close centroid motion (tightened to prevent V-jump swaps)
        if (bestIou >= 0.16 || (!riderPair && distRatio <= 0.62)) {
          const proximity = Math.max(0, 1 - distRatio);
          const sameClassBonus = tr.classId === det.classId ? 0.12 : 0;
          const score = bestIou * 0.65 + proximity * 0.35 + sameClassBonus;
          if (score >= 0.25) {
            pairs.push({ tIdx: t, dIdx: d, score });
          }
        }
      }
    }

    pairs.sort((a, b) => b.score - a.score);

    for (const pair of pairs) {
      if (matchedTrackIndices.has(pair.tIdx) || matchedDetIndices.has(pair.dIdx)) {
        continue;
      }
      matchedTrackIndices.add(pair.tIdx);
      matchedDetIndices.add(pair.dIdx);

      const tr = this.tracks[pair.tIdx];
      const det = detections[pair.dIdx];

      const oldCx = (tr.bbox[0] + tr.bbox[2]) / 2;
      const oldCy = (tr.bbox[1] + tr.bbox[3]) / 2;
      const newCx = (det.bbox[0] + det.bbox[2]) / 2;
      const newCy = (det.bbox[1] + det.bbox[3]) / 2;

      // Update smoothed velocity (px/frame and px/sec)
      const dtFrames = tr.missed + 1;
      const instVx = (newCx - oldCx) / dtFrames;
      const instVy = (newCy - oldCy) / dtFrames;
      tr.vx = tr.vx * 0.55 + instVx * 0.45;
      tr.vy = tr.vy * 0.55 + instVy * 0.45;
      const instSpeedPxSec = Math.hypot(newCx - oldCx, newCy - oldCy) / (safeDt * dtFrames);
      tr.speedPxSec = tr.hits === 1 ? instSpeedPxSec : tr.speedPxSec * 0.5 + instSpeedPxSec * 0.5;

      // Snap directly to the exact detected bbox (no trailing smoothing lag on moving vehicles)
      tr.bbox = [...det.bbox] as [number, number, number, number];

      // Temporal Class Voting & Locking:
      // Accumulate confidence-weighted votes; once locked (>= 3 hits),
      // require overwhelming evidence (1.8x margin) to change class so moving cars never flicker to truck.
      // Prioritize "motorcycle" over "person" when a rider track shows motorcycle detections.
      tr.hits += 1;
      const voteWeight =
        det.classId === 3 && (tr.classId === 0 || (tr.classVotes[0] || 0) > 0)
          ? det.confidence * 1.8
          : det.confidence;
      tr.classVotes[det.classId] = (tr.classVotes[det.classId] || 0) + voteWeight;

      if (!tr.locked) {
        let bestCls = tr.classId;
        let bestVote = -1;
        for (const [cidStr, vote] of Object.entries(tr.classVotes)) {
          if (vote > bestVote) {
            bestVote = vote;
            bestCls = Number(cidStr);
          }
        }
        tr.classId = bestCls;
        tr.label = CCTV_CLASSES[bestCls];
        if (tr.hits >= 3) {
          tr.locked = true;
        }
      } else {
        // Locked: allow instant promotion from person -> motorcycle if bike signal appears strongly
        const currentVote = tr.classVotes[tr.classId] || 0;
        const detVote = tr.classVotes[det.classId] || 0;
        if (tr.classId === 0 && det.classId === 3 && detVote >= currentVote * 0.9) {
          tr.classId = 3;
          tr.label = CCTV_CLASSES[3];
        } else if (
          det.classId !== tr.classId &&
          detVote > currentVote * 1.8 &&
          det.confidence > 0.65
        ) {
          tr.classId = det.classId;
          tr.label = CCTV_CLASSES[det.classId];
        }
      }

      tr.confidence = tr.confidence * 0.4 + det.confidence * 0.6;
      tr.missed = 0;
      tr.trail.push({ x: newCx, y: newCy });
      if (tr.trail.length > 16) tr.trail.shift();

      // Optional Motion-Aware Rider Promotion (only when user enables Rider Lock for rainy nights):
      // Strict threshold (>= 2.6 body-heights/sec across >= 3 points) so walking pedestrians (~0.5-1.4 bh/s)
      // are NEVER misclassified as motorcycles.
      if (trafficRiderMode && tr.classId === 0 && tr.trail.length >= 3) {
        const boxH = Math.max(20, tr.bbox[3] - tr.bbox[1]);
        const firstPt = tr.trail[0];
        const netDisp = Math.hypot(newCx - firstPt.x, newCy - firstPt.y);
        let pathLen = 0;
        for (let k = 1; k < tr.trail.length; k++) {
          pathLen += Math.hypot(
            tr.trail[k].x - tr.trail[k - 1].x,
            tr.trail[k].y - tr.trail[k - 1].y
          );
        }
        const straightness = pathLen > 1 ? netDisp / pathLen : 0;
        const bodyHeightsPerSec = tr.speedPxSec / boxH;

        if (
          bodyHeightsPerSec >= 2.6 &&
          netDisp >= boxH * 0.9 &&
          straightness >= 0.82
        ) {
          tr.classId = 3;
          tr.label = "motorcycle";
          tr.classVotes[3] = Math.max(
            (tr.classVotes[3] || 0) + det.confidence * 2.0,
            (tr.classVotes[0] || 0) * 1.4
          );
          tr.locked = true;
        }
      }

      if (!tr.crossed) {
        const boxDiag = Math.max(24, Math.hypot(tr.bbox[2] - tr.bbox[0], tr.bbox[3] - tr.bbox[1]));
        const totalDisp = Math.hypot(newCx - tr.originX, newCy - tr.originY);
        const crossedVerticalStep =
          (tr.prevY < lineY && newCy >= lineY) || (tr.prevY > lineY && newCy <= lineY);
        const crossedVerticalFull =
          (tr.originY < lineY && newCy >= lineY) || (tr.originY > lineY && newCy <= lineY);
        const inZoneBand = Math.abs(newCy - lineY) <= zoneHalfHeight;
        // Count moving objects that cross vertically OR travel horizontally through the counting zone band
        const movedEnough = tr.hits >= 2 && totalDisp >= Math.max(14, boxDiag * 0.22);
        if (crossedVerticalStep || crossedVerticalFull || (inZoneBand && movedEnough)) {
          tr.crossed = true;
          this.crossedCounts[tr.label] += 1;
        }
      }
      tr.prevY = newCy;
    }

    // Age unmatched tracks (keep alive briefly across missed frames to preserve lock)
    for (let t = 0; t < this.tracks.length; t++) {
      if (!matchedTrackIndices.has(t)) {
        this.tracks[t].missed += 1;
      }
    }
    this.tracks = this.tracks.filter((tr) => tr.missed <= 12);

    // Spawn new tracks for genuinely new unmatched detections
    for (let d = 0; d < detections.length; d++) {
      if (matchedDetIndices.has(d)) continue;
      const det = detections[d];
      const cx = (det.bbox[0] + det.bbox[2]) / 2;
      const cy = (det.bbox[1] + det.bbox[3]) / 2;
      this.tracks.push({
        id: this.nextId++,
        classId: det.classId,
        label: det.label,
        classVotes: { [det.classId]: det.confidence },
        hits: 1,
        locked: false,
        bbox: det.bbox,
        vx: 0,
        vy: 0,
        speedPxSec: 0,
        confidence: det.confidence,
        missed: 0,
        trail: [{ x: cx, y: cy }],
        originX: cx,
        originY: cy,
        prevY: cy,
        crossed: false,
      });
    }

    return this.tracks
      .filter((tr) => tr.missed === 0)
      .map((tr) => ({
        trackId: tr.id,
        classId: tr.classId,
        label: tr.label,
        confidence: tr.confidence,
        bbox: tr.bbox,
        trail: tr.trail,
        crossed: tr.crossed,
        locked: tr.locked,
      }));
  }
}
