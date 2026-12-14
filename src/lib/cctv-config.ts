import { CLASS_COLORS, CCTVClassName, NormalizedPoint } from "@/lib/yolo-engine";

export type ModelPresetId = "v6-fast" | "v6-yolo11m-cctv" | "v5-hardneg-5k" | "v1-fast";

export interface ModelPreset {
  id: ModelPresetId;
  name: string;
  shortLabel: string;
  url: string;
  inputSize: number;
  sizeLabel: string;
  map50: string;
  precision: string;
  description: string;
}

export const MODEL_PRESETS: Record<ModelPresetId, ModelPreset> = {
  "v6-fast": {
    id: "v6-fast",
    name: "v6-Fast Smooth CCTV (YOLO11s)",
    shortLabel: "YOLO11s v6-Fast · 640px",
    url: "/models/cctv_yolo11s_v6fast_640.onnx",
    inputSize: 640,
    sizeLabel: "36.2 MB",
    map50: "0.798",
    precision: "77.7%",
    description:
      "Default Rekomendasi (5.3× lebih ringan di WebGPU): akurasi tinggi (Car 87.5%, Motor 87.0%, Bus 84.1%) + perbaikan taksonomi LCV→Car agar MPV/angkot tidak terdeteksi truck.",
  },
  "v6-yolo11m-cctv": {
    id: "v6-yolo11m-cctv",
    name: "v6 Safe-City CCTV Max (YOLO11m)",
    shortLabel: "YOLO11m v6 · 832px",
    url: "/models/cctv_yolo11m_v6_832.onnx",
    inputSize: 832,
    sizeLabel: "76.8 MB",
    map50: "0.862",
    precision: "82.4%",
    description:
      "Akurasi maksimum (20.1M params): dilatih di BMD-45 Safe-City CCTV (CVPR'26) + Night/Rain + COCO Street + 7 ATCS RI. Lebih berat di WebGPU (~2 FPS).",
  },
  "v5-hardneg-5k": {
    id: "v5-hardneg-5k",
    name: "v5 Balanced 7-Cam ATCS (YOLO11s)",
    shortLabel: "YOLO11s v5 · 960px",
    url: "/models/cctv_yolo11s_v5_960.onnx",
    inputSize: 960,
    sizeLabel: "38.1 MB",
    map50: "0.543",
    precision: "65.6%",
    description:
      "Model seimbang (4.9k gambar + 7 ATCS + Median-BG Hard-Negative Clean) — lebih ringan dari YOLO11m untuk GPU standar.",
  },
  "v1-fast": {
    id: "v1-fast",
    name: "v1 Ultra-Fast (YOLO11n)",
    shortLabel: "YOLO11n v1 · 640px",
    url: "/models/cctv_yolo11.onnx",
    inputSize: 640,
    sizeLabel: "10.7 MB",
    map50: "0.306",
    precision: "70.3%",
    description:
      "Mode ringan & sangat cepat untuk perangkat mobile / CPU (140.6 FPS ONNX di T4).",
  },
};

export interface CameraPreset {
  id: string;
  name: string;
  city: string;
  type: "hls" | "mp4";
  url: string;
  attribution: string;
  roiPolygon?: NormalizedPoint[];
}

const DEFAULT_ATCS_ROI: NormalizedPoint[] = [
  [0.08, 0.11],
  [0.92, 0.11],
  [0.97, 0.97],
  [0.03, 0.97],
];

export const CAMERA_PRESETS: CameraPreset[] = [
  {
    id: "atcs-bandung",
    name: "ATCS Bandung — Batununggal",
    city: "Bandung, Jabar",
    type: "hls",
    url: "https://atcs-dishub.bandung.go.id:1990/Batununggal/index.m3u8",
    attribution: "Dishub Kota Bandung",
    roiPolygon: [
      [0.18, 0.08],
      [0.78, 0.08],
      [0.90, 0.48],
      [0.95, 0.97],
      [0.03, 0.97],
      [0.06, 0.48],
    ],
  },
  {
    id: "atcs-buahbatu",
    name: "ATCS Bandung — Buahbatu",
    city: "Bandung, Jabar",
    type: "hls",
    url: "https://atcs-dishub.bandung.go.id:1990/Buahbatu/index.m3u8",
    attribution: "Dishub Kota Bandung",
    roiPolygon: DEFAULT_ATCS_ROI,
  },
  {
    id: "atcs-pahlawan",
    name: "ATCS Bandung — Pahlawan",
    city: "Bandung, Jabar",
    type: "hls",
    url: "https://atcs-dishub.bandung.go.id:1990/Pahlawan/index.m3u8",
    attribution: "Dishub Kota Bandung",
    roiPolygon: DEFAULT_ATCS_ROI,
  },
  {
    id: "atcs-samsat",
    name: "ATCS Bandung — Samsat",
    city: "Bandung, Jabar",
    type: "hls",
    url: "https://atcs-dishub.bandung.go.id:1990/Samsat/index.m3u8",
    attribution: "Dishub Kota Bandung",
    roiPolygon: DEFAULT_ATCS_ROI,
  },
  {
    id: "cctv-palembang",
    name: "CCTV Palembang — BKB",
    city: "Palembang, Sumsel",
    type: "hls",
    url: "https://stream.palembang.go.id/cam2/index.m3u8",
    attribution: "Pemkot Palembang",
    roiPolygon: DEFAULT_ATCS_ROI,
  },
  {
    id: "atcs-cianjur",
    name: "ATCS Cianjur — Alun-Alun",
    city: "Cianjur, Jabar",
    type: "hls",
    url: "https://atcs.cianjurkab.go.id:5443/LieApp/streams/alun2.m3u8",
    attribution: "Dishub Kab. Cianjur",
    roiPolygon: DEFAULT_ATCS_ROI,
  },
  {
    id: "atcs-denpasar",
    name: "ATCS Denpasar — Ahmad Yani",
    city: "Denpasar, Bali",
    type: "hls",
    url: "https://atcs.denpasarkota.go.id/stream/A073AHMADYANI-MARUTIPTZ/index.m3u8",
    attribution: "Dishub Kota Denpasar",
    roiPolygon: DEFAULT_ATCS_ROI,
  },
  {
    id: "sample-highway",
    name: "Sample CCTV Highway (HD)",
    city: "Built-in Fallback",
    type: "mp4",
    url: "/samples/cctv-highway-cars.mp4",
    attribution: "Overhead traffic surveillance sample",
  },
  {
    id: "sample-street",
    name: "Sample CCTV Street Mixed",
    city: "Built-in Fallback",
    type: "mp4",
    url: "/samples/cctv-street-mixed.mp4",
    attribution: "Multi-class person, bicycle & car sample",
  },
];

export interface BenchmarkRow {
  version: string;
  setup: string;
  map50: string;
  map5095: string;
  precision: string;
  recall: string;
  speed: string;
  highlight?: boolean;
}

export const BENCHMARK_PROGRESSION: BenchmarkRow[] = [
  {
    version: "v0 — Baseline (COCO Pre-trained)",
    setup: "YOLO11n @ 640px · Zero fine-tuning",
    map50: "—",
    map5095: "—",
    precision: "0.778",
    recall: "0.149",
    speed: "10.5 FPS",
  },
  {
    version: "v1 — Fast CCTV Fine-Tune",
    setup: "YOLO11n @ 640px · 1.5k imgs · 15 ep",
    map50: "0.306",
    map5095: "0.163",
    precision: "0.418",
    recall: "0.335",
    speed: "140.6 FPS (ONNX)",
  },
  {
    version: "v2 — High-Res VisDrone Upgrade",
    setup: "YOLO11s @ 960px · 3.0k imgs · 20 ep",
    map50: "0.499",
    map5095: "0.294",
    precision: "0.559",
    recall: "0.496",
    speed: "42.8 FPS (ONNX)",
  },
  {
    version: "v3 — Day+Night ID ATCS Adapted",
    setup: "YOLO11s @ 960px · 112 ATCS + Night/Rain",
    map50: "0.516",
    map5095: "0.306",
    precision: "0.634",
    recall: "0.475",
    speed: "6.4 ms infer (T4)",
  },
  {
    version: "v4 — Rider-Cleaned + Dense Traffic",
    setup: "YOLO11s @ 960px · 3.0k imgs · 332 ATCS + Rider Clean",
    map50: "0.531",
    map5095: "0.323",
    precision: "0.614",
    recall: "0.505",
    speed: "12.3 ms infer (T4)",
  },
  {
    version: "v5 — Hard-Neg 7-Cam ATCS + 4.9k Data",
    setup: "YOLO11s @ 960px · 4.9k imgs · 7 ATCS + Median-BG (VisDrone Val)",
    map50: "0.543",
    map5095: "0.332",
    precision: "0.656",
    recall: "0.517",
    speed: "12.3 ms (T4)",
  },
  {
    version: "v6 — Safe-City CCTV Max (YOLO11m)",
    setup: "YOLO11m @ 832px · 4.6k BMD-45 CCTV + Night/Rain + COCO + 7 ATCS (CCTV Val)",
    map50: "0.862",
    map5095: "0.712",
    precision: "0.824",
    recall: "0.792",
    speed: "76.8 MB ONNX",
  },
  {
    version: "v6-Fast — Smooth WebGPU + Clean Car/Truck (YOLO11s)",
    setup: "YOLO11s @ 640px · 4.6k BMD-45 (LCV→Car) + 7 ATCS Siang · 5.3× lebih cepat",
    map50: "0.798",
    map5095: "0.640",
    precision: "0.777",
    recall: "0.741",
    speed: "36.2 MB ONNX (Default)",
    highlight: true,
  },
];

export const V6_PER_CLASS_METRICS: Array<{
  label: CCTVClassName;
  precision: string;
  recall: string;
  map50: string;
  scoreNum: number;
  color: string;
}> = [
  {
    label: "car",
    precision: "84.1%",
    recall: "87.5%",
    map50: "0.903",
    scoreNum: 0.903,
    color: CLASS_COLORS.car,
  },
  {
    label: "motorcycle",
    precision: "84.3%",
    recall: "83.3%",
    map50: "0.891",
    scoreNum: 0.891,
    color: CLASS_COLORS.motorcycle,
  },
  {
    label: "bus",
    precision: "91.0%",
    recall: "75.8%",
    map50: "0.884",
    scoreNum: 0.884,
    color: CLASS_COLORS.bus,
  },
  {
    label: "bicycle",
    precision: "78.8%",
    recall: "80.7%",
    map50: "0.832",
    scoreNum: 0.832,
    color: CLASS_COLORS.bicycle,
  },
  {
    label: "person",
    precision: "76.3%",
    recall: "74.5%",
    map50: "0.831",
    scoreNum: 0.831,
    color: CLASS_COLORS.person,
  },
  {
    label: "truck",
    precision: "79.5%",
    recall: "73.6%",
    map50: "0.827",
    scoreNum: 0.827,
    color: CLASS_COLORS.truck,
  },
];
