import LiveCCTVTracker from "@/components/LiveCCTVTracker";
import {
  BENCHMARK_PROGRESSION,
  V6_PER_CLASS_METRICS,
} from "@/lib/cctv-config";
import {
  ArrowLeft,
  BarChart3,
  Cpu,
  Database,
  Globe,
  Layers,
  Radar,
  ShieldCheck,
  Zap,
} from "lucide-react";

export default function HomePage() {
  return (
    <div className="min-h-screen bg-[#060911] bg-grid-pattern text-slate-200">
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060911]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <a
              href="https://tedyhermawanto.my.id"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900/90 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-300"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Portfolio
            </a>
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-500 to-blue-600 text-slate-950 shadow-lg shadow-cyan-500/20">
              <Radar className="h-4 w-4" />
            </div>
            <div>
              <span className="text-sm font-bold tracking-tight text-white">
                CCTV Live Tracking
              </span>
              <p className="text-[11px] text-slate-400">
                Tedy Hermawanto · ML Project Demo
              </p>
            </div>
          </div>

          <nav className="hidden items-center gap-6 text-xs font-medium text-slate-400 md:flex">
            <a href="#live-demo" className="transition hover:text-cyan-300">
              Live CCTV Tracking
            </a>
            <a href="#benchmarks" className="transition hover:text-cyan-300">
              Model Benchmarks
            </a>
            <a href="#architecture" className="transition hover:text-cyan-300">
              Architecture
            </a>
          </nav>

          <div className="flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-[11px] text-emerald-300">
            <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
            YOLO11m v6 · mAP@50 86.2%
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-12 px-4 py-6 sm:px-6 sm:py-8">
        <section className="space-y-5">
          <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
            <div className="max-w-3xl space-y-2">
              <div className="inline-flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1 font-mono text-[11px] text-cyan-300">
                <Zap className="h-3.5 w-3.5 text-amber-400" />
                v6 YOLO11m Safe-City CCTV · Road ROI Mask + Smart Counting Zone + Night Vision
              </div>
              <h1 className="text-2xl font-bold tracking-tight text-white sm:text-4xl">
                Real-Time CCTV Object Detection &amp;{" "}
                <span className="bg-gradient-to-r from-cyan-400 to-emerald-400 bg-clip-text text-transparent">
                  Live Multi-Object Tracking
                </span>
              </h1>
              <p className="text-sm leading-relaxed text-slate-400">
                Sistem deteksi objek CCTV real-time ({" "}
                <span className="text-slate-200">
                  manusia, mobil, motor, sepeda, bus, truk
                </span>{" "}
                ) dengan <strong>Road ROI Polygon Masking</strong>,{" "}
                <strong>Smart Counting Zone (N-S / E-W)</strong>,{" "}
                <strong>Night Vision Boost</strong>, <strong>BG Filter</strong>,
                &amp; <strong>Rider Lock</strong>. Model{" "}
                <span className="font-mono text-cyan-300">YOLO11m v6 832px</span>{" "}
                (20.1M parameter) dilatih pada 4.633 frame CCTV tiang jalan asli
                (<strong>BMD-45 CVPR&apos;26</strong> + Night/Rain + COCO Street + 7
                ATCS RI) mencapai{" "}
                <strong className="text-emerald-300">mAP@50 86.2%</strong> (Car{" "}
                <strong>90.3%</strong>, Motor <strong>89.1%</strong>, Bus{" "}
                <strong>88.4%</strong>) &amp;{" "}
                <strong className="text-cyan-300">mAP@50-95 71.2%</strong> via ONNX WebGPU.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:shrink-0">
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5">
                <p className="font-mono text-[10px] uppercase text-slate-400">
                  v6 mAP@50
                </p>
                <p className="mt-0.5 font-mono text-lg font-bold text-emerald-400">
                  86.2%
                </p>
                <p className="text-[10px] text-emerald-300/80">mAP50-95: 71.2%</p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5">
                <p className="font-mono text-[10px] uppercase text-slate-400">
                  Car / Motor
                </p>
                <p className="mt-0.5 font-mono text-lg font-bold text-cyan-400">
                  90.3%
                </p>
                <p className="text-[10px] text-cyan-300/80">Motor: 89.1%</p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5">
                <p className="font-mono text-[10px] uppercase text-slate-400">
                  Precision / R
                </p>
                <p className="mt-0.5 font-mono text-lg font-bold text-orange-400">
                  82.4%
                </p>
                <p className="text-[10px] text-orange-300/80">Recall: 79.2%</p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5">
                <p className="font-mono text-[10px] uppercase text-slate-400">
                  ATCS + ROI
                </p>
                <p className="mt-0.5 font-mono text-lg font-bold text-amber-400">
                  7 Live
                </p>
                <p className="text-[10px] text-slate-400">BDG · PLG · CJR</p>
              </div>
            </div>
          </div>
        </section>

        <LiveCCTVTracker />

        <section id="benchmarks" className="scroll-mt-20 space-y-6">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="flex items-center gap-2 text-xl font-bold text-white">
                <BarChart3 className="h-5 w-5 text-cyan-400" />
                7-Tier Training Progression (v0 → v1 → v2 → v3 → v4 → v5 → v6)
              </h2>
              <p className="mt-1 text-sm text-slate-400">
                Evolusi jujur dari baseline COCO &amp; drone VisDrone (v1–v5) menuju
                arsitektur <code>YOLO11m</code> di dataset CCTV tiang jalan operasional
                BMD-45 + 7 ATCS Indonesia (v6).
              </p>
            </div>
            <span className="font-mono text-xs text-slate-500">
              v6 Val: 256 Unseen Safe-City CCTV Cameras (BMD-45 Official Val)
            </span>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/60">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-800 bg-slate-950/70 font-mono text-xs uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-3.5">Model Iteration</th>
                  <th className="px-4 py-3.5">Resolution &amp; Data</th>
                  <th className="px-4 py-3.5">mAP@50</th>
                  <th className="px-4 py-3.5">mAP@50-95</th>
                  <th className="px-4 py-3.5">Precision</th>
                  <th className="px-4 py-3.5">Recall</th>
                  <th className="px-4 py-3.5">T4 Speed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono text-xs">
                {BENCHMARK_PROGRESSION.map((row) => (
                  <tr
                    key={row.version}
                    className={
                      row.highlight
                        ? "bg-cyan-500/10 text-white"
                        : "text-slate-300"
                    }
                  >
                    <td className="px-4 py-3.5 font-sans font-semibold">
                      <div className="flex items-center gap-2">
                        <span>{row.version}</span>
                        {row.highlight && (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                            ACTIVE
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3.5 text-slate-400">{row.setup}</td>
                    <td className="px-4 py-3.5 font-bold text-emerald-400">
                      {row.map50}
                    </td>
                    <td className="px-4 py-3.5 text-slate-200">{row.map5095}</td>
                    <td className="px-4 py-3.5 font-bold text-cyan-300">
                      {row.precision}
                    </td>
                    <td className="px-4 py-3.5">{row.recall}</td>
                    <td className="px-4 py-3.5 text-amber-300">{row.speed}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-7">
              <h3 className="mb-4 text-sm font-semibold text-white">
                Per-Class mAP@50 — Model v6 (YOLO11m Safe-City CCTV @ 832px)
              </h3>
              <div className="space-y-3.5">
                {V6_PER_CLASS_METRICS.map((item) => (
                  <div key={item.label} className="space-y-1">
                    <div className="flex items-center justify-between font-mono text-xs">
                      <span className="capitalize text-slate-200">
                        {item.label}
                      </span>
                      <span className="text-slate-400">
                        P{" "}
                        <span className="text-slate-200">{item.precision}</span>{" "}
                        · R{" "}
                        <span className="text-slate-200">{item.recall}</span> ·{" "}
                        <span className="font-bold text-cyan-300">
                          mAP@50 {item.map50}
                        </span>
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full transition-all"
                        style={{
                          width: `${Math.round(item.scoreNum * 100)}%`,
                          backgroundColor: item.color,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-5">
              <div>
                <h3 className="mb-3 text-sm font-semibold text-white">
                  Why Model v6 Jumped to 86.2% mAP@50
                </h3>
                <ul className="space-y-3 text-xs leading-relaxed text-slate-300">
                  <li className="flex gap-2.5">
                    <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                    <span>
                      <strong className="text-white">
                        Domain Shift to Real Street CCTV (BMD-45 CVPR&apos;26):
                      </strong>{" "}
                      Beralih dari kamera drone VisDrone ke{" "}
                      <strong>3.400 frame CCTV tiang jalan operasional</strong>{" "}
                      ber-anotasi konsensus manusia (+ 1.000 simulasi Malam/Hujan
                      + COCO Street + 7 ATCS RI) langsung melompatkan{" "}
                      <span className="font-mono text-emerald-300">
                        Car 90.3% · Motor 89.1% · Bus 88.4%
                      </span>
                      .
                    </span>
                  </li>
                  <li className="flex gap-2.5">
                    <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-cyan-400" />
                    <span>
                      <strong className="text-white">
                        YOLO11m (20.1M Params) + Dual-Teacher ATCS:
                      </strong>{" "}
                      Kapasitas backbone 2.1× lebih besar dari <code>YOLO11s</code>{" "}
                      dipadukan dengan konsensus <code>YOLO11x + YOLO11l</code> &amp;
                      Temporal Median-BG Cleaning menghasilkan{" "}
                      <span className="font-mono text-cyan-300">
                        mAP@50-95 71.2%
                      </span>{" "}
                      (naik 2.1× vs v5!).
                    </span>
                  </li>
                  <li className="flex gap-2.5">
                    <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-400" />
                    <span>
                      <strong className="text-white">
                        Road ROI Mask + Smart Zone + EMA BG Filter:
                      </strong>{" "}
                      Poligon badan jalan (standar ITS/ETLE) membuang 100% false
                      positive trotoar/kios/timestamp, sementara zona hitung 2-arah
                      (<code>N-S / E-W</code>) menangkap kendaraan 3 FPS tanpa
                      terlewat.
                    </span>
                  </li>
                </ul>
              </div>
              <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/70 p-3 font-mono text-[11px] text-slate-400">
                Training hardware: Google Colab Pro · NVIDIA Tesla T4 (15 GB
                VRAM) · YOLO11m 18 ep · AdamW + Cosine LR · AMP FP16
              </div>
            </div>
          </div>
        </section>

        <section id="architecture" className="scroll-mt-20 space-y-5">
          <div>
            <h2 className="flex items-center gap-2 text-xl font-bold text-white">
              <Layers className="h-5 w-5 text-emerald-400" />
              End-to-End ML Engineering Architecture
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Pipeline lengkap dari kurasi dataset sampai deployment real-time
              di Vercel.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <Database className="mb-3 h-6 w-6 text-cyan-400" />
              <h3 className="text-sm font-semibold text-white">
                1. Semi-Supervised Data
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                VisDrone 6-kelas + live capture ATCS Indonesia (Teacher Ensemble
                YOLO11x@1280) + augmentasi sintetis malam, hujan &amp; blur.
              </p>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <Cpu className="mb-3 h-6 w-6 text-emerald-400" />
              <h3 className="text-sm font-semibold text-white">
                2. Safe-City CCTV v6
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                Upgrade ke <code>YOLO11m @ 832px</code> di BMD-45 CVPR&apos;26 +
                Night/Rain + 7 ATCS mencapai mAP@50 86.2% (Car 90.3%, Motor 89.1%).
              </p>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <ShieldCheck className="mb-3 h-6 w-6 text-amber-400" />
              <h3 className="text-sm font-semibold text-white">
                3. Vercel HLS CORS Proxy
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                Route API <code>/api/cctv-proxy</code> meneruskan manifest HLS{" "}
                <code>.m3u8</code> &amp; segmen video dari 7 ATCS publik dengan
                proteksi SSRF dan fallback otomatis.
              </p>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <Globe className="mb-3 h-6 w-6 text-purple-400" />
              <h3 className="text-sm font-semibold text-white">
                4. Smart Zone + BG Filter
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                ONNX WebGPU/WASM, Gamma LUT malam, EMA Background Filter,
                Rider Lock, dan Counting Zone 2-arah (N-S / E-W).
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="mt-12 border-t border-slate-800/80 bg-slate-950/60 py-6 text-center text-xs text-slate-500">
        <p>
          © {new Date().getFullYear()}{" "}
          <a href="https://tedyhermawanto.my.id" className="font-semibold text-slate-300 hover:text-cyan-300">
            Tedy Hermawanto
          </a>{" "}
          · Real-Time CCTV Computer Vision Demo
        </p>
      </footer>
    </div>
  );
}
