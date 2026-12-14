"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Hls from "hls.js";
import {
  Activity,
  Camera,
  Cpu,
  Crosshair,
  Eye,
  Link2,
  Moon,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Sliders,
  Sparkles,
  Video,
  AlertTriangle,
} from "lucide-react";
import {
  CCTV_CLASSES,
  CLASS_COLORS,
  CCTVClassName,
  IoUObjectTracker,
  NormalizedPoint,
  TrackedObject,
  YoloOnnxEngine,
} from "@/lib/yolo-engine";
import {
  CAMERA_PRESETS,
  CameraPreset,
  MODEL_PRESETS,
  ModelPresetId,
} from "@/lib/cctv-config";

type StreamStatus = "connecting" | "live" | "fallback" | "webcam" | "error";

const EMPTY_COUNTS: Record<CCTVClassName, number> = {
  person: 0,
  bicycle: 0,
  car: 0,
  motorcycle: 0,
  bus: 0,
  truck: 0,
};

export default function LiveCCTVTracker() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const snapshotCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const hlsRef = useRef<Hls | null>(null);
  const webcamStreamRef = useRef<MediaStream | null>(null);

  const engineRef = useRef<YoloOnnxEngine | null>(null);
  const trackerRef = useRef<IoUObjectTracker>(new IoUObjectTracker());
  const rafRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const isPausedRef = useRef(false);
  const confRef = useRef(0.22);
  const lineRatioRef = useRef(0.58);
  const showTrailsRef = useRef(true);
  const showLineRef = useRef(true);
  const nightBoostRef = useRef(true);
  const trafficRiderRef = useRef(false);
  const bgFilterRef = useRef(false);
  const roadRoiRef = useRef(true);
  const syncFrameRef = useRef(true);
  const roiPolygonRef = useRef<NormalizedPoint[] | undefined>(CAMERA_PRESETS[0].roiPolygon);
  const lastFrameTimeRef = useRef<number>(0);

  const [selectedModelId, setSelectedModelId] = useState<ModelPresetId>("v6-fast");
  const [modelLoading, setModelLoading] = useState(true);
  const [modelError, setModelError] = useState<string | null>(null);
  const [provider, setProvider] = useState("Loading...");

  const [selectedCamera, setSelectedCamera] = useState<CameraPreset>(CAMERA_PRESETS[0]);
  const [customUrl, setCustomUrl] = useState("");
  const [streamStatus, setStreamStatus] = useState<StreamStatus>("connecting");
  const [statusMessage, setStatusMessage] = useState("Menghubungkan ke stream CCTV publik...");

  const [confThreshold, setConfThreshold] = useState(0.22);
  const [lineYRatio, setLineYRatio] = useState(0.58);
  const [showTrails, setShowTrails] = useState(true);
  const [showLine, setShowLine] = useState(true);
  const [nightBoost, setNightBoost] = useState(true);
  const [nightActive, setNightActive] = useState(false);
  const [trafficRiderMode, setTrafficRiderMode] = useState(false);
  const [bgFilter, setBgFilter] = useState(false);
  const [roadRoi, setRoadRoi] = useState(true);
  const [syncFrame, setSyncFrame] = useState(true);
  const [hasSyncedFrame, setHasSyncedFrame] = useState(false);
  const [isPaused, setIsPaused] = useState(false);

  const [fps, setFps] = useState(0);
  const [latencyMs, setLatencyMs] = useState(0);
  const [activeCounts, setActiveCounts] = useState<Record<CCTVClassName, number>>(EMPTY_COUNTS);
  const [crossedCounts, setCrossedCounts] = useState<Record<CCTVClassName, number>>(EMPTY_COUNTS);
  const [latestTracks, setLatestTracks] = useState<TrackedObject[]>([]);

  useEffect(() => {
    confRef.current = confThreshold;
  }, [confThreshold]);

  useEffect(() => {
    lineRatioRef.current = lineYRatio;
  }, [lineYRatio]);

  useEffect(() => {
    showTrailsRef.current = showTrails;
  }, [showTrails]);

  useEffect(() => {
    showLineRef.current = showLine;
  }, [showLine]);

  useEffect(() => {
    nightBoostRef.current = nightBoost;
  }, [nightBoost]);

  useEffect(() => {
    trafficRiderRef.current = trafficRiderMode;
  }, [trafficRiderMode]);

  useEffect(() => {
    bgFilterRef.current = bgFilter;
  }, [bgFilter]);

  useEffect(() => {
    roadRoiRef.current = roadRoi;
  }, [roadRoi]);

  useEffect(() => {
    syncFrameRef.current = syncFrame;
    if (!syncFrame) {
      setHasSyncedFrame(false);
    }
  }, [syncFrame]);

  useEffect(() => {
    roiPolygonRef.current = selectedCamera.roiPolygon;
  }, [selectedCamera]);

  useEffect(() => {
    isPausedRef.current = isPaused;
  }, [isPaused]);

  const stopMedia = useCallback(() => {
    if (hlsRef.current) {
      hlsRef.current.destroy();
      hlsRef.current = null;
    }
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((t) => t.stop());
      webcamStreamRef.current = null;
    }
    const video = videoRef.current;
    if (video) {
      video.onplaying = null;
      video.pause();
      video.srcObject = null;
      video.removeAttribute("src");
      video.load();
    }
  }, []);

  const startFallbackSample = useCallback(
    (reason: string) => {
      const sample = CAMERA_PRESETS.find((c) => c.type === "mp4") || CAMERA_PRESETS[CAMERA_PRESETS.length - 1];
      stopMedia();
      trackerRef.current.reset();
      setCrossedCounts({ ...EMPTY_COUNTS });
      setStreamStatus("fallback");
      setStatusMessage(reason);

      const video = videoRef.current;
      if (!video) return;
      video.src = sample.url;
      video.loop = true;
      video.muted = true;
      video.playsInline = true;
      video.play().catch(() => {});
    },
    [stopMedia]
  );

  const connectCamera = useCallback(
    (cam: CameraPreset) => {
      stopMedia();
      trackerRef.current.reset();
      engineRef.current?.resetBackground();
      setHasSyncedFrame(false);
      setCrossedCounts({ ...EMPTY_COUNTS });
      setActiveCounts({ ...EMPTY_COUNTS });
      setSelectedCamera(cam);

      const video = videoRef.current;
      if (!video) return;

      video.muted = true;
      video.playsInline = true;
      video.crossOrigin = "anonymous";

      if (cam.type === "mp4") {
        setStreamStatus("live");
        setStatusMessage(`Memutar ${cam.name} (Overhead CCTV)`);
        video.src = cam.url;
        video.loop = true;
        video.play().catch(() => {});
        return;
      }

      setStreamStatus("connecting");
      setStatusMessage(`Menghubungkan live HLS: ${cam.name}...`);
      const proxiedUrl = `/api/cctv-proxy?url=${encodeURIComponent(cam.url)}`;

      let fallbackTimer: ReturnType<typeof setTimeout> | null = setTimeout(() => {
        if (video.readyState < 2) {
          startFallbackSample(
            `Stream ${cam.name} sedang offline/lambat — otomatis beralih ke Rekaman CCTV Overhead`
          );
        }
      }, 9500);

      const clearFallbackTimer = () => {
        if (fallbackTimer) {
          clearTimeout(fallbackTimer);
          fallbackTimer = null;
        }
      };

      video.onplaying = () => {
        clearFallbackTimer();
        setStreamStatus("live");
        setStatusMessage(`LIVE · ${cam.name} (${cam.city})`);
      };

      if (Hls.isSupported()) {
        const hls = new Hls({
          enableWorker: true,
          lowLatencyMode: true,
          liveSyncDurationCount: 2,
          manifestLoadingTimeOut: 8000,
          fragLoadingTimeOut: 8000,
        });
        hlsRef.current = hls;

        hls.loadSource(proxiedUrl);
        hls.attachMedia(video);

        hls.on(Hls.Events.MANIFEST_PARSED, () => {
          video
            .play()
            .then(() => {
              clearFallbackTimer();
              setStreamStatus("live");
              setStatusMessage(`LIVE · ${cam.name} (${cam.city})`);
            })
            .catch(() => {});
        });

        hls.on(Hls.Events.ERROR, (_, data) => {
          if (data.fatal) {
            clearFallbackTimer();
            startFallbackSample(
              `Feed ${cam.name} tidak merespons — otomatis memakai CCTV Sample Overhead`
            );
          }
        });
      } else if (video.canPlayType("application/vnd.apple.mpegurl")) {
        video.src = proxiedUrl;
        video.onloadedmetadata = () => {
          clearFallbackTimer();
          setStreamStatus("live");
          setStatusMessage(`LIVE · ${cam.name} (${cam.city})`);
          video.play().catch(() => {});
        };
        video.onerror = () => {
          clearFallbackTimer();
          startFallbackSample(
            `Feed ${cam.name} tidak tersedia — beralih ke CCTV Sample Overhead`
          );
        };
      }
    },
    [stopMedia, startFallbackSample]
  );

  const connectWebcam = useCallback(async () => {
    stopMedia();
    trackerRef.current.reset();
    setCrossedCounts({ ...EMPTY_COUNTS });
    setStreamStatus("connecting");
    setStatusMessage("Meminta izin kamera perangkat...");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      webcamStreamRef.current = stream;
      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
      }
      setStreamStatus("webcam");
      setStatusMessage("LIVE · Kamera Perangkat Anda (Real-Time Inference)");
    } catch {
      startFallbackSample("Izin kamera ditolak — kembali ke Sample CCTV Overhead");
    }
  }, [stopMedia, startFallbackSample]);

  const handleCustomConnect = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = customUrl.trim();
    if (!trimmed) return;
    connectCamera({
      id: "custom-hls",
      name: "Custom Live CCTV",
      city: "Custom URL",
      type: trimmed.toLowerCase().endsWith(".mp4") ? "mp4" : "hls",
      url: trimmed,
      attribution: "User-provided stream",
    });
  };

  useEffect(() => {
    let cancelled = false;
    const preset = MODEL_PRESETS[selectedModelId];

    async function initModel() {
      setModelLoading(true);
      setModelError(null);
      try {
        if (!engineRef.current) {
          engineRef.current = new YoloOnnxEngine();
        }
        const activeProv = await engineRef.current.load(preset.url, preset.inputSize);
        if (!cancelled) {
          setProvider(activeProv);
          setModelLoading(false);
        }
      } catch (err) {
        if (!cancelled) {
          setModelError(err instanceof Error ? err.message : "Gagal memuat model ONNX");
          setModelLoading(false);
        }
      }
    }

    initModel();
    return () => {
      cancelled = true;
    };
  }, [selectedModelId]);

  useEffect(() => {
    connectCamera(CAMERA_PRESETS[0]);
    return () => {
      stopMedia();
    };
  }, [connectCamera, stopMedia]);

  useEffect(() => {
    let cancelled = false;

    const drawOverlay = (
      ctx: CanvasRenderingContext2D,
      width: number,
      height: number,
      tracks: TrackedObject[],
      lineY: number,
      activeRoi?: NormalizedPoint[],
      syncedFrame?: HTMLCanvasElement | null,
      applyNightCss = false
    ) => {
      ctx.clearRect(0, 0, width, height);

      if (syncedFrame) {
        ctx.save();
        if (applyNightCss) {
          ctx.filter = "brightness(1.22) contrast(1.12)";
        }
        ctx.drawImage(syncedFrame, 0, 0, width, height);
        ctx.restore();
      }

      if (activeRoi && activeRoi.length >= 3) {
        ctx.save();
        // Subtle mask outside the Road ROI polygon so non-roadside exclusion is visually clear
        ctx.beginPath();
        ctx.rect(0, 0, width, height);
        ctx.moveTo(activeRoi[0][0] * width, activeRoi[0][1] * height);
        for (let i = 1; i < activeRoi.length; i++) {
          ctx.lineTo(activeRoi[i][0] * width, activeRoi[i][1] * height);
        }
        ctx.closePath();
        ctx.fillStyle = "rgba(2, 6, 23, 0.28)";
        ctx.fill("evenodd");

        // Crisp cyan dashed roadway boundary
        ctx.beginPath();
        ctx.moveTo(activeRoi[0][0] * width, activeRoi[0][1] * height);
        for (let i = 1; i < activeRoi.length; i++) {
          ctx.lineTo(activeRoi[i][0] * width, activeRoi[i][1] * height);
        }
        ctx.closePath();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
        ctx.lineWidth = Math.max(1.5, width / 640);
        ctx.setLineDash([7, 5]);
        ctx.stroke();

        ctx.setLineDash([]);
        const rx = activeRoi[0][0] * width + 6;
        const ry = activeRoi[0][1] * height + 16;
        ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
        ctx.fillRect(rx - 4, ry - 12, 108, 17);
        ctx.fillStyle = "#7dd3fc";
        ctx.font = `600 ${Math.max(10, Math.round(width / 96))}px monospace`;
        ctx.fillText("ROAD ROI MASK", rx, ry);
        ctx.restore();
      }

      if (showLineRef.current) {
        const bandHalf = Math.max(18, Math.round(height * 0.055));
        ctx.save();
        ctx.fillStyle = "rgba(250, 204, 21, 0.11)";
        ctx.fillRect(0, lineY - bandHalf, width, bandHalf * 2);

        ctx.strokeStyle = "rgba(250, 204, 21, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, lineY - bandHalf);
        ctx.lineTo(width, lineY - bandHalf);
        ctx.moveTo(0, lineY + bandHalf);
        ctx.lineTo(width, lineY + bandHalf);
        ctx.stroke();

        ctx.strokeStyle = "rgba(250, 204, 21, 0.92)";
        ctx.lineWidth = Math.max(2, width / 500);
        ctx.setLineDash([10, 6]);
        ctx.beginPath();
        ctx.moveTo(0, lineY);
        ctx.lineTo(width, lineY);
        ctx.stroke();

        ctx.setLineDash([]);
        ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
        ctx.fillRect(12, lineY - bandHalf - 24, 215, 22);
        ctx.fillStyle = "#fde047";
        ctx.font = `600 ${Math.max(11, Math.round(width / 85))}px monospace`;
        ctx.fillText("SMART COUNTING ZONE (N-S / E-W)", 18, lineY - bandHalf - 8);
        ctx.restore();
      }

      const fontSize = Math.max(12, Math.round(width / 72));
      ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;

      for (const tr of tracks) {
        const [x1, y1, x2, y2] = tr.bbox;
        const bw = x2 - x1;
        const bh = y2 - y1;
        const color = CLASS_COLORS[tr.label] || "#38bdf8";

        if (showTrailsRef.current && tr.trail.length > 1) {
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.globalAlpha = 0.7;
          ctx.beginPath();
          tr.trail.forEach((pt, idx) => {
            if (idx === 0) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
          });
          ctx.stroke();
          ctx.restore();
        }

        ctx.save();
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.12;
        ctx.fillRect(x1, y1, bw, bh);
        ctx.restore();

        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, width / 550);
        ctx.strokeRect(x1, y1, bw, bh);

        const labelText = `${tr.label} #${tr.trackId} ${Math.round(tr.confidence * 100)}%`;
        const textWidth = ctx.measureText(labelText).width;
        const pillH = fontSize + 8;
        const pillY = y1 - pillH > 2 ? y1 - pillH : y1 + 2;

        ctx.fillStyle = color;
        ctx.fillRect(x1, pillY, textWidth + 10, pillH);

        ctx.fillStyle = "#030712";
        ctx.fillText(labelText, x1 + 5, pillY + fontSize + 1);
      }
    };

    const tick = async () => {
      if (cancelled) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const engine = engineRef.current;

      if (
        video &&
        canvas &&
        engine &&
        !busyRef.current &&
        !isPausedRef.current &&
        video.readyState >= 2 &&
        video.videoWidth > 0
      ) {
        busyRef.current = true;
        try {
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }

          let inferSource: HTMLVideoElement | HTMLCanvasElement = video;
          let syncedSnap: HTMLCanvasElement | null = null;
          if (syncFrameRef.current) {
            if (!snapshotCanvasRef.current) {
              snapshotCanvasRef.current = document.createElement("canvas");
            }
            const snap = snapshotCanvasRef.current;
            if (snap.width !== video.videoWidth || snap.height !== video.videoHeight) {
              snap.width = video.videoWidth;
              snap.height = video.videoHeight;
            }
            const sCtx = snap.getContext("2d");
            if (sCtx) {
              sCtx.drawImage(video, 0, 0, snap.width, snap.height);
              inferSource = snap;
              syncedSnap = snap;
            }
          }

          const activeRoi = roadRoiRef.current ? roiPolygonRef.current : undefined;
          const { detections, inferenceMs, nightApplied } = await engine.detect(
            inferSource,
            confRef.current,
            0.56,
            nightBoostRef.current,
            bgFilterRef.current,
            activeRoi
          );
          const now = performance.now();
          const dtSec =
            lastFrameTimeRef.current > 0
              ? (now - lastFrameTimeRef.current) / 1000
              : Math.max(0.15, inferenceMs / 1000);
          const lineY = Math.round(canvas.height * lineRatioRef.current);
          const zoneHalf = Math.max(18, Math.round(canvas.height * 0.055));
          const tracked = trackerRef.current.update(
            detections,
            lineY,
            dtSec,
            trafficRiderRef.current,
            zoneHalf
          );

          const ctx = canvas.getContext("2d");
          if (ctx) {
            drawOverlay(
              ctx,
              canvas.width,
              canvas.height,
              tracked,
              lineY,
              activeRoi,
              syncedSnap,
              nightApplied
            );
            if (syncedSnap) {
              setHasSyncedFrame(true);
            }
          }
          setNightActive(nightApplied);

          if (lastFrameTimeRef.current > 0) {
            const dt = now - lastFrameTimeRef.current;
            setFps((prev) => Number((prev * 0.7 + (1000 / Math.max(dt, 1)) * 0.3).toFixed(1)));
          }
          lastFrameTimeRef.current = now;
          setLatencyMs(Number(inferenceMs.toFixed(1)));

          const counts: Record<CCTVClassName, number> = { ...EMPTY_COUNTS };
          for (const tr of tracked) {
            counts[tr.label] += 1;
          }
          setActiveCounts(counts);
          setCrossedCounts(trackerRef.current.getCrossedCounts());
          setLatestTracks(tracked.slice(0, 4));
        } catch {
        } finally {
          busyRef.current = false;
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  const totalActive = Object.values(activeCounts).reduce((a, b) => a + b, 0);
  const totalCrossed = Object.values(crossedCounts).reduce((a, b) => a + b, 0);
  const activePreset = MODEL_PRESETS[selectedModelId];

  return (
    <section id="live-demo" className="scroll-mt-20">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/80 bg-slate-900/60 p-3 backdrop-blur">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 px-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Radio className="h-3.5 w-3.5 text-emerald-400" />
            CCTV Feeds
          </span>
          {CAMERA_PRESETS.map((cam) => {
            const active = selectedCamera.id === cam.id && streamStatus !== "webcam";
            return (
              <button
                key={cam.id}
                onClick={() => connectCamera(cam)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/50"
                    : "bg-slate-800/70 text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    cam.type === "hls" ? "bg-emerald-400" : "bg-amber-400"
                  }`}
                />
                {cam.name}
              </button>
            );
          })}
          <button
            onClick={connectWebcam}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              streamStatus === "webcam"
                ? "bg-purple-500/20 text-purple-200 ring-1 ring-purple-400/50"
                : "bg-slate-800/70 text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            <Camera className="h-3.5 w-3.5" />
            Webcam Saya
          </button>
        </div>

        <form onSubmit={handleCustomConnect} className="flex w-full items-center gap-2 lg:w-auto">
          <div className="relative flex-1 lg:w-64">
            <Link2 className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              type="url"
              value={customUrl}
              onChange={(e) => setCustomUrl(e.target.value)}
              placeholder="Paste URL CCTV (.m3u8)..."
              className="w-full rounded-lg border border-slate-700/80 bg-slate-950/80 py-1.5 pl-8 pr-3 text-xs text-slate-200 placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            className="rounded-lg bg-cyan-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400"
          >
            Connect
          </button>
        </form>
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="xl:col-span-8">
          <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 shadow-2xl shadow-cyan-950/20">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-900/80 px-4 py-2.5 text-xs">
              <div className="flex items-center gap-2.5">
                <span className="relative flex h-2.5 w-2.5">
                  <span
                    className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${
                      streamStatus === "live" || streamStatus === "webcam"
                        ? "bg-emerald-400"
                        : "bg-amber-400"
                    }`}
                  />
                  <span
                    className={`relative inline-flex h-2.5 w-2.5 rounded-full ${
                      streamStatus === "live" || streamStatus === "webcam"
                        ? "bg-emerald-500"
                        : "bg-amber-500"
                    }`}
                  />
                </span>
                <span className="font-mono font-medium text-slate-200">{statusMessage}</span>
              </div>

              <div className="flex items-center gap-2 font-mono text-[11px]">
                <span className="rounded bg-slate-800 px-2 py-0.5 text-cyan-300">
                  {activePreset.shortLabel}
                </span>
                {nightBoost && (
                  <span
                    className={`rounded px-2 py-0.5 ${
                      nightActive
                        ? "bg-indigo-500/20 text-indigo-300"
                        : "bg-amber-500/15 text-amber-300"
                    }`}
                  >
                    {nightActive ? "Night Boost" : "Auto Day"}
                  </span>
                )}
                {syncFrame && (
                  <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                    0-Lag Sync
                  </span>
                )}
                <span className="rounded bg-slate-800 px-2 py-0.5 text-emerald-300">
                  {provider}
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                  {fps.toFixed(1)} FPS · {latencyMs} ms
                </span>
              </div>
            </div>

            <div className="relative aspect-video w-full bg-black">
              <video
                ref={videoRef}
                muted
                playsInline
                autoPlay
                style={
                  nightActive
                    ? { filter: "brightness(1.22) contrast(1.12)" }
                    : undefined
                }
                className={`h-full w-full object-contain transition-opacity duration-150 ${
                  syncFrame && hasSyncedFrame && !modelLoading ? "opacity-0" : "opacity-100"
                }`}
              />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              />

              {modelLoading && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-slate-950/80 backdrop-blur-sm">
                  <div className="h-9 w-9 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent" />
                  <p className="font-mono text-sm text-cyan-200">
                    Memuat model {activePreset.name} ({activePreset.sizeLabel})...
                  </p>
                  <p className="text-xs text-slate-400">
                    Inisialisasi ONNX Runtime Web (WebGPU / WASM) di browser
                  </p>
                </div>
              )}

              {modelError && (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-slate-950/90 p-6 text-center">
                  <AlertTriangle className="h-8 w-8 text-rose-400" />
                  <p className="text-sm font-semibold text-rose-300">Gagal memuat model ONNX</p>
                  <p className="max-w-md font-mono text-xs text-slate-400">{modelError}</p>
                </div>
              )}

              <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap gap-2">
                <div className="rounded-lg border border-slate-700/80 bg-slate-950/80 px-3 py-1.5 font-mono text-xs backdrop-blur">
                  <span className="text-slate-400">ACTIVE:</span>{" "}
                  <span className="font-bold text-cyan-300">{totalActive}</span>
                </div>
                <div className="rounded-lg border border-amber-500/40 bg-slate-950/80 px-3 py-1.5 font-mono text-xs backdrop-blur">
                  <span className="text-slate-400">LINE CROSSED:</span>{" "}
                  <span className="font-bold text-amber-300">{totalCrossed}</span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 bg-slate-900/50 px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => {
                    const next = !isPaused;
                    setIsPaused(next);
                    if (videoRef.current) {
                      if (next) videoRef.current.pause();
                      else videoRef.current.play().catch(() => {});
                    }
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  {isPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                  {isPaused ? "Resume" : "Pause"}
                </button>
                <button
                  onClick={() => {
                    trackerRef.current.reset();
                    setCrossedCounts({ ...EMPTY_COUNTS });
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset Counter
                </button>
                <button
                  onClick={() => setNightBoost((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    nightBoost
                      ? "bg-indigo-500/25 text-indigo-200 ring-1 ring-indigo-400/60"
                      : "bg-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Moon className="h-3.5 w-3.5" />
                  Night Vision Boost
                </button>
                <button
                  onClick={() => setTrafficRiderMode((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    trafficRiderMode
                      ? "bg-orange-500/20 text-orange-200 ring-1 ring-orange-400/50"
                      : "bg-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Rider Lock
                </button>
                <button
                  onClick={() => {
                    setBgFilter((v) => !v);
                    engineRef.current?.resetBackground();
                  }}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    bgFilter
                      ? "bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/50"
                      : "bg-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Activity className="h-3.5 w-3.5" />
                  BG Filter
                </button>
                <button
                  onClick={() => setRoadRoi((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    roadRoi
                      ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/50"
                      : "bg-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Crosshair className="h-3.5 w-3.5" />
                  Road ROI
                </button>
                <button
                  onClick={() => setSyncFrame((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    syncFrame
                      ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50"
                      : "bg-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Video className="h-3.5 w-3.5" />
                  Sync Frame
                </button>
                <button
                  onClick={() => setShowTrails((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    showTrails
                      ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  <Eye className="h-3.5 w-3.5" />
                  Trails
                </button>
                <button
                  onClick={() => setShowLine((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                    showLine
                      ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  <Crosshair className="h-3.5 w-3.5" />
                  Counting Line
                </button>
              </div>
              <span className="text-[11px] text-slate-500">
                Gamma LUT + Class-Locked Tracker
              </span>
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-4 xl:col-span-4">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <Cpu className="h-4 w-4 text-cyan-400" />
                Model Switcher (Custom Fine-Tuned)
              </h3>
              <span className="font-mono text-[11px] text-emerald-400">ONNX</span>
            </div>

            <div className="grid grid-cols-1 gap-2">
              {(Object.keys(MODEL_PRESETS) as ModelPresetId[]).map((id) => {
                const m = MODEL_PRESETS[id];
                const isSelected = selectedModelId === id;
                return (
                  <button
                    key={id}
                    onClick={() => setSelectedModelId(id)}
                    className={`rounded-xl border p-3 text-left transition ${
                      isSelected
                        ? "border-cyan-400/70 bg-cyan-500/10"
                        : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-white">{m.name}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                        {m.sizeLabel}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">{m.description}</p>
                    <div className="mt-2 flex items-center gap-2 font-mono text-[10px] text-slate-300">
                      <span className="text-emerald-400">mAP@50 {m.map50}</span>
                      <span>·</span>
                      <span>P {m.precision}</span>
                      <span>·</span>
                      <span>{m.inputSize}px</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <Activity className="h-4 w-4 text-emerald-400" />
                Live Object Tracking Counts
              </h3>
              <span className="font-mono text-[11px] text-slate-400">Active / Crossed</span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {CCTV_CLASSES.map((cls) => (
                <div
                  key={cls}
                  className="flex items-center justify-between rounded-xl border border-slate-800/90 bg-slate-950/70 px-3 py-2"
                >
                  <div className="flex items-center gap-2">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: CLASS_COLORS[cls] }}
                    />
                    <span className="text-xs capitalize text-slate-300">{cls}</span>
                  </div>
                  <div className="font-mono text-xs">
                    <span className="font-bold text-white">{activeCounts[cls]}</span>
                    <span className="text-slate-600"> / </span>
                    <span className="text-amber-300">{crossedCounts[cls]}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <h3 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
              <Sliders className="h-4 w-4 text-purple-400" />
              Live Tuning Parameters
            </h3>

            <div className="space-y-3">
              <div>
                <div className="mb-1 flex justify-between text-xs">
                  <span className="text-slate-400">Confidence Threshold</span>
                  <span className="font-mono font-semibold text-cyan-300">
                    {confThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.12}
                  max={0.85}
                  step={0.02}
                  value={confThreshold}
                  onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                  className="w-full accent-cyan-400"
                />
              </div>

              <div>
                <div className="mb-1 flex justify-between text-xs">
                  <span className="text-slate-400">Counting Line Position (Y)</span>
                  <span className="font-mono font-semibold text-amber-300">
                    {Math.round(lineYRatio * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={0.8}
                  step={0.02}
                  value={lineYRatio}
                  onChange={(e) => setLineYRatio(parseFloat(e.target.value))}
                  className="w-full accent-amber-400"
                />
              </div>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-3.5">
            <div className="mb-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
              <span className="flex items-center gap-1.5 text-cyan-300">
                <Sparkles className="h-3.5 w-3.5" />
                Live Telemetry JSON
              </span>
              <span className="flex items-center gap-1">
                <Video className="h-3 w-3" /> {latestTracks.length} shown
              </span>
            </div>
            <pre className="max-h-36 overflow-auto rounded-lg bg-black/70 p-2.5 font-mono text-[10px] leading-relaxed text-emerald-300/90">
              {JSON.stringify(
                {
                  model: selectedModelId,
                  night_boost: nightBoost,
                  provider,
                  fps,
                  latency_ms: latencyMs,
                  active_total: totalActive,
                  crossed_total: totalCrossed,
                  sample_tracks: latestTracks.map((t) => ({
                    id: t.trackId,
                    cls: t.label,
                    locked: t.locked,
                    conf: Number(t.confidence.toFixed(2)),
                    box: t.bbox.map((v) => Math.round(v)),
                  })),
                },
                null,
                2
              )}
            </pre>
          </div>
        </div>
      </div>
    </section>
  );
}
