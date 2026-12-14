"""
End-to-End Training & ONNX Export Pipeline — Model v6-Fast (YOLO11s @ 640px)
Author: Tedy Hermawanto (https://tedyhermawanto.my.id)

Dataset:
  - BMD-45 Safe-City CCTV (CVPR'26, 1080p fixed-pole operational CCTV)
    * Taxonomy fix: BMD-45 class 8 (LCV / small boxy vans & minivans) -> car (2)
      so only true medium/heavy cargo trucks (class 5) map to truck (5).
    * Three-wheeler (class 6) soft-blurred in train while preserving vehicles,
      and completely excluded from Official Unseen Val (256 cameras).
  - 1,000 Synthetic Night / Rain / Headlight-Bloom / HLS-Degraded CCTV variants
  - Rider-Cleaned COCO val2017 Street-Traffic subset
  - 7 Live Daytime Indonesian ATCS Cameras (Bandung, Palembang, Cianjur)
    cleaned via Dual-Teacher Consensus (YOLO11x + YOLO11l) & strict car/truck agreement

Output:
  - Official Unseen 256-Cam CCTV Val: mAP@50 = 0.7975, mAP@50-95 = 0.6403
    (Car 87.5%, Motorcycle 87.0%, Bus 84.1%, Person 76.7%, Bicycle 74.4%, Truck 68.8%)
  - Exported ONNX: cctv_yolo11s_v6fast_640.onnx (36.18 MB, ~5.3x fewer FLOPs vs YOLO11m @ 832px)
"""

import os, sys, json, time, random, shutil, zipfile, subprocess
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from ultralytics import YOLO

random.seed(42)
np.random.seed(42)

DRIVE_ROOT = Path("/content/drive/MyDrive/cctv_cv_portfolio")
assert DRIVE_ROOT.exists(), "ERROR: Google Drive is NOT mounted! Run drive.mount('/content/drive') first."

WORK = Path("/content/v6fast_work")
DS = Path("/content/v6fast_dataset")
BMD_PQ = Path("/content/bmd_pq")
ATCS_RAW = WORK / "atcs_raw"
ATCS_TEST = WORK / "atcs_heldout"
DRIVE_RUNS = DRIVE_ROOT / "runs"
DRIVE_RUN_DIR = DRIVE_RUNS / "yolo11s_v6fast_640"
DRIVE_EXPORT_DIR = DRIVE_ROOT / "exports" / "v6fast_yolo11s_640"

for p in [WORK, DS/"images/train", DS/"images/val", DS/"labels/train", DS/"labels/val",
          BMD_PQ, ATCS_RAW, ATCS_TEST, DRIVE_RUN_DIR, DRIVE_EXPORT_DIR]:
    p.mkdir(parents=True, exist_ok=True)

DRIVE_LOG = DRIVE_RUN_DIR / "v6fast_live.log"


def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    try:
        with open(DRIVE_LOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


# Unified 6 classes: 0:person, 1:bicycle, 2:car, 3:motorcycle, 4:bus, 5:truck
BMD_TO_6 = {
    0: 2,   # Hatchback -> car
    1: 2,   # Sedan -> car
    2: 2,   # SUV -> car
    3: 2,   # MUV -> car
    8: 2,   # LCV (boxy van/minivan/pickup) -> car
    12: 2,  # Van -> car
    7: 3,   # Two-wheeler -> motorcycle
    4: 4,   # Bus -> bus
    9: 4,   # Mini-bus -> bus
    10: 4,  # Tempo-traveller -> bus
    5: 5,   # Truck (true cargo truck only) -> truck
    11: 1,  # Bicycle -> bicycle
}
COCO_TO_6 = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 8: 5}
YOLO_COCO_TO_6 = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def box_contain(inner, outer):
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ai = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / ai


def is_rider_box(pbox, veh_boxes):
    px1, py1, px2, py2 = pbox
    pcx = (px1 + px2) * 0.5
    for vc, vb in veh_boxes:
        if vc in (1, 3):
            if box_iou(pbox, vb) > 0.12 or box_contain(pbox, vb) > 0.28:
                return True
            vx1, vy1, vx2, vy2 = vb
            vw, vh = vx2 - vx1, vy2 - vy1
            if (vx1 - 0.30 * vw) <= pcx <= (vx2 + 0.30 * vw) and (vy1 - 0.70 * vh) <= py2 <= (vy2 + 0.25 * vh):
                return True
        else:
            if box_contain(pbox, vb) > 0.45:
                return True
    return False


def save_yolo(img_bgr, boxes, img_out, lbl_out, max_w=1280, quality=92):
    h, w = img_bgr.shape[:2]
    if w > max_w:
        scale = max_w / w
        img_save = cv2.resize(img_bgr, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        img_save = img_bgr
    cv2.imwrite(str(img_out), img_save, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    lines = []
    for cls, (x1, y1, x2, y2) in boxes:
        x1 = max(0.0, min(w - 1.0, float(x1)))
        y1 = max(0.0, min(h - 1.0, float(y1)))
        x2 = max(0.0, min(float(w), float(x2)))
        y2 = max(0.0, min(float(h), float(y2)))
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            continue
        lines.append(f"{int(cls)} {(x1 + x2) * 0.5 / w:.6f} {(y1 + y2) * 0.5 / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    with open(lbl_out, "w") as f:
        f.write("\n".join(lines))
    return len(lines)


def synth_night_rain_cctv(img_bgr):
    img = img_bgr.astype(np.float32) / 255.0
    gamma = random.uniform(1.65, 2.35)
    dark = np.power(np.clip(img, 0, 1), gamma) * random.uniform(0.55, 0.85)
    tint = np.array([random.uniform(0.95, 1.12), random.uniform(0.96, 1.04), random.uniform(0.92, 1.08)], dtype=np.float32)
    dark = np.clip(dark * tint, 0, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bright = np.clip((gray - 0.72) * 3.5, 0, 1)
    if bright.max() > 0.05:
        bloom = cv2.GaussianBlur(bright, (0, 0), random.uniform(6, 14))
        dark = np.clip(dark + bloom[:, :, None] * random.uniform(0.35, 0.65), 0, 1)
    if random.random() < 0.75:
        dark = np.clip(dark + np.random.normal(0, random.uniform(0.012, 0.032), dark.shape).astype(np.float32), 0, 1)
    if random.random() < 0.45:
        k = random.choice([3, 5])
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        dark = cv2.filter2D(dark, -1, kernel)
    out = (dark * 255).astype(np.uint8)
    if random.random() < 0.70:
        _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(35, 62)])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def apply_night_boost(img_bgr):
    lut = np.array([np.clip((pow(i / 255.0, 0.58) - 0.04) * 1.08, 0, 1) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_bgr, lut)


def main():
    DRIVE_LOG.write_text("=== START MODEL v6-Fast (YOLO11s @ 640px, Clean Car/Truck + Drive-Persistent) ===\n")

    # STEP 1: Download BMD-45 Parquet shards & COCO val2017
    log("=== STEP 1: Downloading BMD-45 (16 shards) & COCO val2017 ===")
    COCO_ZIP = WORK / "val2017.zip"
    ANN_ZIP = WORK / "annotations_trainval2017.zip"

    dl_jobs = []
    for i in range(8):
        dl_jobs.append((f"https://huggingface.co/datasets/iisc-aim/BMD-45/resolve/refs%2Fconvert%2Fparquet/default/partial-train/000{i}.parquet", BMD_PQ / f"train_000{i}.parquet"))
        dl_jobs.append((f"https://huggingface.co/datasets/iisc-aim/BMD-45/resolve/refs%2Fconvert%2Fparquet/default/partial-val/000{i}.parquet", BMD_PQ / f"val_000{i}.parquet"))
    dl_jobs.append(("http://images.cocodataset.org/zips/val2017.zip", COCO_ZIP))
    dl_jobs.append(("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", ANN_ZIP))

    def download_one(job):
        url, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 10_000_000:
            return f"CACHED {dst.name}"
        for _ in range(3):
            r = subprocess.run(["curl", "-sSL", "--retry", "3", "-o", str(dst), url], capture_output=True)
            if r.returncode == 0 and dst.exists() and dst.stat().st_size > 1_000_000:
                return f"OK {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)"
            time.sleep(2)
        return f"FAIL {dst.name}"

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(download_one, dl_jobs):
            log("  " + res)

    # STEP 2: Capture Live Indonesian ATCS Frames (7 Cameras)
    log("=== STEP 2: Capturing Live Daytime Indonesian ATCS Frames (7 Cameras) ===")
    ATCS_STREAMS = [
        ("bdg_batununggal", "https://atcs-dishub.bandung.go.id:1990/Batununggal/index.m3u8"),
        ("bdg_buahbatu", "https://atcs-dishub.bandung.go.id:1990/Buahbatu/index.m3u8"),
        ("bdg_pahlawan", "https://atcs-dishub.bandung.go.id:1990/Pahlawan/index.m3u8"),
        ("bdg_samsat", "https://atcs-dishub.bandung.go.id:1990/Samsat/index.m3u8"),
        ("plg_bkb", "https://stream.palembang.go.id/cam2/index.m3u8"),
        ("plg_cam3", "https://stream.palembang.go.id/cam3/index.m3u8"),
        ("cjr_alun", "https://atcs.cianjurkab.go.id:5443/LieApp/streams/alun2.m3u8"),
    ]

    def grab_atcs(item):
        name, url = item
        out_dir = ATCS_RAW / name
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-rw_timeout", "10000000", "-i", url,
               "-vf", "fps=1.2", "-frames:v", "45", "-q:v", "2", str(out_dir / f"{name}_%03d.jpg")]
        try:
            subprocess.run(cmd, timeout=55, check=False)
        except Exception:
            pass
        return f"ATCS {name}: {len(list(out_dir.glob('*.jpg')))} frames"

    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(grab_atcs, ATCS_STREAMS):
            log("  " + res)

    # STEP 3: Load Dual Teachers
    log("=== STEP 3: Loading Teacher Models (YOLO11x + YOLO11l) ===")
    teacher_x = YOLO("yolo11x.pt")
    teacher_l = YOLO("yolo11l.pt")

    def batch_standalone_persons(bgr_list, veh_lists, conf=0.50):
        out_all = []
        bs = 12
        for i in range(0, len(bgr_list), bs):
            chunk = bgr_list[i:i + bs]
            results = teacher_x.predict(chunk, imgsz=960, conf=conf, classes=[0], verbose=False)
            for res, veh_boxes in zip(results, veh_lists[i:i + bs]):
                persons = []
                if res.boxes is not None and len(res.boxes) > 0:
                    for b in res.boxes.xyxy.cpu().numpy():
                        pbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                        if not is_rider_box(pbox, veh_boxes):
                            persons.append((0, pbox))
                out_all.append(persons)
        return out_all

    # STEP 4: BMD-45 Safe-City CCTV
    log("=== STEP 4: Processing BMD-45 Safe-City CCTV (Clean Car vs True Truck) ===")
    train_shards = [BMD_PQ / f"train_000{i}.parquet" for i in range(8)] + [BMD_PQ / f"val_000{i}.parquet" for i in range(4, 8)]
    val_shards = [BMD_PQ / f"val_000{i}.parquet" for i in range(4)]

    train_cls_counts, val_cls_counts = Counter(), Counter()
    bmd_train_items = []
    bmd_val_count, bmd_train_count = 0, 0

    for sp in val_shards:
        if not sp.exists():
            continue
        tbl = pq.read_table(sp)
        bgrs, vehs, stems = [], [], []
        for idx, (im_d, obj) in enumerate(zip(tbl["image"].to_pylist(), tbl["objects"].to_pylist())):
            cats, bboxes = obj["categories"], obj["bbox"]
            if not cats or (6 in cats):
                continue
            vb = [(BMD_TO_6[c], (bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3])) for c, bb in zip(cats, bboxes) if c in BMD_TO_6]
            if not vb:
                continue
            bgr = cv2.imdecode(np.frombuffer(im_d["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            bgrs.append(bgr); vehs.append(vb); stems.append(f"bmdval_{sp.stem}_{idx:04d}")
        if not bgrs:
            continue
        p_lists = batch_standalone_persons(bgrs, vehs, conf=0.52)
        for bgr, vb, pb, stem in zip(bgrs, vehs, p_lists, stems):
            all_b = vb + pb
            if save_yolo(bgr, all_b, DS / "images/val" / f"{stem}.jpg", DS / "labels/val" / f"{stem}.txt") > 0:
                bmd_val_count += 1
                for c, _ in all_b:
                    val_cls_counts[c] += 1

    for sp in train_shards:
        if not sp.exists():
            continue
        tbl = pq.read_table(sp)
        bgrs, vehs, stems = [], [], []
        for idx, (im_d, obj) in enumerate(zip(tbl["image"].to_pylist(), tbl["objects"].to_pylist())):
            cats, bboxes = obj["categories"], obj["bbox"]
            vb, m3w = [], []
            for c, bb in zip(cats, bboxes):
                if c in BMD_TO_6:
                    vb.append((BMD_TO_6[c], (bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3])))
                elif c == 6:
                    m3w.append((int(bb[0]), int(bb[1]), int(bb[0] + bb[2]), int(bb[1] + bb[3])))
            if not vb:
                continue
            bgr = cv2.imdecode(np.frombuffer(im_d["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            if m3w:
                orig = bgr.copy()
                h, w = bgr.shape[:2]
                for x1, y1, x2, y2 in m3w:
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                    if x2 - x1 > 8 and y2 - y1 > 8:
                        bgr[y1:y2, x1:x2] = cv2.GaussianBlur(bgr[y1:y2, x1:x2], (51, 51), 0)
                for _, (vx1, vy1, vx2, vy2) in vb:
                    ix1, iy1, ix2, iy2 = max(0, int(vx1)), max(0, int(vy1)), min(w, int(vx2)), min(h, int(vy2))
                    if ix2 > ix1 and iy2 > iy1:
                        bgr[iy1:iy2, ix1:ix2] = orig[iy1:iy2, ix1:ix2]
            bgrs.append(bgr); vehs.append(vb); stems.append(f"bmdtr_{sp.stem}_{idx:04d}")
        if not bgrs:
            continue
        p_lists = batch_standalone_persons(bgrs, vehs, conf=0.50)
        for bgr, vb, pb, stem in zip(bgrs, vehs, p_lists, stems):
            all_b = vb + pb
            img_out, lbl_out = DS / "images/train" / f"{stem}.jpg", DS / "labels/train" / f"{stem}.txt"
            if save_yolo(bgr, all_b, img_out, lbl_out) > 0:
                bmd_train_count += 1
                for c, _ in all_b:
                    train_cls_counts[c] += 1
                bmd_train_items.append((img_out, lbl_out))

    # STEP 4C: 1,000 Night/Rain/Glare Variants
    random.shuffle(bmd_train_items)
    for img_p, lbl_p in bmd_train_items[:1000]:
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        stem = f"bmdnight_{img_p.stem}"
        cv2.imwrite(str(DS / "images/train" / f"{stem}.jpg"), synth_night_rain_cctv(bgr), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        shutil.copy2(lbl_p, DS / "labels/train" / f"{stem}.txt")

    # STEP 5: COCO val2017 Street-Traffic Subset
    coco_dir = WORK / "coco"
    coco_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(COCO_ZIP) as z:
        z.extractall(coco_dir)
    with zipfile.ZipFile(ANN_ZIP) as z:
        z.extract("annotations/instances_val2017.json", coco_dir)
    with open(coco_dir / "annotations/instances_val2017.json") as f:
        coco = json.load(f)

    coco_imgs = {im["id"]: im for im in coco["images"]}
    coco_anns = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0) == 1:
            continue
        if a["category_id"] in COCO_TO_6:
            x, y, bw, bh = a["bbox"]
            coco_anns[a["image_id"]].append((COCO_TO_6[a["category_id"]], (x, y, x + bw, y + bh)))

    coco_count = 0
    for im_id, boxes in coco_anns.items():
        veh = [b for b in boxes if b[0] in (1, 2, 3, 4, 5)]
        if len(veh) < 2 and not any(b[0] in (1, 3, 4, 5) for b in veh):
            continue
        cleaned = list(veh) + [(0, pb) for c, pb in boxes if c == 0 and not is_rider_box(pb, veh)]
        bgr = cv2.imread(str(coco_dir / "val2017" / coco_imgs[im_id]["file_name"]))
        if bgr is None:
            continue
        stem = f"cocostreet_{im_id:06d}"
        if save_yolo(bgr, cleaned, DS / "images/train" / f"{stem}.jpg", DS / "labels/train" / f"{stem}.txt") > 0:
            coco_count += 1
            for c, _ in cleaned:
                train_cls_counts[c] += 1
        if coco_count >= 1100:
            break

    # STEP 6: Indonesian 7-Cam ATCS Dual-Teacher Cleaning
    atcs_heldout_cnt = 0
    for cam_dir in sorted(ATCS_RAW.iterdir()):
        if not cam_dir.is_dir():
            continue
        frames = sorted(cam_dir.glob("*.jpg"))
        if len(frames) < 6:
            continue
        sample_bgrs = [cv2.imread(str(f)) for f in frames[::max(1, len(frames) // 20)]]
        sample_bgrs = [b for b in sample_bgrs if b is not None]
        if len(sample_bgrs) < 4:
            continue
        h0, w0 = sample_bgrs[0].shape[:2]
        med_bg = np.median(np.stack([cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in sample_bgrs], axis=0), axis=0).astype(np.float32)

        train_frames = frames[:-8] if len(frames) > 16 else frames
        heldout_frames = frames[-8:] if len(frames) > 16 else []
        for hf in heldout_frames:
            shutil.copy2(hf, ATCS_TEST / hf.name)
            atcs_heldout_cnt += 1

        for fp in train_frames:
            bgr = cv2.imread(str(fp))
            if bgr is None:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            fg_mask = (np.abs(gray.astype(np.float32) - med_bg) > 16.0).astype(np.uint8)
            is_dark = float(gray.mean()) < 90.0
            infer_img = apply_night_boost(bgr) if is_dark else bgr

            rx = teacher_x.predict(infer_img, imgsz=1280, conf=0.22, classes=[0, 1, 2, 3, 5, 7], verbose=False)[0]
            rl = teacher_l.predict(infer_img, imgsz=1280, conf=0.22, classes=[0, 1, 2, 3, 5, 7], verbose=False)[0]

            def extract(r):
                if r.boxes is None:
                    return []
                return [(YOLO_COCO_TO_6[int(c)], float(cf), tuple(map(float, b)))
                        for b, cf, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())
                        if int(c) in YOLO_COCO_TO_6]

            dx, dl = extract(rx), extract(rl)
            kept = []
            for c, cf, box in dx:
                x1, y1, x2, y2 = int(max(0, box[0])), int(max(0, box[1])), int(min(w0, box[2])), int(min(h0, box[3]))
                if y2 < h0 * 0.10:
                    continue
                patch = fg_mask[y1:y2, x1:x2]
                fg_ratio = float(patch.mean()) if patch.size > 0 else 1.0
                if fg_ratio < 0.06 and cf < 0.48:
                    continue

                matches_l = [(lc, lcf) for lc, lcf, lb in dl if box_iou(box, lb) >= 0.45]
                agreed = any(lc == c for lc, _ in matches_l)

                final_c = c
                if c == 5:
                    l_says_truck = any(lc == 5 and lcf >= 0.38 for lc, lcf in matches_l)
                    l_says_car = any(lc == 2 for lc, _ in matches_l)
                    if not l_says_truck and (cf < 0.62 or l_says_car):
                        final_c = 2

                if cf >= 0.42 or (cf >= 0.25 and agreed):
                    kept.append((final_c, cf, box))

            motos = [b for c, _, b in kept if c == 3]
            final_boxes = []
            for c, cf, box in kept:
                if c == 2 and cf < 0.50 and any(box_iou(box, mb) > 0.30 or box_contain(mb, box) > 0.55 for mb in motos):
                    continue
                if c == 0 and is_rider_box(box, [(3, mb) for mb in motos]):
                    continue
                final_boxes.append((c, box))

            save_yolo(bgr, final_boxes, DS / "images/train" / f"atcs_raw_{fp.stem}.jpg", DS / "labels/train" / f"atcs_raw_{fp.stem}.txt")
            if final_boxes:
                aug_img = synth_night_rain_cctv(bgr) if not is_dark else apply_night_boost(bgr)
                save_yolo(aug_img, final_boxes, DS / "images/train" / f"atcs_aug_{fp.stem}.jpg", DS / "labels/train" / f"atcs_aug_{fp.stem}.txt")

    del teacher_x, teacher_l
    torch.cuda.empty_cache()

    yaml_path = DS / "v6fast_cctv.yaml"
    yaml_path.write_text(f"""path: {DS}
train: images/train
val: images/val
nc: 6
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: truck
""")

    # STEP 7: Train YOLO11s @ 640px (22 Epochs, AMP FP16, Cosine LR)
    model = YOLO("yolo11s.pt")
    model.train(
        data=str(yaml_path),
        epochs=22,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project=str(DRIVE_RUNS),
        name="yolo11s_v6fast_640",
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.03,
        cos_lr=True,
        warmup_epochs=2.0,
        weight_decay=0.0005,
        amp=True,
        mosaic=1.0,
        mixup=0.10,
        copy_paste=0.12,
        close_mosaic=5,
        hsv_h=0.015,
        hsv_s=0.60,
        hsv_v=0.45,
        scale=0.50,
        fliplr=0.50,
        patience=10,
        plots=True,
        save=True,
    )

    # STEP 8: Official Validation & ONNX Export
    best_pt = DRIVE_RUN_DIR / "weights/best.pt"
    best_model = YOLO(str(best_pt))
    val_m = best_model.val(data=str(yaml_path), imgsz=640, batch=16, device=0, split="val", verbose=True)

    onnx_path = Path(best_model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False))
    final_onnx = DRIVE_EXPORT_DIR / "cctv_yolo11s_v6fast_640.onnx"
    shutil.copy2(onnx_path, final_onnx)
    log(f"Exported ONNX: {final_onnx} ({final_onnx.stat().st_size / 1e6:.2f} MB) | mAP@50={val_m.box.map50:.4f}")


if __name__ == "__main__":
    main()
