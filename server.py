import base64
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import easyocr
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

from plate_utils import (
    classify_plate_color,
    find_plate_candidates_opencv,
    format_indonesian_plate,
    preprocess_plate_for_ocr,
)

BASE_DIR = Path(__file__).resolve().parent
CUSTOM_MODEL_PATH = BASE_DIR / "models" / "best.pt"
DATASET_DIR = BASE_DIR / "License-Plate-Indonesia.v2i.yolov8"
EVAL_DIR = BASE_DIR / "eval"
SAMPLES_DIR = BASE_DIR / "samples"
VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck

EVAL_CHART_META = [
    ("results.png", "Kurva Training & Validasi (Loss, Precision, Recall, mAP)", "Grafik progres pelatihan 50 epoch untuk memantau konvergensi loss dan peningkatan akurasi mAP@50."),
    ("confusion_matrix.png", "Confusion Matrix Deteksi Plat", "Matriks evaluasi perbandingan prediksi kotak plat nomor terhadap ground truth dataset."),
    ("BoxPR_curve.png", "Precision-Recall (PR) Curve", "Kurva trade-off Precision dan Recall serta nilai rata-rata mAP@0.5 pada kelas plate."),
    ("BoxF1_curve.png", "F1-Confidence Curve", "Kurva F1-Score pada berbagai nilai confidence threshold untuk menentukan ambang batas optimal."),
]
ALLOWED_EVAL_CHARTS = {name for name, _, _ in EVAL_CHART_META}

app = FastAPI(title="PlateVision ANPR Indonesia (YOLOv8 + EasyOCR)")


class ANPREngine:
    def __init__(self):
        if CUSTOM_MODEL_PATH.exists():
            self.model = YOLO(str(CUSTOM_MODEL_PATH))
            self.is_custom_plate_model = True
            self.model_label = "Custom YOLOv8 Plat Indonesia (models/best.pt)"
        else:
            self.model = YOLO("yolov8n.pt")
            self.is_custom_plate_model = False
            self.model_label = "YOLOv8n Kendaraan + OpenCV Plate Locator (Siap Upgrade best.pt)"

        self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def reload_model_if_available(self):
        if CUSTOM_MODEL_PATH.exists() and not self.is_custom_plate_model:
            self.model = YOLO(str(CUSTOM_MODEL_PATH))
            self.is_custom_plate_model = True
            self.model_label = "Custom YOLOv8 Plat Indonesia (models/best.pt)"

    @staticmethod
    def _encode_b64(bgr_or_gray: np.ndarray, quality: int = 85) -> str:
        ok, buf = cv2.imencode(".jpg", bgr_or_gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    def _run_ocr_on_crop(
        self, crop_bgr: np.ndarray, use_clahe: bool = True, use_regex: bool = True
    ) -> tuple[str, str, str, float, str]:
        if crop_bgr.size == 0:
            return "", "", "Wilayah Tidak Terdeteksi", 0.0, ""
        proc = preprocess_plate_for_ocr(crop_bgr, use_clahe=use_clahe)
        proc_b64 = self._encode_b64(proc, quality=90)
        ocr_res = self.reader.readtext(
            proc,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
            detail=1,
            paragraph=False,
        )
        if not ocr_res:
            return "", "", "Wilayah Tidak Terdeteksi", 0.0, proc_b64

        # Sort fragments top-to-bottom by visual row (using vertical center), then left-to-right
        def _box_center_y(r):
            return (r[0][0][1] + r[0][2][1]) / 2.0

        def _box_height(r):
            return max(1.0, abs(r[0][2][1] - r[0][0][1]))

        # Group tokens whose vertical centers are within 45% of the median box height
        heights = sorted(_box_height(r) for r in ocr_res)
        row_tol = max(18.0, heights[len(heights) // 2] * 0.45)
        ocr_res.sort(key=lambda r: _box_center_y(r))
        rows: list[list] = []
        for item in ocr_res:
            cy = _box_center_y(item)
            if not rows or abs(cy - _box_center_y(rows[-1][0])) > row_tol:
                rows.append([item])
            else:
                rows[-1].append(item)
        ordered = []
        for row in rows:
            row.sort(key=lambda r: r[0][0][0])
            ordered.extend(row)
        ocr_res = ordered

        texts = [item[1] for item in ocr_res]
        raw_text = " ".join(texts).strip()
        confs = [float(item[2]) for item in ocr_res]
        avg_conf = sum(confs) / len(confs) if confs else 0.0

        if use_regex:
            plate_num, region = format_indonesian_plate(texts)
        else:
            plate_num = raw_text.upper()
            region = "Regex Nonaktif"

        return plate_num, raw_text, region, round(avg_conf * 100, 1), proc_b64

    def _craft_rescue_plate(
        self, bgr: np.ndarray, use_clahe: bool = True, use_regex: bool = True
    ) -> dict | None:
        """Last-resort EasyOCR CRAFT text localization when YOLO and contours miss colored/modified plates."""
        h, w = bgr.shape[:2]
        max_dim = max(h, w)
        scale = 800.0 / float(max_dim) if max_dim > 800 else 1.0
        work = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        if use_clahe:
            gray = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)

        ocr_res = self.reader.readtext(
            gray, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ", detail=1, paragraph=False
        )
        if not ocr_res:
            return None

        # Group horizontally aligned OCR fragments by vertical center
        ocr_res.sort(key=lambda r: (r[0][0][1] + r[0][2][1]) / 2.0)
        rows: list[list] = []
        for item in ocr_res:
            cy = (item[0][0][1] + item[0][2][1]) / 2.0
            bh = max(12.0, abs(item[0][2][1] - item[0][0][1]))
            if not rows or abs(cy - (rows[-1][0][0][0][1] + rows[-1][0][0][2][1]) / 2.0) > bh * 0.6:
                rows.append([item])
            else:
                rows[-1].append(item)

        best_candidate = None
        best_score = -1.0
        inv = 1.0 / scale
        for row in rows:
            row.sort(key=lambda r: r[0][0][0])
            texts = [it[1] for it in row]
            confs = [float(it[2]) for it in row]
            raw_text = " ".join(texts).strip()
            if use_regex:
                plate_num, region = format_indonesian_plate(texts)
            else:
                plate_num, region = raw_text.upper(), "Regex Nonaktif"

            alnum_len = sum(ch.isalnum() for ch in plate_num)
            has_digit = any(ch.isdigit() for ch in plate_num)
            has_alpha = any(ch.isalpha() for ch in plate_num)
            if alnum_len < 5 or not (has_digit and has_alpha):
                continue

            xs = [pt[0] for it in row for pt in it[0]]
            ys = [pt[1] for it in row for pt in it[0]]
            rx1 = max(0, int(min(xs) * inv))
            ry1 = max(0, int(min(ys) * inv))
            rx2 = min(w, int(max(xs) * inv))
            ry2 = min(h, int(max(ys) * inv))
            bw, bh_box = max(1, rx2 - rx1), max(1, ry2 - ry1)
            pad_x, pad_y = max(4, int(bw * 0.08)), max(4, int(bh_box * 0.20))
            bx1, by1 = max(0, rx1 - pad_x), max(0, ry1 - pad_y)
            bx2, by2 = min(w, rx2 + pad_x), min(h, ry2 + pad_y)

            avg_conf = sum(confs) / len(confs)
            valid_reg_bonus = 2.0 if (region and not region.startswith("Kode ") and "Tidak" not in region) else 0.0
            score = valid_reg_bonus + avg_conf + min(alnum_len, 9) * 0.15
            if score > best_score:
                best_score = score
                crop = bgr[by1:by2, bx1:bx2]
                re_plate, re_raw, re_region, re_conf, re_proc_b64 = self._run_ocr_on_crop(
                    crop, use_clahe=use_clahe, use_regex=use_regex
                )
                use_re = sum(ch.isalnum() for ch in re_plate) >= 5
                final_plate = re_plate if use_re else plate_num
                final_raw = re_raw if (use_re and re_raw) else raw_text
                final_region = re_region if use_re else region
                final_conf = re_conf if use_re else round(avg_conf * 100, 1)
                proc_b64 = re_proc_b64 or self._encode_b64(preprocess_plate_for_ocr(crop, use_clahe=use_clahe), quality=90)
                best_candidate = {
                    "plateNumber": final_plate,
                    "rawOcrText": final_raw,
                    "region": final_region,
                    "plateColor": classify_plate_color(crop),
                    "detConfidence": round(avg_conf * 100, 1),
                    "ocrConfidence": final_conf,
                    "cropImage": self._encode_b64(crop, quality=90),
                    "preprocessedImage": proc_b64,
                    "claheApplied": use_clahe,
                    "regexApplied": use_regex,
                    "bbox": [bx1, by1, bx2, by2],
                }
        return best_candidate

    def detect_and_read(
        self,
        image_bytes: bytes,
        conf_thresh: float = 0.35,
        use_clahe: bool = True,
        use_regex: bool = True,
        live_mode: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        self.reload_model_if_available()

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"error": "Gambar tidak valid", "plates": []}

        # Cap huge smartphone uploads (e.g. 12MP/48MP) so inference stays fast and OCR stays crisp
        orig_h, orig_w = bgr.shape[:2]
        if max(orig_h, orig_w) > 1280:
            s_cap = 1280.0 / float(max(orig_h, orig_w))
            bgr = cv2.resize(
                bgr,
                (max(1, int(orig_w * s_cap)), max(1, int(orig_h * s_cap))),
                interpolation=cv2.INTER_AREA,
            )

        h, w = bgr.shape[:2]
        annotated = bgr.copy() if not live_mode else None
        plate_boxes = []

        yolo_imgsz = 480 if live_mode else 640
        results = self.model.predict(bgr, conf=conf_thresh, imgsz=yolo_imgsz, verbose=False)
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                det_conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if self.is_custom_plate_model:
                    plate_boxes.append((x1, y1, x2, y2, det_conf))
                elif cls_id in VEHICLE_CLASSES:
                    if annotated is not None:
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (240, 160, 30), 2)
                    veh_roi = bgr[y1:y2, x1:x2]
                    cands = find_plate_candidates_opencv(veh_roi)
                    for cx1, cy1, cx2, cy2 in cands:
                        plate_boxes.append((x1 + cx1, y1 + cy1, x1 + cx2, y1 + cy2, det_conf))

        # Fallback if no plate box found yet (e.g., close-up handheld webcam plate)
        used_fallback = False
        if not plate_boxes:
            used_fallback = True
            for cx1, cy1, cx2, cy2 in find_plate_candidates_opencv(bgr):
                plate_boxes.append((cx1, cy1, cx2, cy2, 0.5))

        max_cands = 2 if (live_mode and used_fallback) else 5
        detected_plates = []
        for idx, (x1, y1, x2, y2, det_conf) in enumerate(plate_boxes[:max_cands]):
            crop = bgr[y1:y2, x1:x2]
            plate_num, raw_text, region, ocr_conf, proc_b64 = self._run_ocr_on_crop(
                crop, use_clahe=use_clahe, use_regex=use_regex
            )
            plate_color = classify_plate_color(crop)

            # Reject empty/noise boxes from OpenCV fallback (e.g., shirt, basket, or standalone '09' date)
            alnum_len = sum(ch.isalnum() for ch in (plate_num or ""))
            has_valid_region = bool(region) and not region.startswith("Kode ") and "Tidak" not in region
            if used_fallback and (not raw_text.strip() or alnum_len < 4):
                continue
            if used_fallback and ocr_conf < (12.0 if has_valid_region and alnum_len >= 5 else 25.0):
                continue
            if used_fallback and not has_valid_region and ocr_conf < 70.0:
                continue
            if not plate_num and not self.is_custom_plate_model:
                continue

            if annotated is not None:
                label = plate_num if plate_num else f"Plat #{idx + 1}"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (22, 163, 74), 3)
                cv2.rectangle(annotated, (x1, max(0, y1 - 30)), (min(w, x1 + 230), y1), (22, 163, 74), -1)
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 6, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            detected_plates.append({
                "plateNumber": plate_num or "Tidak Terbaca",
                "rawOcrText": raw_text or "-",
                "region": region,
                "plateColor": plate_color,
                "detConfidence": round(det_conf * 100, 1),
                "ocrConfidence": ocr_conf,
                "cropImage": self._encode_b64(crop, quality=90),
                "preprocessedImage": proc_b64,
                "claheApplied": use_clahe,
                "regexApplied": use_regex,
                "bbox": [x1, y1, x2, y2],
            })

            # Stop early in OpenCV fallback once a full valid Indonesian plate (>=5 alnum) is locked cleanly
            if used_fallback and has_valid_region and alnum_len >= 5 and ocr_conf >= 55.0:
                break

        # Stage 3: Last-resort CRAFT full-frame text rescue on uploaded photos if YOLO & OpenCV failed or only got <5 chars
        best_alnum = max((sum(ch.isalnum() for ch in p["plateNumber"]) for p in detected_plates), default=0)
        if not live_mode and (not detected_plates or (used_fallback and best_alnum < 5)):
            rescue = self._craft_rescue_plate(bgr, use_clahe=use_clahe, use_regex=use_regex)
            if rescue is not None:
                detected_plates = [rescue]
                rx1, ry1, rx2, ry2 = rescue["bbox"]
                annotated = bgr.copy()
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (22, 163, 74), 3)
                cv2.rectangle(annotated, (rx1, max(0, ry1 - 30)), (min(w, rx1 + 230), ry1), (22, 163, 74), -1)
                cv2.putText(
                    annotated,
                    rescue["plateNumber"],
                    (rx1 + 6, max(20, ry1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        proc_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "modelLabel": self.model_label,
            "isCustomModel": self.is_custom_plate_model,
            "frameWidth": w,
            "frameHeight": h,
            "plates": detected_plates,
            "annotatedImage": self._encode_b64(annotated, quality=85) if annotated is not None else "",
            "procMs": proc_ms,
        }


anpr_engine = None


def get_engine() -> ANPREngine:
    global anpr_engine
    if anpr_engine is None:
        anpr_engine = ANPREngine()
    return anpr_engine


@app.get("/api/model-status")
def model_status():
    eng = get_engine()
    eng.reload_model_if_available()
    try:
        import torch
        device = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
    except Exception:
        device = "CPU"
    model_size_mb = round(CUSTOM_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if CUSTOM_MODEL_PATH.exists() else 0.0
    return {
        "status": "ok",
        "isCustomModel": eng.is_custom_plate_model,
        "modelLabel": eng.model_label,
        "modelName": "models/best.pt" if eng.is_custom_plate_model else "yolov8n.pt",
        "modelSizeMb": model_size_mb,
        "device": device,
        "imgSize": 640,
        "ocrReady": eng.reader is not None,
    }


@app.post("/api/detect")
async def detect_plate(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    use_clahe: bool = Form(True),
    use_regex: bool = Form(True),
    live_mode: bool = Form(False),
):
    data = await file.read()
    conf_clamped = max(0.25, min(0.90, float(conf)))
    eng = get_engine()
    res = eng.detect_and_read(
        data,
        conf_thresh=conf_clamped,
        use_clahe=use_clahe,
        use_regex=use_regex,
        live_mode=live_mode,
    )
    return JSONResponse(res)


@app.post("/api/detect-video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    use_clahe: bool = Form(True),
    use_regex: bool = Form(True),
):
    t0 = time.perf_counter()
    conf_clamped = max(0.25, min(0.90, float(conf)))
    eng = get_engine()
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    raw_bytes = await file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    unique_plates = {}
    sample_frames = []
    sampled_count = 0

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps)))
        if total_frames > 0 and total_frames // step > 12:
            step = max(step, total_frames // 12)

        frame_idx = 0
        while cap.isOpened() and sampled_count < 12:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                sampled_count += 1
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    res = eng.detect_and_read(
                        buf.tobytes(),
                        conf_thresh=conf_clamped,
                        use_clahe=use_clahe,
                        use_regex=use_regex,
                    )
                    plates = res.get("plates", [])
                    if plates and len(sample_frames) < 4:
                        sample_frames.append({
                            "timestampSec": round(frame_idx / fps, 1),
                            "annotatedImage": res["annotatedImage"],
                        })
                    for p in plates:
                        num = p["plateNumber"]
                        if num and num != "Tidak Terbaca":
                            prev = unique_plates.get(num)
                            if not prev or p["ocrConfidence"] > prev["ocrConfidence"]:
                                p_copy = dict(p)
                                p_copy["timestampSec"] = round(frame_idx / fps, 1)
                                unique_plates[num] = p_copy
            frame_idx += 1
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)

    proc_ms = round((time.perf_counter() - t0) * 1000, 1)
    return JSONResponse({
        "modelLabel": eng.model_label,
        "totalFramesSampled": sampled_count,
        "uniquePlates": list(unique_plates.values()),
        "sampleFrames": sample_frames,
        "procMs": proc_ms,
    })


@app.get("/api/samples")
def list_samples():
    labels = {
        "sample_real_1.jpg": "Foto Asli #1",
        "sample_real_2.jpg": "Foto Asli #2",
        "sample_lampung_putih.jpg": "Lampung (Putih)",
        "sample_jakarta_putih.jpg": "Jakarta (Putih)",
        "sample_lampung_hitam.jpg": "Pribadi (Hitam Klasik)",
        "sample_dinas_merah.jpg": "Dinas (Merah)",
        "sample_bandung_kuning.jpg": "Bandung (Kuning)",
        "sample_ev_biru.jpg": "Listrik EV (Strip Biru)",
    }
    items = []
    if SAMPLES_DIR.exists():
        files = [
            f for f in sorted(SAMPLES_DIR.iterdir())
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        # Show real photos first
        files.sort(key=lambda p: (0 if p.name.startswith("sample_real_") else 1, p.name))
        for f in files:
            items.append({
                "name": f.name,
                "label": labels.get(f.name, f.stem),
                "url": f"/samples/{f.name}",
            })
    return {"samples": items}


def _count_images(split_dir: Path) -> int:
    img_dir = split_dir / "images"
    if not img_dir.exists():
        return 0
    return sum(1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})


@app.get("/api/eval-info")
def eval_info():
    eng = get_engine()
    eng.reload_model_if_available()

    model_exists = CUSTOM_MODEL_PATH.exists()
    model_size_mb = round(CUSTOM_MODEL_PATH.stat().st_size / (1024 * 1024), 2) if model_exists else 0.0

    train_count = _count_images(DATASET_DIR / "train")
    valid_count = _count_images(DATASET_DIR / "valid")
    test_count = _count_images(DATASET_DIR / "test")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    charts = []
    for filename, title, desc in EVAL_CHART_META:
        exists = (EVAL_DIR / filename).exists()
        charts.append({
            "filename": filename,
            "title": title,
            "description": desc,
            "exists": exists,
            "url": f"/eval/{filename}" if exists else None,
        })

    return {
        "modelExists": model_exists,
        "modelName": "models/best.pt" if model_exists else "yolov8n.pt (Fallback)",
        "modelSizeMb": model_size_mb,
        "modelLabel": eng.model_label,
        "architecture": "YOLOv8n + EasyOCR",
        "classes": ["plate"],
        "dataset": {
            "name": "License-Plate-Indonesia (v2 YOLOv8)",
            "train": train_count,
            "valid": valid_count,
            "test": test_count,
            "total": train_count + valid_count + test_count,
        },
        "charts": charts,
    }


@app.post("/api/upload-eval-chart")
async def upload_eval_chart(chart_name: str = Form(...), file: UploadFile = File(...)):
    if chart_name not in ALLOWED_EVAL_CHARTS:
        return JSONResponse({"ok": False, "error": "Nama file grafik tidak valid"}, status_code=400)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    dest = EVAL_DIR / chart_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return {"ok": True, "url": f"/eval/{chart_name}"}


@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(BASE_DIR)), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
