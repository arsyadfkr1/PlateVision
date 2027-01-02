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

    def detect_and_read(
        self,
        image_bytes: bytes,
        conf_thresh: float = 0.35,
        use_clahe: bool = True,
        use_regex: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        self.reload_model_if_available()

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"error": "Gambar tidak valid", "plates": []}

        h, w = bgr.shape[:2]
        annotated = bgr.copy()
        plate_boxes = []

        results = self.model.predict(bgr, conf=conf_thresh, verbose=False)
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
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (240, 160, 30), 2)
                    veh_roi = bgr[y1:y2, x1:x2]
                    cands = find_plate_candidates_opencv(veh_roi)
                    for cx1, cy1, cx2, cy2 in cands:
                        plate_boxes.append((x1 + cx1, y1 + cy1, x1 + cx2, y1 + cy2, det_conf))

        # Fallback if no plate box found yet (e.g., close-up photo of plate)
        if not plate_boxes:
            for cx1, cy1, cx2, cy2 in find_plate_candidates_opencv(bgr):
                plate_boxes.append((cx1, cy1, cx2, cy2, 0.5))

        detected_plates = []
        for idx, (x1, y1, x2, y2, det_conf) in enumerate(plate_boxes[:5]):
            crop = bgr[y1:y2, x1:x2]
            plate_num, raw_text, region, ocr_conf, proc_b64 = self._run_ocr_on_crop(
                crop, use_clahe=use_clahe, use_regex=use_regex
            )
            plate_color = classify_plate_color(crop)

            if not plate_num and not self.is_custom_plate_model:
                continue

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

        proc_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "modelLabel": self.model_label,
            "isCustomModel": self.is_custom_plate_model,
            "plates": detected_plates,
            "annotatedImage": self._encode_b64(annotated, quality=85),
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
):
    data = await file.read()
    conf_clamped = max(0.25, min(0.90, float(conf)))
    eng = get_engine()
    res = eng.detect_and_read(data, conf_thresh=conf_clamped, use_clahe=use_clahe, use_regex=use_regex)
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
        "sample_jakarta_putih.jpg": "Jakarta (Putih)",
        "sample_lampung_hitam.jpg": "Lampung (Hitam)",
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
