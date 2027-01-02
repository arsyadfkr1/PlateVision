"""
benchmark_ocr.py — Ablation Study Evaluasi Pipeline OCR PlateVision
Membandingkan 4 konfigurasi pada foto sampel berlabel:
  1. Raw Grayscale (Tanpa CLAHE, Tanpa Regex)
  2. Grayscale + Regex RI (Tanpa CLAHE)
  3. CLAHE + Bilateral (Tanpa Regex)
  4. Full Pipeline (CLAHE + Bilateral + Regex RI)

Output:
  - eval/ocr_benchmark_results.csv   (hasil detail per gambar)
  - eval/ocr_benchmark_summary.json  (ringkasan metrik untuk PPT & Jurnal)
"""

import csv
import json
import re
import time
from pathlib import Path

from server import ANPREngine

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"
EVAL_DIR = BASE_DIR / "eval"

# Ground truth plat nomor untuk foto di folder samples/
GROUND_TRUTH = {
    "sample_real_1.jpg": "A 1002 ZJ",
    "sample_real_2.jpg": "D 1041 AJH",
    "sample_dinas_merah.jpg": "B 1042 PQA",
    "sample_jakarta_putih.jpg": "B 2156 TQR",
    "sample_lampung_hitam.jpg": "BE 1234 AB",
    "sample_ev_biru.jpg": "B 1280 EVC",
}

CONFIGS = [
    ("raw_no_clahe_no_regex", "1. Grayscale (Raw)", False, False),
    ("gray_with_regex", "2. Grayscale + Regex RI", False, True),
    ("clahe_no_regex", "3. CLAHE + Bilateral (No Regex)", True, False),
    ("full_pipeline", "4. Full (CLAHE + Bilateral + Regex RI)", True, True),
]

TNKB_PATTERN = re.compile(r"^[A-Z]{1,2}\s+\d{1,4}(\s+[A-Z]{0,3})?$")


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    print("Memuat ANPREngine (YOLOv8 + EasyOCR)...")
    engine = ANPREngine()

    available = [(name, gt) for name, gt in GROUND_TRUTH.items() if (SAMPLES_DIR / name).exists()]
    if not available:
        print("Tidak ada gambar sampel yang cocok di folder samples/.")
        return

    # Warm-up 1x agar pengukuran latensi tidak bias inisialisasi awal
    warmup_bytes = (SAMPLES_DIR / available[0][0]).read_bytes()
    engine.detect_and_read(warmup_bytes, conf_thresh=0.35, use_clahe=True, use_regex=True)

    detail_rows = []
    summary = []

    for cfg_id, cfg_label, use_clahe, use_regex in CONFIGS:
        exact_hits = 0
        format_valid = 0
        total_edits = 0
        total_chars = 0
        total_ms = 0.0
        ocr_confs = []

        for filename, gt in available:
            img_bytes = (SAMPLES_DIR / filename).read_bytes()
            t0 = time.perf_counter()
            res = engine.detect_and_read(
                img_bytes, conf_thresh=0.35, use_clahe=use_clahe, use_regex=use_regex
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += elapsed_ms

            plates = res.get("plates", [])
            if plates:
                best = plates[0]
                pred = (best.get("plateNumber") or "").strip().upper()
                raw_txt = (best.get("rawOcrText") or "").strip().upper()
                plate_color = best.get("plateColor", "")
                ocr_conf = float(best.get("ocrConfidence") or 0.0)
            else:
                pred = ""
                raw_txt = ""
                plate_color = ""
                ocr_conf = 0.0

            gt_norm = normalize_plate(gt)
            pred_norm = normalize_plate(pred)
            edits = levenshtein(gt_norm, pred_norm)
            is_exact = pred_norm == gt_norm
            is_valid_fmt = bool(TNKB_PATTERN.match(pred))

            if is_exact:
                exact_hits += 1
            if is_valid_fmt:
                format_valid += 1
            total_edits += edits
            total_chars += len(gt_norm)
            ocr_confs.append(ocr_conf)

            detail_rows.append({
                "config_id": cfg_id,
                "config_label": cfg_label,
                "image": filename,
                "ground_truth": gt,
                "raw_ocr": raw_txt,
                "prediction": pred,
                "plate_color": plate_color,
                "exact_match": int(is_exact),
                "format_valid": int(is_valid_fmt),
                "edit_distance": edits,
                "cer_pct": round((edits / max(len(gt_norm), 1)) * 100.0, 2),
                "ocr_conf_pct": round(ocr_conf, 1),
                "latency_ms": round(elapsed_ms, 1),
            })

        n = len(available)
        row_sum = {
            "config_id": cfg_id,
            "config_label": cfg_label,
            "total_images": n,
            "exact_match_count": exact_hits,
            "exact_match_pct": round((exact_hits / n) * 100.0, 1),
            "format_valid_pct": round((format_valid / n) * 100.0, 1),
            "cer_pct": round((total_edits / max(total_chars, 1)) * 100.0, 2),
            "avg_ocr_conf_pct": round(sum(ocr_confs) / n, 1),
            "avg_latency_ms": round(total_ms / n, 1),
        }
        summary.append(row_sum)

    csv_path = EVAL_DIR / "ocr_benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    json_path = EVAL_DIR / "ocr_benchmark_summary.json"
    json_path.write_text(
        json.dumps({"samples_tested": len(available), "summary": summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== RINGKASAN ABLATION STUDY OCR PLATEVISION ===")
    print(f"Jumlah Sampel Uji: {len(available)} gambar\n")
    print("| Konfigurasi | Exact Match | Validitas TNKB | CER (%) | Avg OCR Conf | Avg Latensi |")
    print("|---|---:|---:|---:|---:|---:|")
    for s in summary:
        print(
            f"| {s['config_label']} | {s['exact_match_count']}/{s['total_images']} ({s['exact_match_pct']}%) "
            f"| {s['format_valid_pct']}% | {s['cer_pct']}% | {s['avg_ocr_conf_pct']}% | {s['avg_latency_ms']} ms |"
        )
    print(f"\nTersimpan ke:\n- {csv_path}\n- {json_path}")


if __name__ == "__main__":
    main()
