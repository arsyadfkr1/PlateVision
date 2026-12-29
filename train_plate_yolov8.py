"""
Script Training YOLOv8 untuk Dataset Plat Nomor Kendaraan Indonesia.
Jalankan di Google Colab (GPU T4) atau PC lokal setelah mengekstrak dataset ke folder dataset/.
Hasil training terbaik (best.pt) otomatis disalin ke models/best.pt.
"""
import shutil
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "dataset" / "data.yaml"
MODELS_DIR = BASE_DIR / "models"


def main():
    if not DATA_YAML.exists():
        print(f"File data.yaml tidak ditemukan di: {DATA_YAML}")
        print("Ekstrak file License-Plate-Indonesia.v2i.yolov8.zip ke folder dataset/ terlebih dahulu.")
        return

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=16,
        project=str(BASE_DIR / "runs"),
        name="indonesian_plate_yolov8",
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, MODELS_DIR / "best.pt")
        print(f"Selesai! Model best.pt berhasil disimpan ke: {MODELS_DIR / 'best.pt'}")


if __name__ == "__main__":
    main()
