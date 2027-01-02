import re
import cv2
import numpy as np

# Kamus Kode Wilayah Plat Nomor Indonesia
REGION_CODES = {
    "A": "Banten (Serang, Cilegon, Pandeglang, Lebak)",
    "AA": "Kedu (Magelang, Purworejo, Kebumen, Temanggung, Wonosobo)",
    "AB": "DI Yogyakarta",
    "AD": "Surakarta / Solo, Boyolali, Klaten, Sragen, Sukoharjo",
    "AE": "Madiun, Ngawi, Magetan, Ponorogo, Pacitan",
    "AG": "Kediri, Blitar, Tulungagung, Nganjuk, Trenggalek",
    "B": "DKI Jakarta, Bekasi, Depok, Tangerang",
    "BA": "Sumatera Barat",
    "BB": "Sumatera Utara (Tapanuli)",
    "BD": "Bengkulu",
    "BE": "Lampung",
    "BG": "Sumatera Selatan",
    "BH": "Jambi",
    "BK": "Sumatera Utara (Medan, Deli Serdang, Binjai, dll.)",
    "BL": "Aceh",
    "BM": "Riau",
    "BN": "Kepulauan Bangka Belitung",
    "BP": "Kepulauan Riau",
    "D": "Bandung, Cimahi, Bandung Barat",
    "DA": "Kalimantan Selatan",
    "DB": "Sulawesi Utara (Manado, Bitung, Minahasa)",
    "DC": "Sulawesi Barat",
    "DD": "Sulawesi Selatan (Makassar, Gowa, Maros, dll.)",
    "DE": "Maluku",
    "DG": "Maluku Utara",
    "DH": "NTT (Timor, Kupang)",
    "DK": "Bali",
    "DL": "Sulawesi Utara (Kepulauan)",
    "DM": "Gorontalo",
    "DN": "Sulawesi Tengah",
    "DP": "Sulawesi Selatan (Luwu, Parepare, Pinrang)",
    "DR": "NTB (Lombok, Mataram)",
    "DT": "Sulawesi Tenggara",
    "DW": "Sulawesi Selatan (Bone, Soppeng, Wajo)",
    "E": "Cirebon, Indramayu, Majalengka, Kuningan",
    "EA": "NTB (Sumbawa, Bima, Dompu)",
    "EB": "NTT (Flores, Sumba)",
    "ED": "NTT (Sumba)",
    "F": "Bogor, Sukabumi, Cianjur",
    "G": "Pekalongan, Tegal, Brebes, Pemalang, Batang",
    "H": "Semarang, Salatiga, Kendal, Demak",
    "K": "Pati, Kudus, Jepara, Rembang, Blora, Grobogan",
    "KB": "Kalimantan Barat",
    "KH": "Kalimantan Tengah",
    "KT": "Kalimantan Timur",
    "KU": "Kalimantan Utara",
    "L": "Surabaya",
    "M": "Madura (Bangkalan, Sampang, Pamekasan, Sumenep)",
    "N": "Malang, Batu, Pasuruan, Probolinggo, Lumajang",
    "P": "Besuki (Jember, Banyuwangi, Bondowoso, Situbondo)",
    "PA": "Papua",
    "PB": "Papua Barat",
    "R": "Banyumas (Purwokerto, Cilacap, Purbalingga, Banjarnegara)",
    "S": "Bojonegoro, Mojokerto, Tuban, Lamongan, Jombang",
    "T": "Purwakarta, Karawang, Subang",
    "W": "Sidoarjo, Gresik",
    "Z": "Priangan Timur (Garut, Tasikmalaya, Ciamis, Sumedang)",
}

TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}


def preprocess_plate_for_ocr(crop_bgr: np.ndarray, use_clahe: bool = True) -> np.ndarray:
    """Enhance cropped plate image for sharper EasyOCR recognition."""
    h, w = crop_bgr.shape[:2]
    scale = max(2.0, 320.0 / max(w, 1))
    resized = cv2.resize(crop_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    if not use_clahe:
        return gray
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.bilateralFilter(enhanced, 7, 50, 50)
    return denoised


def classify_plate_color(crop_bgr: np.ndarray) -> str:
    """Classify Indonesian plate type from dominant background color (HSV), including EV blue strip."""
    if crop_bgr.size == 0:
        return "Tidak Diketahui"
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Exclude very dark borders/text when checking bright colored backgrounds
    red_mask = ((h_ch <= 10) | (h_ch >= 165)) & (s_ch > 90) & (v_ch > 70)
    yellow_mask = (h_ch >= 16) & (h_ch <= 38) & (s_ch > 85) & (v_ch > 85)
    white_mask = (s_ch < 55) & (v_ch > 155)
    black_mask = v_ch < 75

    # Check bottom ~28% strip for Indonesian EV (Kendaraan Listrik) blue indicator bar
    h_img = crop_bgr.shape[0]
    strip_start = int(h_img * 0.72)
    strip_h = h_ch[strip_start:, :]
    strip_s = s_ch[strip_start:, :]
    strip_v = v_ch[strip_start:, :]
    blue_strip_mask = (strip_h >= 98) & (strip_h <= 130) & (strip_s > 90) & (strip_v > 70)
    is_ev = (np.sum(blue_strip_mask) / max(blue_strip_mask.size, 1)) > 0.18

    total = crop_bgr.shape[0] * crop_bgr.shape[1]
    if np.sum(red_mask) / total > 0.22:
        return "Merah Strip Biru (Dinas EV)" if is_ev else "Merah (Kendaraan Dinas)"
    if np.sum(yellow_mask) / total > 0.22:
        return "Kuning Strip Biru (Umum EV)" if is_ev else "Kuning (Angkutan Umum)"
    if np.sum(white_mask) / total > np.sum(black_mask) / total:
        return "Putih Strip Biru (EV / Listrik)" if is_ev else "Putih (Kendaraan Pribadi)"
    return "Hitam Strip Biru (EV / Listrik)" if is_ev else "Hitam (Kendaraan Pribadi)"


def format_indonesian_plate(raw_texts: list[str]) -> tuple[str, str]:
    """
    Parse EasyOCR fragments into Indonesian plate format:
    [1-2 letters] [1-4 digits] [0-3 letters], ignoring bottom expiration date (e.g. 08.27).
    """
    cleaned_tokens = [re.sub(r"[^A-Z0-9]", "", txt.upper()) for txt in raw_texts]
    cleaned_tokens = [t for t in cleaned_tokens if t]
    # Remove trailing 4-5 digit expiration stamp (e.g. 08.28 or 10·29 read as 10629) ONLY if a main plate number already exists
    if len(cleaned_tokens) >= 3 and cleaned_tokens[-1].isdigit() and len(cleaned_tokens[-1]) in (4, 5):
        has_other_digits = any(any(ch.isdigit() for ch in t) for t in cleaned_tokens[:-1])
        if has_other_digits:
            cleaned_tokens = cleaned_tokens[:-1]

    joined = "".join(cleaned_tokens)
    if not joined:
        return "", "Wilayah Tidak Terdeteksi"

    # 1. Exact standard Indonesian plate pattern first: [1-2 letters][1-4 digits][0-3 letters]
    m_exact = re.match(r"^([A-Z]{1,2})([0-9]{1,4})([A-Z]{0,3})$", joined)
    if m_exact:
        prefix, num, suffix = m_exact.group(1), m_exact.group(2), m_exact.group(3)
    else:
        # 2. Fuzzy match with OCR character correction
        m = re.match(r"^([A-Z]{1,2}|[A-Z0-9]{1,2}?)([0-9]{1,4}|[0-9A-Z]{1,4})([A-Z]{0,3}|[A-Z0-9]{0,3})$", joined)
        if m:
            prefix, num, suffix = m.group(1), m.group(2), m.group(3)
            prefix = "".join(TO_LETTER.get(c, c) for c in prefix)
            num = "".join(TO_DIGIT.get(c, c) for c in num)
            suffix = "".join(TO_LETTER.get(c, c) for c in suffix)
        else:
            m2 = re.search(r"([A-Z]{1,2})([0-9]{1,4})([A-Z]{0,3})", joined)
            if m2:
                prefix, num, suffix = m2.group(1), m2.group(2), m2.group(3)
            else:
                return joined, "Wilayah Tidak Terdeteksi"

    # Validate region lookup (prefer 2-letter match, fallback 1-letter)
    region = REGION_CODES.get(prefix)
    if not region and len(prefix) == 2 and prefix[0] in REGION_CODES:
        # Check if 2nd char actually belongs to number if 1-letter code is valid
        region = REGION_CODES.get(prefix, f"Kode {prefix}")
    if not region:
        region = f"Kode {prefix}"

    formatted = " ".join(part for part in [prefix, num, suffix] if part)
    return formatted, region


def find_plate_candidates_opencv(roi_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Fallback plate locator inside vehicle ROI using morphological edges & aspect ratio."""
    h, w = roi_bgr.shape[:2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(blur, 50, 170)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch <= 0 or cw <= 0:
            continue
        aspect = cw / float(ch)
        area_ratio = (cw * ch) / float(max(w * h, 1))
        if 1.8 <= aspect <= 5.5 and 0.004 <= area_ratio <= 0.18 and cw >= 45 and ch >= 14:
            boxes.append((x, y, x + cw, y + ch))

    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return boxes[:2]
