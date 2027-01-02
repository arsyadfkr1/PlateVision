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
    """Enhance cropped plate image for sharper EasyOCR recognition across any input resolution."""
    h, w = crop_bgr.shape[:2]
    if w < 320:
        scale = min(3.0, 360.0 / max(w, 1))
        interp = cv2.INTER_CUBIC
    elif w > 560:
        scale = 560.0 / float(w)
        interp = cv2.INTER_AREA
    else:
        scale = 1.0
        interp = cv2.INTER_CUBIC

    if abs(scale - 1.0) > 1e-3:
        resized = cv2.resize(crop_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=interp)
    else:
        resized = crop_bgr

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
    cleaned_tokens = [re.sub(r"[^A-Z0-9]", "", w.upper()) for txt in raw_texts for w in txt.split()]
    cleaned_tokens = [t for t in cleaned_tokens if t]
    # Remove trailing 4-5 digit expiration stamp (e.g. 08.28 or 10·29 read as 10629)
    # OR trailing 2+2 digit pair (e.g. ['12', '22'] or ['08', '28']) if main plate digits already exist
    if (
        len(cleaned_tokens) >= 4
        and cleaned_tokens[-1].isdigit() and len(cleaned_tokens[-1]) == 2
        and cleaned_tokens[-2].isdigit() and len(cleaned_tokens[-2]) == 2
    ):
        has_other_digits = any(any(ch.isdigit() for ch in t) for t in cleaned_tokens[:-2])
        if has_other_digits:
            cleaned_tokens = cleaned_tokens[:-2]
    elif len(cleaned_tokens) >= 3 and cleaned_tokens[-1].isdigit() and len(cleaned_tokens[-1]) in (4, 5):
        has_other_digits = any(any(ch.isdigit() for ch in t) for t in cleaned_tokens[:-1])
        if has_other_digits:
            cleaned_tokens = cleaned_tokens[:-1]

    joined = "".join(cleaned_tokens)
    if not joined:
        return "", "Wilayah Tidak Terdeteksi"

    # 0. Token-aware correction when OCR splits into [prefix, digits, suffix...] (e.g. ['BE', '4085', '8Z'])
    if len(cleaned_tokens) == 3:
        p_cand = "".join(TO_LETTER.get(c, c) for c in cleaned_tokens[0])
        n_cand = "".join(TO_DIGIT.get(c, c) for c in cleaned_tokens[1])
        s_cand = "".join(TO_LETTER.get(c, c) for c in cleaned_tokens[2])
        if (
            1 <= len(p_cand) <= 2 and p_cand in REGION_CODES
            and 1 <= len(n_cand) <= 4 and n_cand.isdigit()
            and 1 <= len(s_cand) <= 3 and s_cand.isalpha()
        ):
            return f"{p_cand} {n_cand} {s_cand}", REGION_CODES[p_cand]

    # 1. Exact standard Indonesian plate pattern first: [1-2 letters][1-4 digits][0-3 letters]
    m_exact = re.match(r"^([A-Z]{1,2})([0-9]{1,4})([A-Z]{0,3})$", joined)
    if m_exact:
        prefix, num, suffix = m_exact.group(1), m_exact.group(2), m_exact.group(3)
    else:
        # Search all candidate TNKB substrings inside noisy/concatenated OCR output
        candidates = list(re.finditer(r"([A-Z]{1,2})([0-9]{1,4})([A-Z]{0,3})", joined))
        valid_region_cands = [c for c in candidates if c.group(1) in REGION_CODES]
        if valid_region_cands:
            best = max(
                valid_region_cands,
                key=lambda c: (len(c.group(3)) > 0, len(c.group(2)), len(c.group(1)) + len(c.group(3))),
            )
            prefix, num, suffix = best.group(1), best.group(2), best.group(3)
        else:
            # 2. Fuzzy match with OCR character correction
            m = re.match(r"^([A-Z]{1,2}|[A-Z0-9]{1,2}?)([0-9]{1,4}|[0-9A-Z]{1,4})([A-Z]{0,3}|[A-Z0-9]{0,3})$", joined)
            if m:
                prefix, num, suffix = m.group(1), m.group(2), m.group(3)
                prefix = "".join(TO_LETTER.get(c, c) for c in prefix)
                num = "".join(TO_DIGIT.get(c, c) for c in num)
                suffix = "".join(TO_LETTER.get(c, c) for c in suffix)
            elif candidates:
                best = max(candidates, key=lambda c: (len(c.group(3)), len(c.group(2))))
                prefix, num, suffix = best.group(1), best.group(2), best.group(3)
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


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / float(max(union, 1))


def find_plate_candidates_opencv(roi_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Resolution-invariant fallback plate locator supporting vehicle, close-up, and colored plates."""
    orig_h, orig_w = roi_bgr.shape[:2]
    max_dim = max(orig_h, orig_w)
    if max_dim > 640:
        work_scale = 640.0 / float(max_dim)
        work = cv2.resize(
            roi_bgr,
            (max(1, int(orig_w * work_scale)), max(1, int(orig_h * work_scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work_scale = 1.0
        work = roi_bgr

    h, w = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    sobelx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    edges = cv2.Canny(blur, 50, 170)
    adap = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)

    # Sobel-X + Otsu stroke clustering catches colored/red/motorcycle plates regardless of background hue
    sobel_ref = max(float(np.percentile(sobelx, 99.5)), 1.0)
    sobel_u8 = np.clip(sobelx * (255.0 / sobel_ref), 0, 255).astype(np.uint8)
    _, sobel_th = cv2.threshold(sobel_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Zero out outer 3px frame border so image edges never glue plates to background walls/floor
    sobel_th[:3, :] = 0
    sobel_th[-3:, :] = 0
    sobel_th[:, :3] = 0
    sobel_th[:, -3:] = 0
    kx = max(15, int(w * 0.08) | 1)
    ky = 3
    sobel_band = cv2.morphologyEx(
        sobel_th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)), iterations=2
    )
    sobel_band = cv2.morphologyEx(
        sobel_band, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
    )

    masks = [
        (sobel_band, 1.0),
        (cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=2), 1.0),
        (cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)), iterations=2), 1.0),
        (cv2.morphologyEx(adap, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5)), iterations=1), 1.05),
    ]

    scored: list[tuple[float, tuple[int, int, int, int]]] = []
    img_area = float(max(w * h, 1))
    inv_scale = 1.0 / work_scale
    for mask, weight in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 45 or ch < 14:
                continue
            aspect = cw / float(ch)
            area_ratio = (cw * ch) / img_area
            if 1.6 <= aspect <= 6.0 and 0.004 <= area_ratio <= 0.78:
                # Score by horizontal character stroke density + Indonesian TNKB aspect ratio (~2.4-3.6)
                text_energy = float(np.mean(sobelx[y : y + ch, x : x + cw]))
                aspect_score = max(0.25, 1.0 - abs(aspect - 3.1) / 3.5)
                size_bonus = 1.0 + min(area_ratio * 4.0, 1.5)
                score = text_energy * aspect_score * size_bonus * weight
                py = 3 if ch < 55 else 0
                box = (
                    max(0, int(x * inv_scale)),
                    max(0, int((y - py) * inv_scale)),
                    min(orig_w, int((x + cw) * inv_scale)),
                    min(orig_h, int((y + ch + py) * inv_scale)),
                )
                scored.append((score, box))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[int, int, int, int]] = []
    for _, box in scored:
        if any(_box_iou(box, kept) > 0.45 for kept in selected):
            continue
        selected.append(box)
        if len(selected) >= 5:
            break
    return selected
