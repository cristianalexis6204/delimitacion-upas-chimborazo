# -*- coding: utf-8 -*-
"""
Modulo NB3 High-Zoom 100% Cache-Only para v113.1.0_ensamble_evolutivo (Colab/Linux).
- Presupuesto Vertex AI = $0.00 USD (Kill-Switch SDK: cero imports de google.genai/vertexai).
- Lee exclusivamente los 16 tiles cacheados en nb3_roof_cache/ y verifica sha256.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyproj import Transformer


def resolve_tfm_root(start_path: Path = None) -> Path:
    cur = (start_path or Path.cwd()).resolve()
    for p in [cur] + list(cur.parents):
        if p.name == "09_TFM" and (p / "06_Codigo_y_Experimentos").is_dir():
            return p
    drive_direct = Path("/content/drive/MyDrive/CURSOS Y CAPACITACIÓN PERSONAL/MASTER-INTELIGENCIA ARTIFICIAL/Aula Master IA/02_Segundo_Cuatrimestre/09_TFM")
    if drive_direct.is_dir() and (drive_direct / "06_Codigo_y_Experimentos").is_dir():
        return drive_direct
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.is_dir():
        matches = [p for p in drive_root.rglob("09_TFM") if p.is_dir() and (p / "06_Codigo_y_Experimentos").is_dir()]
        if matches:
            return matches[0]
    raise RuntimeError("No se pudo resolver TFM_ROOT (09_TFM)")


def compute_gsd_m(extent: list, shape_hw: tuple) -> float:
    left_lon, right_lon, bot_lat, top_lat = extent
    h, w = shape_hw
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32717", always_xy=True)
    x0, y0 = tr.transform(left_lon, bot_lat)
    x1, y1 = tr.transform(right_lon, top_lat)
    return 0.5 * ((abs(x1 - x0) / w) + (abs(y1 - y0) / h))


def register_and_extract_roof_masks(orig_tile: np.ndarray, nb3_tile: np.ndarray, gsd_m: float):
    """Registro sub-pixel sobre fondo no pintado (phaseCorrelate) y extraccion de techos."""
    h, w = orig_tile.shape[:2]
    nb3_res = cv2.resize(nb3_tile, (w, h), interpolation=cv2.INTER_NEAREST)

    r, g, b = nb3_res[:, :, 0], nb3_res[:, :, 1], nb3_res[:, :, 2]
    painted = ((r > 180) & (g < 80) & ((b < 80) | (b > 170)))

    gray_orig = cv2.cvtColor(orig_tile, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_nb3 = cv2.cvtColor(nb3_res, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if np.any(painted):
        gray_nb3[painted] = gray_orig[painted]

    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(gray_orig * hann, gray_nb3 * hann)
    drift_px = float(np.hypot(dx, dy))
    drift_m = drift_px * gsd_m

    if drift_m <= 1.5 and (abs(dx) > 0.05 or abs(dy) > 0.05):
        m_aff = np.float32([[1, 0, -dx], [0, 1, -dy]])
        nb3_aligned = cv2.warpAffine(nb3_res, m_aff, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    else:
        nb3_aligned = nb3_res

    ra, ga, ba = nb3_aligned[:, :, 0], nb3_aligned[:, :, 1], nb3_aligned[:, :, 2]
    viv_mask = ((ra > 180) & (ga < 80) & (ba < 80)).astype(np.uint8)
    agro_mask = ((ra > 180) & (ga < 80) & (ba > 170)).astype(np.uint8)
    return viv_mask, agro_mask, round(drift_m, 3)


def load_nb3_highzoom_cached_all_quads(base_dir: Path, v106_vhr_dir: Path):
    roof_cache_dir = base_dir / "nb3_roof_cache"
    assert roof_cache_dir.is_dir(), f"Falta directorio {roof_cache_dir}"

    q_meta = {
        "CIRC-Q1": (-1.6035, -78.6940, v106_vhr_dir / "san_andres_vhr_pilot_z18.npz"),
        "CIRC-Q2": (-1.6110, -78.7020, v106_vhr_dir / "san_andres_vhr_CIRC-Q2_z18.npz"),
        "CIRC-Q3": (-1.6220, -78.7100, v106_vhr_dir / "san_andres_vhr_CIRC-Q3_z18.npz"),
        "CIRC-Q4": (-1.5950, -78.6850, v106_vhr_dir / "san_andres_vhr_CIRC-Q4_z18.npz"),
    }
    windows = [
        (0, 0, 0, 632, 0, 632),
        (0, 1, 0, 632, 568, 1200),
        (1, 0, 568, 1200, 0, 632),
        (1, 1, 568, 1200, 568, 1200),
    ]

    quad_masks = {}
    tile_logs = []
    manifest_hasher = hashlib.sha256()

    for qid, (lat, lon, npz_path) in q_meta.items():
        d_npz = np.load(npz_path)
        mosaic, extent = d_npz["vhr"], d_npz["extent"].tolist()
        mh, mw, _ = mosaic.shape
        crop_size = 1200
        left_lon, right_lon, bot_lat, top_lat = extent
        cx = (lon - left_lon) / (right_lon - left_lon) * (mw - 1)
        cy = (top_lat - lat) / (top_lat - bot_lat) * (mh - 1)
        sx = max(0, min(mw - crop_size, int(round(cx - crop_size / 2.0))))
        sy = max(0, min(mh - crop_size, int(round(cy - crop_size / 2.0))))
        crop_rgb = mosaic[sy:sy + crop_size, sx:sx + crop_size]
        gsd_m = compute_gsd_m(extent, (mh, mw))

        viv_full = np.zeros((crop_size, crop_size), dtype=np.uint8)
        agro_full = np.zeros((crop_size, crop_size), dtype=np.uint8)

        for r_i, c_i, y0, y1, x0, x1 in windows:
            tile_id = f"{qid}_r{r_i}_c{c_i}"
            cache_path = roof_cache_dir / f"{tile_id}.png"
            assert cache_path.is_file() and cache_path.stat().st_size > 1000, f"Tile cache faltante o vacio: {cache_path}"
            raw_bytes = cache_path.read_bytes()
            manifest_hasher.update(tile_id.encode("utf-8"))
            manifest_hasher.update(hashlib.sha256(raw_bytes).digest())

            nb3_tile = np.array(Image.open(cache_path).convert("RGB"))
            tile_rgb = crop_rgb[y0:y1, x0:x1]
            v_m, a_m, drift_m = register_and_extract_roof_masks(tile_rgb, nb3_tile, gsd_m)
            kept = drift_m <= 1.5
            if kept:
                viv_full[y0:y1, x0:x1] = np.maximum(viv_full[y0:y1, x0:x1], v_m)
                agro_full[y0:y1, x0:x1] = np.maximum(agro_full[y0:y1, x0:x1], a_m)
            tile_logs.append({
                "tile_id": tile_id,
                "drift_m": drift_m,
                "accepted": kept,
                "from_cache": True,
                "viv_px": int(v_m.sum()),
                "agro_px": int(a_m.sum()),
            })

        quad_masks[qid] = {"viv_mask_px": viv_full, "agro_mask_px": agro_full}

    assert len(tile_logs) == 16, f"Se esperaban 16 tiles NB3, encontrados {len(tile_logs)}"
    mean_drift = round(float(np.mean([t["drift_m"] for t in tile_logs])), 3)
    accepted_cnt = sum(1 for t in tile_logs if t["accepted"])
    rep = {
        "model_id": "gemini-nano-banana-3",
        "nb3_tiles_loaded": len(tile_logs),
        "accepted_tiles": accepted_cnt,
        "discarded_tiles": len(tile_logs) - accepted_cnt,
        "mean_drift_m": mean_drift,
        "nb3_api_calls_made": 0,
        "nb3_cost_usd": 0.0,
        "nb3_cache_manifest_sha256": manifest_hasher.hexdigest(),
        "tiles": tile_logs,
    }
    return quad_masks, rep
