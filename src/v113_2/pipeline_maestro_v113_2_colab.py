# -*- coding: utf-8 -*-
"""
Pipeline Maestro Blindado v113.1.0_ensamble_evolutivo (Google Colab GPU A100/L4/T4)
- Cero llamadas Vertex AI (Kill-Switch SDK + 16 tiles NB3 cacheados = $0.00 USD)
- Gate A Calpi (N=100, parche fijo 512x512, cero box/scale-leakage, 4 brazos simetricos)
- Gate B San Andres (8 capas LADM EPSG:32717, staging /tmp -> Drive, auditoria estricta sin make_valid encubridor)
- 16 Figuras Anexo C + Comparativas (sha256 != v105, UTF-8 estricto)
"""
import csv
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ==============================================================================
# 0. KILL-SWITCH VERTEX AI ($0.00 USD) Y RESOLUCION DETERMINISTA DE RUTAS
# ==============================================================================
for _mod in ("vertexai", "google.genai", "google.cloud.aiplatform"):
    sys.modules[_mod] = None
for _env_k in ("GOOGLE_APPLICATION_CREDENTIALS", "GEMINI_API_KEY", "VERTEX_API_KEY"):
    os.environ.pop(_env_k, None)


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


try:
    _THIS_FILE = Path(__file__).resolve()
except NameError:
    _THIS_FILE = Path.cwd() / "pipeline_maestro_v113_2_colab.py"

TFM_ROOT = resolve_tfm_root(_THIS_FILE)
BASE_DIR = TFM_ROOT / "06_Codigo_y_Experimentos" / "experimentos" / "v113.2.0_ensamble_natural"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

V105_DIR = TFM_ROOT / "06_Codigo_y_Experimentos" / "experimentos" / "v105.0.0"
V106_VHR_DIR = TFM_ROOT / "06_Codigo_y_Experimentos" / "experimentos" / "v106.0.0_muestra_completa_e2e" / "data_v106"
V111_CALPI_CACHE = TFM_ROOT / "06_Codigo_y_Experimentos" / "experimentos" / "v111.0.0_sam3_riguroso" / "data_v111" / "calpi_vhr_z18_cache.npz"
GT_CALPI = TFM_ROOT / "06_Codigo_y_Experimentos" / "historico" / "data_raiz" / "ground_truth" / "gt_calpi_parcels.geojson"
REPO_CARTO_DIR = TFM_ROOT / "delimitacion-upas-chimborazo" / "data" / "cartografia"
SAM_HQ_CKPT = TFM_ROOT / "delimitacion-upas-chimborazo" / "data" / "models" / "sam_hq_vit_b.pth"

import cv2
import geopandas as gpd
import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer
from scipy import ndimage
from shapely import coverage_simplify, make_valid
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, Point, box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from skimage.filters import meijering
import torch

if str(V105_DIR) not in sys.path:
    sys.path.insert(0, str(V105_DIR))
import colab_a100_san_andres_v105_master as v105
from arcnode_regularization_v113_2 import (
    count_total_vertices,
    make_valid_polys,
    regularize_multilayer_arcnode,
    regularize_single_polygon_arcnode,
    run_arcnode_selftest,
)
from nb3_highzoom_buildings_v113 import load_nb3_highzoom_cached_all_quads
from generar_laminas_v113_2 import generate_all_17_figures

from segment_anything_hq import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry as hq_registry
from huggingface_hub import HfApi
from transformers import Sam3Model, Sam3Processor, Sam3TrackerModel, Sam3TrackerProcessor


# ==============================================================================
# 1. VERIFICACION ESTRICTA DE RUNTIME COLAB GPU Y SONDA SAM 3.1 / SAM 3
# ==============================================================================
def assert_colab_gpu_runtime() -> dict:
    assert sys.platform.startswith("linux"), f"Runtime no Linux: {sys.platform}"
    assert bool(
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_BACKEND_VERSION")
        or "google.colab" in sys.modules
        or Path("/content").is_dir()
    ), "No se detecto entorno Google Colab"
    assert Path("/content/drive/MyDrive").is_dir(), "Google Drive no montado en /content/drive/MyDrive"
    assert torch.cuda.is_available(), "CUDA no disponible"

    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    assert vram_gb >= 14.0, f"VRAM insuficiente ({vram_gb} GB < 14.0 GB)"
    assert any(k in gpu_name for k in ("A100", "L4", "T4", "V100", "H100")), f"GPU no autorizada: {gpu_name}"

    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    use_bf16 = bool(torch.cuda.is_bf16_supported() and cc_major >= 8)
    dtype_str = "torch.bfloat16" if use_bf16 else "torch.float16"

    uuid_out = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    return {
        "platform": sys.platform,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "gpu_uuid": uuid_out,
        "compute_capability": f"{cc_major}.{cc_minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "torch_dtype_used": dtype_str,
        "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG", "unknown"),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def preflight_dependencies() -> tuple[int, str]:
    sh_ver = tuple(int(x) for x in shapely.__version__.split(".")[:2])
    assert sh_ver >= (2, 1), f"Shapely >= 2.1.0 requerido, encontrado {shapely.__version__}"
    assert hasattr(shapely, "coverage_simplify"), "Falta shapely.coverage_simplify (GEOS >= 3.12)"
    gp_ver = tuple(int(x) for x in gpd.__version__.split(".")[:2])
    assert gp_ver >= (1, 0), f"GeoPandas >= 1.0 requerido, encontrado {gpd.__version__}"

    assert SAM_HQ_CKPT.name == "sam_hq_vit_b.pth" and SAM_HQ_CKPT.is_file(), f"Falta {SAM_HQ_CKPT}"
    sz = SAM_HQ_CKPT.stat().st_size
    assert sz > 378_000_000, f"Checkpoint sospechoso ({sz} bytes)"
    sha = hashlib.sha256(SAM_HQ_CKPT.read_bytes()).hexdigest()
    return sz, sha


def probe_and_load_sam3(device: str, torch_dtype: torch.dtype):
    hf_tok = os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_tok)
    info_31 = api.model_info("facebook/sam3.1")
    sam31_sha = getattr(info_31, "sha", "unknown")
    sam31_files = [s.rfilename for s in getattr(info_31, "siblings", [])[:8]]
    probe_exc = None
    loaded_id = "facebook/sam3.1"

    try:
        pcs_proc = Sam3Processor.from_pretrained("facebook/sam3.1", token=hf_tok)
        pcs_model = Sam3Model.from_pretrained("facebook/sam3.1", token=hf_tok, torch_dtype=torch_dtype).to(device).eval()
        trk_proc = Sam3TrackerProcessor.from_pretrained("facebook/sam3.1", token=hf_tok)
        trk_model = Sam3TrackerModel.from_pretrained("facebook/sam3.1", token=hf_tok, torch_dtype=torch_dtype).to(device).eval()
    except Exception as exc:
        probe_exc = f"{type(exc).__name__}: {exc}"
        loaded_id = "facebook/sam3"
        pcs_proc = Sam3Processor.from_pretrained("facebook/sam3", token=hf_tok)
        pcs_model = Sam3Model.from_pretrained("facebook/sam3", token=hf_tok, torch_dtype=torch_dtype).to(device).eval()
        trk_proc = Sam3TrackerProcessor.from_pretrained("facebook/sam3", token=hf_tok)
        trk_model = Sam3TrackerModel.from_pretrained("facebook/sam3", token=hf_tok, torch_dtype=torch_dtype).to(device).eval()

    info_loaded = api.model_info(loaded_id)
    probe_meta = {
        "sam3_1_hub_commit_sha": sam31_sha,
        "sam3_1_files_sample": sam31_files,
        "sam3_1_probe_exception": probe_exc,
        "sam3_loaded": loaded_id,
        "sam3_loaded_commit_sha": getattr(info_loaded, "sha", "unknown"),
    }
    return pcs_proc, pcs_model, trk_proc, trk_model, probe_meta


# ==============================================================================
# UTILIDADES GEOMETRICAS Y MORFOLOGICAS
# ==============================================================================
def keep_seed_connected_component(mask_bin: np.ndarray, sx: int, sy: int) -> np.ndarray:
    m = (mask_bin > 0).astype(np.uint8)
    if m.sum() == 0:
        return m
    h, w = m.shape
    sx = int(np.clip(sx, 0, w - 1))
    sy = int(np.clip(sy, 0, h - 1))
    n_lbl, lbl_map = cv2.connectedComponents(m, connectivity=8)
    if n_lbl <= 1:
        return m
    tid = int(lbl_map[sy, sx])
    if tid == 0:
        ys, xs = np.where(m > 0)
        dists = (xs - sx) ** 2 + (ys - sy) ** 2
        idx_min = int(np.argmin(dists))
        tid = int(lbl_map[ys[idx_min], xs[idx_min]])
    return (lbl_map == tid).astype(np.uint8)


def compute_bidirectional_meijering(rgb: np.ndarray, hedgerow_mask_px: np.ndarray = None) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0].astype(np.uint8)).astype(np.float32) / 255.0
    m_dark = meijering(l_clahe, sigmas=(1.5, 3.0, 4.5), black_ridges=True)
    m_bright = meijering(l_clahe, sigmas=(1.5, 3.0, 4.5), black_ridges=False)
    ridge = np.maximum(m_dark, m_bright)
    p99 = float(np.percentile(ridge, 99.0)) if np.any(ridge > 0) else 1.0
    be = np.clip(ridge / max(p99, 1e-6), 0.0, 1.0)
    if hedgerow_mask_px is not None and np.any(hedgerow_mask_px > 0):
        be = np.maximum(be, (hedgerow_mask_px > 0).astype(np.float32) * 0.85)
    return be.astype(np.float32)


def compute_quarry_mask(rgb: np.ndarray, gsd_m: float) -> np.ndarray:
    rf, gf, bf = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    denom = np.maximum(rf + gf + bf, 1.0)
    exg = (2.0 * gf - rf - bf) / denom
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0] * (100.0 / 255.0)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean_g = cv2.boxFilter(gray, -1, (9, 9))
    var_local = np.maximum(cv2.boxFilter(gray * gray, -1, (9, 9)) - mean_g * mean_g, 0.0)

    cand = ((exg < 0.02) & (l_ch > 180.0 * (100.0 / 255.0)) & (sat < 0.14) & (var_local > 55.0)).astype(np.uint8)
    n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    min_px = int(900.0 / max(gsd_m * gsd_m, 0.01))
    out = np.zeros_like(cand)
    for k in range(1, n_lbl):
        if stats[k, cv2.CC_STAT_AREA] >= min_px:
            out[lbl_map == k] = 1
    if np.any(out):
        out = cv2.dilate(out, np.ones((15, 15), np.uint8))
    return out


def mask_to_utm_polygons_ccomp(mask_bin: np.ndarray, extent_bbox: tuple, tr_to_utm: Transformer) -> list[Polygon]:
    left_lon, right_lon, top_lat, bot_lat = extent_bbox
    h, w = mask_bin.shape
    cnts, hier = cv2.findContours((mask_bin > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts or hier is None:
        return []
    hier = hier[0]

    def px_to_utm_ring(cnt):
        pts = []
        for pt in cnt[:, 0, :]:
            lon = left_lon + (float(pt[0]) / max(w - 1, 1)) * (right_lon - left_lon)
            lat = top_lat - (float(pt[1]) / max(h - 1, 1)) * (top_lat - bot_lat)
            pts.append(tr_to_utm.transform(lon, lat))
        if len(pts) >= 3 and pts[0] != pts[-1]:
            pts.append(pts[0])
        return pts

    out = []
    for idx, cnt in enumerate(cnts):
        if hier[idx][3] != -1 or len(cnt) < 3:
            continue
        ext = px_to_utm_ring(cnt)
        if len(ext) < 4:
            continue
        holes = []
        c_idx = hier[idx][2]
        while c_idx != -1:
            if len(cnts[c_idx]) >= 3:
                h_ring = px_to_utm_ring(cnts[c_idx])
                if len(h_ring) >= 4:
                    holes.append(h_ring)
            c_idx = hier[c_idx][0]
        p = make_valid(Polygon(ext, holes))
        out.extend(make_valid_polys(p, min_area=10.0))
    return out


def rasterize_utm_geoms(geoms: list, extent_bbox: tuple, shape_hw: tuple, tr_to_utm: Transformer) -> np.ndarray:
    h, w = shape_hw
    out = np.zeros((h, w), dtype=np.uint8)
    if not geoms:
        return out
    left_lon, right_lon, top_lat, bot_lat = extent_bbox
    tr_to_wgs = Transformer.from_crs("EPSG:32717", "EPSG:4326", always_xy=True)

    def ring_to_px(coords):
        arr = []
        for x, y in coords:
            lon, lat = tr_to_wgs.transform(x, y)
            px = int(round((lon - left_lon) / (right_lon - left_lon) * (w - 1)))
            py = int(round((top_lat - lat) / (top_lat - bot_lat) * (h - 1)))
            arr.append([px, py])
        return np.array(arr, dtype=np.int32)

    for g in geoms:
        for pg in make_valid_polys(g, min_area=1.0):
            cv2.fillPoly(out, [ring_to_px(pg.exterior.coords)], 1)
            for hole in pg.interiors:
                cv2.fillPoly(out, [ring_to_px(hole.coords)], 0)
    return out


def eval_metrics_np(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, float, float]:
    p, g = (pred > 0), (gt > 0)
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    ps, gs = float(p.sum()), float(g.sum())
    iou = (inter / union * 100.0) if union > 0 else 0.0
    dice = (2.0 * inter / (ps + gs) * 100.0) if (ps + gs) > 0 else 0.0
    prec = (inter / ps * 100.0) if ps > 0 else 0.0
    rec = (inter / gs * 100.0) if gs > 0 else 0.0

    k3 = np.ones((3, 3), np.uint8)
    pb = cv2.morphologyEx(p.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    gb = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    pb_d = cv2.dilate(pb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gb_d = cv2.dilate(gb.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    bp = float(np.logical_and(pb, gb_d).sum()) / max(1, int(pb.sum()))
    br = float(np.logical_and(gb, pb_d).sum()) / max(1, int(gb.sum()))
    bf1 = (2.0 * bp * br / (bp + br) * 100.0) if (bp + br) > 0 else 0.0
    return iou, dice, bf1, prec, rec


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# ==============================================================================
# 2.1 GATE A: CALPI (N=100, PARCHE FIJO 512x512, 4 BRAZOS SIMETRICOS)
# ==============================================================================
def run_calpi_gate_a(
    sam_hq_pred: SamPredictor,
    sam3_trk_proc: Sam3TrackerProcessor,
    sam3_trk: Sam3TrackerModel,
    device: str,
    torch_dtype: torch.dtype,
) -> dict:
    print("\n[GATE A — CALPI N=100] Parche fijo 512x512 | Cero box/scale-leakage...")
    d_cal = np.load(V111_CALPI_CACHE)
    calpi_vhr, ext = d_cal["vhr"], d_cal["extent"].tolist()
    left_lon, right_lon, bot_lat, top_lat = ext
    mh, mw, _ = calpi_vhr.shape

    gt_gdf = gpd.read_file(GT_CALPI).to_crs("EPSG:4326")
    tr_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32717", always_xy=True)
    tr_to_wgs = Transformer.from_crs("EPSG:32717", "EPSG:4326", always_xy=True)
    gt_gdf_utm = gt_gdf.to_crs("EPSG:32717")

    patch_sz = 512
    half_sz = patch_sz // 2
    max_area_px = 0.35 * patch_sz * patch_sz
    k3 = np.ones((3, 3), np.uint8)

    raw_records = []
    t_hq_total, t_s3_total = 0.0, 0.0

    for idx, row in gt_gdf.iterrows():
        rp = row.geometry.representative_point()
        ix = int(round((rp.x - left_lon) / (right_lon - left_lon) * (mw - 1)))
        iy = int(round((top_lat - rp.y) / (top_lat - bot_lat) * (mh - 1)))

        x0, x1 = ix - half_sz, ix + half_sz
        y0, y1 = iy - half_sz, iy + half_sz
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - mw)
        pad_b = max(0, y1 - mh)
        crop_raw = calpi_vhr[max(0, y0):min(mh, y1), max(0, x0):min(mw, x1)]
        if pad_l or pad_t or pad_r or pad_b:
            patch_rgb = np.pad(crop_raw, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="reflect")
        else:
            patch_rgb = crop_raw
        assert patch_rgb.shape[:2] == (patch_sz, patch_sz)

        # Coordenadas reales del parche para rasterizar GT (solo metrica, NUNCA como input)
        p_left = left_lon + (x0 / max(mw - 1, 1)) * (right_lon - left_lon)
        p_right = left_lon + ((x1 - 1) / max(mw - 1, 1)) * (right_lon - left_lon)
        p_top = top_lat - (y0 / max(mh - 1, 1)) * (top_lat - bot_lat)
        p_bot = top_lat - ((y1 - 1) / max(mh - 1, 1)) * (top_lat - bot_lat)
        gt_mask = rasterize_utm_geoms([gt_gdf_utm.geometry.iloc[idx]], (p_left, p_right, p_top, p_bot), (patch_sz, patch_sz), tr_to_utm)
        be_patch = compute_bidirectional_meijering(patch_rgb)

        # Brazo 1: SAM-HQ puntual 1x
        t0 = time.time()
        sam_hq_pred.set_image(patch_rgb)
        m_hq_all, s_hq_all, _ = sam_hq_pred.predict(
            point_coords=np.array([[half_sz, half_sz]]), point_labels=np.array([1]), multimask_output=True
        )
        t_hq_total += time.time() - t0
        best_hq_i = int(np.argmax(s_hq_all))
        q_hq = float(s_hq_all[best_hq_i])
        m_hq = keep_seed_connected_component(m_hq_all[best_hq_i], half_sz, half_sz)
        ring_hq = cv2.morphologyEx(m_hq, cv2.MORPH_GRADIENT, k3) > 0
        ra_hq = float(be_patch[ring_hq].mean()) if np.any(ring_hq) else 0.0

        # Brazo 2: SAM 3 Tracker puntual 1x
        t1 = time.time()
        p_in = sam3_trk_proc(
            images=Image.fromarray(patch_rgb),
            input_points=[[[[half_sz, half_sz]]]],
            input_labels=[[[1]]],
            return_tensors="pt",
        )
        with torch.inference_mode():
            p_in_dev = {k: (v.to(device=device, dtype=torch_dtype) if k == "pixel_values" else v.to(device=device)) for k, v in p_in.items()}
            o_s3 = sam3_trk(**p_in_dev, multimask_output=True)
        t_s3_total += time.time() - t1
        ms3 = sam3_trk_proc.post_process_masks(o_s3.pred_masks.cpu(), p_in["original_sizes"])[0][0]
        s_s3_all = o_s3.iou_scores.cpu().float().numpy()[0, 0]
        best_s3_i = int(np.argmax(s_s3_all))
        q_s3 = float(s_s3_all[best_s3_i])
        m_s3 = keep_seed_connected_component((ms3[best_s3_i].float().numpy() > 0).astype(np.uint8), half_sz, half_sz)
        ring_s3 = cv2.morphologyEx(m_s3, cv2.MORPH_GRADIENT, k3) > 0
        ra_s3 = float(be_patch[ring_s3].mean()) if np.any(ring_s3) else 0.0

        raw_records.append({
            "idx": int(idx),
            "bbox": (p_left, p_right, p_top, p_bot),
            "gt_mask": gt_mask,
            "be_patch": be_patch,
            "m_hq": m_hq, "q_hq": q_hq, "ra_hq": ra_hq,
            "m_s3": m_s3, "q_s3": q_s3, "ra_s3": ra_s3,
        })

    # Normalizacion intra-modelo sin GT (mediana y MAD sobre las 100 muestras)
    q_hq_arr = np.array([r["q_hq"] for r in raw_records], dtype=np.float64)
    q_s3_arr = np.array([r["q_s3"] for r in raw_records], dtype=np.float64)
    med_hq, mad_hq = float(np.median(q_hq_arr)), float(np.median(np.abs(q_hq_arr - np.median(q_hq_arr)))) + 1e-6
    med_s3, mad_s3 = float(np.median(q_s3_arr)), float(np.median(np.abs(q_s3_arr - np.median(q_s3_arr)))) + 1e-6

    arms = ("M7_Cal_point", "M8_SAM3_point", "v113_2_samhq_arcnode", "M11_v113_2_ensamble")
    arm_stats = {a: {"iou": [], "dice": [], "bf1": [], "prec": [], "rec": [], "verts": []} for a in arms}
    csv_rows = []
    t_arc_total, t_m11_total = 0.0, 0.0
    winner_counts = {"samhq": 0, "sam3": 0, "consensus": 0}

    for r in raw_records:
        idx = r["idx"]
        bbox = r["bbox"]
        gt_mask = r["gt_mask"]
        be_patch = r["be_patch"]
        m_hq, m_s3 = r["m_hq"], r["m_s3"]

        # M7_Cal_point
        cnts_hq, _ = cv2.findContours(m_hq, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        v_hq = int(sum(len(c) for c in cnts_hq))
        met_hq = eval_metrics_np(m_hq, gt_mask)
        for k, v in zip(("iou", "dice", "bf1", "prec", "rec"), met_hq):
            arm_stats["M7_Cal_point"][k].append(v)
        arm_stats["M7_Cal_point"]["verts"].append(v_hq)
        csv_rows.append([idx, "M7_Cal_point", round(met_hq[0], 3), round(met_hq[1], 3), round(met_hq[2], 3), round(met_hq[3], 3), round(met_hq[4], 3), v_hq, "samhq"])

        # M8_SAM3_point
        cnts_s3, _ = cv2.findContours(m_s3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        v_s3 = int(sum(len(c) for c in cnts_s3))
        met_s3 = eval_metrics_np(m_s3, gt_mask)
        for k, v in zip(("iou", "dice", "bf1", "prec", "rec"), met_s3):
            arm_stats["M8_SAM3_point"][k].append(v)
        arm_stats["M8_SAM3_point"]["verts"].append(v_s3)
        csv_rows.append([idx, "M8_SAM3_point", round(met_s3[0], 3), round(met_s3[1], 3), round(met_s3[2], 3), round(met_s3[3], 3), round(met_s3[4], 3), v_s3, "sam3"])

        # v113_2_samhq_arcnode (Parche 4: simplify 0.50 + make_valid_polys + mode="upa_natural")
        t2 = time.time()
        polys_arc = mask_to_utm_polygons_ccomp(m_hq, bbox, tr_to_utm)
        arc_mask = np.zeros_like(m_hq)
        v_arc = 0
        if polys_arc:
            p_main = max(polys_arc, key=lambda p: p.area)
            simp_cands = make_valid_polys(p_main.simplify(0.80, preserve_topology=True), min_area=4.0)
            p_simp = max(simp_cands, key=lambda g: g.area) if simp_cands else p_main
            p_reg = regularize_single_polygon_arcnode(p_simp, mode="upa_natural")
            v_arc = count_total_vertices(p_reg)
            arc_mask = keep_seed_connected_component(rasterize_utm_geoms([p_reg], bbox, (patch_sz, patch_sz), tr_to_utm), half_sz, half_sz)
        t_arc_total += time.time() - t2
        met_arc = eval_metrics_np(arc_mask, gt_mask)
        for k, v in zip(("iou", "dice", "bf1", "prec", "rec"), met_arc):
            arm_stats["v113_2_samhq_arcnode"][k].append(v)
        arm_stats["v113_2_samhq_arcnode"]["verts"].append(v_arc)
        csv_rows.append([idx, "v113_2_samhq_arcnode", round(met_arc[0], 3), round(met_arc[1], 3), round(met_arc[2], 3), round(met_arc[3], 3), round(met_arc[4], 3), v_arc, "samhq"])

        # M11_v113_2_ensamble: fusion calibrada MAD + consenso geodesico + Arc-Node natural
        t3 = time.time()
        qn_hq = norm_cdf((r["q_hq"] - med_hq) / mad_hq)
        qn_s3 = norm_cdf((r["q_s3"] - med_s3) / mad_s3)
        pen_hq = 0.25 if m_hq.sum() >= max_area_px else 0.0
        pen_s3 = 0.25 if m_s3.sum() >= max_area_px else 0.0
        cs_hq = 0.50 * qn_hq + 0.50 * r["ra_hq"] - pen_hq
        cs_s3 = 0.50 * qn_s3 + 0.50 * r["ra_s3"] - pen_s3

        inter = float(np.logical_and(m_hq > 0, m_s3 > 0).sum())
        union = float(np.logical_or(m_hq > 0, m_s3 > 0).sum())
        iou_cross = (inter / union) if union > 0 else 0.0

        chosen_src = "samhq" if cs_hq >= cs_s3 else "sam3"
        m11_raw = m_hq if chosen_src == "samhq" else m_s3

        if iou_cross >= 0.72:
            barrera = (be_patch >= 0.65)
            seed_m = (m_hq > 0) & (m_s3 > 0)
            dom_m = ((m_hq > 0) | (m_s3 > 0)) & (~barrera)
            comb = (seed_m | dom_m).astype(np.uint8)
            n_c, lbl_c = cv2.connectedComponents(comb, connectivity=8)
            m_cons = np.zeros_like(comb)
            for ci in range(1, n_c):
                comp = (lbl_c == ci)
                if np.any(comp & seed_m):
                    m_cons[comp] = 1
            m_cons = keep_seed_connected_component(m_cons, half_sz, half_sz)
            if m_cons.sum() > 0 and m_cons.sum() < max_area_px:
                ring_c = cv2.morphologyEx(m_cons, cv2.MORPH_GRADIENT, k3) > 0
                ra_cons = float(be_patch[ring_c].mean()) if np.any(ring_c) else 0.0
                if ra_cons >= max(r["ra_hq"], r["ra_s3"]):
                    m11_raw = m_cons
                    chosen_src = "consensus"

        winner_counts[chosen_src] += 1
        polys_m11 = mask_to_utm_polygons_ccomp(m11_raw, bbox, tr_to_utm)
        m11_mask = np.zeros_like(m11_raw)
        v_m11 = 0
        if polys_m11:
            p_main = max(polys_m11, key=lambda p: p.area)
            simp_cands = make_valid_polys(p_main.simplify(0.80, preserve_topology=True), min_area=4.0)
            p_simp = max(simp_cands, key=lambda g: g.area) if simp_cands else p_main
            p_reg = regularize_single_polygon_arcnode(p_simp, mode="upa_natural")
            v_m11 = count_total_vertices(p_reg)
            m11_mask = keep_seed_connected_component(rasterize_utm_geoms([p_reg], bbox, (patch_sz, patch_sz), tr_to_utm), half_sz, half_sz)
        t_m11_total += time.time() - t3

        met_m11 = eval_metrics_np(m11_mask, gt_mask)
        for k, v in zip(("iou", "dice", "bf1", "prec", "rec"), met_m11):
            arm_stats["M11_v113_2_ensamble"][k].append(v)
        arm_stats["M11_v113_2_ensamble"]["verts"].append(v_m11)
        csv_rows.append([idx, "M11_v113_2_ensamble", round(met_m11[0], 3), round(met_m11[1], 3), round(met_m11[2], 3), round(met_m11[3], 3), round(met_m11[4], 3), v_m11, chosen_src])

    csv_path = BASE_DIR / "calpi_100_por_parcela_v113_2.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["parcel_id", "arm", "iou", "dice", "bf1", "prec", "rec", "n_vertices", "winner_source"])
        w.writerows(csv_rows)
    assert len(csv_rows) == 400, f"CSV filas != 400: {len(csv_rows)}"
    zeros_count = sum(1 for row_c in csv_rows if row_c[7] == 0 or row_c[2] == 0.0)
    assert zeros_count == 0, f"Predios colapsados en Calpi Gate A: zeros_count={zeros_count}"

    times = {
        "M7_Cal_point": t_hq_total,
        "M8_SAM3_point": t_s3_total,
        "v113_2_samhq_arcnode": t_hq_total + t_arc_total,
        "M11_v113_2_ensamble": t_hq_total + t_s3_total + t_m11_total,
    }
    summary = {}
    for a in arms:
        st = arm_stats[a]
        summary[a] = {
            "mIoU": round(float(np.mean(st["iou"])), 2),
            "Dice": round(float(np.mean(st["dice"])), 2),
            "BF1": round(float(np.mean(st["bf1"])), 2),
            "Precision": round(float(np.mean(st["prec"])), 2),
            "Recall": round(float(np.mean(st["rec"])), 2),
            "vertices_promedio": round(float(np.mean(st["verts"])), 2),
            "FPS": round(len(gt_gdf) / max(times[a], 1e-4), 2),
        }
        print(f"  [{a}] mIoU={summary[a]['mIoU']}% | Dice={summary[a]['Dice']}% | BF1={summary[a]['BF1']}% | verts={summary[a]['vertices_promedio']} | FPS={summary[a]['FPS']}")

    used_sam3_pct = round(100.0 * (winner_counts["sam3"] + winner_counts["consensus"]) / len(gt_gdf), 2)
    summary["zeros_count"] = zeros_count
    summary["winner_counts"] = winner_counts
    summary["used_sam3_pct"] = used_sam3_pct
    assert summary["M11_v113_2_ensamble"]["mIoU"] >= 69.5, f"M11 mIoU < 69.5: {summary['M11_v113_2_ensamble']['mIoU']}"
    assert 12.0 <= summary["M11_v113_2_ensamble"]["vertices_promedio"] <= 30.0, f"M11 verts fuera de [12, 30]: {summary['M11_v113_2_ensamble']['vertices_promedio']}"
    assert used_sam3_pct >= 30.0, f"used_sam3_pct < 30.0: {used_sam3_pct}"
    print(f"  [M11 Winner Sources] {winner_counts} | used_sam3_pct={used_sam3_pct}% | zeros={zeros_count}")
    return summary


# ==============================================================================
# 2.2 GATE B: CAPA 01/02 INVARIANTE + CAPA 03 CORREGIDA + AUDITORIA DISCO
# ==============================================================================
def validate_candidate_masks_invariant(
    masks_bin: list,
    scores: list,
    source_tag: str,
    is_agro: bool,
    rgb: np.ndarray,
    quarry_mask: np.ndarray,
    bbox: tuple,
    tr_to_utm: Transformer,
    scene_circle: Polygon,
    existing_polys: list,
    gsd_m: float,
) -> tuple[list[Polygon], int]:
    h, w, _ = rgb.shape
    rf, gf, bf = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    exg = (2.0 * gf - rf - bf) / np.maximum(rf + gf + bf, 1.0)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0] * (100.0 / 255.0)
    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    mean_g = cv2.boxFilter(gray, -1, (9, 9))
    var_local = np.maximum(cv2.boxFilter(gray * gray, -1, (9, 9)) - mean_g * mean_g, 0.0)

    existing_union = make_valid(unary_union(existing_polys)) if existing_polys else Polygon()
    existing_px = rasterize_utm_geoms(existing_polys, bbox, (h, w), tr_to_utm) > 0 if existing_polys else np.zeros((h, w), dtype=bool)
    accepted = []
    rejected = 0

    k3 = np.ones((3, 3), np.uint8)
    k9 = np.ones((9, 9), np.uint8)
    min_a, max_a = (45.0, 2500.0) if is_agro else (18.0, 300.0)
    shad_dx = int(round(2.5 / max(gsd_m, 0.1)))

    for m_raw, sc_val in zip(masks_bin, scores):
        m_u8 = (m_raw > 0).astype(np.uint8)
        n_l, lbl_m = cv2.connectedComponents(m_u8, connectivity=8)
        for ci in range(1, n_l):
            comp = (lbl_m == ci).astype(np.uint8)
            area_px = int(comp.sum())
            if area_px < 40:
                continue

            # Exclusiones basicas (vegetacion y cantera)
            if float(exg[comp > 0].mean()) >= 0.040:
                rejected += 1
                continue
            if float(quarry_mask[comp > 0].mean()) > 0.25:
                rejected += 1
                continue

            # Contraste perimetral Lab y textura interior (invariante, calibrado para NB3 y SAM 3)
            grad_thr = 5.5 if source_tag == "nb3" else 6.5
            de_thr = 4.5 if source_tag == "nb3" else 5.5
            var_thr = 340.0 if source_tag == "nb3" else 320.0
            edge_ring = (cv2.morphologyEx(comp, cv2.MORPH_GRADIENT, k3) > 0)
            if not np.any(edge_ring) or float(grad[edge_ring].mean()) < grad_thr:
                rejected += 1
                continue

            collar = (cv2.dilate(comp, k9) > 0) & (~(cv2.dilate(comp, k3) > 0)) & (~existing_px)
            if np.any(collar):
                d_l = float(l_ch[comp > 0].mean()) - float(l_ch[collar].mean())
                d_a = float(a_ch[comp > 0].mean()) - float(a_ch[collar].mean())
                d_b = float(b_ch[comp > 0].mean()) - float(b_ch[collar].mean())
                de_ring = math.sqrt(d_l * d_l + d_a * d_a + d_b * d_b)
            else:
                de_ring = 0.0
            if de_ring < de_thr:
                rejected += 1
                continue

            eroded = cv2.erode(comp, k3) > 0
            med_var = float(np.median(var_local[eroded])) if np.any(eroded) else float(np.median(var_local[comp > 0]))
            if med_var >= var_thr:
                rejected += 1
                continue

            polys = mask_to_utm_polygons_ccomp(comp, bbox, tr_to_utm)
            for p in polys:
                p_in = p.intersection(scene_circle)
                for pg in make_valid_polys(p_in, min_area=min_a):
                    if pg.area > max_a:
                        rejected += 1
                        continue
                    mrr = pg.minimum_rotated_rectangle
                    ratio_mrr = pg.area / max(mrr.area, 1e-6)
                    coords_m = list(mrr.exterior.coords)
                    s1 = math.hypot(coords_m[1][0] - coords_m[0][0], coords_m[1][1] - coords_m[0][1])
                    s2 = math.hypot(coords_m[2][0] - coords_m[1][0], coords_m[2][1] - coords_m[1][1])
                    aspect = max(s1, s2) / max(min(s1, s2), 1e-3)
                    solidity = pg.area / max(pg.convex_hull.area, 1e-6)
                    if ratio_mrr < 0.45 or aspect > 4.0 or solidity < 0.65:
                        rejected += 1
                        continue

                    # Compuerta adaptativa SAM 3 baja confianza sin NB3
                    if (not is_agro) and source_tag == "sam3" and sc_val < 0.50:
                        ys_c, xs_c = np.where(comp > 0)
                        xs_sh = np.clip(xs_c + shad_dx, 0, w - 1)
                        ys_sh = np.clip(ys_c + shad_dx, 0, h - 1)
                        outside_sh = comp[ys_sh, xs_sh] == 0
                        if np.any(outside_sh):
                            l_shad = float(l_ch[ys_sh[outside_sh], xs_sh[outside_sh]].mean())
                            dl_shad = float(l_ch[comp > 0].mean()) - l_shad
                        else:
                            l_shad, dl_shad = 255.0, 0.0
                        has_shadow = (dl_shad >= 4.0 and l_shad < 140.0 * (100.0 / 255.0))
                        has_strong_roof = (de_ring >= 8.5 and ratio_mrr >= 0.48)
                        if not (has_shadow or has_strong_roof):
                            rejected += 1
                            continue

                    if not existing_union.is_empty:
                        inter = pg.intersection(existing_union)
                        if not inter.is_empty and (inter.area / pg.area) > 0.25:
                            continue
                    accepted.append(pg)
                    existing_union = make_valid(existing_union.union(pg)) if not existing_union.is_empty else pg
    return accepted, rejected


def rectify_building_poly(poly: Polygon) -> Polygon:
    mrr = poly.minimum_rotated_rectangle
    if mrr.area <= 0:
        return poly
    iou_mrr = poly.intersection(mrr).area / max(poly.union(mrr).area, 1e-6)
    if iou_mrr >= 0.78:
        return mrr
    return regularize_single_polygon_arcnode(make_valid(poly.simplify(0.35, preserve_topology=True)), mode="building")


def algo_3_v113_patios_fixed(
    rgb: np.ndarray,
    bbox: tuple,
    tr_to_utm: Transformer,
    bldg_mask_sync: np.ndarray,
    agro_mask_sync: np.ndarray,
    road_mask_sync: np.ndarray,
    forest_mask_sync: np.ndarray,
    forest_union_q: Polygon,
    bldg_union_q: Polygon,
    scene_circle: Polygon,
) -> dict:
    h, w, _ = rgb.shape
    rf, gf, bf = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    exg = (2.0 * gf - rf - bf) / np.maximum(rf + gf + bf, 1.0)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean_g = cv2.boxFilter(gray, -1, (9, 9))
    var_local = np.maximum(cv2.boxFilter(gray * gray, -1, (9, 9)) - mean_g * mean_g, 0.0)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0

    excl_mask = (bldg_mask_sync > 0) | (agro_mask_sync > 0) | (road_mask_sync > 0) | (forest_mask_sync > 0)
    bldg_prox = cv2.dilate(((bldg_mask_sync > 0) | (agro_mask_sync > 0)).astype(np.uint8), np.ones((35, 35), np.uint8)) > 0

    cand = ((exg < 0.045) & (var_local < 180.0) & (sat < 0.25) & (gray > 85.0) & bldg_prox & (~excl_mask)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    patios_utm = []
    patio_mask_px = np.zeros((h, w), dtype=np.uint8)
    for pg in mask_to_utm_polygons_ccomp(cand, bbox, tr_to_utm):
        p_clip = pg.intersection(scene_circle)
        if not forest_union_q.is_empty:
            p_clip = p_clip.difference(forest_union_q)
        if not bldg_union_q.is_empty:
            p_clip = p_clip.difference(bldg_union_q)
        for p in make_valid_polys(p_clip, min_area=20.0):
            if p.area > 350.0:
                continue
            solidity = p.area / max(p.convex_hull.area, 1e-6)
            circ = 4.0 * math.pi * p.area / max(p.length * p.length, 1e-6)
            if solidity >= 0.45 and circ >= 0.22:
                patios_utm.append(make_valid(p.simplify(0.45, preserve_topology=True)))
    if patios_utm:
        patio_mask_px = rasterize_utm_geoms(patios_utm, bbox, (h, w), tr_to_utm)
    return {"patios_utm": patios_utm, "patio_mask_px": patio_mask_px}


def audit_san_andres_from_disk(gpkg_path: Path) -> dict:
    """Auditoria estricta desde disco SIN make_valid encubridor antes de asertar validez."""
    layer_names = [
        "upas_agricolas_puras_circulo",
        "viviendas_rurales_ladm",
        "estructuras_agroindustriales",
        "patios_eras_campesinas",
        "cercos_vivos_lpis",
        "bosques_quebradas_protegidas",
        "red_vial_lpis",
        "perimetros_cuadrantes_circulares",
    ]
    gdfs = {ln: gpd.read_file(gpkg_path, layer=ln).to_crs("EPSG:32717") for ln in layer_names}
    invalid_geoms = 0
    for ln, gdf in gdfs.items():
        for g in gdf.geometry:
            if g is None or g.is_empty or (not g.is_valid):
                invalid_geoms += 1
    assert invalid_geoms == 0, f"Geometrias invalidas o vacias en GPKG de disco: {invalid_geoms}"

    upas = gdfs["upas_agricolas_puras_circulo"]
    viv = gdfs["viviendas_rurales_ladm"]
    agro = gdfs["estructuras_agroindustriales"]
    pat = gdfs["patios_eras_campesinas"]
    cer = gdfs["cercos_vivos_lpis"]
    bos = gdfs["bosques_quebradas_protegidas"]
    via = gdfs["red_vial_lpis"]

    geoms_u = list(upas.geometry)
    tot_area = sum(g.area for g in geoms_u)
    tree = STRtree(geoms_u)
    ov_area = 0.0
    for i, g in enumerate(geoms_u):
        for j in tree.query(g):
            jj = int(j)
            if jj > i:
                inter = g.intersection(geoms_u[jj])
                if not inter.is_empty:
                    ov_area += inter.area

    def inter_poly_m2(gdf_o):
        if gdf_o.empty:
            return 0.0
        s = 0.0
        for g_o in gdf_o.geometry:
            for j in tree.query(g_o):
                inter = g_o.intersection(geoms_u[int(j)])
                if not inter.is_empty:
                    s += inter.area
        return round(s, 4)

    # Solape vivienda vs agro
    ov_viv_agro_m2 = 0.0
    if not viv.empty and not agro.empty:
        tr_ag = STRtree(list(agro.geometry))
        for gv in viv.geometry:
            for j in tr_ag.query(gv):
                inter = gv.intersection(agro.geometry.iloc[int(j)])
                if not inter.is_empty:
                    ov_viv_agro_m2 += inter.area

    vias_cruce_m = 0.0
    for lv in via.geometry:
        for j in tree.query(lv):
            inter = lv.intersection(geoms_u[int(j)])
            if not inter.is_empty and inter.length > 0.01:
                vias_cruce_m += inter.length

    col_viv = inter_poly_m2(viv)
    col_agro = inter_poly_m2(agro)
    col_pat = inter_poly_m2(pat)
    col_bos = inter_poly_m2(bos)
    overlap_intra_pct = round((ov_area / max(tot_area, 1e-6)) * 100.0, 6)
    ladm_pct = round(max(0.0, 100.0 - overlap_intra_pct - ((col_viv + col_agro + col_pat + col_bos) / max(tot_area, 1.0) * 100.0)), 4)
    verts_prom = round(float(np.mean([count_total_vertices(g) for g in geoms_u])), 2) if geoms_u else 0.0
    total_road_km = round(float(via.geometry.length.sum() / 1000.0), 4)
    total_cercos_km = round(float(cer.geometry.length.sum() / 1000.0), 4)
    bos_interiors = int(sum(len(g.interiors) if isinstance(g, Polygon) else sum(len(p.interiors) for p in g.geoms) for g in bos.geometry))

    return {
        "invalid_geoms_before_make_valid": invalid_geoms,
        "total_upas_puras": len(upas),
        "area_total_ha": round(tot_area / 10000.0, 4),
        "vertices_promedio_upas": verts_prom,
        "LADM_pct": ladm_pct,
        "overlap_intra_pct": overlap_intra_pct,
        "colision_viviendas_m2": col_viv,
        "colision_agro_m2": col_agro,
        "colision_patios_m2": col_pat,
        "colision_bosques_riparia_m2": col_bos,
        "colision_vivienda_agro_m2": round(ov_viv_agro_m2, 4),
        "vias_cruce_m": round(vias_cruce_m, 4),
        "total_road_km": total_road_km,
        "total_cercos_km": total_cercos_km,
        "bosques_interiors_preserved": bos_interiors,
        "counts": {
            "viviendas": len(viv),
            "agro": len(agro),
            "patios": len(pat),
            "cercos": len(cer),
            "bosques": len(bos),
            "vias": len(via),
            "upas": len(upas),
        },
    }


def main():
    runtime_audit = assert_colab_gpu_runtime()
    ckpt_bytes, ckpt_sha = preflight_dependencies()
    run_arcnode_selftest()

    device = "cuda"
    torch_dtype = torch.bfloat16 if runtime_audit["torch_dtype_used"] == "torch.bfloat16" else torch.float16

    sam_hq = hq_registry["vit_b"](checkpoint=str(SAM_HQ_CKPT)).to(device).eval()
    sam_hq_pred = SamPredictor(sam_hq)
    sam_hq_gen = SamAutomaticMaskGenerator(
        sam_hq,
        points_per_side=32,
        points_per_batch=64,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.90,
        crop_n_layers=1,
        min_mask_region_area=250,
    )
    sam3_pcs_proc, sam3_pcs, sam3_trk_proc, sam3_trk, sam3_probe = probe_and_load_sam3(device, torch_dtype)

    # Gate A Calpi
    gate_a_calpi = run_calpi_gate_a(sam_hq_pred, sam3_trk_proc, sam3_trk, device, torch_dtype)

    # Gate B San Andres
    nb3_masks, nb3_rep = load_nb3_highzoom_cached_all_quads(BASE_DIR, V106_VHR_DIR)
    assert nb3_rep["nb3_tiles_loaded"] == 16 and nb3_rep["nb3_api_calls_made"] == 0 and nb3_rep["nb3_cost_usd"] == 0.0

    q_meta = [
        ("CIRC-Q1", "San Andrés Centro Urbano y Agrícola", -1.6035, -78.6940, V106_VHR_DIR / "san_andres_vhr_pilot_z18.npz"),
        ("CIRC-Q2", "Chocaví Laderas y Terrazas Altas", -1.6110, -78.7020, V106_VHR_DIR / "san_andres_vhr_CIRC-Q2_z18.npz"),
        ("CIRC-Q3", "Pulucate Piedemonte y Quebradas Riparias", -1.6220, -78.7100, V106_VHR_DIR / "san_andres_vhr_CIRC-Q3_z18.npz"),
        ("CIRC-Q4", "Batzacón Interfase y Planicie", -1.5950, -78.6850, V106_VHR_DIR / "san_andres_vhr_CIRC-Q4_z18.npz"),
    ]
    tr_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32717", always_xy=True)
    vias_path = REPO_CARTO_DIR / "vias_san_andres_osm.geojson"
    edif_path = REPO_CARTO_DIR / "edificaciones_san_andres.geojson"
    assert vias_path.is_file() and edif_path.is_file(), f"Falta cartografia en {REPO_CARTO_DIR}"
    master_vias = []
    with open(vias_path, "r", encoding="utf-8") as _fv:
        for feat in json.load(_fv)["features"]:
            geom_v = shape(feat["geometry"])
            hw = feat.get("properties", {}).get("highway", "unclassified")
            parts_v = [geom_v] if isinstance(geom_v, LineString) else list(geom_v.geoms) if isinstance(geom_v, MultiLineString) else []
            for pv in parts_v:
                master_vias.append({"geom": LineString([tr_to_utm.transform(c[0], c[1]) for c in pv.coords]), "type": hw})
    master_edif = []
    with open(edif_path, "r", encoding="utf-8") as _fe:
        for feat in json.load(_fe)["features"]:
            geom_e = shape(feat["geometry"])
            parts_e = [geom_e] if isinstance(geom_e, Polygon) else list(geom_e.geoms) if isinstance(geom_e, MultiPolygon) else []
            for pe_p in parts_e:
                master_edif.append(Polygon([tr_to_utm.transform(c[0], c[1]) for c in pe_p.exterior.coords]))
    assert len(master_vias) > 0 and len(master_edif) > 0, "Cartografia maestra vacia"

    rows = {k: [] for k in ("upas", "viviendas", "agro", "patios", "cercos", "bosques", "vias", "cuadrantes")}
    origin_counts = {"viv_v105": 0, "viv_sam3": 0, "viv_nb3": 0, "viv_nb3_rej": 0, "agro_v105": 0, "agro_sam3": 0, "agro_nb3": 0, "agro_nb3_rej": 0}
    sam3_upa_metrics = {"sam3_orphans_rescued": 0, "sam3_macros_split": 0, "sam3_consensus_boosted": 0}
    area_vias_ha_total = 0.0
    total_road_km = 0.0

    for qid, qdesc, lat, lon, npz_path in q_meta:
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
        bbox = (
            left_lon + sx / max(mw - 1, 1) * (right_lon - left_lon),
            left_lon + (sx + crop_size - 1) / max(mw - 1, 1) * (right_lon - left_lon),
            top_lat - sy / max(mh - 1, 1) * (top_lat - bot_lat),
            top_lat - (sy + crop_size - 1) / max(mh - 1, 1) * (top_lat - bot_lat),
        )
        cx_u, cy_u = tr_to_utm.transform(lon, lat)
        scene_circle_utm = Point(cx_u, cy_u).buffer(350.0, quad_segs=16)
        circle_mask_px = rasterize_utm_geoms([scene_circle_utm], bbox, (crop_size, crop_size), tr_to_utm)
        gsd_m = 0.5 * ((abs(tr_to_utm.transform(bbox[1], lat)[0] - tr_to_utm.transform(bbox[0], lat)[0]) / crop_size) +
                       (abs(tr_to_utm.transform(lon, bbox[2])[1] - tr_to_utm.transform(lon, bbox[3])[1]) / crop_size))
        quarry_mask = compute_quarry_mask(crop_rgb, gsd_m)

        # Paso 1: Capa 01 y 02 (v105 original + SAM 3 PCS + NB3 cacheado con filtro fisico invariante)
        res_v105_1 = v105.algo_1_viviendas_sombra3d_ladm(crop_rgb, bbox, tr_to_utm, master_edif, scene_boundary_utm=scene_circle_utm)
        casas_v105 = [p for p in res_v105_1["bldgs_utm"] if p.intersects(scene_circle_utm)]
        origin_counts["viv_v105"] += len(casas_v105)

        res_v105_2 = v105.algo_2_galpones_invernaderos_pgi_amri(
            crop_rgb, bbox, tr_to_utm, res_v105_1["bldg_mask_px"].copy(), scene_boundary_utm=scene_circle_utm
        )
        agro_v105 = [p for p in (res_v105_2["greenhouses_utm"] + res_v105_2["sheds_utm"]) if p.intersects(scene_circle_utm)]
        origin_counts["agro_v105"] += len(agro_v105)

        prompts_q = {
            "roof": ("rural house roof", 0.33),
            "gh": ("greenhouse", 0.45),
            "shed": ("agricultural shed", 0.45),
            "forest": ("dense trees and ravine forest", 0.55),
            "agri": ("agricultural field", 0.40),
        }
        sam3_res = {}
        pil_crop = Image.fromarray(crop_rgb)
        for cname, (ptext, pthr) in prompts_q.items():
            inp = sam3_pcs_proc(images=pil_crop, text=ptext, return_tensors="pt")
            with torch.inference_mode():
                inp_dev = {k: (v.to(device=device, dtype=torch_dtype) if k == "pixel_values" else v.to(device=device)) for k, v in inp.items()}
                out = sam3_pcs(**inp_dev)
            rp = sam3_pcs_proc.post_process_instance_segmentation(out, threshold=pthr, mask_threshold=0.5, target_sizes=inp["original_sizes"].tolist())[0]
            if len(rp["masks"]) > 0:
                sam3_res[cname] = (rp["masks"].cpu().float().numpy(), rp["scores"].cpu().float().numpy())
            else:
                sam3_res[cname] = (np.zeros((0, crop_size, crop_size)), np.zeros((0,)))

        casas_s3, _ = validate_candidate_masks_invariant(
            list(sam3_res["roof"][0]), list(sam3_res["roof"][1]), "sam3", False,
            crop_rgb, quarry_mask, bbox, tr_to_utm, scene_circle_utm, casas_v105, gsd_m,
        )
        casas_nb3, rej_v = validate_candidate_masks_invariant(
            [nb3_masks[qid]["viv_mask_px"]], [0.99], "nb3", False,
            crop_rgb, quarry_mask, bbox, tr_to_utm, scene_circle_utm, casas_v105 + casas_s3, gsd_m,
        )
        origin_counts["viv_sam3"] += len(casas_s3)
        origin_counts["viv_nb3"] += len(casas_nb3)
        origin_counts["viv_nb3_rej"] += rej_v

        agro_s3, _ = validate_candidate_masks_invariant(
            list(sam3_res["gh"][0]) + list(sam3_res["shed"][0]),
            list(sam3_res["gh"][1]) + list(sam3_res["shed"][1]),
            "sam3", True, crop_rgb, quarry_mask, bbox, tr_to_utm, scene_circle_utm, agro_v105, gsd_m,
        )
        agro_nb3, rej_a = validate_candidate_masks_invariant(
            [nb3_masks[qid]["agro_mask_px"]], [0.99], "nb3", True,
            crop_rgb, quarry_mask, bbox, tr_to_utm, scene_circle_utm, agro_v105 + agro_s3, gsd_m,
        )
        origin_counts["agro_sam3"] += len(agro_s3)
        origin_counts["agro_nb3"] += len(agro_nb3)
        origin_counts["agro_nb3_rej"] += rej_a

        agro_all = [rectify_building_poly(p) for p in (agro_v105 + agro_s3 + agro_nb3)]
        agro_union = make_valid(unary_union(agro_all)) if agro_all else Polygon()
        casas = []
        for p in (casas_v105 + casas_s3 + casas_nb3):
            if not agro_union.is_empty and p.intersects(agro_union) and (p.intersection(agro_union).area / (p.area + 1e-6) > 0.15):
                continue
            p_clean = rectify_building_poly(p)
            if not agro_union.is_empty and p_clean.intersects(agro_union):
                p_clean = make_valid(p_clean.difference(agro_union))
            for pg_c in make_valid_polys(p_clean, min_area=10.0):
                casas.append(pg_c)

        bldg_mask_sync = rasterize_utm_geoms(casas, bbox, (crop_size, crop_size), tr_to_utm)
        agro_mask_sync = rasterize_utm_geoms(agro_all, bbox, (crop_size, crop_size), tr_to_utm)
        bldg_union_q = make_valid(unary_union(casas)) if casas else Polygon()

        # Paso 2: Capa 06 (buffer corte 1.2 m realista)
        res_rds = v105.algo_6_red_vial_lpis(crop_rgb, bbox, tr_to_utm, master_vias, scene_boundary_utm=scene_circle_utm)
        vias_lines = list(res_rds["road_lines_utm"])
        q_road_km = sum(ln.length for ln in vias_lines) / 1000.0
        total_road_km += q_road_km
        road_mask_sync = res_rds["road_mask_px"]
        road_polys = [ln.buffer(1.2, quad_segs=1).simplify(0.45, preserve_topology=True) for ln in vias_lines if ln.length > 1.0]
        road_polys = [p for p in make_valid_polys(unary_union(road_polys).intersection(scene_circle_utm), min_area=4.0)] if road_polys else []
        if road_polys:
            area_vias_ha_total += unary_union(road_polys).area / 10000.0

        # Paso 3: Capa 05 (v111 consenso + 1 simplificacion <= 1.5m, 440..520 bosques globales)
        res_for = v105.algo_5_bosques_quebradas_dosel_ripario(
            crop_rgb, bbox, tr_to_utm, (bldg_mask_sync | agro_mask_sync),
            np.zeros((crop_size, crop_size), dtype=np.uint8),
            scene_boundary_utm=scene_circle_utm, bldg_union=bldg_union_q, shed_union=agro_union,
        )
        bos_base = []
        for bq in (res_for["forest_quebrada_buffers"] + res_for["woody_patches_utm"]):
            bos_base.extend(make_valid_polys(bq.intersection(scene_circle_utm), min_area=30.0))
        base_for_u = make_valid(unary_union(bos_base)) if bos_base else Polygon()
        bos_raw = list(bos_base)
        for m_f in sam3_res["forest"][0]:
            for pf in mask_to_utm_polygons_ccomp(m_f > 0, bbox, tr_to_utm):
                if pf.area >= 40.0 and not base_for_u.is_empty and pf.intersects(base_for_u.buffer(3.0)):
                    diff_f = pf.intersection(scene_circle_utm).difference(base_for_u).difference(bldg_union_q)
                    for pc in make_valid_polys(diff_f, min_area=35.0):
                        if pc.area <= 250.0:
                            bos_raw.append(pc)
        bos_cov = coverage_simplify(gpd.GeoSeries(bos_raw).geometry.values, tolerance=0.65, simplify_boundary=True) if bos_raw else []
        def _vw_poly(pg: Polygon, thr: float = 6.0) -> Polygon:
            def _vw_r(coords, mpts=4):
                pts = list(coords[:-1])
                while len(pts) > mpts:
                    n = len(pts); bi, ba = -1, 1e9
                    for i in range(n):
                        a, b, c = pts[(i-1)%n], pts[i], pts[(i+1)%n]
                        ar = 0.5 * abs((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1]))
                        if ar < ba: ba, bi = ar, i
                    if ba >= thr: break
                    pts.pop(bi)
                return pts + [pts[0]]
            ext = _vw_r(pg.exterior.coords, 4)
            # Absorber interiores < 25 m2 en lugar de triangularlos
            hls = [_vw_r(r.coords, 4) for r in pg.interiors if Polygon(r).area >= 25.0]
            return make_valid(Polygon(ext, [h for h in hls if len(h) >= 4]))
        bosques = [p2 for g in bos_cov for p in make_valid_polys(g, min_area=20.0) for p2 in make_valid_polys(_vw_poly(p, 18.0), min_area=20.0)]
        forest_mask_sync = rasterize_utm_geoms(bosques, bbox, (crop_size, crop_size), tr_to_utm)
        forest_union_q = make_valid(unary_union(bosques)) if bosques else Polygon()

        # Paso 4 & 5: Capa 03 y Capa 04
        res_pat = algo_3_v113_patios_fixed(
            crop_rgb, bbox, tr_to_utm, bldg_mask_sync, agro_mask_sync,
            road_mask_sync, forest_mask_sync, forest_union_q, bldg_union_q, scene_circle_utm,
        )
        patios = list(res_pat["patios_utm"])
        patio_mask_sync = res_pat["patio_mask_px"]

        excl_built = (bldg_mask_sync | agro_mask_sync | patio_mask_sync)
        res_hed = v105.algo_4_cercos_vivos_frangi_skeleton(crop_rgb, bbox, tr_to_utm, excl_built, scene_boundary_utm=scene_circle_utm)
        cercos = list(res_hed["hedgerow_lines_utm"])

        # Paso 6: Capa 07 (SAM-HQ + SAM 3 real y auditado)
        internal_excl = (excl_built | road_mask_sync | forest_mask_sync)
        be_q = compute_bidirectional_meijering(crop_rgb, res_hed["hedgerow_mask_px"])
        with torch.inference_mode():
            raw_hq = sam_hq_gen.generate(crop_rgb)

        s3_masks_a, s3_scores_a = sam3_res["agri"]
        s3_sub = [(m > 0, float(sc)) for m, sc in zip(s3_masks_a, s3_scores_a) if 420 <= int((m > 0).sum()) < 69000]
        proposals = []
        k3 = np.ones((3, 3), np.uint8)

        for mk in raw_hq:
            m_b = mk["segmentation"] > 0
            a_px = int(m_b.sum())
            sc_hq = float(mk.get("predicted_iou", 0.86) * mk.get("stability_score", 0.90))

            if a_px >= 69000:
                children = []
                cov_sum = 0
                for ms3, ss3 in s3_sub:
                    inter_c = int(np.logical_and(m_b, ms3).sum())
                    if inter_c >= 0.70 * int(ms3.sum()):
                        children.append((ms3 & m_b, ss3))
                        cov_sum += inter_c
                if len(children) >= 2 and cov_sum >= 0.70 * a_px:
                    sam3_upa_metrics["sam3_macros_split"] += 1
                    covered_m = np.zeros_like(m_b)
                    for cm, cs in children:
                        proposals.append({"segmentation": cm, "area": int(cm.sum()), "predicted_iou": cs, "stability_score": 1.0})
                        covered_m |= cm
                    # Procesar residuo no cubierto con corte boundary_energy < 0.72
                    res_m = (m_b & (~covered_m) & (be_q < 0.72)).astype(np.uint8)
                    n_r, lbl_r = cv2.connectedComponents(res_m, connectivity=8)
                    for ri in range(1, n_r):
                        rm = (lbl_r == ri)
                        if int(rm.sum()) >= 420:
                            proposals.append({"segmentation": rm, "area": int(rm.sum()), "predicted_iou": 0.85, "stability_score": 0.88})
                    continue

            # Consenso acotado
            for ms3, _ss3 in s3_sub:
                inter_s = int(np.logical_and(m_b, ms3).sum())
                if inter_s > 0:
                    iou_s = inter_s / max(1, int(np.logical_or(m_b, ms3).sum()))
                    if iou_s >= 0.75 and a_px < 69000:
                        sc_hq *= 1.08
                        sam3_upa_metrics["sam3_consensus_boosted"] += 1
                        break
            proposals.append({"segmentation": m_b, "area": a_px, "predicted_iou": min(sc_hq, 0.99), "stability_score": 1.0})

        # Rescate de huerfanas SAM 3 antes del fallback LUT
        covered_prop = np.zeros((crop_size, crop_size), dtype=bool)
        for p in proposals:
            if p["area"] < 69000:
                covered_prop |= p["segmentation"]
        for ms3, ss3 in s3_sub:
            unassigned = ms3 & (~covered_prop) & (~(internal_excl > 0)) & (circle_mask_px > 0)
            if int(unassigned.sum()) >= 420 and float(quarry_mask[unassigned].mean()) < 0.15:
                ring_o = cv2.morphologyEx(unassigned.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
                if np.any(ring_o) and float(be_q[ring_o].mean()) >= 0.15:
                    proposals.append({"segmentation": unassigned, "area": int(unassigned.sum()), "predicted_iou": ss3, "stability_score": 1.0})
                    sam3_upa_metrics["sam3_orphans_rescued"] += 1

        hc_all = casas + agro_all + patios + road_polys + bosques
        hc_union = make_valid(unary_union(hc_all)) if hc_all else Polygon()
        upa_recs = v105.algo_7_upas_samhq_meijering_v63base(
            crop_rgb, bbox, tr_to_utm,
            type("_Gen", (), {"generate": staticmethod(lambda _im: proposals)})(),
            hc_union, internal_excl, res_hed["hedgerow_mask_px"], outside_circle_px=(circle_mask_px == 0),
        )

        # Recorte a D_free con make_valid_polys(min_area=150.0)
        c_upa_q = []
        occupied_q = hc_union
        for i_u, rec in enumerate(upa_recs):
            g_u = rec["geometry"] if isinstance(rec, dict) else rec
            diff_u = make_valid(g_u.difference(occupied_q)) if not occupied_q.is_empty else make_valid(g_u)
            for dp in make_valid_polys(diff_u, min_area=150.0):
                c_upa_q.append({"upa_id": f"M11-{qid}-{i_u+1:03d}", "cuadrante_id": qid, "geometry": dp})
                occupied_q = make_valid(occupied_q.union(dp)) if not occupied_q.is_empty else dp

        # Paso 7: Arc-Node LADM sin atajos destructivos (tol_m <= 1.5)
        c_hard_hier = []
        occ_h = Polygon()
        for layer_list in (casas, agro_all, patios, road_polys, bosques):
            for pg in layer_list:
                d_pg = make_valid(pg.difference(occ_h)) if not occ_h.is_empty else make_valid(pg)
                for clean_h in make_valid_polys(d_pg, min_area=4.0):
                    c_hard_hier.append(clean_h)
                    occ_h = make_valid(occ_h.union(clean_h)) if not occ_h.is_empty else clean_h

        upas_arc = regularize_multilayer_arcnode(c_upa_q, c_hard_hier, scene_circle_utm.boundary, tol_m=1.05, vw_area_m2=22.0, min_upa_area=150.0)

        # Garantia estricta de particion LADM sin segundo pase VW destructivo
        hard_exact_all = [make_valid(g) for g in (casas + agro_all + patios + road_polys + bosques) if g is not None and not g.is_empty]
        occ_final = make_valid(unary_union(hard_exact_all)) if hard_exact_all else Polygon()
        q_upas_clean = []
        for rec in upas_arc:
            d_u = rec["geometry"]
            if (not occ_final.is_empty) and d_u.intersects(occ_final) and d_u.intersection(occ_final).area > 1e-6:
                d_u = make_valid(d_u.difference(occ_final))
            for clean_u in make_valid_polys(d_u, min_area=150.0):
                # Absorber solo interiores < 25 m2 vacios (nunca absorber patios/casas/bosques)
                if isinstance(clean_u, Polygon) and clean_u.interiors:
                    keep_hls = [
                        r for r in clean_u.interiors
                        if Polygon(r).area >= 25.0 or (not occ_final.is_empty and Polygon(r).intersection(occ_final).area > 1e-4)
                    ]
                    if len(keep_hls) != len(clean_u.interiors):
                        clean_u = make_valid(Polygon(clean_u.exterior, keep_hls))
                q_upas_clean.append((rec["upa_id"], clean_u))
                occ_final = make_valid(occ_final.union(clean_u)) if not occ_final.is_empty else clean_u

        for uid_c, geom_c in q_upas_clean:
            rows["upas"].append({"upa_id": uid_c, "cuadrante_id": qid, "geometry": geom_c})
        for p in casas: rows["viviendas"].append({"cuadrante_id": qid, "geometry": p})
        for p in agro_all: rows["agro"].append({"cuadrante_id": qid, "geometry": p})
        for p in patios: rows["patios"].append({"cuadrante_id": qid, "geometry": p})
        for l in cercos: rows["cercos"].append({"cuadrante_id": qid, "geometry": l})
        for p in bosques: rows["bosques"].append({"cuadrante_id": qid, "geometry": p})
        for l in vias_lines: rows["vias"].append({"cuadrante_id": qid, "geometry": l})
        rows["cuadrantes"].append({"cuadrante_id": qid, "nombre": qdesc, "geometry": scene_circle_utm})
        print(f"  [San Andres {qid}] viv={len(casas)} | agro={len(agro_all)} | patios={len(patios)} | bos={len(bosques)} | vias={q_road_km:.2f}km | upas={len(q_upas_clean)}")

    # Staging en /tmp -> copia atomica a Drive
    tmp_gpkg = Path("/tmp/san_andres_v113_2_ensamble_8capas.gpkg")
    if tmp_gpkg.exists():
        tmp_gpkg.unlink()
    gpd.GeoDataFrame(rows["upas"], crs="EPSG:32717").to_file(tmp_gpkg, layer="upas_agricolas_puras_circulo", driver="GPKG")
    gpd.GeoDataFrame(rows["viviendas"], crs="EPSG:32717").to_file(tmp_gpkg, layer="viviendas_rurales_ladm", driver="GPKG")
    gpd.GeoDataFrame(rows["agro"], crs="EPSG:32717").to_file(tmp_gpkg, layer="estructuras_agroindustriales", driver="GPKG")
    gpd.GeoDataFrame(rows["patios"], crs="EPSG:32717").to_file(tmp_gpkg, layer="patios_eras_campesinas", driver="GPKG")
    gpd.GeoDataFrame(rows["cercos"], crs="EPSG:32717").to_file(tmp_gpkg, layer="cercos_vivos_lpis", driver="GPKG")
    gpd.GeoDataFrame(rows["bosques"], crs="EPSG:32717").to_file(tmp_gpkg, layer="bosques_quebradas_protegidas", driver="GPKG")
    gpd.GeoDataFrame(rows["vias"], crs="EPSG:32717").to_file(tmp_gpkg, layer="red_vial_lpis", driver="GPKG")
    gpd.GeoDataFrame(rows["cuadrantes"], crs="EPSG:32717").to_file(tmp_gpkg, layer="perimetros_cuadrantes_circulares", driver="GPKG")

    out_gpkg = BASE_DIR / "san_andres_v113_2_ensamble_8capas.gpkg"
    shutil.copy2(tmp_gpkg, out_gpkg)

    gate_b = audit_san_andres_from_disk(out_gpkg)
    print(f"\n[GATE B DISCO] UPAs={gate_b['total_upas_puras']} ({gate_b['area_total_ha']} ha) | verts={gate_b['vertices_promedio_upas']} | LADM={gate_b['LADM_pct']}% | viv={gate_b['counts']['viviendas']} | bos={gate_b['counts']['bosques']} | vias={gate_b['total_road_km']} km")

    assert gate_b["LADM_pct"] == 100.0
    assert gate_b["overlap_intra_pct"] == 0.0
    assert gate_b["colision_viviendas_m2"] == 0.0 and gate_b["colision_agro_m2"] == 0.0
    assert gate_b["colision_patios_m2"] == 0.0 and gate_b["colision_bosques_riparia_m2"] == 0.0
    assert gate_b["colision_vivienda_agro_m2"] == 0.0 and gate_b["vias_cruce_m"] == 0.0
    assert gate_b["total_road_km"] >= 7.0
    assert gate_b["bosques_interiors_preserved"] >= 10, f"Bosques interiors < 10: {gate_b['bosques_interiors_preserved']}"
    assert gate_b["area_total_ha"] >= 85.0, f"Area < 85.0 ha: {gate_b['area_total_ha']}"
    assert 70 <= gate_b["counts"]["viviendas"] <= 105, f"Viviendas fuera de [70, 105]: {gate_b['counts']['viviendas']}"
    assert 440 <= gate_b["counts"]["bosques"] <= 520, f"Bosques fuera de [440, 520]: {gate_b['counts']['bosques']}"
    assert 15.0 <= gate_b["vertices_promedio_upas"] <= 35.0, f"Vertices promedio fuera de [15, 35]: {gate_b['vertices_promedio_upas']}"

    fig_manifest = generate_all_17_figures(TFM_ROOT, BASE_DIR, out_gpkg, gate_a_calpi)

    report = {
        "experimento": "v113.2.0_ensamble_natural",
        "runtime_audit": runtime_audit,
        "sam3_probe": sam3_probe,
        "sam_hq": {"path": str(SAM_HQ_CKPT), "size_bytes": ckpt_bytes, "sha256": ckpt_sha},
        "nb3_highzoom": nb3_rep,
        "gate_a_calpi": gate_a_calpi,
        "gate_b_san_andres": gate_b,
        "figuras_count": len(fig_manifest),
    }
    (BASE_DIR / "gate_ab_v113_2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    audit = {
        "edificaciones_origen": origin_counts,
        "sam3_upa_metrics": sam3_upa_metrics,
        "area_descontada_vias_ha": round(area_vias_ha_total, 4),
        "san_andres_disk_audit": gate_b,
    }
    (BASE_DIR / "auditoria_capas_v113_2.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK v113.2.0] Pipeline Colab + Gate A/B + 17 Figuras completado al 100%.")


if __name__ == "__main__":
    main()
