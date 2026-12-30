# -*- coding: utf-8 -*-
"""
Ablacion controlada v113.4.0_preproc_ablation (RTX 3050 local, $0.00 USD):
Evalua en Calpi N=100 (1-click, parche fijo 512x512, CERO box/scale-leakage) si alimentar
SAM-HQ directamente con las fases de preprocesamiento prometidas en 03_metodologia.tex
mejora mIoU / Dice / BF1 frente a RGB crudo:
  - B0_rgb_raw              : RGB crudo (512x512) -> SAM-HQ (baseline v113.2.0)
  - B1_cielab_clahe         : CIELAB + CLAHE(2.0, 8x8) en L* -> RGB (512x512) -> SAM-HQ
  - B2_cielab_clahe_bilat   : CIELAB + Bilateral(5, 35, 35) + CLAHE(2.0, 8x8) -> RGB (512x512) -> SAM-HQ
  - B3_b2_meijering_2x      : B2 + realce suave de crestas Meijering en L* + resize 2x (1024x1024) -> SAM-HQ
"""
import json
import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import torch
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from skimage.filters import meijering
from segment_anything_hq import SamPredictor, sam_model_registry

HERE = Path(__file__).resolve().parent
TFM_ROOT = HERE.parents[2]
CALPI_CACHE = TFM_ROOT / "06_Codigo_y_Experimentos" / "experimentos" / "v111.0.0_sam3_riguroso" / "data_v111" / "calpi_vhr_z18_cache.npz"
GT_CALPI = TFM_ROOT / "06_Codigo_y_Experimentos" / "historico" / "data_raiz" / "ground_truth" / "gt_calpi_parcels.geojson"
SAM_HQ_CKPT = TFM_ROOT / "delimitacion-upas-chimborazo" / "data" / "models" / "sam_hq_vit_b.pth"


def rasterize_utm_geoms(geoms, bbox, shape_hw, tr_to_utm):
    h, w = shape_hw
    left, right, top, bot = bbox
    x0, y0 = tr_to_utm.transform(left, bot)
    x1, y1 = tr_to_utm.transform(right, top)
    tr = from_bounds(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), w, h)
    valid = [(g, 1) for g in geoms if g is not None and not g.is_empty]
    if not valid:
        return np.zeros((h, w), dtype=np.uint8)
    return rasterize(valid, out_shape=(h, w), transform=tr, fill=0, dtype=np.uint8)


def keep_seed_connected_component(mask: np.ndarray, sx: int, sy: int) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    n, lab = cv2.connectedComponents(m)
    if n <= 1:
        return m
    lbl = lab[min(max(sy, 0), m.shape[0] - 1), min(max(sx, 0), m.shape[1] - 1)]
    if lbl > 0:
        return (lab == lbl).astype(np.uint8)
    return m


def compute_metrics(pred: np.ndarray, gt: np.ndarray):
    p = pred > 0
    g = gt > 0
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    psum = int(p.sum())
    gsum = int(g.sum())
    iou = (inter / union * 100.0) if union > 0 else 0.0
    dice = (2 * inter / (psum + gsum) * 100.0) if (psum + gsum) > 0 else 0.0
    prec = (inter / psum * 100.0) if psum > 0 else 0.0
    rec = (inter / gsum * 100.0) if gsum > 0 else 0.0
    k3 = np.ones((3, 3), np.uint8)
    pb = cv2.morphologyEx(p.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    gb = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_GRADIENT, k3) > 0
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pd = cv2.dilate(pb.astype(np.uint8), k_tol) > 0
    gd = cv2.dilate(gb.astype(np.uint8), k_tol) > 0
    bp = float(np.logical_and(pb, gd).sum() / max(int(pb.sum()), 1))
    br = float(np.logical_and(gb, pd).sum() / max(int(gb.sum()), 1))
    bf1 = (2 * bp * br / (bp + br) * 100.0) if (bp + br) > 0 else 0.0
    return iou, dice, bf1, prec, rec


def prep_b1_cielab_clahe(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l_c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l_c, a, b]), cv2.COLOR_LAB2RGB)


def prep_b2_cielab_clahe_bilat(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l_b = cv2.bilateralFilter(l, d=5, sigmaColor=35, sigmaSpace=35)
    l_c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_b)
    return cv2.cvtColor(cv2.merge([l_c, a, b]), cv2.COLOR_LAB2RGB)


def prep_b3_meijering_2x(rgb: np.ndarray) -> np.ndarray:
    b2 = prep_b2_cielab_clahe_bilat(rgb)
    lab = cv2.cvtColor(b2, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    lf = l.astype(np.float32) / 255.0
    r_d = meijering(lf, sigmas=(1.5, 3.0), black_ridges=True)
    r_b = meijering(lf, sigmas=(1.5, 3.0), black_ridges=False)
    ridge = np.maximum(r_d, r_b)
    ridge_n = ridge / max(float(np.percentile(ridge, 99)), 1e-6)
    ridge_n = np.clip(ridge_n, 0.0, 1.0)
    l_enh = np.clip(l.astype(np.float32) - 18.0 * ridge_n, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.merge([l_enh, a, b]), cv2.COLOR_LAB2RGB)
    return cv2.resize(out, (rgb.shape[1] * 2, rgb.shape[0] * 2), interpolation=cv2.INTER_CUBIC)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[v113.4.0] Device: {device} | Loading SAM-HQ ViT-B...")
    sam = sam_model_registry["vit_b"](checkpoint=str(SAM_HQ_CKPT)).to(device=device)
    sam.eval()
    pred = SamPredictor(sam)

    d_cal = np.load(CALPI_CACHE)
    calpi_vhr, ext = d_cal["vhr"], d_cal["extent"].tolist()
    left_lon, right_lon, bot_lat, top_lat = ext
    mh, mw, _ = calpi_vhr.shape
    gt_gdf = gpd.read_file(GT_CALPI).to_crs("EPSG:4326")
    gt_gdf_utm = gt_gdf.to_crs("EPSG:32717")
    tr_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32717", always_xy=True)

    patch_sz = 512
    half_sz = patch_sz // 2

    arms = {
        "B0_rgb_raw": (lambda im: im, 1),
        "B1_cielab_clahe": (prep_b1_cielab_clahe, 1),
        "B2_cielab_clahe_bilat": (prep_b2_cielab_clahe_bilat, 1),
        "B3_b2_meijering_2x": (prep_b3_meijering_2x, 2),
    }
    stats = {k: {"iou": [], "dice": [], "bf1": [], "prec": [], "rec": [], "time": 0.0} for k in arms}

    for idx, row in gt_gdf.iterrows():
        rp = row.geometry.representative_point()
        ix = int(round((rp.x - left_lon) / (right_lon - left_lon) * (mw - 1)))
        iy = int(round((top_lat - rp.y) / (top_lat - bot_lat) * (mh - 1)))
        x0, x1 = ix - half_sz, ix + half_sz
        y0, y1 = iy - half_sz, iy + half_sz
        pad_l, pad_t = max(0, -x0), max(0, -y0)
        pad_r, pad_b = max(0, x1 - mw), max(0, y1 - mh)
        crop = calpi_vhr[max(0, y0):min(mh, y1), max(0, x0):min(mw, x1)]
        patch = np.pad(crop, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="reflect") if (pad_l or pad_t or pad_r or pad_b) else crop

        p_left = left_lon + (x0 / max(mw - 1, 1)) * (right_lon - left_lon)
        p_right = left_lon + ((x1 - 1) / max(mw - 1, 1)) * (right_lon - left_lon)
        p_top = top_lat - (y0 / max(mh - 1, 1)) * (top_lat - bot_lat)
        p_bot = top_lat - ((y1 - 1) / max(mh - 1, 1)) * (top_lat - bot_lat)
        gt_mask = rasterize_utm_geoms([gt_gdf_utm.geometry.iloc[idx]], (p_left, p_right, p_top, p_bot), (patch_sz, patch_sz), tr_to_utm)

        for name, (fn, scale) in arms.items():
            t0 = time.time()
            im_in = fn(patch)
            pred.set_image(im_in)
            pt = np.array([[half_sz * scale, half_sz * scale]])
            masks, scores, _ = pred.predict(point_coords=pt, point_labels=np.array([1]), multimask_output=True)
            m = masks[int(np.argmax(scores))].astype(np.uint8)
            if scale != 1:
                m = cv2.resize(m, (patch_sz, patch_sz), interpolation=cv2.INTER_NEAREST)
            m = keep_seed_connected_component(m, half_sz, half_sz)
            stats[name]["time"] += time.time() - t0
            iou, dice, bf1, prec, rec = compute_metrics(m, gt_mask)
            stats[name]["iou"].append(iou)
            stats[name]["dice"].append(dice)
            stats[name]["bf1"].append(bf1)
            stats[name]["prec"].append(prec)
            stats[name]["rec"].append(rec)

        if (idx + 1) % 25 == 0:
            print(f"  Progreso: {idx + 1}/{len(gt_gdf)}")

    summary = {}
    print("\n=== RESULTADOS ABLACION v113.4.0 (CALPI N=100, 1-click SAM-HQ) ===")
    for name, s in stats.items():
        row_s = {
            "mIoU": round(float(np.mean(s["iou"])), 2),
            "Dice": round(float(np.mean(s["dice"])), 2),
            "BF1": round(float(np.mean(s["bf1"])), 2),
            "Precision": round(float(np.mean(s["prec"])), 2),
            "Recall": round(float(np.mean(s["rec"])), 2),
            "FPS": round(len(gt_gdf) / max(s["time"], 1e-6), 2),
        }
        summary[name] = row_s
        print(f"  [{name:22s}] mIoU={row_s['mIoU']:.2f}% | Dice={row_s['Dice']:.2f}% | BF1={row_s['BF1']:.2f}% | Prec={row_s['Precision']:.2f}% | Rec={row_s['Recall']:.2f}% | FPS={row_s['FPS']:.2f}")

    (HERE / "ablation_preproc_v113_4.json").write_text(json.dumps({"experimento": "v113.4.0_preproc_ablation", "device": device, "n_calpi": len(gt_gdf), "arms": summary}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK] Guardado:", HERE / "ablation_preproc_v113_4.json")


if __name__ == "__main__":
    main()
