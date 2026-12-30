# -*- coding: utf-8 -*-
"""
Micro-iteracion v113.3.0_pulido_visual (CPU local determinista, $0.00 USD):
Parte del GPKG validado de v113.2.0 sin tocar v113.2.0, v105.0.0 ni .tex, y aplica:
  1. Bosques (Capa 05): eliminacion TOTAL de solape intra-capa (0.0 m2) + _vw_poly(9.0) sin puntas picudas.
  2. Red Vial (Capa 06) + UPAs (Capa 07): buffer vial estratificado (>=250m -> 4.2m, >=100m -> 2.2m, <100m -> 1.2m).
  3. Patios y Eras (Capa 03): filtro anti-arcen (rechaza bermas viales).
  4. Etiquetado cartografico: 'Ensamble Multietapa LADM' + 17 figuras (tripticos v105 vs v113.2 vs v113.3).
"""
import json
import sys
from pathlib import Path
from typing import List

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

HERE = Path(__file__).resolve().parent
TFM_ROOT = HERE.parents[2]
V113_2_DIR = TFM_ROOT / "06_Codigo_y_Experimentos" / "experimentos" / "v113.2.0_ensamble_natural"
SRC_GPKG = V113_2_DIR / "san_andres_v113_2_ensamble_8capas.gpkg"
SRC_REP = V113_2_DIR / "gate_ab_v113_2_report.json"
OUT_GPKG = HERE / "san_andres_v113_3_pulido_8capas.gpkg"

sys.path.insert(0, str(V113_2_DIR))
sys.path.insert(0, str(HERE))

from arcnode_regularization_v113_2 import count_total_vertices, make_valid_polys
from generar_laminas_v113_3 import generate_all_17_figures


def vw_poly(pg: Polygon, thr: float = 9.0) -> Polygon:
    def _vw_r(coords, mpts=4):
        pts = list(coords[:-1])
        while len(pts) > mpts:
            n = len(pts)
            bi, ba = -1, 1e9
            for i in range(n):
                a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
                ar = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
                if ar < ba:
                    ba, bi = ar, i
            if ba >= thr:
                break
            pts.pop(bi)
        return pts + [pts[0]]

    ext = _vw_r(pg.exterior.coords, 4)
    hls = [_vw_r(r.coords, 4) for r in pg.interiors if Polygon(r).area >= 25.0]
    return make_valid(Polygon(ext, [h for h in hls if len(h) >= 4]))


def elongation_mrr(pg: Polygon) -> float:
    mrr = pg.minimum_rotated_rectangle
    if not isinstance(mrr, Polygon):
        return 1.0
    cs = list(mrr.exterior.coords)
    if len(cs) < 4:
        return 1.0
    d1 = float(np.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1]))
    d2 = float(np.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1]))
    lo, hi = min(d1, d2), max(d1, d2)
    return hi / max(lo, 1e-6)


def intra_overlap_m2(geoms: List[Polygon]) -> float:
    if not geoms:
        return 0.0
    tree = STRtree(geoms)
    ov = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            jj = int(j)
            if jj > i:
                inter = g.intersection(geoms[jj])
                if not inter.is_empty:
                    ov += inter.area
    return round(ov, 4)


def stratified_road_halfwidth(length_m: float) -> float:
    if length_m >= 250.0:
        return 4.2
    if length_m >= 100.0:
        return 2.2
    return 1.2


def main():
    assert SRC_GPKG.exists(), f"No existe {SRC_GPKG}"
    assert SRC_REP.exists(), f"No existe {SRC_REP}"

    rep_v113_2 = json.loads(SRC_REP.read_text(encoding="utf-8"))
    gate_a_calpi = rep_v113_2["gate_a_calpi"]

    layers = [
        "upas_agricolas_puras_circulo",
        "viviendas_rurales_ladm",
        "estructuras_agroindustriales",
        "patios_eras_campesinas",
        "cercos_vivos_lpis",
        "bosques_quebradas_protegidas",
        "red_vial_lpis",
        "perimetros_cuadrantes_circulares",
    ]
    gdfs = {ln: gpd.read_file(SRC_GPKG, layer=ln).to_crs("EPSG:32717") for ln in layers}

    rows = {k: [] for k in ["upas", "viviendas", "agro", "patios", "cercos", "bosques", "vias", "cuadrantes"]}
    patios_rechazados_arcen = 0
    bosques_ov_antes = intra_overlap_m2(list(gdfs["bosques_quebradas_protegidas"].geometry))
    area_vias_ha_total = 0.0

    for _, crow in gdfs["perimetros_cuadrantes_circulares"].iterrows():
        qid = crow["cuadrante_id"]
        circle = crow["geometry"]

        casas = list(gdfs["viviendas_rurales_ladm"][gdfs["viviendas_rurales_ladm"]["cuadrante_id"] == qid].geometry)
        agro = list(gdfs["estructuras_agroindustriales"][gdfs["estructuras_agroindustriales"]["cuadrante_id"] == qid].geometry)
        patios_in = list(gdfs["patios_eras_campesinas"][gdfs["patios_eras_campesinas"]["cuadrante_id"] == qid].geometry)
        cercos = list(gdfs["cercos_vivos_lpis"][gdfs["cercos_vivos_lpis"]["cuadrante_id"] == qid].geometry)
        bos_in = list(gdfs["bosques_quebradas_protegidas"][gdfs["bosques_quebradas_protegidas"]["cuadrante_id"] == qid].geometry)
        vias = list(gdfs["red_vial_lpis"][gdfs["red_vial_lpis"]["cuadrante_id"] == qid].geometry)
        upas_df = gdfs["upas_agricolas_puras_circulo"][gdfs["upas_agricolas_puras_circulo"]["cuadrante_id"] == qid]

        # 1. Buffer vial estratificado (asfalto principal mas ancho)
        road_polys = []
        for ln in vias:
            if ln.length > 1.0:
                hw = stratified_road_halfwidth(ln.length)
                road_polys.append(ln.buffer(hw, quad_segs=2).simplify(0.35, preserve_topology=True))
        road_union = make_valid(unary_union(road_polys).intersection(circle)) if road_polys else Polygon()
        road_polys_clean = make_valid_polys(road_union, min_area=4.0) if not road_union.is_empty else []
        if road_polys_clean:
            area_vias_ha_total += unary_union(road_polys_clean).area / 10000.0

        # 2. Filtro anti-arcen en patios (Capa 03)
        shoulder_band = road_union.buffer(3.5) if not road_union.is_empty else Polygon()
        shoulder_tight = road_union.buffer(2.0) if not road_union.is_empty else Polygon()
        patios_clean = []
        for p in patios_in:
            if not shoulder_band.is_empty:
                frac_in_shoulder = p.intersection(shoulder_band).area / max(p.area, 1e-6)
                is_elongated_shoulder = (elongation_mrr(p) >= 4.0) and p.intersects(shoulder_tight)
                if frac_in_shoulder >= 0.50 or is_elongated_shoulder:
                    patios_rechazados_arcen += 1
                    continue
            patios_clean.append(p)

        # 3. Bosques sin solape intra-capa + VW suave (9.0 m2)
        hard_bldg_u = make_valid(unary_union(casas + agro + patios_clean + road_polys_clean)) if (casas + agro + patios_clean + road_polys_clean) else Polygon()
        bos_cand = []
        for g in bos_in:
            for p in make_valid_polys(g, min_area=20.0):
                ps = vw_poly(p, 9.0)
                if not hard_bldg_u.is_empty and ps.intersects(hard_bldg_u):
                    ps = make_valid(ps.difference(hard_bldg_u))
                bos_cand.extend(make_valid_polys(ps.intersection(circle), min_area=20.0))
        bos_cand.sort(key=lambda pg: pg.area, reverse=True)
        occ_bos = Polygon()
        bos_clean = []
        for pg in bos_cand:
            d = make_valid(pg.difference(occ_bos)) if (not occ_bos.is_empty and pg.intersects(occ_bos)) else pg
            for cp in make_valid_polys(d, min_area=20.0):
                bos_clean.append(cp)
                occ_bos = make_valid(occ_bos.union(cp)) if not occ_bos.is_empty else cp

        # 4. Restar todas las capas duras estratificadas a UPAs (0.0 solape inter/intra-capa)
        hard_all = casas + agro + patios_clean + road_polys_clean + bos_clean
        occ_final = make_valid(unary_union(hard_all)) if hard_all else Polygon()
        q_upas = []
        for _, urow in upas_df.iterrows():
            du = urow["geometry"]
            if not occ_final.is_empty and du.intersects(occ_final) and du.intersection(occ_final).area > 1e-6:
                du = make_valid(du.difference(occ_final))
            for cu in make_valid_polys(du, min_area=150.0):
                if isinstance(cu, Polygon) and cu.interiors:
                    keep_hls = [
                        r for r in cu.interiors
                        if Polygon(r).area >= 25.0 or (not occ_final.is_empty and Polygon(r).intersection(occ_final).area > 1e-4)
                    ]
                    if len(keep_hls) != len(cu.interiors):
                        cu = make_valid(Polygon(cu.exterior, keep_hls))
                q_upas.append((urow["upa_id"], cu))
                occ_final = make_valid(occ_final.union(cu)) if not occ_final.is_empty else cu

        for uid_c, geom_c in q_upas:
            rows["upas"].append({"upa_id": uid_c, "cuadrante_id": qid, "geometry": geom_c})
        for p in casas:
            rows["viviendas"].append({"cuadrante_id": qid, "geometry": p})
        for p in agro:
            rows["agro"].append({"cuadrante_id": qid, "geometry": p})
        for p in patios_clean:
            rows["patios"].append({"cuadrante_id": qid, "geometry": p})
        for l in cercos:
            rows["cercos"].append({"cuadrante_id": qid, "geometry": l})
        for p in bos_clean:
            rows["bosques"].append({"cuadrante_id": qid, "geometry": p})
        for l in vias:
            rows["vias"].append({"cuadrante_id": qid, "geometry": l})
        rows["cuadrantes"].append({"cuadrante_id": qid, "nombre": crow["nombre"], "geometry": circle})
        print(f"  [v113.3 {qid}] viv={len(casas)} | agro={len(agro)} | patios={len(patios_clean)} | bos={len(bos_clean)} | upas={len(q_upas)}")

    if OUT_GPKG.exists():
        OUT_GPKG.unlink()
    gpd.GeoDataFrame(rows["upas"], crs="EPSG:32717").to_file(OUT_GPKG, layer="upas_agricolas_puras_circulo", driver="GPKG")
    gpd.GeoDataFrame(rows["viviendas"], crs="EPSG:32717").to_file(OUT_GPKG, layer="viviendas_rurales_ladm", driver="GPKG")
    gpd.GeoDataFrame(rows["agro"], crs="EPSG:32717").to_file(OUT_GPKG, layer="estructuras_agroindustriales", driver="GPKG")
    gpd.GeoDataFrame(rows["patios"], crs="EPSG:32717").to_file(OUT_GPKG, layer="patios_eras_campesinas", driver="GPKG")
    gpd.GeoDataFrame(rows["cercos"], crs="EPSG:32717").to_file(OUT_GPKG, layer="cercos_vivos_lpis", driver="GPKG")
    gpd.GeoDataFrame(rows["bosques"], crs="EPSG:32717").to_file(OUT_GPKG, layer="bosques_quebradas_protegidas", driver="GPKG")
    gpd.GeoDataFrame(rows["vias"], crs="EPSG:32717").to_file(OUT_GPKG, layer="red_vial_lpis", driver="GPKG")
    gpd.GeoDataFrame(rows["cuadrantes"], crs="EPSG:32717").to_file(OUT_GPKG, layer="perimetros_cuadrantes_circulares", driver="GPKG")

    # Auditoria estricta desde disco SIN make_valid encubridor
    out_gdfs = {ln: gpd.read_file(OUT_GPKG, layer=ln).to_crs("EPSG:32717") for ln in layers}
    invalid_geoms = sum(
        1 for gdf in out_gdfs.values() for g in gdf.geometry if g is None or g.is_empty or (not g.is_valid)
    )
    assert invalid_geoms == 0, f"Geometrias invalidas: {invalid_geoms}"

    upas = out_gdfs["upas_agricolas_puras_circulo"]
    viv = out_gdfs["viviendas_rurales_ladm"]
    agro = out_gdfs["estructuras_agroindustriales"]
    pat = out_gdfs["patios_eras_campesinas"]
    cer = out_gdfs["cercos_vivos_lpis"]
    bos = out_gdfs["bosques_quebradas_protegidas"]
    via = out_gdfs["red_vial_lpis"]

    geoms_u = list(upas.geometry)
    tot_area = sum(g.area for g in geoms_u)
    tree_u = STRtree(geoms_u)
    ov_upa_m2 = intra_overlap_m2(geoms_u)
    ov_bos_m2 = intra_overlap_m2(list(bos.geometry))

    def inter_poly_m2(gdf_o):
        if gdf_o.empty:
            return 0.0
        s = 0.0
        for g_o in gdf_o.geometry:
            for j in tree_u.query(g_o):
                inter = g_o.intersection(geoms_u[int(j)])
                if not inter.is_empty:
                    s += inter.area
        return round(s, 4)

    col_viv = inter_poly_m2(viv)
    col_agro = inter_poly_m2(agro)
    col_pat = inter_poly_m2(pat)
    col_bos = inter_poly_m2(bos)
    vias_cruce_m = 0.0
    for lv in via.geometry:
        for j in tree_u.query(lv):
            inter = lv.intersection(geoms_u[int(j)])
            if not inter.is_empty and inter.length > 0.01:
                vias_cruce_m += inter.length

    overlap_intra_pct = round((ov_upa_m2 / max(tot_area, 1e-6)) * 100.0, 6)
    ladm_pct = round(max(0.0, 100.0 - overlap_intra_pct - ((col_viv + col_agro + col_pat + col_bos) / max(tot_area, 1.0) * 100.0)), 4)
    bos_interiors = int(sum(len(g.interiors) if isinstance(g, Polygon) else sum(len(p.interiors) for p in g.geoms) for g in bos.geometry))

    gate_b = {
        "invalid_geoms_before_make_valid": invalid_geoms,
        "total_upas_puras": len(upas),
        "area_total_ha": round(tot_area / 10000.0, 4),
        "area_descontada_vias_ha": round(area_vias_ha_total, 4),
        "vertices_promedio_upas": round(float(np.mean([count_total_vertices(g) for g in geoms_u])), 2),
        "LADM_pct": ladm_pct,
        "overlap_intra_upa_pct": overlap_intra_pct,
        "bosques_intra_overlap_antes_m2": bosques_ov_antes,
        "bosques_intra_overlap_despues_m2": ov_bos_m2,
        "patios_rechazados_arcen": patios_rechazados_arcen,
        "colision_viviendas_m2": col_viv,
        "colision_agro_m2": col_agro,
        "colision_patios_m2": col_pat,
        "colision_bosques_riparia_m2": col_bos,
        "vias_cruce_m": round(vias_cruce_m, 4),
        "total_road_km": round(float(via.geometry.length.sum() / 1000.0), 4),
        "total_cercos_km": round(float(cer.geometry.length.sum() / 1000.0), 4),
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
    print("\n[GATE B v113.3.0 DISCO]", json.dumps(gate_b, ensure_ascii=False, indent=2))

    assert gate_b["LADM_pct"] == 100.0
    assert gate_b["overlap_intra_upa_pct"] == 0.0
    assert gate_b["bosques_intra_overlap_despues_m2"] == 0.0, f"Bosques intra-overlap != 0: {ov_bos_m2}"
    assert gate_b["colision_viviendas_m2"] == 0.0 and gate_b["colision_agro_m2"] == 0.0
    assert gate_b["colision_patios_m2"] == 0.0 and gate_b["colision_bosques_riparia_m2"] == 0.0
    assert gate_b["vias_cruce_m"] == 0.0

    # Regenerar las 17 figuras con etiquetas limpias
    generate_all_17_figures(TFM_ROOT, HERE, OUT_GPKG, gate_a_calpi)

    report = {
        "experimento": "v113.3.0_pulido_visual",
        "base": "v113.2.0_ensamble_natural",
        "vertex_ai_cost_usd": 0.0,
        "gate_a_calpi_heredado_v113_2": gate_a_calpi,
        "gate_b_san_andres": gate_b,
        "figuras_count": 17,
    }
    (HERE / "gate_ab_v113_3_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK v113.3.0] Pulido visual + 0 solape en bosques + buffer vial estratificado + 17 figuras completado.")


if __name__ == "__main__":
    main()
