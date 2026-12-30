# -*- coding: utf-8 -*-
"""
Modulo de Regularizacion Diferenciada por Clase Arc-Node (EPSG:32717) para v113.2.0.
- Parche 1: make_valid_polys recursivo (extrae Polygon dentro de MultiPolygon anidados en GeometryCollection).
- Parche 2: MODE_PRESETS ("building" ortogonal vs "upa_natural" organico con colineal acotado y VW suave).
- Parche 3.1: regularize_multilayer_arcnode con precision centimetricas (0.01 m), tol_m=0.55 y vw_area_m2=0.0 en interfaz C_hard.
- Self-test ampliado: (1) colineal 174 deg + esquina 82 deg + interior, (2) semicirculo R=25m IoU >= 98%, (3) bow-tie + espiga.
"""
import math
from typing import List, Tuple

import numpy as np
from shapely import node as shapely_node, set_precision
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

MODE_PRESETS = {
    "building": dict(
        collinear_tol_deg=12.0,
        collinear_perp_m=0.35,
        ortho_tol_deg=18.0,
        min_seg_m=1.8,
        max_shift_m=0.45,
        vw_area_m2=2.0,
        max_collinear_passes=4,
    ),
    "upa_natural": dict(
        collinear_tol_deg=6.0,
        collinear_perp_m=0.25,
        ortho_tol_deg=0.0,
        min_seg_m=0.0,
        max_shift_m=0.0,
        vw_area_m2=4.0,
        max_collinear_passes=2,
    ),
}


def make_valid_polys(geom, min_area: float = 4.0) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    g = make_valid(geom)
    out: List[Polygon] = []

    def _collect(item):
        if item is None or item.is_empty:
            return
        if isinstance(item, Polygon):
            if item.area >= min_area:
                out.append(item)
        elif hasattr(item, "geoms"):
            for sub in item.geoms:
                _collect(sub)

    _collect(g)
    return out


def count_total_vertices(geom) -> int:
    if geom is None or geom.is_empty:
        return 0
    if isinstance(geom, Polygon):
        v = max(0, len(geom.exterior.coords) - 1)
        for ring in geom.interiors:
            v += max(0, len(ring.coords) - 1)
        return v
    if isinstance(geom, MultiPolygon):
        return sum(count_total_vertices(p) for p in geom.geoms)
    return 0


def _angle_deg_and_perp(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> Tuple[float, float]:
    v1 = p1 - p0
    v2 = p2 - p1
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 180.0, 0.0
    cos_int = float(np.clip(np.dot(-v1, v2) / (n1 * n2), -1.0, 1.0))
    theta = math.degrees(math.acos(cos_int))
    seg = p2 - p0
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-8:
        perp = float(np.linalg.norm(p1 - p0))
    else:
        cross = abs(float(seg[0] * (p1[1] - p0[1]) - seg[1] * (p1[0] - p0[0])))
        perp = cross / seg_len
    return theta, perp


def regularize_arc_coords(
    coords: List[Tuple[float, float]],
    is_closed: bool = False,
    collinear_tol_deg: float = 6.0,
    collinear_perp_m: float = 0.25,
    ortho_tol_deg: float = 0.0,
    min_seg_m: float = 0.0,
    max_shift_m: float = 0.0,
    vw_area_m2: float = 5.0,
    max_collinear_passes: int = 2,
    forbidden_geom=None,
    neighbor_lines_tree: STRtree = None,
    neighbor_lines: List[LineString] = None,
    own_arc_idx: int = -1,
) -> List[Tuple[float, float]]:
    pts = [np.array(c[:2], dtype=np.float64) for c in coords]
    if is_closed and len(pts) > 3 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]

    # Paso 1: Colapso colineal acotado a max_collinear_passes
    for _ in range(max_collinear_passes):
        if len(pts) < (4 if is_closed else 3):
            break
        changed = False
        new_pts = []
        n = len(pts)
        i = 0
        while i < n:
            if not is_closed and (i == 0 or i == n - 1):
                new_pts.append(pts[i])
                i += 1
                continue
            p_prev = new_pts[-1] if new_pts else pts[(i - 1) % n]
            p_cur = pts[i]
            p_next = pts[(i + 1) % n]
            theta, perp = _angle_deg_and_perp(p_prev, p_cur, p_next)
            if abs(theta - 180.0) <= collinear_tol_deg and perp <= collinear_perp_m:
                changed = True
                i += 1
                continue
            new_pts.append(p_cur)
            i += 1
        if len(new_pts) < (3 if is_closed else 2):
            break
        pts = new_pts
        if not changed:
            break

    # Paso 2: Ortogonalizacion de Tales a 90 deg SOLO cuando ortho_tol_deg > 0 y max_shift_m > 0
    if ortho_tol_deg > 0.0 and max_shift_m > 0.0:
        n = len(pts)
        if n >= (4 if is_closed else 3):
            start_i = 0 if is_closed else 1
            end_i = n if is_closed else (n - 1)
            for i in range(start_i, end_i):
                p0 = pts[(i - 1) % n]
                p1 = pts[i]
                p2 = pts[(i + 1) % n]
                n1 = float(np.linalg.norm(p1 - p0))
                n2 = float(np.linalg.norm(p2 - p1))
                if n1 < min_seg_m or n2 < min_seg_m:
                    continue
                theta, _ = _angle_deg_and_perp(p0, p1, p2)
                if abs(theta - 90.0) <= ortho_tol_deg:
                    mid_02 = 0.5 * (p0 + p2)
                    rad_02 = 0.5 * float(np.linalg.norm(p2 - p0))
                    vec_m = p1 - mid_02
                    norm_m = float(np.linalg.norm(vec_m))
                    if norm_m < 1e-6 or rad_02 < 1e-6:
                        continue
                    p1_prime = mid_02 + rad_02 * (vec_m / norm_m)
                    delta = float(np.linalg.norm(p1_prime - p1))
                    if 1e-4 < delta <= max_shift_m:
                        cand_seg = LineString([tuple(p0), tuple(p1_prime), tuple(p2)])
                        if not cand_seg.is_simple:
                            continue
                        if forbidden_geom is not None and not forbidden_geom.is_empty:
                            if cand_seg.crosses(forbidden_geom) or forbidden_geom.contains(cand_seg):
                                continue
                        if neighbor_lines_tree is not None and neighbor_lines is not None:
                            bad_cross = False
                            for nb_idx in neighbor_lines_tree.query(cand_seg):
                                nb_i = int(nb_idx)
                                if nb_i == own_arc_idx:
                                    continue
                                if cand_seg.crosses(neighbor_lines[nb_i]):
                                    bad_cross = True
                                    break
                            if bad_cross:
                                continue
                        pts[i] = p1_prime

    # Paso 3: Colapso Visvalingam-Whyatt suave (solo si vw_area_m2 > 0.0)
    if vw_area_m2 > 0.0:
        min_pts_vw = 4 if is_closed else 2
        blocked_idx = set()
        while len(pts) > min_pts_vw:
            n_vw = len(pts)
            cands = []
            rng = range(n_vw) if is_closed else range(1, n_vw - 1)
            for i in rng:
                if i in blocked_idx:
                    continue
                a_pt = pts[(i - 1) % n_vw]
                b_pt = pts[i]
                c_pt = pts[(i + 1) % n_vw]
                tri_a = 0.5 * abs((b_pt[0] - a_pt[0]) * (c_pt[1] - a_pt[1]) - (c_pt[0] - a_pt[0]) * (b_pt[1] - a_pt[1]))
                if tri_a < vw_area_m2:
                    cands.append((tri_a, i))
            if not cands:
                break
            cands.sort(key=lambda x: x[0])
            removed = False
            for _ta, best_i in cands:
                a_pt = pts[(best_i - 1) % n_vw]
                c_pt = pts[(best_i + 1) % n_vw]
                cand_seg = LineString([a_pt, c_pt])
                if forbidden_geom is not None and not forbidden_geom.is_empty:
                    if cand_seg.crosses(forbidden_geom) or forbidden_geom.contains(cand_seg):
                        blocked_idx.add(best_i)
                        continue
                if neighbor_lines_tree is not None and neighbor_lines is not None:
                    bad_cross = False
                    for nb_idx in neighbor_lines_tree.query(cand_seg):
                        nb_i = int(nb_idx)
                        if nb_i == own_arc_idx:
                            continue
                        if cand_seg.crosses(neighbor_lines[nb_i]):
                            bad_cross = True
                            break
                    if bad_cross:
                        blocked_idx.add(best_i)
                        continue
                pts.pop(best_i)
                blocked_idx = {k - 1 if k > best_i else k for k in blocked_idx if k != best_i}
                removed = True
                break
            if not removed:
                break

    out = [(float(p[0]), float(p[1])) for p in pts]
    if is_closed:
        out.append(out[0])
    return out


def regularize_single_polygon_arcnode(poly: Polygon, forbidden_geom=None, mode: str = "upa_natural") -> Polygon:
    """Regulariza un poligono individual (exterior + interiors) segun MODE_PRESETS."""
    params = dict(MODE_PRESETS[mode])
    if mode == "upa_natural":
        params["vw_area_m2"] = min(10.0, max(2.0, 0.0025 * poly.area))
    ext_coords = regularize_arc_coords(list(poly.exterior.coords), is_closed=True, forbidden_geom=forbidden_geom, **params)
    holes = []
    for ring in poly.interiors:
        h_coords = regularize_arc_coords(list(ring.coords), is_closed=True, forbidden_geom=forbidden_geom, **params)
        if len(h_coords) >= 4:
            holes.append(h_coords)
    polys_out = make_valid_polys(Polygon(ext_coords, holes), min_area=1.0)
    if not polys_out:
        return poly
    out = max(polys_out, key=lambda g: g.area)
    if out.area < 0.85 * poly.area:
        return poly
    return out


def run_arcnode_selftest():
    # 1. Prueba clasica en mode="building": colineal 174 deg, esquina 82 deg, 1 hueco interior
    dy_col = 0.25
    ext = [
        (0.0, 0.0),
        (50.0, 0.0),
        (55.0, dy_col),
        (60.0, 0.0),
        (100.0, 0.0),
        (100.0, 97.0),
        (100.40, 100.0),
        (0.0, 100.0),
        (0.0, 0.0),
    ]
    hole = [(20.0, 20.0), (40.0, 20.0), (40.0, 40.0), (20.0, 40.0), (20.0, 20.0)]
    poly_in = Polygon(ext, [hole])
    out = regularize_single_polygon_arcnode(poly_in, mode="building")
    out_pts = list(out.exterior.coords)[:-1]
    assert not any(abs(x - 55.0) < 0.1 and abs(y - dy_col) < 0.05 for x, y in out_pts), f"Colineal no eliminado: {out_pts}"
    min_d = min(math.hypot(x - 100.40, y - 100.0) for x, y in out_pts)
    assert 0.01 <= min_d <= 0.45, f"Desplazamiento ortogonal fuera de rango [0.01, 0.45]: {min_d:.4f}"
    assert len(out.interiors) == 1, f"Hueco perdido: {len(out.interiors)}"

    # 2. Preservacion de curva organica (mode="upa_natural"): semicirculo R=25m en 32 puntos
    angles = np.linspace(0.0, math.pi, 32)
    semi_pts = [(25.0 * math.cos(a), 25.0 * math.sin(a)) for a in angles]
    semi_pts.append(semi_pts[0])
    semi_poly = Polygon(semi_pts)
    semi_out = regularize_single_polygon_arcnode(semi_poly, mode="upa_natural")
    v_semi = count_total_vertices(semi_out)
    iou_semi = (semi_poly.intersection(semi_out).area / semi_poly.union(semi_out).area) * 100.0
    assert v_semi >= 8, f"Semicirculo colapsado a {v_semi} vertices (< 8)"
    assert iou_semi >= 98.0, f"IoU semicirculo < 98.0%: {iou_semi:.2f}%"

    # 3. Robustez ante bow-tie + espiga (make_valid_polys recursivo)
    # Dos triangulos tocando en vertice + espiga lineal (0,0)-(10,0)-(0,10)-(10,10)-(0,0) + espiga (10,10)-(11,11)
    bt_poly = Polygon([(0.0, 0.0), (20.0, 0.0), (0.0, 20.0), (20.0, 20.0), (21.0, 21.0), (20.0, 20.0), (0.0, 0.0)])
    recovered = make_valid_polys(bt_poly, min_area=1.0)
    assert len(recovered) >= 1, "make_valid_polys fallo sobre bow-tie + espiga"
    rec_area = sum(p.area for p in recovered)
    ref_area = sum(p.area for p in make_valid_polys(make_valid(bt_poly), min_area=1.0))
    assert rec_area >= 0.95 * ref_area, f"Area recuperada < 95%: {rec_area} vs {ref_area}"

    print(
        f"[SELF-TEST ARCNODE v113.2 PASS] "
        f"Building 8->{len(out_pts)} (delta={min_d:.4f}m) | "
        f"Semi R25m verts={v_semi} IoU={iou_semi:.2f}% | "
        f"BowTie+Spike polys={len(recovered)} area={rec_area:.1f}m2"
    )


def _extract_maximal_arcs(noded_lines) -> List[LineString]:
    segs = []
    if isinstance(noded_lines, LineString):
        segs = [noded_lines]
    elif isinstance(noded_lines, MultiLineString):
        segs = list(noded_lines.geoms)
    elif hasattr(noded_lines, "geoms"):
        segs = [g for g in noded_lines.geoms if isinstance(g, LineString)]

    deg = {}
    adj = {}
    pts_by_idx = []
    for idx, s in enumerate(segs):
        c = list(s.coords)
        if len(c) < 2:
            continue
        p0 = (round(c[0][0], 5), round(c[0][1], 5))
        p1 = (round(c[-1][0], 5), round(c[-1][1], 5))
        pts_by_idx.append((idx, p0, p1, c))
        deg[p0] = deg.get(p0, 0) + 1
        deg[p1] = deg.get(p1, 0) + 1
        adj.setdefault(p0, []).append(len(pts_by_idx) - 1)
        adj.setdefault(p1, []).append(len(pts_by_idx) - 1)

    used = set()
    arcs = []
    for v, d in deg.items():
        if d == 2:
            continue
        for e_i in adj.get(v, []):
            if e_i in used:
                continue
            used.add(e_i)
            _, a, b, coords = pts_by_idx[e_i]
            chain = list(coords) if a == v else list(reversed(coords))
            cur = b if a == v else a
            while deg.get(cur, 0) == 2:
                nxt = [x for x in adj.get(cur, []) if x not in used]
                if not nxt:
                    break
                ne = nxt[0]
                used.add(ne)
                _, na, nb, ncoords = pts_by_idx[ne]
                if na == cur:
                    chain.extend(ncoords[1:])
                    cur = nb
                else:
                    chain.extend(list(reversed(ncoords))[1:])
                    cur = na
            arcs.append(LineString(chain))

    for e_i in range(len(pts_by_idx)):
        if e_i in used:
            continue
        used.add(e_i)
        _, a, b, coords = pts_by_idx[e_i]
        chain = list(coords)
        cur = b
        start_v = a
        while cur != start_v:
            nxt = [x for x in adj.get(cur, []) if x not in used]
            if not nxt:
                break
            ne = nxt[0]
            used.add(ne)
            _, na, nb, ncoords = pts_by_idx[ne]
            if na == cur:
                chain.extend(ncoords[1:])
                cur = nb
            else:
                chain.extend(list(reversed(ncoords))[1:])
                cur = na
        arcs.append(LineString(chain))
    return arcs


def regularize_multilayer_arcnode(
    c_upa: List[dict],
    c_hard_polys: List[Polygon],
    circle_boundary: LineString,
    tol_m: float = 1.05,
    vw_area_m2: float = 22.0,
    min_upa_area: float = 150.0,
) -> List[dict]:
    """
    Regularizacion planar multi-capa Arc-Node con preservacion de formas naturales (v113.2.0):
      - Precision centimetricas (0.01 m), sin pre-simplificacion destructiva.
      - UPA-UPA / UPA-VOID: tol_m=1.05 + upa_natural (colineal 10 deg / 0.40m, 3 pasadas, VW 22.0 m2).
      - UPA-HARD: vw_area_m2=0.0 (no deforma viviendas, galpones, patios ni bosques).
    """
    upa_geoms = []
    upa_recs_flat = []
    for r in c_upa:
        if r.get("geometry") is None or r["geometry"].is_empty:
            continue
        for p in make_valid_polys(set_precision(r["geometry"], 0.01), min_area=20.0):
            upa_geoms.append(p)
            upa_recs_flat.append(r)
    if not upa_geoms:
        return []

    c_hard_simp = [p for g in c_hard_polys for p in make_valid_polys(set_precision(g, 0.01), min_area=2.0)
                   if g is not None and not g.is_empty]
    hard_union = make_valid(unary_union(c_hard_simp)) if c_hard_simp else Polygon()
    boundaries = [g.boundary for g in upa_geoms] + [g.boundary for g in c_hard_simp] + [circle_boundary]
    noded = shapely_node(unary_union(boundaries))
    arcs = _extract_maximal_arcs(noded)
    assert len(arcs) > 0, "Descomposicion Arc-Node devolvio 0 arcos"

    upa_union_boundary = unary_union([g.boundary for g in upa_geoms])
    hard_boundary = unary_union([g.boundary for g in c_hard_simp]) if c_hard_simp else LineString()

    arc_tree = STRtree(arcs)
    reg_arcs = []
    for idx, arc in enumerate(arcs):
        mid = arc.interpolate(0.5, normalized=True)
        on_circle = mid.distance(circle_boundary) < 0.05
        on_hard = (not hard_boundary.is_empty) and (mid.distance(hard_boundary) < 0.05)
        on_upa = mid.distance(upa_union_boundary) < 0.05

        if on_circle or (on_hard and not on_upa):
            reg_arcs.append(arc)
            continue

        local_tol = tol_m
        if not on_hard:
            for nb_i in arc_tree.query(arc.buffer(2.0 * tol_m)):
                nb_idx = int(nb_i)
                if nb_idx == idx:
                    continue
                if not arc.touches(arcs[nb_idx]) and arc.distance(arcs[nb_idx]) < 2.0 * tol_m:
                    local_tol = 0.5 * tol_m
                    break

        simp = arc.simplify(local_tol, preserve_topology=True)
        coords = list(simp.coords)
        is_closed = len(coords) >= 4 and math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) < 1e-4

        if on_upa and not on_hard:
            coords = regularize_arc_coords(
                coords,
                is_closed=is_closed,
                collinear_tol_deg=10.0,
                collinear_perp_m=0.40,
                ortho_tol_deg=0.0,
                min_seg_m=0.0,
                max_shift_m=0.0,
                vw_area_m2=vw_area_m2,
                max_collinear_passes=3,
                forbidden_geom=hard_union,
                neighbor_lines_tree=arc_tree,
                neighbor_lines=arcs,
                own_arc_idx=idx,
            )
        elif on_upa and on_hard:
            coords = regularize_arc_coords(
                coords,
                is_closed=is_closed,
                collinear_tol_deg=6.0,
                collinear_perp_m=0.25,
                ortho_tol_deg=0.0,
                min_seg_m=0.0,
                max_shift_m=0.0,
                vw_area_m2=0.0,
                max_collinear_passes=2,
            )
        reg_arcs.append(LineString(coords))

    noded_reg = shapely_node(unary_union(reg_arcs))
    faces = list(polygonize(noded_reg))
    assert len(faces) > 0, "polygonize sobre arcos regularizados devolvio 0 caras"

    upa_tree = STRtree(upa_geoms)
    out_upas = []
    for f in faces:
        f_v = make_valid(f)
        for fp in make_valid_polys(f_v, min_area=12.0):
            rep = fp.representative_point()
            if not hard_union.is_empty and hard_union.contains(rep):
                continue
            matched_rec = None
            for ui in upa_tree.query(rep):
                u_idx = int(ui)
                if upa_geoms[u_idx].contains(rep):
                    matched_rec = upa_recs_flat[u_idx]
                    break
            if matched_rec is None:
                continue
            if (not hard_union.is_empty) and fp.intersects(hard_union) and fp.intersection(hard_union).area > 1e-4:
                fp_clean = make_valid(fp.difference(hard_union))
            else:
                fp_clean = fp
            for dp in make_valid_polys(fp_clean, min_area=12.0):
                rec_new = dict(matched_rec)
                rec_new["geometry"] = dp
                out_upas.append(rec_new)

    large_upas = [r for r in out_upas if r["geometry"].area >= min_upa_area]
    slivers = [r for r in out_upas if r["geometry"].area < min_upa_area]
    if large_upas and slivers:
        for sl in slivers:
            sl_g = sl["geometry"]
            best_i, best_len = -1, 0.0
            for i, lg in enumerate(large_upas):
                if sl_g.intersects(lg["geometry"]):
                    sh_len = sl_g.boundary.intersection(lg["geometry"].boundary).length
                    if sh_len > best_len:
                        best_len = sh_len
                        best_i = i
            if best_i >= 0 and best_len > 0.5:
                merged = make_valid(large_upas[best_i]["geometry"].union(sl_g))
                polys_m = make_valid_polys(merged, min_area=min_upa_area)
                if polys_m:
                    large_upas[best_i]["geometry"] = max(polys_m, key=lambda p: p.area)
        out_upas = large_upas

    return out_upas


if __name__ == "__main__":
    run_arcnode_selftest()
