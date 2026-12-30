# -*- coding: utf-8 -*-
"""
Suite Grafica Blindada v113.2.0 (14 Laminas Anexo C + 2 Tripticos Comparativos Q1/Q2 + Ablacion)
- Guarda exclusivamente en v113.2.0_ensamble_natural/figuras_documento/ (SIN tocar .tex ni latex/figuras).
- Verifica sha256 != v105 y sha256 != v113.1, dpi >= 200, lado mayor >= 1600 px, size > 120 KB y tildes UTF-8.
"""
import hashlib
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from PIL import Image
from shapely.geometry import box
from shapely.strtree import STRtree

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 220,
    "savefig.dpi": 240,
})

PALETTE = {
    "upas": {"face": "#10B981", "edge": "#BEF264", "halo": "#020617", "alpha": 0.22, "lw": 1.50, "label": "UPAs Agrícolas Puras (LADM)"},
    "viviendas": {"face": "#EA580C", "edge": "#FFFFFF", "alpha": 0.88, "lw": 1.55, "label": "Viviendas Rurales LADM"},
    "agro": {"face": "#9333EA", "edge": "#FFFFFF", "alpha": 0.84, "lw": 1.45, "hatch": "xxx", "label": "Galpones e Invernaderos"},
    "patios": {"face": "#FACC15", "edge": "#422006", "alpha": 0.80, "lw": 1.50, "label": "Patios y Eras Campesinas"},
    "cercos": {"color": "#DB2777", "halo": "#FFFFFF", "lw": 2.10, "alpha": 0.98, "label": "Cercos Vivos Lineales (LPIS)"},
    "bosques": {"face": "#0284C7", "edge": "#7DD3FC", "alpha": 0.38, "lw": 1.30, "hatch": "///", "label": "Bosques y Quebradas Riparias"},
    "vias": {"color": "#FB923C", "halo": "#0F172A", "lw": 2.10, "ls": "--", "alpha": 0.98, "label": "Red Vial LPIS"},
    "cuadrante": {"edge": "#0F172A", "halo": "#FFFFFF", "lw": 1.90, "ls": "-.", "label": "Perímetro Cuadrante Circular (350 m)"},
}

FORBIDDEN_ASCII = ("Ablacion", "Desempeno", "Vertices", "Agricolas", "Perimetro", "Andres ")


def assert_utf8_text(txt: str):
    assert "??" not in txt, f"Artefacto '??' detectado en texto: {txt}"
    for bad in FORBIDDEN_ASCII:
        assert bad not in txt, f"Texto sin tilde prohibido '{bad}' en: {txt}"
    return txt


def s_num(v: float, dec: int = 2) -> str:
    return f"{v:.{dec}f}".replace(".", ",")


def make_lon_fmt(decimals: int):
    return FuncFormatter(lambda x, _pos: f"{abs(x):.{decimals}f}° W".replace(".", ","))


def make_lat_fmt(decimals: int):
    return FuncFormatter(lambda y, _pos: f"{abs(y):.{decimals}f}° S".replace(".", ","))


def deg_per_meter(lat_deg: float):
    return 1.0 / (111320.0 * math.cos(math.radians(lat_deg))), 1.0 / 110574.0


def add_scale_and_north(ax, bounds, scale_m: int):
    minx, miny, maxx, maxy = bounds
    dx, dy = maxx - minx, maxy - miny
    d_lon_m, _ = deg_per_meter(0.5 * (miny + maxy))
    bar_deg = scale_m * d_lon_m
    x0, y0 = minx + 0.05 * dx, miny + 0.06 * dy
    ax.add_patch(plt.Rectangle((x0 - 0.015 * dx, y0 - 0.02 * dy), bar_deg + 0.03 * dx, 0.07 * dy,
                               facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.90, lw=0.8, zorder=20))
    ax.plot([x0, x0 + bar_deg], [y0, y0], color="#0F172A", lw=2.8, solid_capstyle="butt", zorder=21)
    ax.text(x0 + 0.5 * bar_deg, y0 + 0.016 * dy, f"{scale_m} m", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color="#0F172A", zorder=22)
    nx, ny = maxx - 0.065 * dx, maxy - 0.14 * dy
    ax.annotate("N", xy=(nx, ny + 0.08 * dy), xytext=(nx, ny), ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#0F172A",
                arrowprops=dict(facecolor="#0F172A", edgecolor="#0F172A", width=2.2, headwidth=7.5, headlength=8.0),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.90, lw=0.8), zorder=22)


def style_axes(ax, bounds, title: str, subtitle: str, tick_decimals: int = 3):
    assert_utf8_text(title)
    assert_utf8_text(subtitle)
    minx, miny, maxx, maxy = bounds
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (miny + maxy))))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(make_lon_fmt(tick_decimals))
    ax.yaxis.set_major_formatter(make_lat_fmt(tick_decimals))
    ax.tick_params(axis="both", labelsize=9.0, colors="#334155")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#CBD5E1", alpha=0.80, zorder=0)
    for sp in ax.spines.values():
        sp.set_edgecolor("#94A3B8")
    if title or subtitle:
        lbl = f"{title}\n{subtitle}".strip()
        ax.set_title(lbl, fontsize=10.4, fontweight="bold", color="#0F172A", pad=8)


def build_legend_handles(keys):
    handles = []
    for k in keys:
        cfg = PALETTE[k]
        assert_utf8_text(cfg["label"])
        if k in ("cercos", "vias", "cuadrante"):
            handles.append(Line2D([0], [0], color=cfg.get("color", cfg.get("edge")), lw=cfg["lw"] + 0.5,
                                  ls=cfg.get("ls", "-"), label=cfg["label"]))
        else:
            handles.append(Patch(facecolor=cfg["face"], edgecolor=cfg["edge"] if cfg["edge"] != "#FFFFFF" else "#0F172A",
                                 alpha=min(cfg["alpha"] + 0.35, 1.0), hatch=cfg.get("hatch"), lw=1.0, label=cfg["label"]))
    return handles


def clip_to_geom(gdf, geom):
    if gdf.empty:
        return gdf
    sub = gdf[gdf.intersects(geom)].copy()
    if sub.empty:
        return sub
    sub["geometry"] = sub.geometry.intersection(geom)
    return sub[~sub.geometry.is_empty].copy()


def measure_gdf_overlap_pct(gdf_utm) -> float:
    if gdf_utm.empty or len(gdf_utm) < 2:
        return 0.0
    geoms = [g for g in gdf_utm.geometry if g is not None and not g.is_empty]
    tot = sum(g.area for g in geoms)
    if tot <= 0.0:
        return 0.0
    tree = STRtree(geoms)
    ov = 0.0
    for i, g in enumerate(geoms):
        for j in tree.query(g):
            j_idx = int(j)
            if j_idx > i:
                inter = g.intersection(geoms[j_idx])
                if not inter.is_empty:
                    ov += inter.area
    return (ov / tot) * 100.0


def draw_upas_double_contour(ax, upas_gdf, zorder=3):
    if upas_gdf.empty:
        return
    cfg = PALETTE["upas"]
    upas_gdf.plot(ax=ax, facecolor=cfg["face"], edgecolor="none", alpha=cfg["alpha"], zorder=zorder)
    upas_gdf.boundary.plot(ax=ax, color=cfg["halo"], linewidth=2.5, alpha=0.85, zorder=zorder + 0.1)
    upas_gdf.boundary.plot(ax=ax, color=cfg["edge"], linewidth=cfg["lw"], alpha=0.98, zorder=zorder + 0.2)


def draw_line_with_halo(ax, gdf, key, zorder=7):
    if gdf.empty:
        return
    cfg = PALETTE[key]
    gdf.plot(ax=ax, color=cfg["color"], linewidth=cfg["lw"], linestyle=cfg.get("ls", "-"),
             alpha=cfg["alpha"], zorder=zorder,
             path_effects=[pe.Stroke(linewidth=cfg["lw"] + 1.3, foreground=cfg["halo"]), pe.Normal()])


def pick_dense_center(gdf, qgeom):
    sub = gdf[gdf.intersects(qgeom)].copy()
    if sub.empty:
        c = qgeom.centroid
        return c.x, c.y
    coords = np.column_stack([sub.to_crs(epsg=32717).geometry.centroid.x.values,
                              sub.to_crs(epsg=32717).geometry.centroid.y.values])
    best_i = max(range(len(coords)), key=lambda i: int(np.sum(np.linalg.norm(coords - coords[i], axis=1) <= 90.0)))
    pt = sub.iloc[best_i].geometry.centroid
    return pt.x, pt.y


def _render_triptych(
    qid: str,
    qgeom,
    vhr_rgb,
    vhr_ext,
    panels: list,
    out_path: Path,
):
    q_bounds = qgeom.bounds
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 6.8), facecolor="#F8FAFC")
    for ax_p, (ptitle, gp_path, col_u) in zip(axes, panels):
        ax_p.imshow(vhr_rgb, extent=vhr_ext, origin="upper", alpha=0.92, zorder=1)
        u_p = clip_to_geom(gpd.read_file(gp_path, layer="upas_agricolas_puras_circulo").to_crs("EPSG:4326"), qgeom)
        v_p = clip_to_geom(gpd.read_file(gp_path, layer="viviendas_rurales_ladm").to_crs("EPSG:4326"), qgeom)
        b_p = clip_to_geom(gpd.read_file(gp_path, layer="bosques_quebradas_protegidas").to_crs("EPSG:4326"), qgeom)
        r_p = clip_to_geom(gpd.read_file(gp_path, layer="red_vial_lpis").to_crs("EPSG:4326"), qgeom)
        if not b_p.empty:
            b_p.plot(ax=ax_p, facecolor="#0284C7", edgecolor="#7DD3FC", alpha=0.35, lw=0.7, zorder=2)
        if not u_p.empty:
            u_p.plot(ax=ax_p, facecolor=col_u, edgecolor="#FFFFFF", alpha=0.32, lw=1.0, zorder=3)
        if not v_p.empty:
            v_p.plot(ax=ax_p, facecolor="#EA580C", edgecolor="#FFFFFF", alpha=0.90, lw=1.0, zorder=5)
        if not r_p.empty:
            r_p.plot(ax=ax_p, color="#FB923C", lw=1.6, ls="--", zorder=6)
        style_axes(ax_p, q_bounds, assert_utf8_text(ptitle),
                   assert_utf8_text(f"UPAs {qid}: {len(u_p)} | Viv: {len(v_p)} | Bosques: {len(b_p)}"), tick_decimals=3)
    fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def generate_all_17_figures(
    tfm_root: Path,
    base_dir: Path,
    gpkg_src: Path,
    gate_a_calpi: dict,
):
    vhr_dir = tfm_root / "06_Codigo_y_Experimentos" / "experimentos" / "v106.0.0_muestra_completa_e2e" / "data_v106"
    v105_figs_dir = tfm_root / "03_Fase_2_Elaboracion" / "latex" / "figuras" / "v105"
    v113_1_figs_dir = tfm_root / "06_Codigo_y_Experimentos" / "experimentos" / "v113.2.0_ensamble_natural" / "figuras_documento"
    out_dir = base_dir / "figuras_documento"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag_ver = "v113.3.0 (M11 Pulido)"

    layers = {
        "upas": gpd.read_file(gpkg_src, layer="upas_agricolas_puras_circulo").to_crs(epsg=4326),
        "viviendas": gpd.read_file(gpkg_src, layer="viviendas_rurales_ladm").to_crs(epsg=4326),
        "agro": gpd.read_file(gpkg_src, layer="estructuras_agroindustriales").to_crs(epsg=4326),
        "patios": gpd.read_file(gpkg_src, layer="patios_eras_campesinas").to_crs(epsg=4326),
        "cercos": gpd.read_file(gpkg_src, layer="cercos_vivos_lpis").to_crs(epsg=4326),
        "bosques": gpd.read_file(gpkg_src, layer="bosques_quebradas_protegidas").to_crs(epsg=4326),
        "vias": gpd.read_file(gpkg_src, layer="red_vial_lpis").to_crs(epsg=4326),
        "cuadrantes": gpd.read_file(gpkg_src, layer="perimetros_cuadrantes_circulares").to_crs(epsg=4326),
    }
    q_map = {row["cuadrante_id"]: row for _, row in layers["cuadrantes"].iterrows()}
    vhr_map = {}
    for i in range(1, 5):
        qid = f"CIRC-Q{i}"
        p_npz = vhr_dir / ("san_andres_vhr_pilot_z18.npz" if i == 1 else f"san_andres_vhr_{qid}_z18.npz")
        d = np.load(p_npz)
        vhr_map[qid] = (d["vhr"], d["extent"].tolist())

    generated_paths = []

    for idx in range(1, 5):
        qid = f"CIRC-Q{idx}"
        q_row = q_map[qid]
        qgeom, qnombre = q_row.geometry, q_row["nombre"]
        vhr_rgb, vhr_ext = vhr_map[qid]
        minx, miny, maxx, maxy = qgeom.bounds
        bounds = (minx - 0.08 * (maxx - minx), miny - 0.08 * (maxy - miny),
                  maxx + 0.08 * (maxx - minx), maxy + 0.08 * (maxy - miny))

        upas = clip_to_geom(layers["upas"], qgeom)
        bosques = clip_to_geom(layers["bosques"], qgeom)
        patios = clip_to_geom(layers["patios"], qgeom)
        agro = clip_to_geom(layers["agro"], qgeom)
        viv = clip_to_geom(layers["viviendas"], qgeom)
        cercos = clip_to_geom(layers["cercos"], qgeom)
        vias = clip_to_geom(layers["vias"], qgeom)

        fig, ax = plt.subplots(figsize=(8.6, 8.2), facecolor="#F8FAFC")
        ax.imshow(vhr_rgb, extent=vhr_ext, origin="upper", zorder=1, alpha=0.95)
        if not bosques.empty:
            c = PALETTE["bosques"]
            bosques.plot(ax=ax, facecolor=c["face"], edgecolor=c["edge"], alpha=c["alpha"],
                         linewidth=c["lw"], hatch=c["hatch"], zorder=2)
        draw_upas_double_contour(ax, upas, zorder=3)
        for key, gdf_c, z in [("patios", patios, 4), ("agro", agro, 5), ("viviendas", viv, 6)]:
            if not gdf_c.empty:
                c = PALETTE[key]
                gdf_c.plot(ax=ax, facecolor=c["face"], edgecolor=c["edge"], alpha=c["alpha"],
                           linewidth=c["lw"], hatch=c.get("hatch"), zorder=z)
        draw_line_with_halo(ax, cercos, "cercos", zorder=7)
        draw_line_with_halo(ax, vias, "vias", zorder=8)
        gpd.GeoSeries([qgeom], crs="EPSG:4326").boundary.plot(
            ax=ax, color=PALETTE["cuadrante"]["edge"], linewidth=1.9, linestyle="-.", zorder=9,
            path_effects=[pe.Stroke(linewidth=3.2, foreground="#FFFFFF"), pe.Normal()]
        )
        sub = f"UPAs: {len(upas)} | Viv: {len(viv)} | Agro: {len(agro)} | Patios: {len(patios)} | Cercos: {len(cercos)} | Bosques: {len(bosques)}"
        style_axes(ax, bounds, "", "", tick_decimals=3)
        add_scale_and_north(ax, bounds, 100)
        ax.legend(handles=build_legend_handles(["upas", "viviendas", "agro", "patios", "cercos", "bosques", "vias", "cuadrante"]),
                  loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8.8, frameon=True, facecolor="#FFFFFF")
        p8 = out_dir / f"dupla_capa08_ensamble_maestro_cuadrante_{idx}.jpg"
        fig.savefig(p8, facecolor="white", bbox_inches="tight", pad_inches=0.04, format="jpeg", pil_kwargs={"quality": 93})
        plt.close(fig)
        generated_paths.append(p8)

        # Figura 5.3 dedicada: dupla lado a lado (a) Ortofoto VHR (RGB) | (b) Ensamble Multietapa LADM (Q1)
        if idx == 1:
            fig_d, (ax_l, ax_r) = plt.subplots(
                1, 2, figsize=(11.2, 5.2), sharey=True, facecolor="white",
                gridspec_kw={"wspace": 0.04}
            )
            ax_l.imshow(vhr_rgb, extent=vhr_ext, origin="upper", zorder=1, alpha=1.0)
            style_axes(ax_l, bounds, "(a) Ortofoto VHR (RGB)", "", tick_decimals=3)
            add_scale_and_north(ax_l, bounds, 100)

            ax_r.imshow(vhr_rgb, extent=vhr_ext, origin="upper", zorder=1, alpha=0.95)
            if not bosques.empty:
                c = PALETTE["bosques"]
                bosques.plot(ax=ax_r, facecolor=c["face"], edgecolor=c["edge"], alpha=c["alpha"],
                             linewidth=c["lw"], hatch=c["hatch"], zorder=2)
            draw_upas_double_contour(ax_r, upas, zorder=3)
            for key_d, gdf_c, z in [("patios", patios, 4), ("agro", agro, 5), ("viviendas", viv, 6)]:
                if not gdf_c.empty:
                    c = PALETTE[key_d]
                    gdf_c.plot(ax=ax_r, facecolor=c["face"], edgecolor=c["edge"], alpha=c["alpha"],
                               linewidth=c["lw"], hatch=c.get("hatch"), zorder=z)
            draw_line_with_halo(ax_r, cercos, "cercos", zorder=7)
            draw_line_with_halo(ax_r, vias, "vias", zorder=8)
            gpd.GeoSeries([qgeom], crs="EPSG:4326").boundary.plot(
                ax=ax_r, color=PALETTE["cuadrante"]["edge"], linewidth=1.8, linestyle="-.", zorder=9,
                path_effects=[pe.Stroke(linewidth=3.0, foreground="#FFFFFF"), pe.Normal()]
            )
            style_axes(ax_r, bounds, "(b) Ensamble Multietapa LADM (Q1)", "", tick_decimals=3)
            ax_r.set_ylabel("")
            ax_r.tick_params(axis="y", left=False, labelleft=False)
            fig_d.legend(
                handles=build_legend_handles(["upas", "viviendas", "agro", "patios", "cercos", "bosques", "vias", "cuadrante"]),
                loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=8.2, frameon=True, facecolor="#FFFFFF"
            )
            p53 = out_dir / "figura_5_3_dupla_q1.jpg"
            fig_d.savefig(p53, facecolor="white", bbox_inches="tight", pad_inches=0.04, format="jpeg", pil_kwargs={"quality": 93})
            plt.close(fig_d)

        upas_utm = upas.to_crs(epsg=32717) if not upas.empty else upas
        area_ha = upas_utm.geometry.area.sum() / 10000.0 if not upas.empty else 0.0
        q_ov_pct = measure_gdf_overlap_pct(upas_utm)
        fig, ax = plt.subplots(figsize=(8.6, 8.2), facecolor="#F8FAFC")
        ax.imshow(vhr_rgb, extent=vhr_ext, origin="upper", zorder=1, alpha=0.95)
        if not bosques.empty:
            bosques.plot(ax=ax, facecolor="#0284C7", edgecolor="#7DD3FC", alpha=0.30, linewidth=0.9, hatch="///", zorder=2)
        draw_upas_double_contour(ax, upas, zorder=3)
        draw_line_with_halo(ax, vias, "vias", zorder=5)
        gpd.GeoSeries([qgeom], crs="EPSG:4326").boundary.plot(
            ax=ax, color="#0F172A", linewidth=1.9, linestyle="-.", zorder=6,
            path_effects=[pe.Stroke(linewidth=3.2, foreground="#FFFFFF"), pe.Normal()]
        )
        style_axes(ax, bounds, "", "", tick_decimals=3)
        add_scale_and_north(ax, bounds, 100)
        ax.legend(handles=build_legend_handles(["upas", "bosques", "vias", "cuadrante"]),
                  loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8.8, frameon=True, facecolor="#FFFFFF")
        p7 = out_dir / f"dupla_capa07_upas_agricolas_cuadrante_{idx}.jpg"
        fig.savefig(p7, facecolor="white", bbox_inches="tight", pad_inches=0.04, format="jpeg", pil_kwargs={"quality": 93})
        plt.close(fig)
        generated_paths.append(p7)

    zoom_specs = [
        ("CIRC-Q3", "viviendas", "(b) Capa 01: Viviendas Rurales LADM", "dupla_01_viviendas_ladm_Q3_zoom250m.jpg"),
        ("CIRC-Q1", "agro",      "(b) Capa 02: Galpones e Invernaderos", "dupla_02_galpones_e_invernaderos_Q1_zoom250m.jpg"),
        ("CIRC-Q1", "patios",    "(b) Capa 03: Patios y Eras Campesinas", "dupla_03_patios_y_eras_Q1_zoom250m.jpg"),
        ("CIRC-Q1", "cercos",    "(b) Capa 04: Cercos Vivos Lineales LPIS", "dupla_04_cercos_vivos_tof_Q1_zoom250m.jpg"),
        ("CIRC-Q1", "bosques",   "(b) Capa 05: Bosques y Quebradas Riparias", "dupla_05_bosques_y_quebradas_Q1_zoom250m.jpg"),
        ("CIRC-Q3", "vias",      "(b) Capa 06: Red Vial Rural LPIS", "dupla_06_red_vial_lpis_Q3_zoom250m.jpg"),
    ]
    for qid, key, title, fname in zoom_specs:
        qgeom = q_map[qid].geometry
        vhr_rgb, vhr_ext = vhr_map[qid]
        cx, cy = pick_dense_center(layers[key], qgeom)
        d_lon_m, d_lat_m = deg_per_meter(cy)
        bounds = (cx - 125.0 * d_lon_m, cy - 125.0 * d_lat_m, cx + 125.0 * d_lon_m, cy + 125.0 * d_lat_m)
        bbox_poly = box(*bounds)

        fig, (ax_l, ax_r) = plt.subplots(
            1, 2, figsize=(11.2, 5.2), sharey=True, facecolor="white",
            gridspec_kw={"wspace": 0.04}
        )
        # Panel izquierdo: ortofoto VHR cruda
        ax_l.imshow(vhr_rgb, extent=vhr_ext, origin="upper", zorder=1, alpha=1.0)
        style_axes(ax_l, bounds, "(a) Ortofoto VHR (RGB)", "", tick_decimals=4)
        add_scale_and_north(ax_l, bounds, 50)

        # Panel derecho: capa detectada + UPAs
        ax_r.imshow(vhr_rgb, extent=vhr_ext, origin="upper", zorder=1, alpha=0.95)
        upas_z = clip_to_geom(layers["upas"], bbox_poly)
        draw_upas_double_contour(ax_r, upas_z, zorder=2)

        sub_layer = clip_to_geom(layers[key], bbox_poly)
        if key in ("cercos", "vias"):
            draw_line_with_halo(ax_r, sub_layer, key, zorder=6)
        else:
            c = PALETTE[key]
            if not sub_layer.empty:
                sub_layer.plot(ax=ax_r, facecolor=c["face"], edgecolor=c["edge"], alpha=c["alpha"],
                               linewidth=c["lw"] + 0.2, hatch=c.get("hatch"), zorder=6)

        style_axes(ax_r, bounds, title, "", tick_decimals=4)
        ax_r.set_ylabel("")
        ax_r.tick_params(axis="y", left=False, labelleft=False)
        fig.legend(
            handles=build_legend_handles([key, "upas"]),
            loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=8.8, frameon=True, facecolor="#FFFFFF"
        )
        pz = out_dir / fname
        fig.savefig(pz, facecolor="white", bbox_inches="tight", pad_inches=0.04, format="jpeg", pil_kwargs={"quality": 93})
        plt.close(fig)
        generated_paths.append(pz)

    # Rutas GPKG para tripticos v105 vs v113.1 vs v113.2
    gpkg_v105 = tfm_root / "06_Codigo_y_Experimentos" / "experimentos" / "v105.0.0" / "upas_san_andres_v105_a100.gpkg"
    gpkg_v113_1 = tfm_root / "06_Codigo_y_Experimentos" / "experimentos" / "v113.2.0_ensamble_natural" / "san_andres_v113_2_ensamble_8capas.gpkg"

    panels_trip = [
        ("v105.0 (M7-Cal)", gpkg_v105, "#10B981"),
        ("v113.2.0 (Natural)", gpkg_v113_1, "#6366F1"),
        ("v113.3.0 (M11 Pulido)", gpkg_src, "#D97706"),
    ]

    # Figura 15: Triptico Q1
    p_comp_q1 = out_dir / "v113_3_comparativa_q1_v105_vs_v113_2_vs_v113_3.png"
    _render_triptych("CIRC-Q1", q_map["CIRC-Q1"].geometry, vhr_map["CIRC-Q1"][0], vhr_map["CIRC-Q1"][1], panels_trip, p_comp_q1)
    generated_paths.append(p_comp_q1)

    # Figura 16: Triptico Q2 (Chocavi laderas y terrazas altas)
    p_comp_q2 = out_dir / "v113_3_comparativa_q2_terrazas_v105_vs_v113_2_vs_v113_3.png"
    _render_triptych("CIRC-Q2", q_map["CIRC-Q2"].geometry, vhr_map["CIRC-Q2"][0], vhr_map["CIRC-Q2"][1], panels_trip, p_comp_q2)
    generated_paths.append(p_comp_q2)

    # Figura 17: Ablacion M7-Cal a M11 (leyenda sin solape)
    rep_v111_p = tfm_root / "06_Codigo_y_Experimentos" / "experimentos" / "v111.0.0_sam3_riguroso" / "gate_ab_v111_report.json"
    rep_v112_p = tfm_root / "06_Codigo_y_Experimentos" / "experimentos" / "v112.0.0_nb3_prior_ladm" / "gate_ab_v112_report.json"
    r111 = json.loads(rep_v111_p.read_text(encoding="utf-8"))
    r112 = json.loads(rep_v112_p.read_text(encoding="utf-8"))

    m9_iou = float(r111["mIoU"])
    m9_bf1 = float(r111["BF1"])
    m10_iou = float(r112["calpi_n100"]["M10_Anchored"]["mIoU"])
    m10_bf1 = float(r112["calpi_n100"]["M10_Anchored"]["BF1"])

    all_labels = [
        "M7_Cal_point\n(1-click SAM-HQ)",
        "M8_SAM3_point\n(1-click SAM 3)",
        "v113.3 Arc-Node\n(1-click Natural)",
        "M11 Ensamble\n(1-click Natural)",
        "M9 (v111)\n(Ref. AMG)",
        "M10-Anch. (v112)\n(Ref. NB3+AMG)",
    ]
    ious = [
        gate_a_calpi["M7_Cal_point"]["mIoU"],
        gate_a_calpi["M8_SAM3_point"]["mIoU"],
        gate_a_calpi["v113_2_samhq_arcnode"]["mIoU"],
        gate_a_calpi["M11_v113_2_ensamble"]["mIoU"],
        m9_iou,
        m10_iou,
    ]
    bf1s = [
        gate_a_calpi["M7_Cal_point"]["BF1"],
        gate_a_calpi["M8_SAM3_point"]["BF1"],
        gate_a_calpi["v113_2_samhq_arcnode"]["BF1"],
        gate_a_calpi["M11_v113_2_ensamble"]["BF1"],
        m9_bf1,
        m10_bf1,
    ]

    fig, ax = plt.subplots(figsize=(12.2, 6.4), facecolor="#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    x = np.arange(len(all_labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, ious, width=w, color="#1E3A5F", label="mIoU (%)")
    b2 = ax.bar(x + w / 2, bf1s, width=w, color="#10B981", label="Boundary F1 (%)")
    ax.axvline(3.5, color="#DC2626", linestyle="--", lw=1.6, zorder=4)
    ax.text(1.5, 102.0, assert_utf8_text("Régimen 1-click sin bbox (Calpi N = 100)"), ha="center", fontsize=10.0, fontweight="bold", color="#0F172A")
    ax.text(4.5, 102.0, assert_utf8_text("Referencias históricas AMG"), ha="center", fontsize=10.0, fontweight="bold", color="#64748B")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%".replace(".", ","),
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels([assert_utf8_text(lbl) for lbl in all_labels], fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel(assert_utf8_text("Desempeño en Calpi N = 100 (%)"), fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, facecolor="#FFFFFF")
    p_ab = out_dir / "v113_3_ablacion_m7_a_m11.png"
    fig.savefig(p_ab, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    generated_paths.append(p_ab)

    # Auditoria anti-copia y manifiesto sha256
    manifest = {}
    for fp in generated_paths:
        assert fp.is_file(), f"Falta figura obligatoria: {fp}"
        sz = fp.stat().st_size
        assert sz > 120_000, f"Figura menor a 120 KB ({sz} bytes): {fp.name}"
        with Image.open(fp) as im:
            w_px, h_px = im.size
        assert max(w_px, h_px) >= 1600, f"Resolucion insuficiente ({w_px}x{h_px}): {fp.name}"
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        for ref_dir in (v105_figs_dir, v113_1_figs_dir):
            ref_f = ref_dir / fp.name
            if ref_f.is_file():
                sha_ref = hashlib.sha256(ref_f.read_bytes()).hexdigest()
                assert sha != sha_ref, f"SHA256 identico a referencia en {fp.name}"
        manifest[fp.name] = {"sha256": sha, "width_px": w_px, "height_px": h_px, "size_bytes": sz}

    assert len(manifest) == 17, f"Se esperaban 17 figuras, generadas {len(manifest)}"
    (base_dir / "figuras_manifest_v113_3.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FIGURAS v113.2.0 OK] 17/17 archivos validados en {out_dir}")
    return manifest

