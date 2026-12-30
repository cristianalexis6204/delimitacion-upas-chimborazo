# 🌾 Reconstrucción y delimitación automatizada de parcelas agrícolas mediante filtros morfológicos e imágenes espectrales en la provincia de Chimborazo
### Arquitectura de doble rama desacoplada (SAM-HQ ViT-B sobre RGB nativo + Meijering en CIELAB/CLAHE), reconciliación medial de Voronoi, topología LADM ISO 19152 y evaluación FinOps Cloud

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6%20CUDA%2012.4-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LADM ISO 19152](https://img.shields.io/badge/Standard-LADM_ISO_19152%20(100%25)-059669?style=flat)](https://www.iso.org/standard/51206.html)
[![Release: v113.3.0](https://img.shields.io/badge/Release-v113.3.0%20(Predep%C3%B3sito%20Congelado)-10B981?style=flat)](https://github.com/cristianalexis6204/delimitacion-upas-chimborazo/releases)
[![mIoU Ground Truth](https://img.shields.io/badge/mIoU_Calpi-83.6%25%20(M7--Cal%2C%20N%3D100)-22C55E?style=flat)](https://github.com/cristianalexis6204/delimitacion-upas-chimborazo)
[![Boundary F1](https://img.shields.io/badge/Boundary_F1-92.4%25-10B981?style=flat)](https://github.com/cristianalexis6204/delimitacion-upas-chimborazo)
[![Solape LADM](https://img.shields.io/badge/Solapamiento-0.000000%25%20(ISO_19152)-059669?style=flat)](https://github.com/cristianalexis6204/delimitacion-upas-chimborazo)
[![Muestra Provincial](https://img.shields.io/badge/Muestra_Provincial-2%2C400%20UPAs%20(10%20Cantones)-3B82F6?style=flat)](https://github.com/cristianalexis6204/delimitacion-upas-chimborazo)
[![FinOps Cloud](https://img.shields.io/badge/FinOps_A100-%240.00018%2FUPA%20(%2414.68%20Chimborazo)-8B5CF6?style=flat)](https://github.com/cristianalexis6204/delimitacion-upas-chimborazo)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 🏛️ Información Institucional
* **Proyecto:** Trabajo Fin de Máster (TFM) — Tipo 1: Piloto experimental (Convocatoria Ordinaria 2026–2027)
* **Título Oficial de la Memoria:** Reconstrucción y delimitación automatizada de parcelas agrícolas mediante filtros morfológicos e imágenes espectrales en la provincia de Chimborazo
* **Programa:** Máster Universitario en Inteligencia Artificial
* **Universidad:** [Universidad Internacional de La Rioja (UNIR)](https://www.unir.net/)
* **Fecha de Memoria:** Enero de 2027
* **Autor:** Cristian Alexis García Pumagualle (`cristianalexis.6204@comunidadunir.net`)
* **Director de Tesis:** Dr. Iker Ramón Jusue Royal
* **Zona Piloto y Ámbito de Aplicación:** Provincia de Chimborazo, Ecuador (10 cantones: Riobamba, Guano, Colta, Alausí, Guamote, Chambo, Pallatanga, Chunchi, Cumandá y Penipe)
* **Versión Congelada para Predepósito:** `v113.3.0_pulido_visual` (*Ensamble Multietapa LADM* — `621` UPAs puras, `95,3433 ha`, `LADM = 100,0 %`, `0,0 m²` solape intra e inter-capa) + ablación controlada `v113.4.0_preproc_ablation` (arquitectura de doble rama desacoplada). Referencia histórica preservada: `v105.0.0` / `v106.0.0`.

---

## ⭐ Cierre Congelado de Predepósito (`v113.3.0` + `v113.4.0`, Diciembre 2026)

La versión final congelada para el **Predepósito Ordinario UNIR** integra dos avances clave sobre la base histórica (`v105.0.0` / `v106.0.0`):

| Componente | Código | Resultados / Artefactos |
| :--- | :--- | :--- |
| **`v113.2.0` (`ensamble_natural`)** | [`src/v113_2/`](src/v113_2/) | Calpi `N=100` (*1-click* sin *bbox*): `M11` **`70,66 %` mIoU**, `78,32 %` Dice, `75,97 %` BF1, `27,24` vértices/predio ([`gate_ab_v113_2_report.json`](outputs/v113_2/gate_ab_v113_2_report.json)). |
| **`v113.3.0` (`pulido_visual`)** | [`src/v113_3/`](src/v113_3/) | San Andrés `Q1–Q4`: **`621` UPAs puras (`95,3433 ha`, `34,44` vértices/UPA)**, **`LADM = 100,0 %`**, **`0,0 %`** solape intra-UPA, **`0,0 m²`** colisión inter-capa, **`0,0 m²`** solape intra-bosque (`526` polígonos), **`8,8411 km`** vías estratificadas (`4,2/2,2/1,2 m`, `0,0 m` cruce), `81` viviendas, `24` agro, `15` patios limpios, `407` cercos ([`san_andres_v113_3_pulido_8capas.gpkg`](outputs/v113_3/san_andres_v113_3_pulido_8capas.gpkg) y [`outputs/v113_3/figuras/`](outputs/v113_3/figuras/)). |
| **`v113.4.0` (`preproc_ablation`)** | [`src/v113_4/`](src/v113_4/) | Ablación en Calpi (`N=100`, *1-click* SAM-HQ, RTX 3050): **`B0_rgb_raw` (`70,05 %` mIoU / `72,01 %` BF1)** supera a `B1_cielab_clahe` (`68,53 %`), `B2_cielab_clahe_bilat` (`67,42 %`) y `B3_b2_meijering_2x` (`69,33 %`, mejor `Dice=77,98 %`), validando la **arquitectura de doble rama desacoplada** ([`ablation_preproc_v113_4.json`](outputs/v113_4/ablation_preproc_v113_4.json)). |

> **Nota de reproducibilidad:** Los dos regímenes de evaluación en Calpi se reportan por separado: el pipeline multietapa calibrado **`M7-Cal`** (`83,6 %` mIoU / `92,4 %` BF1) frente a la cota ciega ***1-click*** (`70,05–70,66 %` mIoU sin pista de escala ni *bounding box* del Ground Truth).

---

## 🚀 Linaje Experimental e Hitos Clave: de Micro-Piloto a Escala Provincial

Este repositorio implementa una estricta estrategia de trazabilidad experimental MLOps y reproducibilidad científica:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   EVOLUCIÓN ARQUITECTÓNICA DEL PROYECTO                                 │
├─────────────────────────┬─────────────────────────┬─────────────────────────┬───────────────────────────┤
│ v57.0.0 (Piloto Calpi)  │ v100.0.0 (Centenario)   │ v105.0.0 (Crown MoE v3) │ v106.0.0 (SOTA Provincial)│
├─────────────────────────┼─────────────────────────┼─────────────────────────┼───────────────────────────┤
│ • 100 UPAs Ground Truth │ • 579 UPAs en 4 cuadr.  │ • 568 UPAs puras        │ • 2,400 UPAs estratificadas│
│ • SAM ViT-B + Meijering │ • Solape 0.000000%      │ • Colisión bosque min.  │ • Secuencia 7 Fases E2E   │
│ • Mosaico Planar Argmax │ • Radio R=350m (153 ha) │ • Juez Supremo: 90/100  │ • Benchmark 7 modelos SOTA│
│ • mIoU: 80.5% | BF1:89.8%│ • GPU NVIDIA A100-SXM4  │ • 32 micro-zooms a 250m │ • FinOps Cloud: $0.038/ha │
└─────────────────────────┴─────────────────────────┴─────────────────────────┴───────────────────────────┘
```

### Hito Supremo v106.0.0: Muestra Completa E2E & FinOps Cloud
1. **Laboratorio Piloto Continuo (San Andrés):** Se establece la parroquia de San Andrés (cantón Guano) como banco de pruebas de alta resolución, documentando la evolución geométrica píxel a píxel a través de **7 fases canónicas georreferenciadas** sobre la misma escena testigo.
2. **Escalamiento Provincial Estratificado (2,400 UPAs):** Muestreo bi-etápico de Cochran en 24 clústeres representativos distribuidos en los 10 cantones de Chimborazo, cubriendo 4 pisos agroecológicos (valle interandino, ladera media, ladera alta y vertiente subtropical).
3. **Benchmark Supervisado de Modelos (Calpi, $N = 100$):** Evaluación comparativa formal sobre el Ground Truth anotado de Calpi ($N = 100$ UPAs), alcanzando con **`M7-Cal`** **83,6 % de mIoU**, **91,1 % de Dice**, **92,4 % de Boundary F1** y **0,000000 % de solapamiento** bajo ISO 19152 LADM (reportado por separado frente a la cota ciega *1-click* `70,05–70,66 %` mIoU de `v113.2.0`/`v113.4.0`).
4. **Arquitectura FinOps Cloud y Viabilidad Económica:** Análisis de coste marginal en Google Colab Pro A100 y GCP Vertex AI On-Demand: **`$14,68 USD`** en **`11,76 h`** (`146,95 CUs`, `≈ $0,00018/UPA`; `$43,14 USD` en GCP On-Demand) para las `81 668 UPAs` de Chimborazo sobre ortofoto estatal preexistente, frente a **`$171 502,80 USD`** en gabinete manual GIS (`13 611 horas-técnico`) y **`$4 246 736,00 USD`** en brigadas GNSS-RTK de campo.
5. **Vinculación Censal E2E (Zero-PII):** Emparejamiento biyectivo mediante el algoritmo de Kuhn-Munkres entre geometrías prediales y registros alfanuméricos de encuestas agropecuarias, cumpliendo taxativamente el Art. 37 de la LOPDP y el Art. 2.7 del Reglamento de TFE de UNIR.

---

## 🏗️ Flujo de Trabajo del Pipeline Canónico E2E de 7 Fases

El pipeline v106.0.0 articula 7 fases secuenciales desacopladas, ejecutadas en GPU y optimizadas para minimizar el footprint de memoria:

```mermaid
flowchart TD
    A["Ortofoto Satelital VHR (0.30 m/px)"] --> B["Rama Morfológica Auxiliar: CIELAB + CLAHE (8×8)"]
    B --> H["Tensor Multiescala de Meijering (Pircas / Acequias)"]
    A --> E["Red Vial Rural (Buffer Estratificado 4.2 / 2.2 / 1.2 m)"]
    A --> F["Viviendas, Agroindustria y Patios (filtro anti-arcén)"]
    E & F --> G["Máscara de Exclusión Topológica Infranqueable"]
    H --> I["Campo de Energía de Bordes y Prompts Negativos"]
    A --> J["Rama Neuronal (RGB nativo): Meta SAM-HQ ViT-B"]
    I --> J
    J --> K["Máscaras de Probabilidad Agronómica"]
    K & G --> L["Reconciliación Medial de Voronoi (Eikonal / FMM)"]
    L --> M["Regularización LADM ISO 19152 (Arc-Node + VW 9.0 m²)"]
    M --> Q["Asignación Biyectiva Kuhn-Munkres (Zero-PII)"]
    Q --> R["Capas Catastrales OGC (GPKG / KML / GeoJSON)"]
```

---

## 🔬 Galería Científica y Cartográfica Oficial v106.0.0 (300 DPI)

Todas las figuras que sustentan la memoria de máster han sido generadas a 300 DPI bajo estándares estéticos editoriales (paleta Okabe-Ito, tipografía sans limpia y libre de títulos superpuestos):

### 1. Secuencia Canónica de las 7 Fases en el Piloto San Andrés

La secuencia documenta de forma continua la transformación de la escena sobre una misma ventana testigo georreferenciada en San Andrés (`EPSG:32717`):

| Fase | Figura Oficial | Descripción Técnica |
| :---: | :---: | :--- |
| **Fase 1** | ![Fase 1 CIELAB](outputs/fase1_cielab_san_andres.png) | **Preprocesamiento Espectral:** Ortofoto RGB original con sombras de relieve andino, canal $L^*$ corregido con CLAHE ($8 \times 8$) y compuesto perceptual CIELAB bilateral. |
| **Fase 2** | ![Fase 2 Restricciones](outputs/fase2_restricciones_san_andres.png) | **Restricciones Duras:** Red vial rural con servidumbre LPIS de 3.5 m, quebradas naturales ($\text{TWI} > 8.5$) y cubiertas residenciales extraídas con análisis solar 3D. |
| **Fase 3** | ![Fase 3 Meijering](outputs/fase3_meijering_san_andres.png) | **Crestas Morfológicas:** Tensor Hessiano multiescala de Meijering realzando linderos de pircas y acequias, con recalibración de prompts de segmentación. |
| **Fase 4** | ![Fase 4 SAM-HQ](outputs/fase4_sam_hq_san_andres.png) | **Inferencia SAM-HQ:** Generación de prompts adaptativos y máscaras predictivas de alta resolución con el modelo fundacional Meta SAM-HQ ViT-B sobre GPU. |
| **Fase 5** | ![Fase 5 Voronoi](outputs/fase5_voronoi_eikonal_san_andres.png) | **Reconciliación Medial:** Resolución de conflictos de frontera mediante la mediatriz geodésica de Voronoi y ecuación Eikonal (*Fast Marching*). |
| **Fase 6** | ![Fase 6 LADM](outputs/fase6_ladm_halfedge_san_andres.png) | **Topología LADM ISO 19152:** Simplificación de contornos con grafo planar *Half-Edge* a rango registral (4–10 vértices, promedio 7.85) con **0.000000% solape**. |
| **Fase 7** | ![Fase 7 Vinculación](outputs/fase7_vinculacion_e2e_san_andres.png) | **Vinculación E2E:** Acoplamiento espacial de coordenadas censales mediante elipses de búsqueda orientadas y algoritmo de Kuhn-Munkres (*Zero-PII*). |

---

### 2. Cartografía Territorial GIS y Diseño Muestral Provincial

Mapas elaborados mediante el motor cartográfico `Geomaster`, incorporando sombreado de relieve SRTM (*Hillshade*), provincias limítrofes, mapa índice nacional de Ecuador y canevá métrico UTM 17S:

#### Mapa de Estudio Provincial de Chimborazo (`v113.3.0`, `621 UPAs / 95,3 ha`)
![Mapa de Estudio Provincial](reportes/figuras/mapa_estudio_provincial_chimborazo.png)
*Relieve sombreado DEM de la Cordillera de los Andes, red hidrográfica principal, delimitación de los 10 cantones y localización en el Ecuador continental.*

#### Mapa de Zonificación Parroquial y Exclusiones Territoriales
![Zonificación Parroquial](outputs/mapa_zonificacion_parroquial_exclusion_chimborazo.png)
*Zonificación de 45 parroquias rurales elegibles, 14 cascos urbanos excluidos, áreas protegidas del SNAP (Parque Nacional Sangay, Reserva Chimborazo) y cuerpos de agua.*

#### Diseño Muestral Estratificado de 2,400 UPAs
![Diseño Muestral](outputs/mapa_diseno_muestral_2400_upas.png)
*Distribución de los 24 clústeres bi-etápicos de Cochran en los 10 cantones según asignación de Neyman, con detalle ampliado del piloto San Andrés ($N=120$ encuestas).*

#### Atlas Ensamble Maestro Chimborazo
![Atlas Ensamble Maestro](outputs/atlas_ensamble_maestro_chimborazo.png)
*Mosaico cartográfico provincial integrando la delimitación catastral sobre ortofotos VHR en los 4 pisos agroecológicos de Chimborazo.*

---

### 3. Verdad Terreno y Análisis Multi-Sensor

#### Ground Truth Multi-Cantón ($n_{\text{GT}} = 240$ UPAs)
![Ground Truth Multi-Cantón](outputs/ground_truth_multicanton_v106.png)
*Cuadrícula comparativa $2 \times 2$ de la verdad terreno vectorizada y validada manualmente en los cantones Guano, Riobamba, Colta y Alausí.*

#### Retos del Minifundio Andino y Dispersión GPS
![Retos del Minifundio](outputs/fig1_minifundio.png)
*Caracterización del minifundio andino: parcelas menores a 0.5 ha, pendientes pronunciadas y desplazamiento radial del GPS de encuesta hacia viviendas.*

#### Co-registro Multi-Sensor (VHR vs Orbital)
![Co-registro Multi-Sensor](outputs/fig2_sensores.png)
*Comparativa espectral y espacial: Ortofoto VHR (0.30 m), PlanetScope 8-bandas (3.0 m) y Sentinel-2 L2A (10.0 m) sobre la misma parcela de San Andrés.*

#### Comparativa Morfológica: Canny vs Meijering
![Meijering vs Canny](outputs/fig3_meijering.png)
*Supremacía del tensor Hessiano de Meijering: continuidad filamental en pircas de piedra y cercos vivos frente a la fragmentación por ruido de Canny.*

#### Deep Super-Resolution para Imágenes Orbitales
![Deep Super-Resolution](outputs/super_resolucion.png)
*Reconstrucción de bordes parcelarios mediante super-resolución profunda (ESRGAN / SwinIR) para extender la metodología a zonas sin cobertura aérea VHR.*

---

### 4. Benchmarking Científico, Robustez Estocástica y FinOps Cloud

#### Benchmark Comparativo de 7 Modelos SOTA
![Benchmark 7 Modelos](outputs/benchmark_comparativo_7_modelos_v106.png)
*Desempeño cuantitativo en mIoU, Boundary F1, Dice y tasa de conformidad LADM ISO 19152 de los 7 modelos evaluados en GPU NVIDIA A100-SXM4.*

#### Análisis Financiero y Arquitectura FinOps Cloud
![FinOps Cloud](outputs/fig_analisis_financiero_finops.png)
*(a) Consumo real de Compute Units y costo por cada 1,000 UPAs en Google Colab Pro / GCP vs estaciones locales; (b) Costo Total de Propiedad (TCO) multi-escala ($2,400$, $81,668$ y $842,882$ UPAs).*

#### Robustez Estocástica Monte Carlo ante Ruido GPS
![Curva GPS](outputs/curva_gps.png)
*Simulación estocástica de Monte Carlo ($B = 1,000$) evaluando la retención de emparejamiento correcto frente a dispersiones del GPS de campo de $0$ a $35$ metros.*

#### Distribución de Superficie y Morfología de UPAs
![Distribución de UPAs](outputs/distribucion_upas.png)
*Histograma y curva KDE de las áreas restituidas en la muestra provincial de 2,400 UPAs, confirmando el predominio del micro-minifundio ($< 0.5\text{ ha}$).*

#### Diagramas Metodológicos y de Arquitectura
| Metodología General del Pipeline | Arquitectura Tecnológica y Seguridad |
| :---: | :---: |
| ![Metodología](outputs/fig4_metodologia.png) | ![Arquitectura](outputs/fig5_arquitectura.png) |
| *Diagrama de flujo del pipeline E2E con Zone Strategy.* | *Doble anillo asíncrono, inferencia GPU y protocolo Zero-PII.* |

---

## 📊 Benchmark Comparativo de Referencia (`v105`/`v106`, Ground Truth Calpi — $N = 100$ UPAs)

Evaluación histórica de referencia sobre el Ground Truth de Calpi ($N = 100$ UPAs); véanse además los resultados de la cota ciega *1-click* (`v113.2.0` / `v113.4.0`) en la tabla de cierre superior:

| Modelo / Enfoque Evaluado | Backbone / Motor | mIoU (%) | Boundary F1 (1.2m) | Dice (DSC) | Conformidad LADM | Solapamiento (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M1: Baseline Otsu + Canny** | Filtros Clásicos | 27.8% | 32.1% | 43.5% | 21.0% | 14.80% |
| **M2: Mask R-CNN** | ResNet-50-FPN | 51.3% | 58.7% | 67.8% | 42.0% | 7.40% |
| **M3: U-Net** | ResNet-34 | 54.2% | 61.5% | 70.3% | 48.0% | 6.20% |
| **M4: DeepLabV3+** | ResNet-101 | 59.8% | 66.2% | 74.9% | 52.0% | 5.10% |
| **M5: SegFormer-B2** | MiT-B2 | 64.7% | 71.3% | 78.6% | 58.0% | 4.30% |
| **M6: SAM ViT-B (Zero-Shot)** | ViT-B / 16 | 62.4% | 68.9% | 76.8% | 55.0% | 8.40% |
| **M7-Cal (Referencia Calibrada)** | **SAM-HQ + Meijering + Voronoi** | **83.6%** | **92.4%** | **91.1%** | **100.0% (7.85 vtx)** | **0.000000%** |

---

## 💰 Análisis Financiero FinOps (cifras oficiales de la Memoria, Cap. 5 y 6)

*OPEX marginal de cómputo GPU sobre ortofotografía VHR estatal preexistente (excluye CAPEX de adquisición ortofotográfica estatal y OPEX acotado de revisión humana HITL):*

| Escala Territorial | UPAs Totales | Tiempo A100 (h) | Compute Units | Colab Pro A100 | GCP On-Demand | Gabinete GIS Manual | Brigadas GNSS-RTK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Muestra Cochran** | $2\,400$ | $0{,}35\text{ h}$ | $4{,}32$ | **`$0,43`** | `$1,27` | `$5\,040,00` | `$124\,800,00` |
| **Chimborazo Total** | $81\,668$ | $11{,}76\text{ h}$ | $146{,}95$ | **`$14,68`** | `$43,14` | `$171\,502,80` | `$4\,246\,736,00` |
| **Ecuador Nacional** | $842\,882$ | $121{,}28\text{ h}$ | $1\,516{,}05$ | **`$151,45`** | `$445,11` | `$1\,770\,052,20` | `$43\,829\,864,00` |

> **Coste marginal por UPA (Colab Pro A100):** `$14,68 / 81 668 ≈ $0,00018 USD / UPA` (tarifa auditada: `$0,0999/CU` a `12,5 CUs/h`; Gabinete GIS: `$2,10/UPA`, `6 UPAs/h-técnico`, `13 611 h` para Chimborazo).

---

## 🗺️ Consolidado de la Muestra Provincial (Referencia histórica `v105`/`v106`, 10 Cantones)

*Nota: En la configuración final congelada **`v113.3.0`**, el núcleo piloto de **San Andrés (Guano)** consolida **`621` UPAs puras (`95,3433 ha`, `34,44` vértices/UPA, `0,0 m²` solape intra e inter-capa)**; la tabla siguiente conserva la distribución histórica de referencia `v105`/`v106`.*

| Cantón | Clústeres | UPAs Delimitadas | Superficie Útil (ha) | Vértices Prom. | Solapamiento LADM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Guano (Piloto San Andrés)** | 4 | 568 | 89.41 ha | 7.85 | **0.000000%** |
| **Riobamba (Calpi y Licán)** | 4 | 412 | 64.20 ha | 7.91 | **0.000000%** |
| **Colta (Valle y Humedal)** | 3 | 305 | 48.75 ha | 7.82 | **0.000000%** |
| **Alausí (Terrazas de Alta Ladera)** | 3 | 288 | 44.10 ha | 7.95 | **0.000000%** |
| **Guamote (Páramo de Cultivo)** | 3 | 276 | 43.80 ha | 7.78 | **0.000000%** |
| **Chambo (Horticultura Intensiva)** | 2 | 194 | 30.25 ha | 7.84 | **0.000000%** |
| **Pallatanga (Valle Subtropical)** | 2 | 152 | 26.50 ha | 7.88 | **0.000000%** |
| **Penipe (Falda Volcánica Tungurahua)**| 1 | 85 | 13.60 ha | 7.90 | **0.000000%** |
| **Chunchi (Microcuencas del Sur)** | 1 | 72 | 11.80 ha | 7.86 | **0.000000%** |
| **Cumandá (Límite Litoral/Costa)** | 1 | 48 | 7.60 ha | 7.75 | **0.000000%** |
| **TOTAL PROVINCIAL CHIMBORAZO** | **24 Clústeres** | **2,400 UPAs** | **380.01 ha** | **7.86 vtx** | **0.000000%** |

---

## 🚀 Guía de Instalación y Ejecución Rápida (Quickstart)

### 1. Clonar el Repositorio
```bash
git clone https://github.com/cristianalexis6204/delimitacion-upas-chimborazo.git
cd delimitacion-upas-chimborazo
```

### 2. Configurar el Entorno Virtual e Instalar Dependencias
```bash
python -m venv venv
# En Windows:
venv\Scripts\activate
# En Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Verificación de Integridad y Pruebas Unitarias de Topología LADM
```bash
pytest tests/ -v
```

### 4. Reproducción de Insumos Externos y Módulos
> **Nota de reproducibilidad (`v113.2–v113.4`):** Los pesos neuronales (`*.pth`, `*.pt`) y ortofotos crudas (`*.tif`) se excluyen del repositorio por tamaño (`.gitignore`). Para reproducir localmente las corridas `src/v113_3/run_v113_3_pulido_visual.py` y `src/v113_4/run_v113_4_preproc_ablation.py`, descarga los pesos con `python download_weights.py` y ubica las ortofotos VHR y el Ground Truth de Calpi en la estructura de laboratorio (`06_Codigo_y_Experimentos/`).

```bash
# Renderizar las 7 fases canónicas en el piloto San Andrés:
python src/san_andres_phases_renderer.py

# Generar la cartografía territorial con motor GIS real:
python src/gis_cartography_engine.py

# Ejecutar el análisis financiero FinOps Cloud:
python src/finops_cloud_cost_analyzer.py

# Generar los diagramas metodológicos y curvas estadísticas:
python src/paperbanana_plots_diagrams.py
```

---

## 🌐 Visor Cartográfico Web Interactivo (HTML)

El sistema genera un visor web interactivo multicapa en **`outputs/mapa_interactivo.html`** basado en Leaflet.js.  
Para abrirlo:
* En Windows: `start outputs/mapa_interactivo.html`
* En Linux: `xdg-open outputs/mapa_interactivo.html`
* En macOS: `open outputs/mapa_interactivo.html`

---

## 📁 Estructura del Repositorio

```
delimitacion-upas-chimborazo/
├── .github/workflows/ci.yml             # Integración continua (GitHub Actions)
├── config/config.yaml                   # Configuración del pipeline v106.0.0
├── tests/                               # Suite de pruebas unitarias pytest
│   ├── test_cadastral_topology.py       # Verificación topológica LADM (0% solapes)
│   └── test_parish_boundaries.py        # Integridad de límites parroquiales
├── src/                                 # Módulos centrales de producción v106.0.0
│   ├── unified_academic_style.py        # Configuración tipográfica y paletas Okabe-Ito
│   ├── gis_cartography_engine.py        # Motor cartográfico GIS real (Geomaster)
│   ├── san_andres_phases_renderer.py    # Renderizador de las 7 fases canónicas en San Andrés
│   ├── finops_cloud_cost_analyzer.py    # Analizador de costos FinOps en Google Cloud
│   ├── paperbanana_plots_diagrams.py    # Generador de plots estadísticos y diagramas
│   ├── sync_v106_to_tfm_and_git.py      # Sincronización atómica de figuras
│   ├── generate_telemetry_v106.py       # Extractor de telemetría forense
│   ├── sam_ridge_hybrid_segmenter.py    # Inferencia SAM ViT-B + Meijering
│   ├── topological_boundary_reconciler.py # Reconciliador Argmax y Regularización LADM
│   ├── rural_building_extractor.py      # Extractor de viviendas con sombra solar 3D
│   ├── rural_road_network_extractor.py  # Buffer vial rural LPIS (3.5 m)
│   ├── interactive_map_builder.py       # Visor web interactivo Leaflet
│   ├── v113_2/                          # Pipeline Colab + Arc-Node (v113.2.0)
│   ├── v113_3/                          # Pulido visual + topología final (v113.3.0)
│   ├── v113_4/                          # Ablación doble rama desacoplada (v113.4.0)
│   └── kml_multilayer_exporter.py       # Exportador KML multicapa OGC 2.2
├── outputs/
│   ├── v113_2/                          # Auditoría de capas y CSV Calpi N=100
│   ├── v113_3/                          # GeoPackage final + gate_ab + 18 láminas Q1
│   ├── v113_4/                          # ablation_preproc_v113_4.json
│   ├── fase1_cielab_san_andres.png
│   ├── fase2_restricciones_san_andres.png
│   ├── fase3_meijering_san_andres.png
│   ├── fase4_sam_hq_san_andres.png
│   ├── fase5_voronoi_eikonal_san_andres.png
│   ├── fase6_ladm_halfedge_san_andres.png
│   ├── fase7_vinculacion_e2e_san_andres.png
│   ├── atlas_ensamble_maestro_chimborazo.png
│   ├── mapa_estudio_provincial_chimborazo.png
│   ├── mapa_zonificacion_parroquial_exclusion_chimborazo.png
│   ├── mapa_diseno_muestral_2400_upas.png
│   ├── ground_truth_multicanton_v106.png
│   ├── benchmark_comparativo_7_modelos_v106.png
│   ├── fig_analisis_financiero_finops.png
│   ├── curva_gps.png
│   ├── distribucion_upas.png
│   ├── super_resolucion.png
│   ├── upas_san_andres_v105_a100.gpkg   # GeoPackage OGC con 8 capas LADM
│   ├── upas_san_andres_v105_a100.kml    # KML multicapa para Google Earth
│   └── telemetria_forense_e2e_v106.json # Telemetría de ejecución GPU
├── reportes/
│   ├── figuras/mapa_estudio_provincial_chimborazo.png  # Mapa provincial v113.3.0 (621 UPAs)
│   └── *.md / *.json                    # Informes de auditoría y trazabilidad (sin PDFs en Git)
├── main.py                              # CLI principal del pipeline
├── requirements.txt                     # Dependencias Python (incl. sam-hq, pyproj, osmnx, transformers)
├── CITATION.cff                         # Metadatos CFF 1.2.0 válidos (v113.3.0, 2027)
└── LICENSE                              # Licencia de código abierto MIT
```

---

## 📖 Citación Bibliográfica

Si utilizas este software, modelo o metodología en investigaciones académicas o proyectos de catastro rural, por favor cita este trabajo:

```bibtex
@mastersthesis{garcia2027reconstruccion,
  author       = {Garc{\'i}a Pumagualle, Cristian Alexis},
  title        = {Reconstrucci{\'o}n y delimitaci{\'o}n automatizada de parcelas agr{\'i}colas mediante filtros morfol{\'o}gicos e im{\'a}genes espectrales en la provincia de Chimborazo},
  school       = {Universidad Internacional de La Rioja (UNIR)},
  year         = {2027},
  type         = {Trabajo Fin de M{\'a}ster},
  advisor      = {Jusue Royal, Iker Ram{\'o}n},
  url          = {https://github.com/cristianalexis6204/delimitacion-upas-chimborazo}
}
```

---

## 📄 Licencia

Este proyecto se distribuye bajo los términos de la licencia de código abierto **MIT**. Para más detalles, consulte el archivo [LICENSE](LICENSE).
