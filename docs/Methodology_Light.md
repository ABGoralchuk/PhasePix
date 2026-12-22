# 📐 Methodology — Transmitted-Light Droplet Quantification

> **Document:** `docs/Methodology_Light.md` · **Downloadable Word twin:** `docs/Methodology_Light.docx`
> **Companion procedure:** [`SOP_Light.md`](SOP_Light.md)
> **Modality:** 💡 Light (transmitted-light / brightfield) Microscopy
> **Dispersed system:** Fat droplets — 💧 liquid, ❄️ crystallised, or 🔷 self-shaping (5 geometric classes)
> **Revision:** 2.1.0 · **Validated on build:** v2.0.3 and later

## 1. 🎯 Purpose and Scope

This document specifies how PhasePix converts a transmitted-light micrograph of
an emulsion into a droplet size distribution: intensity normalisation, optional
brightfield inversion, edge-preserving crystal smoothing, multi-scale neural
segmentation, solidity/circularity gates, granulometry and uncertainty
propagation. It is the reference for every light-mode control in the sidebar.

Transmitted-light imaging is the hardest of the three modalities because the
contrast mechanism is **refraction and absorption along the optical path**, not
a physical interface signature: droplet edges are bright or dark rims whose
position depends on focus, aperture and refractive-index difference. The
methodology below is therefore built around shape gates rather than intensity
thresholds.

## 2. 🔤 Symbols and Notation

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $I_0$ | incident (background) intensity | counts |
| $I(x,y)$ | transmitted intensity at a pixel | counts |
| $\hat{I}$ | normalised intensity | 0–255 |
| $s$ | spatial sampling | µm/px |
| $d_{\text{eff}}$ | effective Cellpose diameter | px |
| $A$ | mask area | px² / µm² |
| $P$ | mask perimeter | px / µm |
| $C$ | circularity | – |
| $S$ | solidity (convexity) | – |
| $AR$ | aspect ratio | – |
| $\sigma_s$ | bilateral spatial sigma | px |
| $\sigma_r$ | bilateral range sigma | grey levels |
| $S_{\min}$ | solidity gate (profile dependent) | – |

## 3. 🖼️ Image Formation and Pre-Processing

### 3.1 Normalisation and optional inversion

$$
\hat{I} = 255\cdot\frac{I - I_{\min}}{I_{\max} - I_{\min}},
\qquad
\hat{I}_{\text{inv}} = 255 - \hat{I}\ \ (\text{if brightfield inversion is on}).
$$

**Purpose:** remove lamp intensity and exposure differences so one set of gates
is valid across sessions, and let the same pipeline accept both "bright droplets
on a dark background" and "dark droplets on a bright background" geometries.

**Where:**

- $I$ — raw transmitted intensity;
- $I_{\min}$, $I_{\max}$ — global extrema of the frame;
- $\hat{I}$ — normalised plane, droplets bright after inversion;
- the inversion checkbox is off by default because most transmitted-light
  exports already show dark rims on a bright field, which the network segments
  correctly without inversion.

### 3.2 Edge-preserving crystal smoothing (❄️ profile only)

Internal crystal needles are high-frequency ridges that a segmentation network
reads as object boundaries, splitting one globule into many fragments. PhasePix
applies a bilateral filter that smooths *within* a grey level but keeps *across*
strong edges:

$$
I_s(p) = \frac{1}{W_p}\sum_{q\in\Omega}
I(q)\,G_{\sigma_s}\!\left(\lVert p-q\rVert\right)\,
G_{\sigma_r}\!\left(\left|I(p)-I(q)\right|\right),
\qquad
W_p = \sum_{q\in\Omega} G_{\sigma_s}G_{\sigma_r}.
$$

**Purpose:** erase the crystal texture inside a globule while preserving the
globule's true outer boundary, which is the only boundary that carries size
information.

**Where:**

- $p$ — the pixel being smoothed, $q$ — its neighbours in window $\Omega$;
- $G_{\sigma_s}$ — Gaussian weight on spatial distance (kernel radius in px);
- $G_{\sigma_r}$ — Gaussian weight on intensity difference (grey levels);
- $W_p$ — normalisation so a flat region keeps its intensity exactly;
- $I_s$ — smoothed plane handed to the network.

The sidebar exposes this as an integer strength 0–4 that maps onto the pair
$(\sigma_s,\sigma_r)$; **0 disables the filter**, and 2–3 is the recommended
range for crystallised fat.

### 3.3 Multi-scale globule detection

For crystallised samples the frame is segmented twice and the results merged:

$$
\mathcal{S} = \operatorname{dedup}\!\left(\mathcal{S}_{\text{coarse}} \cup \mathcal{S}_{\text{fine}}\right),
$$

where $\mathcal{S}_{\text{coarse}}$ uses a large target diameter (large
globules, whole) and $\mathcal{S}_{\text{fine}}$ a small one (small globules),
and $\operatorname{dedup}$ removes a mask when more than 90 % of its area is
already covered by a larger accepted mask.

**Purpose:** a single diameter cannot capture a population that spans one order
of magnitude without either fragmenting large globules or missing small ones;
the merge keeps both extremes while guaranteeing that no droplet is counted
twice.

**Where:**

- $\mathcal{S}_{\text{coarse}}$ — masks from the large-diameter pass;
- $\mathcal{S}_{\text{fine}}$ — masks from the small-diameter pass;
- $\operatorname{dedup}$ — containment-based de-duplication (descending area
  order).

### 3.4 Bounded downscale

Very large frames are downscaled so that one inference pass stays inside a fixed
pixel budget; the scale factor is carried into every measurement:

$$
X_{\downarrow} = \operatorname{resize}\!\left(X,\;1/k\right),
\qquad
d\,[\mu\text{m}] = s\,k\,d_{\downarrow}\,[\text{px}] .
$$

**Purpose:** keep inference time bounded on large camera frames without ever
changing the physical calibration of the reported diameters.

**Where:**

- $k$ — integer downscale factor actually applied (1 when the frame fits the
  budget);
- $d_{\downarrow}$ — diameter measured on the downscaled plane;
- $s$ — calibration of the original frame.

## 4. 🧠 Segmentation

$$
\mathcal{S} = \operatorname{Cellpose}\!\big(I_{\text{pre}},\, d_{\text{eff}},\, f_{\text{flow}},\, p_{\text{cell}}\big),
\qquad
d_{\text{eff}} = \operatorname{clip}\!\left(\frac{d_{\text{target}}}{s},\,12,\,220\right).
$$

**Purpose:** obtain droplet candidates from a generalist model whose only
physical input is the droplet scale the operator declared, so the result does not
depend on a hand-tuned edge threshold that would have to be re-tuned per
microscope.

**Where:**

- $I_{\text{pre}}$ — normalised (and, for ❄️, bilateral-smoothed) plane;
- $d_{\text{target}}$ — typical droplet diameter entered in µm (1–40 µm);
- $s$ — calibration in µm/px;
- $d_{\text{eff}}$ — effective network diameter in pixels (12–220 px);
- $f_{\text{flow}}$ — `flow_threshold` (default 0.70), the tolerated boundary
  flow error;
- $p_{\text{cell}}$ — `cellprob_threshold` (default −1.0), the object-probability
  floor.

## 5. 🏷️ Shape Gates

A candidate becomes a measured droplet only when all three gates pass:

$$
C = \frac{4\pi A}{P^2} \ge C_{\min},
\qquad
S = \frac{A}{A_{\text{hull}}} \ge S_{\min},
\qquad
AR = \frac{a_{\text{major}}}{a_{\text{minor}}} \le AR_{\max}.
$$

**Purpose:** remove the three artefact families that transmitted light produces —
thin fragments (low $C$), crescents of ruptured droplets (low $S$) and flattened
droplets under coverslip pressure (high $AR$) — without ever touching the true
droplet population.

**Where:**

- $C_{\min}$ — 🟧 Matrix Fat Min Circularity, default 0.60;
- $S_{\min}$ — 🛡️ Matrix Fat Min Solidity, default 0.72 for 💧 liquid fat and
  0.84 for ❄️ crystallised fat;
- $AR_{\max}$ — aspect-ratio ceiling applied to the fitted ellipse;
- $A_{\text{hull}}$ — convex hull area of the mask;
- $a_{\text{major}}, a_{\text{minor}}$ — fitted-ellipse axes.

Because crystallised droplets contain non-convex internal texture, their
*pixel* mask is less convex than a liquid droplet's even when the physical
droplet is perfectly spherical; that is exactly why the solidity default is
raised for the ❄️ profile instead of being lowered to admit fragments.

## 6. 📏 Morphometry

$$
d_{\text{eq}} = 2\sqrt{\frac{A}{\pi}}\,s,
\qquad
A\,[\mu\text{m}^2] = A\,[\text{px}^2]\cdot s^2,
\qquad
P\,[\mu\text{m}] = P\,[\text{px}]\cdot s .
$$

**Purpose:** convert mask geometry into the physical size and area that the
granulometry and the exported tables require.

**Where:**

- $d_{\text{eq}}$ — equivalent circular diameter (µm);
- $A$, $P$ — mask area and perimeter, in pixels and in micrometres;
- $s$ — calibration (µm/px).

## 7. 📊 Granulometry

With $d_i$ the equivalent diameter of the $i$-th accepted droplet:

$$
D[3,2] = \frac{\sum_i d_i^{3}}{\sum_i d_i^{2}},
\qquad
D[4,3] = \frac{\sum_i d_i^{4}}{\sum_i d_i^{3}},
\qquad
\text{Span} = \frac{D_{90} - D_{10}}{D_{50}} .
$$

**Purpose:** express the distribution with the same surface- and volume-weighted
means used by laser diffraction so light-microscopy and diffraction results for
the same emulsion are directly comparable, plus a dimensionless width.

**Where:**

- $D[3,2]$ — Sauter mean diameter (specific-surface equivalent);
- $D[4,3]$ — De Brouckere volume mean;
- $D_{10}, D_{50}, D_{90}$ — decile diameters from the empirical CDF;
- $\text{Span}$ — relative width; $< 1$ is narrow, $> 2$ is broad or bimodal.

The inequality $D[3,2] \le D[4,3]$ is guaranteed mathematically and is surfaced
in the UI as a correctness check; a violation indicates a corrupted table, never
a physical result.

## 8. 🍇 Coalescence Indicators

Droplets that share a mask boundary or overlap after dilation form a coalescence
group. For each group of $n \ge 2$ droplets:

$$
\bar{d}_{\text{group}} = \frac{1}{n}\sum_{i=1}^{n} d_i,
\qquad
\rho_{\text{coal}} = \frac{N_{\text{groups}}}{N_{\text{droplets}}} .
$$

**Purpose:** quantify how much of the population is already coalesced, which is
the practical stability indicator for a stored emulsion, without requiring
time-resolved acquisitions.

**Where:**

- $d_i$ — equivalent diameter of droplet $i$ inside the group;
- $N_{\text{groups}}$ — number of multi-droplet groups;
- $N_{\text{droplets}}$ — total number of accepted droplets;
- $\rho_{\text{coal}}$ — dimensionless coalescence fraction ($0$ = fully
  dispersed, $\to 1$ = heavily coalesced).

A rising $\rho_{\text{coal}}$ together with a rising $D[4,3]$ is the signature of
ongoing coalescence; a rising $D[4,3]$ at constant $\rho_{\text{coal}}$ indicates
Ostwald ripening or a formulation change instead.

## 9. 🔷 Self-Shaping Emulsion: Hybrid Segmentation, 31-Descriptor Morphometry & Dual-Engine Classification

Self-shaping cooling emulsions produce anisotropic, faceted droplets across five geometric classes (**🔵 Sphere**, **🟢 Triangle**, **🔴 Rod**, **🟠 Quadrilateral**, **🟣 Polygon**) plus **🟤 Unclassified**. Because vertex sharpness and straight facets carry the physical class signature, this profile uses a dedicated vertex-preserving extraction and classification pipeline separate from the liquid and crystallised fat modes.

### 9.1 Hybrid Vertex-Preserving Segmentation

Two complementary label streams are fused without crystal smoothing or Fourier contour rounding:

1. **Stream A (Dark-Rim Geometric Extractor, OpenCV):** uneven brightfield illumination is flattened by dividing by a large Gaussian background estimate ($\sigma \approx \max(25, \min(H, W)/20)$), dark refractive rims are isolated with adaptive thresholding and morphological black-hat filtering, enclosed interiors are extracted via connected-component labeling, and hollow rings caused by microlens cores are repaired with tight-bounding-box hole filling (`binary_fill_holes` plus enclosed-core absorption). Non-convex background crevices are rejected unless they satisfy the concave-sided cooling triangle gate ($S \ge 0.58$, $T_{\text{hull}} \ge 0.80$, $R_{\text{hull}} \le 0.72$) or the thin-rod protection gate ($A_{\text{px}} \ge 45$, $AR_{\text{rot}} \ge 2.0$, $E_{\text{rect}} \ge 0.65$).
2. **Stream B (Cellpose `cyto2` Small-Sphere Rescue):** inverted brightfield inference separates tightly packed small and medium spheres whose dark rims merge in Stream A, with the same fast hole-filling pass applied before fusion.
3. **Priority Fusion & Nested-Mask Containment Filtering:** well-defined polygonal, elongated, and faceted masks from Stream A are placed first so neural inference never splits long rods or rounds sharp triangle corners. Stream B labels are accepted only when less than 35 % of their area overlaps already-placed Stream A masks. Final **nested-mask containment filtering** removes concentric duplicates before sequential re-indexing `1..N`.

### 9.2 31 Scale- and Rotation-Invariant Descriptors

All 31 ML features (`SHAPE_ML_FEATURES`) are computed strictly inside tight `scipy.ndimage.find_objects` bounding-box slices using exact external contours (`cv2.CHAIN_APPROX_NONE`). Raw size metrics ($d_{\text{eq}}$, $A$) are deliberately excluded so trained models generalize across droplet sizes and objective magnifications.

#### Family 1 — Convex-Hull and Classical Geometry (11)

$$
S = \frac{A}{A_{\text{hull}}},
\qquad
\Phi = \frac{4\pi A}{P^2},
\qquad
\Phi_{\text{hull}} = \frac{4\pi A_{\text{hull}}}{P_{\text{hull}}^2},
\qquad
AR_{\text{rot}} = \frac{L_{\text{rot}}}{W_{\text{rot}}},
\qquad
E_{\text{rect}} = \frac{A}{L_{\text{rot}} W_{\text{rot}}},
$$

$$
T_{\text{hull}} = \frac{A_{\text{hull}}}{A_{\text{tri}}},
\qquad
R_{\text{hull}} = \frac{A_{\text{hull}}}{L_{\text{rot}} W_{\text{rot}}},
\qquad
C_{\text{hull}} = \frac{A_{\text{hull}}}{\pi R_{\text{enc}}^2},
\qquad
\rho_{\text{io}} = \frac{r_{\text{in}}}{R_{\text{enc}}},
\qquad
\mathrm{CV}_R = \frac{\sigma_R}{\bar{R}}.
$$

**Purpose:** separate convex faceted particles from circles and elongated rods while remaining immune to discrete pixel-staircase inflation on small brightfield droplets.

**Where:**

- $A, P$ and $A_{\text{hull}}, P_{\text{hull}}$ — mask and convex-hull area and perimeter;
- $L_{\text{rot}}, W_{\text{rot}}$ — major and minor sides of `cv2.minAreaRect`;
- $A_{\text{tri}}$ — area of the minimum enclosing triangle (`cv2.minEnclosingTriangle`);
- $R_{\text{enc}}$ — radius of the minimum enclosing circle (`cv2.minEnclosingCircle`);
- $r_{\text{in}}$ — maximum interior Euclidean distance-transform radius;
- $\sigma_R, \bar{R}$ — standard deviation and mean of centroid-to-contour radii;
- $N_{\text{hull}}$ — convex-hull vertex count after Douglas–Peucker simplification ($\varepsilon = 0.03 P_{\text{hull}}$).

#### Family 2 — Radial Fourier Harmonics (6)

The contour radius profile $R(\theta)$ is resampled uniformly on 64 angular bins around the centroid via periodic linear interpolation, and the normalized discrete Fourier magnitudes are computed as:

$$
H_k = \frac{|\mathcal{F}_k(R(\theta))|}{|\mathcal{F}_0(R(\theta))|},
\qquad
k \in \{2, 3, 4, 5, 6, 8\},
\qquad
S_n = (n^2 - 1)\,H_n.
$$

**Purpose:** capture $n$-fold rotational symmetry directly (2-fold elongation, 3-fold triangularity, 4-fold squares/diamonds, 5/6/8-fold polygons) independently of particle orientation and size.

**Where:**

- $\mathcal{F}_k$ — $k$-th real-DFT harmonic coefficient of $R(\theta)$;
- $\mathcal{F}_0$ — DC component proportional to mean radius;
- $S_n$ — normalized symmetry index ($\approx 1$ for an ideal regular $n$-gon, $\approx 0$ for a circle; $S_8$ is evaluated only for $d_{\text{px}} \ge 24$).

#### Family 3 — Log-Transformed Hu Invariant Moments (3)

From the binary moments of each local object mask, the first three Hu invariants $h_m$ ($m \in \{1, 2, 3\}$) are compressed with a sign-preserving logarithm:

$$
\eta_m^{\log} = -\operatorname{sgn}(h_m)\,\log_{10}\!\left(\max(|h_m|,\,10^{-12})\right).
$$

**Purpose:** provide global translation-, scale-, and rotation-invariant mass-distribution cues complementary to boundary Fourier harmonics.

**Where:**

- $h_1, h_2, h_3$ — first three Hu moments from `cv2.HuMoments`;
- $\eta_m^{\log}$ — dynamic-range-compressed invariants stored as `hu_log1`, `hu_log2`, `hu_log3`.

#### Family 4 — Fine Polygon-Facet and Corner-Angle Descriptors (5)

A fine Douglas–Peucker simplification ($\varepsilon = 0.015 P_{\text{hull}}$) produces a closed polygon of $N_{\text{fine}}$ vertices with normalized edge lengths sorted descending ($f_1 \ge f_2 \ge \cdots \ge f_{N_{\text{fine}}}$, $\sum f_j = 1$):

$$
F_3 = \sum_{j=1}^{3} f_j,
\qquad
F_4 = \sum_{j=1}^{4} f_j,
\qquad
\theta_{\max} = \max_i \arccos\!\left(\frac{\mathbf{v}_{i-1}\cdot\mathbf{v}_i}{\lVert\mathbf{v}_{i-1}\rVert\,\lVert\mathbf{v}_i\rVert}\right).
$$

**Purpose:** distinguish faceted polygons (hexagons, pentagons, octagons) from rounded droplets, quadrilaterals, and triangles by quantifying straight-edge concentration and sharpness of the strongest corner.

**Where:**

- $N_{\text{fine}}$ (`dp_verts_fine`) — vertex count of the fine hull approximation;
- $f_1$ (`max_edge_frac`), $F_3$ (`top3_edge_frac`), $F_4$ (`top4_edge_frac`) — longest, top-3, and top-4 edge fractions;
- $\theta_{\max}$ (`max_turn_deg`) — maximum exterior turning angle between consecutive edges (degrees).

#### Family 5 — Brightfield Optical Contrast and Boundary Features (6)

To separate bright-core, dark-rimmed droplets from silhouette-identical background pockets and edge fragments, the image-border contact fraction $f_{\text{border}}$ (fraction of contour pixels within 2 px of any frame edge) is paired with five optical features normalized by the robust global contrast span:

$$
\Delta I_{95-5} = \max\!\left(P_{95}(I) - P_5(I),\,8.0\right),
$$

$$
z_{\text{int}} = \frac{\operatorname{median}(I_{\text{core}}) - \operatorname{median}(I)}{\Delta I_{95-5}},
\qquad
c_{\text{rim}} = \frac{\operatorname{median}(I_{\text{core}}) - \operatorname{mean}(I_{\text{outer}})}{\Delta I_{95-5}},
$$

$$
\sigma_{\text{int}} = \frac{\operatorname{std}(I_{\text{mask}})}{\Delta I_{95-5}},
\qquad
g_{\text{edge}} = \frac{\operatorname{mean}(\lVert\nabla I\rVert_{\text{inner}})}{\Delta I_{95-5}},
\qquad
c_{\text{cr}} = \frac{\operatorname{median}(I_{\text{core}}) - \operatorname{median}(I_{\text{inner}})}{\Delta I_{95-5}}.
$$

**Purpose:** keep optical contrast features consistent across both sparse and densely packed micrographs; using $\Delta I_{95-5}$ instead of the interquartile range prevents sparse uniform backgrounds from inflating contrast values 3–4×.

**Where:**

- $I_{\text{core}}$ — 1 px eroded interior mask; $I_{\text{inner}}$ — 1 px inner boundary ring; $I_{\text{outer}}$ — 2 px outer refractive rim;
- $\lVert\nabla I\rVert$ — 3×3 Sobel gradient magnitude field computed once per frame;
- $P_{95}(I), P_5(I)$ — 95th and 5th intensity percentiles of the grayscale micrograph.

### 9.3 Morphological Resolution Gate (8 px Floor)

Below the optical shape-resolution floor ($d_{\text{px}} < 8.0$ in ML mode, or $d_{\text{px}} < d_{\min,\text{px}}$ in Zero-Shot mode), polygon corners cannot be resolved reliably. Rather than defaulting irregular fragments to `sphere`, sub-resolution objects follow a strict three-way gate:

$$
\text{label}_{\text{tiny}} =
\begin{cases}
\text{rod}, & \text{if } AR_{\text{rot}} \ge 2.0 \wedge S \ge 0.72,\\[2pt]
\text{sphere}, & \text{if } AR_{\text{rot}} \le 1.38 \wedge \Phi_{\text{hull}} \ge 0.85 \wedge S \ge 0.82,\\[2pt]
\text{Unclassified}, & \text{otherwise}.
\end{cases}
$$

The Section 4 **Min Size Advisor** surfaces both the morphological floor ($8\,s$ µm) and the diffraction/sizing floor ($5\,s$ µm) so objects below $8$ px can be excluded consistently across an experimental series as `size_filtered` debris.

### 9.4 Dual-Engine Classification

#### Engine A — Zero-Shot Physics + FFT Classifier

Objects passing global size bounds ($[d_{\min}, d_{\max}]$) and the solidity gate ($S \ge 0.82$, or the concave-triangle rescue $S \ge 0.66 \wedge \Phi \ge 0.28 \wedge N_{\text{hull}} \le 5 \wedge T_{\text{hull}} \ge 0.78 \wedge R_{\text{hull}} \le 0.72 \wedge H_3 \ge 0.028$) are scored competitively across all five shapes in $[0, 1]$:

| Parameter | Default | Role |
| --- | --- | --- |
| `min_classify_px` | 13 px | Zero-shot anti-pixelation gate |
| `min_solidity` | 0.82 | General convexity gate rejecting background gaps |
| `rod_min_ar` | 2.15 | Minimum $AR_{\text{rot}}$ for rods (with $E_{\text{rect}} \ge 0.62$, $H_3 < 0.045$) |
| `tri_min_triangularity` | 0.78 | Minimum $T_{\text{hull}}$ for triangles (with $H_3 \ge 0.028$, $R_{\text{hull}} \le 0.74$) |
| `quad_min_rectangularity` | 0.80 | Box-quad gate (plus diamond gate requiring $N_{\text{hull}} = 4$, $S_4 \ge 0.62$) |
| Polygon resolution gate | 22 px | Minimum $d_{\text{px}}$ for zero-shot pentagons/hexagons/octagons |
| Minimum winning score | 0.22 | Scores below 0.22 are routed to `Unclassified` |

#### Engine B — Few-Shot Soft-Voting ML Ensemble

For high-accuracy batch series, a calibrated soft-voting ensemble (`shape_ml.py`) combines three complementary class-balanced learners, each preceded by median imputation (`SimpleImputer`):

$$
\hat{p}(c \mid \mathbf{x}) = \frac{1}{3}\!\left(p_{\text{ET}}(c \mid \mathbf{x}) + p_{\text{SVM}}(c \mid \mathbf{x}) + p_{\text{LR}}(c \mid \mathbf{x})\right).
$$

**Purpose:** blend non-linear tree boundaries, smooth kernel margins, and regularized linear planes so small multi-image training banks (~150–400 verified objects) generalize cleanly across temperatures and fields of view.

**Where:**

- $p_{\text{ET}}$ — `ExtraTreesClassifier` (350 trees, `min_samples_leaf=2`, balanced weights);
- $p_{\text{SVM}}$ — `RobustScaler + SVC` (RBF kernel, $C = 6.0$, balanced weights, Platt probability scaling);
- $p_{\text{LR}}$ — `StandardScaler + LogisticRegression` ($C = 2.0$, balanced weights, max 2000 iterations);
- predicted class is $\arg\max_c \hat{p}(c \mid \mathbf{x})$ when $\max_c \hat{p}(c \mid \mathbf{x}) \ge \tau_{\text{conf}}$ (default $\tau_{\text{conf}} = 0.45$), and `Unclassified` otherwise.

Models are validated with Stratified $k$-Fold Cross-Validation ($k = \min(5, \min_c n_c)$) reporting `Macro-F1`, `Balanced Accuracy`, per-class F1, confusion matrix, and an out-of-fold conflict audit table sorted by lowest true-label probability.

### 9.5 Per-Class Granulometry

For each geometric class, PhasePix reports object count ($n$), Count Share (%), Area Share (%), mean $d_{\text{eq}}$, median $D_{50}$, mean projected area, mean rotated length $L$ and width $W$, and mean $AR_{\text{rot}}$. Because surface- and volume-weighted moment diameters ($D[3,2]$, $D[4,3]$) assume spherical 3D volume/surface scaling, they are reported **strictly for the `Sphere` class** and left undefined (`—`) for anisotropic shapes and the pooled total.

## 10. 🎯 Uncertainty Propagation

$$
\frac{\delta d}{d} = \frac{\delta s}{s},
\qquad
\frac{\delta A}{A} = 2\,\frac{\delta s}{s},
\qquad
\delta \text{Span} \approx \frac{\delta s}{s}\cdot\frac{D_{90}+D_{10}}{D_{50}} .
$$

**Purpose:** state how a calibration error moves each reported quantity. Because
all lengths scale linearly with $s$, a systematic offset cancels in the
dimensionless shape metrics ($C$, $S$, $AR$) but not in the size distribution.

**Where:**

- $\delta s/s$ — relative calibration uncertainty of the objective preset;
- $\delta d$, $\delta A$ — induced size and area uncertainties;
- $\delta\text{Span}$ — worst-case width uncertainty, which is the most
  calibration-sensitive reported number.

Additional, non-calibration uncertainty sources are the segmentation boundary
(≈ 1 px per side, i.e. ≈ 2 px per diameter) and the subjective choice of gates;
both are documented by archiving the parameter snapshot with the data.

## 11. ⚠️ Assumptions and Limitations

1. **Projection of a 3D droplet.** A droplet outside the focal plane is blurred
   symmetrically and measured with an inflated diameter; only in-focus droplets
   are valid.
2. **Refractive-index contrast.** A droplet whose refractive index matches the
   continuous phase is invisible, so the measured population is biased against
   such droplets.
3. **Coverslip flattening.** Compressed droplets violate sphericity; they are
   rejected rather than corrected.
4. **Crystal texture.** Smoothing removes internal structure but can also soften a
   genuinely irregular boundary — always confirm the ❄️ profile visually.
5. **Multi-scale merge order.** The coarse pass wins containment; a small droplet
   whose mask is fully inside a large (incorrectly merged) mask disappears.
6. **Bounded downscale.** When $k > 1$, droplets smaller than about 3 px on the
   downscaled plane fall below the measurable limit.

## 12. 🔁 Reproducibility Contract

Archive the raw micrographs, the objective preset name and its µm/px value, the
emulsion profile, the smoothing strength, the gate values, the image SHA-256 and
the build identity. These items are all captured in the JSON session manifest, so
the exact droplet table can be regenerated without relying on memory or on the
current sidebar state.

## 13. 📚 References

1. Stringer, C. et al. *Cellpose: a generalist algorithm for cellular
   segmentation.* Nature Methods 18, 100–106 (2021).
2. Tomasi, C. & Manduchi, R. *Bilateral filtering for gray and color images.*
   ICCV 1998, 839–846.
3. ISO 13320:2020 — *Particle size analysis, laser diffraction methods.*
4. McClements, D. J. *Food Emulsions: Principles, Practices and Techniques*,
   3rd ed. — droplet-size measurement and coalescence.
5. Russ, J. C. *The Image Processing Handbook*, 7th ed. — solidity, convexity
   and perimeter measurement.
6. Zuiderveld, K. *Contrast limited adaptive histogram equalization.* Graphics
   Gems IV, 474–485 (1994) — why CLAHE is disabled by default here.

---

*This methodology is mirrored by the downloadable Word document
[`docs/Methodology_Light.docx`](Methodology_Light.docx). Editing it by hand makes
your Word file authoritative — PhasePix serves it and will not regenerate it from
the Markdown.*


