"""
Module for quantitative morphological and photometric feature extraction from SEM images.
Calculates area, equivalent diameter, and mean intensity from labeled segmentation masks.
"""

from typing import Any, Iterable, Optional, Sequence, Tuple, Union
import io
import logging
import math
import zipfile
import cv2
import numpy as np
import pandas as pd
import scipy.interpolate as interp
from scipy.ndimage import find_objects, median_filter
from skimage.measure import regionprops
from skimage.segmentation import watershed
import tifffile

logger = logging.getLogger(__name__)

# Fraction of a globule's own segmented area that must fall inside the dilated
# bubble-rim band for it to count as Pickering corona (adsorbed) fat. A globule
# that merely touches the bubble still has its inner cap inside the band, while a
# free matrix globule that happens to sit in the neighbourhood does not.
_CORONA_OVERLAP_MIN = 0.15

# ---------------------------------------------------------------------------
# Three-phase contact angle (theta) geometry — locked in v1.8.0
# ---------------------------------------------------------------------------
# A cryo-SEM freeze-fractured bubble exposes TWO different globule populations on
# TWO different surfaces, and v1.8.0 keeps them strictly apart:
#
#   * Corona rim globules (is_corona_globule = True) sit on the fractured equatorial
#     perimeter cross-section  ->  theta_i = arcsin(L_c,i / D_i)  +  Rim Coverage (%)
#   * Interior adsorbed globules (is_corona_globule = False) sit on the inner crater
#     floor                    ->  Surface Coverage (%) + Packing Density (glob/µm²)
#
# CONTACT_ANGLE_MODE_INDIVIDUAL is therefore the ONLY theta recipe:
#
#       theta_i = arcsin(L_c,i / D_i) computed ONLY for corona rim globules, where
#       D_i is the globule's own measured diameter and L_c,i is the interfacial
#       contact chord measured on its own mask at the bubble boundary.
#
# CONTACT_ANGLE_MODE_REFERENCE (the legacy ``theta = arcsin(L_c / D_ref)`` recipe that
# mixed interior and corona globules into one global-reference angle) was retired in
# v1.8.0: the name is still accepted by ``contact_angle_mode`` for backward
# compatibility with old scripts/exports, but the value is ignored.
CONTACT_ANGLE_MODE_INDIVIDUAL = "individual_corona"
CONTACT_ANGLE_MODE_REFERENCE = "d_ref"  # retired in v1.8.0 — accepted but ignored
CONTACT_ANGLE_MODES = (CONTACT_ANGLE_MODE_INDIVIDUAL,)

# Half-width (px) of the interface strip used to measure the chord, capped so the
# chord of a strongly curved rim cannot be inflated by a wide band.
_CONTACT_STRIP_MAX_PX = 3
# Widest segmentation gap (px) between a globule mask and the bubble contour that
# still counts as interfacial contact. Absorbs the anti-aliased contour edge only.
_CONTACT_REACH_MAX_PX = 3
# Widest aspect ratio (major/minor axis) a corona rim globule may show and still enter
# the contact-angle statistics. Cryo-SEM freeze-fracture can cleave a globule
# off-centre and leave an elongated half-globule whose visible cross-section is not its
# true diameter, so such globules are flagged ``excluded_from_theta`` instead of
# distorting the mean theta.
_CORONA_MAX_ASPECT_RATIO = 1.65

# ---------------------------------------------------------------------------
# Rim-shard rejection (v1.8.4)
# ---------------------------------------------------------------------------
# A measurement-table (or Fourier-regularised) ``circularity`` is computed on a smoothed
# outline, so a thin CURVED strip lying along the bubble rim can still report a roundness
# that its raw pixels do not have. Two extra descriptors are therefore measured directly
# on the raw pixel mask of every corona candidate, and the WORST of the two circularities
# / solidities is used::
#
#     circularity = 4 * pi * area / perimeter**2   (chain-coded pixel perimeter)
#     solidity    = area / convex_hull_area        (crescents and rim strips are concave)
#
# A Pickering corona globule must be compact AND convex AND short. ``_CORONA_MIN_SOLIDITY``
# is the hard convexity floor of the corona population; values below
# ``_SHARD_MAX_SOLIDITY`` / above ``_SHARD_MAX_ASPECT_RATIO`` additionally identify the
# particle as a rim-wall shard, which is dropped from the INTERIOR crater population as
# well whenever it sits on the outer rim band instead of the eroded crater core — so a
# rim-edge artefact can pollute neither ``Surface Coverage`` nor ``Contact Angle θ Mode``.
_CORONA_MIN_SOLIDITY = 0.78
_SHARD_MAX_SOLIDITY = 0.72
_SHARD_MAX_ASPECT_RATIO = 1.85
# Fraction of a globule's own area that must sit in the interface strip before the shard
# is considered to lie ON the rim band (instead of inside the crater core).
_SHARD_STRIP_FRACTION_MIN = 0.50
# Smallest rim band (px) used by that outer-rim test, so the anti-aliased bubble edge can
# never be mistaken for the crater core.
_SHARD_RIM_BAND_MIN_PX = 3


SELF_SHAPING_CLASSES: Tuple[str, ...] = (
    "sphere",
    "triangle",
    "rod",
    "quadrilateral",
    "polygon",
)

SELF_SHAPING_DISPLAY_NAMES: dict[str, str] = {
    "sphere": "Sphere",
    "triangle": "Triangle",
    "rod": "Rod",
    "quadrilateral": "Quadrilateral",
    "polygon": "Polygon",
}

SHAPE_DESCRIPTOR_COLUMNS: Tuple[str, ...] = (
    "rot_length_um",
    "rot_width_um",
    "rot_aspect_ratio",
    "rectangularity",
    "triangularity",
    "circle_fill",
    "radial_cv",
    "hull_vertices",
    "hull_circularity",
    "tri_fill_hull",
    "rect_fill_hull",
    "circle_fill_hull",
    "in_out_ratio",
    "fft_h2",
    "fft_h3",
    "fft_h4",
    "fft_h5",
    "fft_h6",
    "fft_h8",
    "hu_log1",
    "hu_log2",
    "hu_log3",
    "dp_verts_fine",
    "max_edge_frac",
    "top3_edge_frac",
    "top4_edge_frac",
    "max_turn_deg",
    "border_touch_frac",
    "opt_interior_z",
    "opt_rim_contrast",
    "opt_interior_std",
    "opt_edge_grad",
    "opt_core_vs_ring",
)

SHAPE_ML_FEATURES: Tuple[str, ...] = (
    "solidity",
    "hull_circularity",
    "circularity",
    "rot_aspect_ratio",
    "rectangularity",
    "tri_fill_hull",
    "rect_fill_hull",
    "circle_fill_hull",
    "in_out_ratio",
    "radial_cv",
    "hull_vertices",
    "fft_h2",
    "fft_h3",
    "fft_h4",
    "fft_h5",
    "fft_h6",
    "fft_h8",
    "hu_log1",
    "hu_log2",
    "hu_log3",
    "dp_verts_fine",
    "max_edge_frac",
    "top3_edge_frac",
    "top4_edge_frac",
    "max_turn_deg",
    "border_touch_frac",
    "opt_interior_z",
    "opt_rim_contrast",
    "opt_interior_std",
    "opt_edge_grad",
    "opt_core_vs_ring",
)

_RADIAL_FFT_THETA = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)


def _contour_shape_descriptors(
    contour: np.ndarray,
    area_px_fallback: float,
    pixel_to_um_ratio: float = 1.0,
    binary_padded: Optional[np.ndarray] = None,
) -> dict:
    """
    Compute scale- and rotation-invariant contour and convex-hull shape descriptors.

    Uses exact external contour coordinates (``cv2.CHAIN_APPROX_NONE``) and
    computes area-ratio invariants in Green's-theorem contour coordinate space so
    squares reach ``rectangularity ~ 1.0``, concave cooling triangles score high
    ``tri_fill_hull``, and discrete circles score ``hull_circularity >= 0.97``.
    """
    ratio = float(pixel_to_um_ratio) if float(pixel_to_um_ratio) > 0 else 1.0
    cnt = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    c_area = float(cv2.contourArea(cnt))

    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    l_c = max(float(rw), float(rh))
    w_c = min(float(rw), float(rh))
    rot_len_px_phys = l_c + 1.0
    rot_wid_px_phys = w_c + 1.0
    rot_length_um = rot_len_px_phys * ratio
    rot_width_um = rot_wid_px_phys * ratio
    rot_aspect_ratio = rot_len_px_phys / max(rot_wid_px_phys, 1e-6)

    if c_area >= 1.0 and l_c > 0.5 and w_c > 0.5:
        rectangularity = float(np.clip(c_area / max(l_c * w_c, 1e-6), 0.0, 1.0))
    else:
        rectangularity = float(
            np.clip(
                float(area_px_fallback)
                / max(rot_len_px_phys * rot_wid_px_phys, 1e-6),
                0.0,
                1.0,
            )
        )

    try:
        _, tri_pts = cv2.minEnclosingTriangle(cnt)
        tri_area = (
            float(abs(cv2.contourArea(tri_pts.astype(np.float32))))
            if tri_pts is not None
            else 0.0
        )
    except Exception:
        tri_area = 0.0
    triangularity = (
        float(np.clip(c_area / max(tri_area, 1e-6), 0.0, 1.0))
        if (c_area >= 1.0 and tri_area > 0.0)
        else 0.0
    )

    try:
        (_, _), r_enc = cv2.minEnclosingCircle(cnt)
    except Exception:
        r_enc = 0.0
    if c_area >= 1.0 and r_enc > 0.25:
        circle_fill = float(
            np.clip(c_area / max(math.pi * (float(r_enc) ** 2), 1e-6), 0.0, 1.0)
        )
    else:
        circle_fill = float(
            np.clip(
                float(area_px_fallback)
                / max(math.pi * ((float(r_enc) + 0.5) ** 2), 1e-6),
                0.0,
                1.0,
            )
        )

    fft_h2 = 0.0
    fft_h3 = 0.0
    fft_h4 = 0.0
    fft_h5 = 0.0
    fft_h6 = 0.0
    fft_h8 = 0.0
    hu_log1 = 0.0
    hu_log2 = 0.0
    hu_log3 = 0.0

    pts = cnt.reshape(-1, 2).astype(np.float64)
    if len(pts) > 0:
        moments = cv2.moments(cnt)
        if moments["m00"] > 0.0:
            mx = float(moments["m10"] / moments["m00"])
            my = float(moments["m01"] / moments["m00"])
        else:
            mx = float(pts[:, 0].mean())
            my = float(pts[:, 1].mean())
        dx = pts[:, 0] - mx
        dy = pts[:, 1] - my
        radii = np.hypot(dx, dy)
        radial_cv = float(np.std(radii) / max(float(np.mean(radii)), 1e-6))
        if len(pts) >= 4 and float(radii.max()) > 1e-6:
            angles = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)
            order = np.argsort(angles)
            ang_s = angles[order]
            rad_s = radii[order]
            ang_ext = np.concatenate([ang_s - 2.0 * math.pi, ang_s, ang_s + 2.0 * math.pi])
            rad_ext = np.concatenate([rad_s, rad_s, rad_s])
            r_uniform = np.interp(_RADIAL_FFT_THETA, ang_ext, rad_ext)
            fft_mag = np.abs(np.fft.rfft(r_uniform))
            r0 = max(float(fft_mag[0]), 1e-6)
            fft_h2 = float(fft_mag[2] / r0)
            fft_h3 = float(fft_mag[3] / r0)
            fft_h4 = float(fft_mag[4] / r0)
            fft_h5 = float(fft_mag[5] / r0)
            fft_h6 = float(fft_mag[6] / r0)
            fft_h8 = float(fft_mag[8] / r0)
    else:
        radial_cv = 0.0

    hull = cv2.convexHull(cnt)
    hull_perim = float(cv2.arcLength(hull, True))
    hull_area = float(cv2.contourArea(hull))
    dp_verts_fine = 0.0
    max_edge_frac = 0.0
    top3_edge_frac = 0.0
    top4_edge_frac = 0.0
    max_turn_deg = 0.0
    if hull_perim > 0.0:
        approx = cv2.approxPolyDP(hull, 0.03 * hull_perim, True)
        hull_vertices = int(len(approx))
        approx_fine = cv2.approxPolyDP(hull, 0.015 * hull_perim, True).reshape(-1, 2).astype(np.float64)
        dp_verts_fine = float(len(approx_fine))
        if len(approx_fine) >= 2:
            edge_vecs = np.roll(approx_fine, -1, axis=0) - approx_fine
            edge_lens = np.hypot(edge_vecs[:, 0], edge_vecs[:, 1])
            poly_perim = float(edge_lens.sum())
            if poly_perim > 1e-6:
                seg_fracs = np.sort(edge_lens / poly_perim)[::-1]
                max_edge_frac = float(seg_fracs[0])
                top3_edge_frac = float(seg_fracs[:3].sum())
                top4_edge_frac = float(seg_fracs[:4].sum())
            v_prev = np.roll(edge_vecs, 1, axis=0)
            v_next = edge_vecs
            n_prev = np.hypot(v_prev[:, 0], v_prev[:, 1])
            n_next = np.hypot(v_next[:, 0], v_next[:, 1])
            valid_v = (n_prev > 1e-6) & (n_next > 1e-6)
            if np.any(valid_v):
                cos_a = np.clip(
                    np.sum(v_prev[valid_v] * v_next[valid_v], axis=1)
                    / (n_prev[valid_v] * n_next[valid_v]),
                    -1.0,
                    1.0,
                )
                max_turn_deg = float(np.max(np.degrees(np.arccos(cos_a))))
    else:
        hull_vertices = int(len(hull))
    hull_circularity = (
        float(np.clip((4.0 * math.pi * hull_area) / max(hull_perim ** 2, 1e-6), 0.0, 1.0))
        if (hull_perim > 0.0 and hull_area > 0.0)
        else 0.0
    )

    tri_fill_hull = (
        float(np.clip(hull_area / max(tri_area, 1e-6), 0.0, 1.0))
        if (hull_area >= 1.0 and tri_area > 0.0)
        else 0.0
    )
    rect_fill_hull = (
        float(np.clip(hull_area / max(l_c * w_c, 1e-6), 0.0, 1.0))
        if (hull_area >= 1.0 and l_c > 0.5 and w_c > 0.5)
        else float(rectangularity)
    )
    circle_fill_hull = (
        float(np.clip(hull_area / max(math.pi * (float(r_enc) ** 2), 1e-6), 0.0, 1.0))
        if (hull_area >= 1.0 and r_enc > 0.25)
        else float(circle_fill)
    )

    # Binary-mask Hu moments + inscribed-to-circumscribed radius ratio
    if binary_padded is not None and binary_padded.size > 0:
        local_mask_u8 = (binary_padded > 0).astype(np.uint8)
    elif len(pts) > 0:
        min_xy = np.floor(pts.min(axis=0)).astype(np.int32)
        max_xy = np.ceil(pts.max(axis=0)).astype(np.int32)
        bw_loc = max(int(max_xy[0] - min_xy[0] + 1), 1)
        bh_loc = max(int(max_xy[1] - min_xy[1] + 1), 1)
        local_pad = np.zeros((bh_loc + 2, bw_loc + 2), dtype=np.uint8)
        shifted_cnt = np.round(cnt - min_xy.reshape(1, 1, 2)).astype(np.int32) + 1
        cv2.drawContours(local_pad, [shifted_cnt], -1, 1, thickness=cv2.FILLED)
        local_mask_u8 = local_pad
    else:
        local_mask_u8 = np.zeros((0, 0), dtype=np.uint8)

    if local_mask_u8.size > 0:
        m_bin = cv2.moments(local_mask_u8, binaryImage=True)
        if m_bin["m00"] > 0.0:
            hu_raw = cv2.HuMoments(m_bin).flatten()
            hu_logs = [
                (
                    float(-np.sign(float(hv_i)) * math.log10(max(abs(float(hv_i)), 1e-12)))
                    + 0.0
                )
                for hv_i in hu_raw[:3]
            ]
            hu_log1, hu_log2, hu_log3 = hu_logs[0], hu_logs[1], hu_logs[2]
        dt = cv2.distanceTransform(local_mask_u8, cv2.DIST_L2, 5)
    else:
        dt = np.zeros((0, 0), dtype=np.float32)

    r_inscribed = float(dt.max()) if dt.size > 0 else 0.0
    in_out_ratio = (
        float(np.clip(r_inscribed / max(float(r_enc), 1e-6), 0.0, 1.0))
        if r_enc > 0.25
        else 1.0
    )

    return {
        "rot_length_um": float(rot_length_um),
        "rot_width_um": float(rot_width_um),
        "rot_aspect_ratio": float(rot_aspect_ratio),
        "rectangularity": float(rectangularity),
        "triangularity": float(triangularity),
        "circle_fill": float(circle_fill),
        "radial_cv": float(radial_cv),
        "hull_vertices": int(hull_vertices),
        "hull_circularity": float(hull_circularity),
        "tri_fill_hull": float(tri_fill_hull),
        "rect_fill_hull": float(rect_fill_hull),
        "circle_fill_hull": float(circle_fill_hull),
        "in_out_ratio": float(in_out_ratio),
        "fft_h2": float(fft_h2),
        "fft_h3": float(fft_h3),
        "fft_h4": float(fft_h4),
        "fft_h5": float(fft_h5),
        "fft_h6": float(fft_h6),
        "fft_h8": float(fft_h8),
        "hu_log1": float(hu_log1),
        "hu_log2": float(hu_log2),
        "hu_log3": float(hu_log3),
        "dp_verts_fine": float(dp_verts_fine),
        "max_edge_frac": float(max_edge_frac),
        "top3_edge_frac": float(top3_edge_frac),
        "top4_edge_frac": float(top4_edge_frac),
        "max_turn_deg": float(max_turn_deg),
        "border_touch_frac": 0.0,
        "opt_interior_z": 0.0,
        "opt_rim_contrast": 0.0,
        "opt_interior_std": 0.0,
        "opt_edge_grad": 0.0,
        "opt_core_vs_ring": 0.0,
    }


def compute_shape_descriptors(
    mask: np.ndarray,
    pixel_to_um_ratio: float = 1.0,
    raw_img: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Compute invariant geometric, facet, border, and optical shape descriptors
    for every labeled object in ``mask``.

    Extracts exact external contours (``cv2.CHAIN_APPROX_NONE``) on 1-px padded
    bounding-box crops from ``scipy.ndimage.find_objects`` so border-touching
    objects remain closed and runtime scales linearly with object area.

    Args:
        mask: 2D integer label mask (``0`` = background, ``1..N`` = objects).
        pixel_to_um_ratio: Spatial calibration factor (µm/px).
        raw_img: Optional 2D/3D micrograph aligned with ``mask`` used to compute
            robust optical contrast features (``opt_*``).

    Returns:
        pd.DataFrame: Columns ``id`` plus :data:`SHAPE_DESCRIPTOR_COLUMNS`.
    """
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a numpy ndarray.")
    if pixel_to_um_ratio <= 0:
        raise ValueError(f"pixel_to_um_ratio must be positive, got {pixel_to_um_ratio}")

    mask_2d = mask.squeeze() if mask.ndim == 3 else mask
    if mask_2d.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {mask.shape}")

    cols = ["id", *SHAPE_DESCRIPTOR_COLUMNS]
    mask_int = mask_2d.astype(np.int32, copy=False)
    if mask_int.size == 0 or int(mask_int.max()) <= 0:
        return pd.DataFrame(columns=cols)

    h_img, w_img = mask_int.shape[:2]
    gray_f: Optional[np.ndarray] = None
    grad_mag: Optional[np.ndarray] = None
    img_med = 0.0
    img_scale = 8.0
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    if (
        raw_img is not None
        and isinstance(raw_img, np.ndarray)
        and raw_img.ndim in (2, 3)
        and raw_img.shape[:2] == (h_img, w_img)
    ):
        if raw_img.ndim == 3:
            if raw_img.dtype == np.uint8 and raw_img.shape[2] >= 3:
                gray_f = cv2.cvtColor(
                    raw_img[:, :, :3], cv2.COLOR_RGB2GRAY
                ).astype(np.float32)
            else:
                gray_f = raw_img[:, :, :3].astype(np.float32).mean(axis=-1)
        else:
            gray_f = raw_img.astype(np.float32, copy=False)
        img_med = float(np.median(gray_f))
        p05, p95 = np.percentile(gray_f, [5.0, 95.0])
        img_scale = max(float(p95 - p05), 8.0)
        gx_s = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy_s = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx_s, gy_s)

    slices = find_objects(mask_int)
    data: dict[str, list] = {name: [] for name in cols}

    for obj_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        y0, y1 = int(sl[0].start), int(sl[0].stop)
        x0, x1 = int(sl[1].start), int(sl[1].stop)
        sub = (mask_int[sl] == obj_id).astype(np.uint8)
        area_px = int(np.count_nonzero(sub))
        if area_px <= 0:
            continue
        padded = np.pad(sub, ((1, 1), (1, 1)), mode="constant", constant_values=0)
        cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        desc = _contour_shape_descriptors(
            cnt,
            area_px_fallback=float(area_px),
            pixel_to_um_ratio=float(pixel_to_um_ratio),
            binary_padded=padded,
        )

        # Fraction of external contour pixels within 2 px of any image border
        c_pts = cnt.reshape(-1, 2)
        if len(c_pts) > 0:
            gx_c = x0 + c_pts[:, 0] - 1
            gy_c = y0 + c_pts[:, 1] - 1
            on_border = (
                (gx_c <= 2) | (gx_c >= (w_img - 3)) | (gy_c <= 2) | (gy_c >= (h_img - 3))
            )
            desc["border_touch_frac"] = float(np.mean(on_border))

        # Tight 3-px padded optical contrast descriptors
        if gray_f is not None and grad_mag is not None:
            py0 = max(0, y0 - 3)
            py1 = min(h_img, y1 + 3)
            px0 = max(0, x0 - 3)
            px1 = min(w_img, x1 + 3)
            loc_u8 = (mask_int[py0:py1, px0:px1] == obj_id).astype(np.uint8)
            loc_bool = loc_u8 > 0
            if np.any(loc_bool):
                eroded = cv2.erode(loc_u8, k3) > 0
                core_mask = eroded if np.any(eroded) else loc_bool
                outer_ring_2px = (cv2.dilate(loc_u8, k5) > 0) & (~loc_bool)
                inner_ring_1px = loc_bool & (~core_mask)
                if not np.any(inner_ring_1px):
                    inner_ring_1px = loc_bool
                g_crop = gray_f[py0:py1, px0:px1]
                grad_crop = grad_mag[py0:py1, px0:px1]
                core_med = float(np.median(g_crop[core_mask]))
                desc["opt_interior_z"] = float((core_med - img_med) / img_scale)
                desc["opt_rim_contrast"] = (
                    float((core_med - float(np.mean(g_crop[outer_ring_2px]))) / img_scale)
                    if np.any(outer_ring_2px)
                    else 0.0
                )
                desc["opt_interior_std"] = float(np.std(g_crop[loc_bool]) / img_scale)
                desc["opt_edge_grad"] = float(np.mean(grad_crop[inner_ring_1px]) / img_scale)
                desc["opt_core_vs_ring"] = float(
                    (core_med - float(np.median(g_crop[inner_ring_1px]))) / img_scale
                )

        data["id"].append(int(obj_id))
        for k in SHAPE_DESCRIPTOR_COLUMNS:
            data[k].append(desc[k])

    return pd.DataFrame(data, columns=cols)


def classify_self_shaping_morphologies(
    df: pd.DataFrame,
    pixel_to_um_ratio: float = 1.0,
    min_size_um: float = 0.50,
    max_size_um: float = 150.0,
    min_classify_px: float = 13.0,
    min_solidity: float = 0.82,
    rod_min_ar: float = 2.15,
    tri_min_triangularity: float = 0.78,
    quad_min_rectangularity: float = 0.80,
    sphere_min_circularity: float = 0.86,
    per_shape_min_um: Optional[dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Classify Self-Shaping Emulsion droplets using Method 1: Scale-Normalized
    Radial FFT Harmonic Spectrum (``H2..H8``) and Soft Competitive Scoring.

    Assigns ``phase_class`` in {``"sphere"``, ``"triangle"``, ``"rod"``,
    ``"quadrilateral"``, ``"polygon"``, ``"Unclassified"``} alongside
    ``shape_confidence`` (0–100%).
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        out = pd.DataFrame() if df is None else df.copy()
        if "phase_class" not in out.columns:
            out["phase_class"] = pd.Series(dtype=str)
        if "shape_confidence" not in out.columns:
            out["shape_confidence"] = pd.Series(dtype=float)
        if "size_filtered" not in out.columns:
            out["size_filtered"] = pd.Series(dtype=bool)
        if "excluded" not in out.columns:
            out["excluded"] = pd.Series(dtype=bool)
        return out

    ratio = float(pixel_to_um_ratio) if float(pixel_to_um_ratio) > 0 else 1.0
    out = df.copy()

    shape_min_map: dict[str, float] = {}
    if isinstance(per_shape_min_um, dict):
        for k, v in per_shape_min_um.items():
            if v is not None:
                try:
                    shape_min_map[str(k).strip().lower()] = max(float(v), 0.0)
                except (TypeError, ValueError):
                    continue

    def _passes_shape_min_um(shape_key: str, d_um_val: float) -> bool:
        return d_um_val >= shape_min_map.get(shape_key, 0.0)

    n_rows = len(out)
    diam_um = pd.to_numeric(out.get("diameter_um", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    sol = pd.to_numeric(out.get("solidity", 1.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    circ = pd.to_numeric(out.get("circularity", 1.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    if "rot_aspect_ratio" in out.columns:
        rot_ar = pd.to_numeric(out["rot_aspect_ratio"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    else:
        rot_ar = pd.to_numeric(out.get("aspect_ratio", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)

    if "rot_length_um" in out.columns:
        rot_len = pd.to_numeric(out["rot_length_um"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        rot_len = diam_um * np.sqrt(np.maximum(rot_ar, 1.0))

    rect = pd.to_numeric(out.get("rectangularity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hverts = pd.to_numeric(out.get("hull_vertices", 0), errors="coerce").fillna(0).to_numpy(dtype=int)

    if "hull_circularity" in out.columns:
        hcirc = pd.to_numeric(out["hull_circularity"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    elif "_hull_circularity" in out.columns:
        hcirc = pd.to_numeric(out["_hull_circularity"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    else:
        hcirc = pd.to_numeric(out.get("circularity", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)

    if "tri_fill_hull" in out.columns:
        tri_hull = pd.to_numeric(out["tri_fill_hull"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        tri_hull = pd.to_numeric(out.get("triangularity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    if "rect_fill_hull" in out.columns:
        rect_hull = pd.to_numeric(out["rect_fill_hull"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        rect_hull = rect

    if "circle_fill_hull" in out.columns:
        cfill_hull = pd.to_numeric(out["circle_fill_hull"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        cfill_hull = pd.to_numeric(out.get("circle_fill", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    if "in_out_ratio" in out.columns:
        io_ratio = pd.to_numeric(out["in_out_ratio"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    else:
        io_ratio = np.ones(n_rows, dtype=float)

    fft_h3_arr = pd.to_numeric(out.get("fft_h3", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fft_h4_arr = pd.to_numeric(out.get("fft_h4", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fft_h5_arr = pd.to_numeric(out.get("fft_h5", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fft_h6_arr = pd.to_numeric(out.get("fft_h6", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    fft_h8_arr = pd.to_numeric(out.get("fft_h8", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    def _clip01(val: float) -> float:
        return 0.0 if val <= 0.0 else (1.0 if val >= 1.0 else float(val))

    labels = ["Unclassified"] * n_rows
    confs = np.zeros(n_rows, dtype=float)
    size_filtered_flags = np.zeros(n_rows, dtype=bool)
    _tri_min_px = max(10.0, 0.80 * float(min_classify_px))
    _poly_min_px = max(float(min_classify_px), 22.0)

    for idx in range(n_rows):
        d_um = float(diam_um[idx])
        s = float(sol[idx])
        c = float(circ[idx])
        d_px = d_um / ratio
        ar = float(rot_ar[idx])
        r = float(rect[idx])
        hv = int(hverts[idx])
        hc = float(hcirc[idx])
        tfh = float(tri_hull[idx])
        rfh = float(rect_hull[idx])
        cfh = float(cfill_hull[idx])
        io = float(io_ratio[idx])
        h3 = float(fft_h3_arr[idx])
        h4 = float(fft_h4_arr[idx])
        h5 = float(fft_h5_arr[idx])
        h6 = float(fft_h6_arr[idx])
        h8 = float(fft_h8_arr[idx])

        # Regular-n-gon normalized symmetry indices S_n = (n^2 - 1) * H_n
        s3 = 8.0 * h3
        s4 = 15.0 * h4
        s5 = 24.0 * h5
        s6 = 35.0 * h6
        s8 = (63.0 * h8) if d_px >= 24.0 else 0.0

        # Step 1: Global size bounds (mark out-of-range debris as size_filtered/excluded, not Unclassified)
        if d_um < float(min_size_um) or d_um > float(max_size_um):
            size_filtered_flags[idx] = True
            labels[idx] = "size_filtered"
            confs[idx] = 0.0
            continue

        # Step 2: Anti-pixelation resolution gate for tiny droplets (< min_classify_px)
        # Placed before the general solidity gate so tiny elongated rod slivers
        # (solidity >= 0.72) are never blocked or defaulted into fake spheres.
        if d_px < float(min_classify_px):
            if ar >= 2.0 and s >= 0.72 and _passes_shape_min_um("rod", float(rot_len[idx])):
                labels[idx] = "rod"
                confs[idx] = round(
                    100.0 * _clip01(0.68 + 0.32 * _clip01((ar - 2.0) / 1.2)),
                    1,
                )
            elif (
                ar <= 1.38
                and hc >= 0.85
                and s >= 0.82
                and _passes_shape_min_um("sphere", d_um)
            ):
                labels[idx] = "sphere"
                confs[idx] = round(
                    100.0 * _clip01(0.65 + 0.30 * _clip01((hc - 0.85) / 0.14)),
                    1,
                )
            else:
                labels[idx] = "Unclassified"
                confs[idx] = 0.0
            continue

        # Step 3: Solidity gate with concave-sided cooling triangle rescue
        # Require s >= 0.66, circularity >= 0.28, and hull_vertices <= 5 so jagged
        # multi-lobe background crevices never slip into Triangle.
        is_concave_tri = (
            d_px >= _tri_min_px
            and s >= 0.66
            and c >= 0.28
            and hv <= 5
            and tfh >= max(0.75, float(tri_min_triangularity))
            and rfh <= 0.72
            and h3 >= 0.028
        )
        if s < float(min_solidity) and not is_concave_tri:
            labels[idx] = "Unclassified"
            confs[idx] = 0.0
            continue

        # Step 4: Soft competitive scores [0..1] across all 5 classes
        sc_tri = 0.0
        if (
            s >= 0.66
            and c >= 0.28
            and hv <= 5
            and tfh >= (float(tri_min_triangularity) - 0.03)
            and h3 >= 0.028
            and rfh <= 0.74
            and _passes_shape_min_um("triangle", d_um)
        ):
            sc_tri = (
                0.45 * _clip01((tfh - (float(tri_min_triangularity) - 0.08)) / 0.16)
                + 0.35 * _clip01((s3 - 0.20) / 0.55)
                + 0.20 * _clip01((0.75 - rfh) / 0.18)
            )

        sc_rod = 0.0
        if (
            ar >= float(rod_min_ar)
            and r >= 0.62
            and h3 < 0.045
            and _passes_shape_min_um("rod", float(rot_len[idx]))
        ):
            sc_rod = (
                0.45 * _clip01((ar - (float(rod_min_ar) - 0.30)) / 0.90)
                + 0.30 * _clip01((r - 0.58) / 0.25)
                + 0.25 * _clip01((0.045 - h3) / 0.035) * _clip01((0.84 - tfh) / 0.16)
            )

        sc_quad = 0.0
        is_box_quad = (
            r >= float(quad_min_rectangularity)
            and cfh <= 0.78
            and hc <= 0.915
            and h3 < 0.035
            and ar < float(rod_min_ar)
            and (hv in (4, 5) or r >= 0.88)
        )
        is_diamond_quad = (
            hv == 4
            and s4 >= 0.62
            and h3 < 0.025
            and cfh <= 0.74
            and hc <= 0.88
            and ar < float(rod_min_ar)
            and s >= 0.88
        )
        if (is_box_quad or is_diamond_quad) and _passes_shape_min_um("quadrilateral", d_um):
            s_q_rect = _clip01((r - 0.74) / 0.18) if is_box_quad else _clip01((s4 - 0.50) / 0.50)
            sc_quad = min(
                1.0,
                0.35 * s_q_rect
                + 0.25 * _clip01((s4 - 0.25) / 0.65)
                + 0.25 * _clip01((0.82 - cfh) / 0.22)
                + 0.15 * _clip01((0.035 - h3) / 0.025)
                + (0.10 if hv == 4 else 0.0),
            )

        sc_poly = 0.0
        poly_sym = max(s5, s6, s8 if s4 < 0.45 else 0.0)
        has_poly = (
            d_px >= _poly_min_px
            and s >= 0.90
            and ar <= 1.35
            and h3 < 0.042
            and s4 < 0.50
            and _passes_shape_min_um("polygon", d_um)
            and (
                (
                    hc < 0.935
                    and cfh < 0.85
                    and (s5 >= 0.68 or s6 >= 0.68 or hv in (5, 6, 7))
                )
                or (
                    d_px >= 30.0
                    and s8 >= 0.72
                    and s4 < 0.35
                    and hc < 0.968
                    and io < 0.915
                )
            )
        )
        if has_poly:
            sc_poly = (
                0.55 * _clip01((poly_sym - 0.45) / 0.50)
                + 0.25 * _clip01((0.985 - hc) / 0.08)
                + 0.20 * _clip01((0.950 - io) / 0.12)
            )

        sc_sph = 0.0
        max_facet_sym = max(s3, s4, s5, s6, s8)
        if hc >= 0.88 and ar < float(rod_min_ar) and _passes_shape_min_um("sphere", d_um):
            sc_sph = (
                0.30 * _clip01((hc - 0.88) / 0.10)
                + 0.40 * _clip01((0.72 - max_facet_sym) / 0.52)
                + 0.15 * _clip01((1.65 - ar) / 0.55)
                + 0.15 * _clip01((io - 0.78) / 0.18)
            )

        scores_sorted = sorted(
            (
                ("triangle", sc_tri),
                ("rod", sc_rod),
                ("quadrilateral", sc_quad),
                ("polygon", sc_poly),
                ("sphere", sc_sph),
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
        best_cls, best_sc = scores_sorted[0]
        second_sc = scores_sorted[1][1]
        if best_sc < 0.22:
            labels[idx] = "Unclassified"
            confs[idx] = round(best_sc * 100.0, 1)
        else:
            labels[idx] = best_cls
            confs[idx] = round(
                100.0 * _clip01(0.65 * best_sc + 0.35 * _clip01((best_sc - second_sc) / 0.35 + 0.35)),
                1,
            )

    out["phase_class"] = labels
    out["size_filtered"] = size_filtered_flags
    out["excluded"] = size_filtered_flags
    out["shape_confidence"] = np.round(confs, 1)
    if "_hull_circularity" in out.columns:
        out = out.drop(columns=["_hull_circularity"])
    return out


def compute_sub_resolution_diagnostics(
    df: pd.DataFrame,
    pixel_to_um_ratio: float,
    floor_px: float = 8.0,
) -> dict[str, Any]:
    """
    Compute objective morphological resolution floors and live sub-floor
    sliver diagnostics for the current Self-Shaping micrograph.
    """
    ratio = float(pixel_to_um_ratio) if float(pixel_to_um_ratio) > 0 else 1.0
    f_px = float(floor_px) if float(floor_px) > 0 else 8.0
    res: dict[str, Any] = {
        "floor_px": f_px,
        "floor_um": round(f_px * ratio, 4),
        "diffraction_floor_px": 5.0,
        "diffraction_floor_um": round(5.0 * ratio, 4),
        "total_objects": 0,
        "sub_floor_count": 0,
        "sub_floor_pct": 0.0,
        "tiny_rod_count": 0,
        "tiny_sphere_count": 0,
        "irregular_sliver_count": 0,
        "irregular_sliver_pct": 0.0,
    }
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return res

    n_total = len(df)
    diam_um = pd.to_numeric(df.get("diameter_um", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    diam_px = diam_um / ratio
    if "rot_aspect_ratio" in df.columns:
        rot_ar = pd.to_numeric(df["rot_aspect_ratio"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
    else:
        rot_ar = pd.to_numeric(df.get("aspect_ratio", 1.0), errors="coerce").fillna(1.0).to_numpy(dtype=float)
    sol = pd.to_numeric(df.get("solidity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if "hull_circularity" in df.columns:
        hcirc = pd.to_numeric(df["hull_circularity"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        hcirc = pd.to_numeric(df.get("circularity", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    sub_mask = diam_px < f_px
    n_sub = int(np.sum(sub_mask))
    tiny_rod = sub_mask & (rot_ar >= 2.0) & (sol >= 0.72)
    tiny_sphere = (
        sub_mask
        & (~tiny_rod)
        & (rot_ar <= 1.38)
        & (hcirc >= 0.85)
        & (sol >= 0.82)
    )
    tiny_irreg = sub_mask & (~tiny_rod) & (~tiny_sphere)

    n_rod = int(np.sum(tiny_rod))
    n_sph = int(np.sum(tiny_sphere))
    n_irreg = int(np.sum(tiny_irreg))

    res.update(
        {
            "total_objects": n_total,
            "sub_floor_count": n_sub,
            "sub_floor_pct": round(100.0 * n_sub / max(n_total, 1), 1),
            "tiny_rod_count": n_rod,
            "tiny_sphere_count": n_sph,
            "irregular_sliver_count": n_irreg,
            "irregular_sliver_pct": round(100.0 * n_irreg / max(n_sub, 1), 1),
        }
    )
    return res


def summarize_self_shaping_classes(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Aggregate Self-Shaping Emulsion measurements across the 5 geometric shape classes.

    Moment diameters ``D[3,2]`` and ``D[4,3]`` assume spherical 3D volume/surface
    scaling and are reported strictly for ``Sphere`` (``NaN`` for anisotropic
    shapes and ``Total Classified``).
    """
    cols = [
        "Shape Class",
        "Count (n)",
        "Count Share (%)",
        "Area Share (%)",
        "Mean d_eq (µm)",
        "Median D50 (µm)",
        "Mean Area (µm²)",
        "D[3,2] (µm)",
        "D[4,3] (µm)",
        "Mean Length L (µm)",
        "Mean Width W (µm)",
        "Mean Aspect Ratio",
    ]

    def _empty_row(label: str) -> dict:
        is_sphere = label == "Sphere"
        return {
            "Shape Class": label,
            "Count (n)": 0,
            "Count Share (%)": 0.0,
            "Area Share (%)": 0.0,
            "Mean d_eq (µm)": 0.0,
            "Median D50 (µm)": 0.0,
            "Mean Area (µm²)": 0.0,
            "D[3,2] (µm)": 0.0 if is_sphere else float("nan"),
            "D[4,3] (µm)": 0.0 if is_sphere else float("nan"),
            "Mean Length L (µm)": 0.0,
            "Mean Width W (µm)": 0.0,
            "Mean Aspect Ratio": 0.0,
        }

    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "phase_class" not in df.columns:
        rows = [_empty_row(SELF_SHAPING_DISPLAY_NAMES[k]) for k in SELF_SHAPING_CLASSES]
        rows.append(_empty_row("Total Classified"))
        return pd.DataFrame(rows, columns=cols)

    work = df.copy()
    if "size_filtered" in work.columns or "excluded" in work.columns:
        sf_col = pd.Series(False, index=work.index)
        if "size_filtered" in work.columns:
            sf_col = sf_col | work["size_filtered"].fillna(False).astype(bool)
        if "excluded" in work.columns:
            sf_col = sf_col | work["excluded"].fillna(False).astype(bool)
        work = work[~sf_col].copy()
    work["_phase_norm"] = work["phase_class"].astype(str).str.strip().str.lower()
    classified = work[work["_phase_norm"].isin(SELF_SHAPING_CLASSES)].copy()
    total_count = int(len(classified))
    total_area = float(
        pd.to_numeric(classified.get("area_um2", 0.0), errors="coerce").fillna(0.0).sum()
    )

    def _build_row(label: str, subset: pd.DataFrame) -> dict:
        cnt = int(len(subset))
        if cnt == 0:
            return _empty_row(label)
        diams = pd.to_numeric(subset.get("diameter_um", 0.0), errors="coerce").dropna().to_numpy(dtype=float)
        areas = pd.to_numeric(subset.get("area_um2", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        len_col = "rot_length_um" if "rot_length_um" in subset.columns else "major_axis_um"
        wid_col = "rot_width_um" if "rot_width_um" in subset.columns else "minor_axis_um"
        ar_col = "rot_aspect_ratio" if "rot_aspect_ratio" in subset.columns else "aspect_ratio"
        lens = pd.to_numeric(subset.get(len_col, 0.0), errors="coerce").dropna().to_numpy(dtype=float)
        wids = pd.to_numeric(subset.get(wid_col, 0.0), errors="coerce").dropna().to_numpy(dtype=float)
        ars = pd.to_numeric(subset.get(ar_col, 0.0), errors="coerce").dropna().to_numpy(dtype=float)

        gran = _compute_granulometry_dict(diams)
        area_sum = float(areas.sum())
        is_sphere = label == "Sphere"
        return {
            "Shape Class": label,
            "Count (n)": cnt,
            "Count Share (%)": round(100.0 * cnt / total_count, 2) if total_count > 0 else 0.0,
            "Area Share (%)": round(100.0 * area_sum / total_area, 2) if total_area > 0 else 0.0,
            "Mean d_eq (µm)": round(float(np.mean(diams)), 2) if diams.size > 0 else 0.0,
            "Median D50 (µm)": float(gran["D50 (µm)"]),
            "Mean Area (µm²)": round(float(np.mean(areas)), 2) if areas.size > 0 else 0.0,
            "D[3,2] (µm)": float(gran["D[3,2] (µm)"]) if is_sphere else float("nan"),
            "D[4,3] (µm)": float(gran["D[4,3] (µm)"]) if is_sphere else float("nan"),
            "Mean Length L (µm)": round(float(np.mean(lens)), 2) if lens.size > 0 else 0.0,
            "Mean Width W (µm)": round(float(np.mean(wids)), 2) if wids.size > 0 else 0.0,
            "Mean Aspect Ratio": round(float(np.mean(ars)), 2) if ars.size > 0 else 0.0,
        }

    records = []
    for cls_key in SELF_SHAPING_CLASSES:
        sub = classified[classified["_phase_norm"] == cls_key]
        records.append(_build_row(SELF_SHAPING_DISPLAY_NAMES[cls_key], sub))
    records.append(_build_row("Total Classified", classified))
    return pd.DataFrame(records, columns=cols)


def extract_metrics(
    original_image: np.ndarray,
    mask: np.ndarray,
    pixel_to_um_ratio: float = 1.0,
    include_shape_descriptors: bool = False,
) -> pd.DataFrame:
    """
    Extract morphological and photometric metrics for each segmented object in the mask.

    Uses skimage.measure.regionprops with intensity_image=original_image to extract:
    1) Object Area converted to square micrometers (area_um2).
    2) Mean pixel intensity on the original grayscale image (mean_intensity).
    3) Equivalent spherical/circular diameter in micrometers (diameter_um) calculated
       using the formula: sqrt(4 * area / pi).
    4) Circularity shape factor calculated as: (4 * pi * area_px) / (perimeter ** 2).
    5) Spatial centroid coordinates: centroid_x (column), centroid_y (row).

    Args:
        original_image: 2D numpy array containing the raw grayscale SEM image.
        mask: 2D integer numpy array containing labeled object masks (0=background, 1..N=objects).
        pixel_to_um_ratio: Spatial calibration factor in micrometers per pixel (um/pixel).
            Must be greater than 0. Defaults to 1.0.

    Returns:
        pd.DataFrame: DataFrame containing metrics with columns:
            - 'id': Unique integer label of each segmented object.
            - 'area_um2': Object area in square micrometers (um^2).
            - 'diameter_um': Equivalent circular diameter in micrometers (um).
            - 'mean_intensity': Mean grayscale pixel intensity of the object.
            - 'circularity': Shape factor (1.0 for perfect circle, <1.0 for irregular shapes).
            - 'centroid_x': Horizontal centroid coordinate (column index in pixels).
            - 'centroid_y': Vertical centroid coordinate (row index in pixels).
            - 'minor_axis_um': Minor axis of the fitted ellipse in micrometers (um).
            - 'solidity': Convexity ratio area / convex_hull_area (1.0 for a perfect convex object).
            - 'aspect_ratio': major_axis_um / minor_axis_um (elongation; 1.0 for round objects,
              used for coalescence and apparent contact angle analysis).

    Raises:
        TypeError: If inputs are not numpy arrays.
        ValueError: If spatial dimensions mismatch or calibration ratio is non-positive.
    """
    if not isinstance(original_image, np.ndarray) or not isinstance(mask, np.ndarray):
        raise TypeError("Both original_image and mask must be numpy arrays.")

    if pixel_to_um_ratio <= 0:
        raise ValueError(f"pixel_to_um_ratio must be positive, got {pixel_to_um_ratio}")

    # Standardize original_image to 2D
    img_2d = original_image.squeeze() if original_image.ndim == 3 else original_image
    mask_2d = mask.squeeze() if mask.ndim == 3 else mask

    if img_2d.ndim != 2:
        raise ValueError(
            f"original_image must be a 2D grayscale image, got shape {original_image.shape}"
        )
    if mask_2d.ndim != 2:
        raise ValueError(f"mask must be a 2D labeled mask, got shape {mask.shape}")

    if img_2d.shape != mask_2d.shape:
        raise ValueError(
            f"Shape mismatch: original_image shape {img_2d.shape} != mask shape {mask_2d.shape}"
        )

    # Convert mask to integer type for regionprops
    mask_labeled = mask_2d.astype(np.int32, copy=False)

    # Use intensity_image=original_image inside regionprops
    props = regionprops(mask_labeled, intensity_image=img_2d)

    columns = [
        "id",
        "area_um2",
        "diameter_um",
        "major_axis_um",
        "minor_axis_um",
        "solidity",
        "aspect_ratio",
        "mean_intensity",
        "circularity",
        "centroid_x",
        "centroid_y",
    ]
    if not props:
        return pd.DataFrame(columns=columns)

    pixel_area_scale = pixel_to_um_ratio ** 2
    four_pi = 4.0 * math.pi

    # v1.8.6 - column-oriented accumulation.
    # One list per output column (instead of one dict per row) lets pandas build a
    # single block per dtype, which is what keeps a 1000+ droplet Light Microscopy
    # table cheap.  Nothing here re-derives a contour, a Fourier harmonic fit or a
    # convex hull: every number is the exact Cython property of ``regionprops``
    # (area, perimeter, solidity, axis lengths, intensity_mean, centroid), and each
    # of those already works on the object's bounding-box crop - so small / standard
    # droplets pay exactly the same per-pixel cost as before, never a full-frame one.
    data = {name: [] for name in columns}

    for prop in props:
        # 1) Area in square micrometres plus the pixel area every shape factor uses
        area_px = float(prop.area)
        area_um2 = area_px * pixel_area_scale

        # 2) Mean intensity of the object on the original image.
        #    ``intensity_mean`` (skimage >= 0.26) replaced ``mean_intensity``; reading
        #    it exactly once also removes the two extra recomputations the previous
        #    ``hasattr(...) and ... is not None`` chain triggered per object.
        intensity_mean = getattr(prop, "intensity_mean", None)
        if intensity_mean is None:
            intensity_mean = prop.mean_intensity

        # 3) Equivalent diameter from the circle area: sqrt(4 * A / pi)
        #    (A already in um^2, so the result is in um).
        # 4) Perimeter (exact marching-squares walk) -> circularity 4*pi*A / P^2
        perimeter = float(prop.perimeter)
        circularity = (
            (four_pi * area_px) / (perimeter ** 2)
            if perimeter > 0.0
            else 0.0
        )

        # 5) Spatial centroid (row, col) of the binary mask
        row, col = prop.centroid

        # 6) Fitted-ellipse axes in micrometres.  ``axis_*_length`` is the current
        #    spelling of ``*_axis_length`` (identical value, no deprecation shim).
        major_axis_px = getattr(prop, "axis_major_length", None)
        if major_axis_px is None:
            major_axis_px = prop.major_axis_length
        minor_axis_px = getattr(prop, "axis_minor_length", None)
        if minor_axis_px is None:
            minor_axis_px = getattr(prop, "minor_axis_length", 0.0)
        major_axis_um = float(major_axis_px) * pixel_to_um_ratio
        minor_axis_um = float(minor_axis_px) * pixel_to_um_ratio

        # 7) Convexity / elongation descriptors used for coalescence and the
        #    apparent contact angle analysis.
        solidity = float(getattr(prop, "solidity", 1.0))
        aspect_ratio = (
            float(major_axis_um / max(minor_axis_um, 1e-6))
            if minor_axis_um > 0
            else 1.0
        )

        data["id"].append(int(prop.label))
        data["area_um2"].append(area_um2)
        data["diameter_um"].append(math.sqrt(4.0 * area_um2 / math.pi))
        data["major_axis_um"].append(major_axis_um)
        data["minor_axis_um"].append(minor_axis_um)
        data["solidity"].append(solidity)
        data["aspect_ratio"].append(aspect_ratio)
        data["mean_intensity"].append(float(intensity_mean))
        data["circularity"].append(circularity)
        data["centroid_x"].append(float(col))
        data["centroid_y"].append(float(row))

    res_df = pd.DataFrame(data, columns=columns)
    if include_shape_descriptors and not res_df.empty:
        shape_df = compute_shape_descriptors(
            mask_labeled,
            pixel_to_um_ratio=pixel_to_um_ratio,
            raw_img=original_image,
        )
        if not shape_df.empty:
            res_df = res_df.merge(shape_df, on="id", how="left")
    return res_df


def _compute_granulometry_dict(diameters: np.ndarray) -> dict:
    """Helper to compute D[3,2], D[4,3], D10, D50, D90, Span on 1D diameter array."""
    d = diameters[np.isfinite(diameters) & (diameters > 0)].astype(np.float64)
    n = len(d)
    if n == 0:
        return {
            "Count": 0,
            "D[3,2] (µm)": 0.0,
            "D[4,3] (µm)": 0.0,
            "D10 (µm)": 0.0,
            "D50 (µm)": 0.0,
            "D90 (µm)": 0.0,
            "Span": 0.0,
        }
    sum_d2 = np.sum(d ** 2)
    sum_d3 = np.sum(d ** 3)
    sum_d4 = np.sum(d ** 4)

    d32 = float(sum_d3 / sum_d2) if sum_d2 > 0 else 0.0
    d43 = float(sum_d4 / sum_d3) if sum_d3 > 0 else 0.0
    d10 = float(np.percentile(d, 10))
    d50 = float(np.percentile(d, 50))
    d90 = float(np.percentile(d, 90))
    span = float((d90 - d10) / d50) if d50 > 0 else 0.0

    return {
        "Count": int(n),
        "D[3,2] (µm)": round(d32, 2),
        "D[4,3] (µm)": round(d43, 2),
        "D10 (µm)": round(d10, 2),
        "D50 (µm)": round(d50, 2),
        "D90 (µm)": round(d90, 2),
        "Span": round(span, 2),
    }


def calculate_granulometry_metrics(
    df: pd.DataFrame,
    diameter_col: str = "diameter_um",
    phase_col: str = "phase_class",
) -> pd.DataFrame:
    """
    Calculate advanced Food Science granulometry metrics for segmented particle phases:
    1) Sauter mean surface diameter D[3,2] = sum(d^3) / sum(d^2)
    2) De Brouckere volume mean diameter D[4,3] = sum(d^4) / sum(d^3)
    3) Percentile diameters: D10 (10%), D50 (median, 50%), D90 (90%)
    4) Relative span = (D90 - D10) / D50

    Args:
        df: DataFrame containing particle measurements with diameter and phase class.
        diameter_col: Column name for equivalent diameter (um). Defaults to 'diameter_um'.
        phase_col: Column name for phase classification. Defaults to 'phase_class'.

    Returns:
        pd.DataFrame: Table with granulometry statistics per phase.
    """
    cols = ["Phase", "Count", "D[3,2] (µm)", "D[4,3] (µm)", "D10 (µm)", "D50 (µm)", "D90 (µm)", "Span"]
    if df.empty or diameter_col not in df.columns:
        return pd.DataFrame(columns=cols)

    records = []
    # adsorbed_fat / corona_fat are explicitly excluded from PSD statistics
    # (Sauter/De Brouckere/histogram) because partially-visible globules on bubble walls
    # underestimate the true size. They appear as a separate informational row only.
    _ADSORBED_PHASES = ("adsorbed_fat", "corona_fat")
    canonical_phases = [
        ("fat_particles", "Fat Particles"),
        # Confocal Fluorescence (CLSM) single dispersed phase: silica microspheres.
        ("silica", "Silica"),
        # Self-Shaping Emulsion (Light Microscopy) 5 geometric droplet classes.
        ("sphere", "Sphere"),
        ("triangle", "Triangle"),
        ("rod", "Rod"),
        ("quadrilateral", "Quadrilateral"),
        ("polygon", "Polygon"),
        ("air_bubbles", "Air Bubbles"),
        ("unclassified", "Unclassified"),
    ]

    for p_key, p_name in canonical_phases:
        if phase_col in df.columns:
            mask_phase = df[phase_col].astype(str).str.lower() == p_key.lower()
            # Explicit scientific safety: fat_particles PSD strictly excludes any adsorbed globules
            if p_key.lower() == "fat_particles":
                mask_phase = mask_phase & (~df[phase_col].astype(str).str.lower().isin(list(_ADSORBED_PHASES)))
                if "is_partial_in_bubble" in df.columns:
                    mask_phase = mask_phase & (~df["is_partial_in_bubble"].fillna(False).astype(bool))
            subset = df[mask_phase][diameter_col].values
            if len(subset) > 0:
                stats = _compute_granulometry_dict(subset)
                if p_key.lower() in ("triangle", "rod", "quadrilateral", "polygon"):
                    stats["D[3,2] (µm)"] = float("nan")
                    stats["D[4,3] (µm)"] = float("nan")
                stats["Phase"] = p_name
                records.append(stats)

    # Informational row for adsorbed fat globules (excluded from PSD)
    if phase_col in df.columns:
        partial_mask = df[phase_col].astype(str).str.lower().isin(list(_ADSORBED_PHASES))
        partial_count = int(partial_mask.sum())
        if partial_count > 0:
            partial_row = {
                "Phase": "Adsorbed Fat (in Bubbles, Excluded from PSD)",
                "Count": partial_count,
                "D[3,2] (µm)": float("nan"),
                "D[4,3] (µm)": float("nan"),
                "D10 (µm)": float("nan"),
                "D50 (µm)": float("nan"),
                "D90 (µm)": float("nan"),
                "Span": float("nan"),
            }
            records.append(partial_row)

    if phase_col in df.columns:
        known_keys = {k.lower() for k, _ in canonical_phases} | set(_ADSORBED_PHASES)
        other_phases = [p for p in df[phase_col].dropna().unique() if str(p).lower() not in known_keys]
        for p in other_phases:
            subset = df[df[phase_col] == p][diameter_col].values
            if len(subset) > 0:
                stats = _compute_granulometry_dict(subset)
                stats["Phase"] = str(p).replace("_", " ").title()
                records.append(stats)

    if not records:
        return pd.DataFrame(columns=cols)

    res_df = pd.DataFrame(records)[cols]
    return res_df


def _clean_contour_vertices(pts: np.ndarray) -> np.ndarray:
    """
    Remove duplicated or degenerate consecutive vertices and trailing closed loops.
    """
    pts_arr = np.asarray(pts, dtype=np.float32)
    if len(pts_arr) < 3:
        return pts_arr
    cleaned = [pts_arr[0]]
    for p in pts_arr[1:]:
        if np.linalg.norm(p - cleaned[-1]) > 1e-2:
            cleaned.append(p)
    res = np.array(cleaned, dtype=np.float32)
    # If the last point duplicates the first point, drop it for periodic spline
    if len(res) > 2 and np.linalg.norm(res[0] - res[-1]) < 1e-2:
        res = res[:-1]
    return res


def _smooth_contour_fourier(
    pts: np.ndarray,
    n_harmonics: int = 7,
    num_points: int = 140,
) -> np.ndarray:
    """
    Fourier contour regularizer for closed biological and physical interfaces (air bubbles / pores).
    Resamples closed contour along cumulative arc length and truncates high-frequency spatial harmonics
    above n_harmonics. Guarantees 100% smooth, natural, low-order closed curves without pixel steps or
    cubic spline ringing artifacts.

    Args:
        pts: (N, 2) array of contour coordinates.
        n_harmonics: Number of low-frequency Fourier harmonics to retain (default: 7).
        num_points: Number of uniformly-spaced output vertices along arc length (default: 140).

    Returns:
        np.ndarray: (num_points, 2) float32 coordinates of the regularized contour.
    """
    raw = np.asarray(pts, dtype=np.float32)
    if len(raw) < 3:
        return raw

    # Ensure closed loop for cumulative arc length calculation
    if np.linalg.norm(raw[0] - raw[-1]) > 1e-4:
        closed = np.vstack([raw, raw[0]])
    else:
        closed = raw.copy()

    diffs = np.diff(closed, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_dist = np.concatenate([[0.0], np.cumsum(dists)])
    total_len = float(cum_dist[-1])
    if total_len < 1e-4:
        return raw

    # Uniform arc-length resampling
    u = np.linspace(0.0, total_len, num_points, endpoint=False)
    x_res = np.interp(u, cum_dist, closed[:, 0])
    y_res = np.interp(u, cum_dist, closed[:, 1])

    # Complex representation & Discrete Fourier Transform
    z = x_res + 1j * y_res
    coeffs = np.fft.fft(z)

    # Low-pass filter in Fourier domain: zero out frequencies above n_harmonics
    N = len(z)
    k = max(1, min(int(n_harmonics), N // 2 - 1))
    filtered = np.zeros_like(coeffs)
    filtered[:k + 1] = coeffs[:k + 1]
    if k > 0:
        filtered[-k:] = coeffs[-k:]

    # Inverse Fourier Transform to recover smooth spatial coordinates
    z_smooth = np.fft.ifft(filtered)
    return np.column_stack([z_smooth.real, z_smooth.imag]).astype(np.float32)


def _generate_periodic_bspline(pts: np.ndarray, num_points: int = 160) -> np.ndarray:
    """
    Generate a closed smooth periodic spline through user control points.
    Uses scipy.interpolate.CubicSpline with bc_type='periodic' and chord-length
    parameterization for reliable, guaranteed-smooth closed curves.
    """
    cleaned = _clean_contour_vertices(pts)
    if len(cleaned) < 3:
        return np.asarray(pts, dtype=np.float32)

    # Close the contour: last point EXACTLY equals the first for bc_type='periodic'
    closed_pts = np.vstack([cleaned, cleaned[0]])

    # Remove consecutive near-duplicate points (chord < 1e-3 px) that break CubicSpline
    diffs = np.diff(closed_pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate([[True], seg_lens > 1e-3])
    closed_pts = closed_pts[keep]
    if len(closed_pts) < 4:
        return cleaned.astype(np.float32)

    # Ensure the last point is exactly the first for strict periodicity
    closed_pts[-1] = closed_pts[0]

    # Chord-length parameterization: t in [0, 1]
    t = np.zeros(len(closed_pts), dtype=np.float64)
    t[1:] = np.cumsum(np.hypot(np.diff(closed_pts[:, 0]), np.diff(closed_pts[:, 1])))
    if t[-1] <= 0:
        return cleaned.astype(np.float32)
    t /= t[-1]

    try:
        cs_x = interp.CubicSpline(t, closed_pts[:, 0], bc_type="periodic")
        cs_y = interp.CubicSpline(t, closed_pts[:, 1], bc_type="periodic")
        u_dense = np.linspace(0.0, 1.0, num_points, endpoint=False)
        return np.column_stack([cs_x(u_dense), cs_y(u_dense)]).astype(np.float32)
    except Exception:
        return cleaned.astype(np.float32)


def _fit_smooth_ellipse_contour(pts: np.ndarray, num_points: int = 120) -> np.ndarray:
    """
    Fit a smooth parametric ellipse using cv2.fitEllipse and generate num_points coordinates.
    """
    cleaned = _clean_contour_vertices(pts)
    if len(cleaned) < 3:
        return pts.astype(np.float32)

    # When exactly 3 points are provided, analytically construct the exact circumcircle
    if len(cleaned) == 3:
        p1, p2, p3 = cleaned[0], cleaned[1], cleaned[2]
        d = 2.0 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]))
        if abs(d) > 1e-4:
            ux = ((p1[0]**2 + p1[1]**2) * (p2[1] - p3[1]) + (p2[0]**2 + p2[1]**2) * (p3[1] - p1[1]) + (p3[0]**2 + p3[1]**2) * (p1[1] - p2[1])) / d
            uy = ((p1[0]**2 + p1[1]**2) * (p3[0] - p2[0]) + (p2[0]**2 + p2[1]**2) * (p1[0] - p3[0]) + (p3[0]**2 + p3[1]**2) * (p2[0] - p1[0])) / d
            r = float(np.hypot(p1[0] - ux, p1[1] - uy))
            if 2.0 <= r <= 2000.0:
                t = np.linspace(0.0, 2.0 * math.pi, num_points, endpoint=False)
                return np.column_stack([ux + r * np.cos(t), uy + r * np.sin(t)]).astype(np.float32)

    # cv2.fitEllipse requires at least 5 points
    if len(cleaned) < 5:
        dense = _generate_periodic_bspline(cleaned, num_points=60)
    else:
        dense = cleaned.astype(np.float32)

    try:
        ellipse = cv2.fitEllipse(dense)
        (cx, cy), (d1, d2), angle_deg = ellipse
        a = float(d1) / 2.0
        b = float(d2) / 2.0
        if a <= 0 or b <= 0 or not math.isfinite(a) or not math.isfinite(b):
            return _generate_periodic_bspline(cleaned, num_points=num_points)

        theta = np.radians(angle_deg)
        t = np.linspace(0, 2.0 * math.pi, num_points, endpoint=False)
        x_rot = a * np.cos(t) * np.cos(theta) - b * np.sin(t) * np.sin(theta)
        y_rot = a * np.cos(t) * np.sin(theta) + b * np.sin(t) * np.cos(theta)
        return np.column_stack([cx + x_rot, cy + y_rot]).astype(np.float32)
    except Exception:
        return _generate_periodic_bspline(cleaned, num_points=num_points)


def auto_grow_dark_bubble_contour(
    seed_xy: Tuple[float, float],
    image_2d: np.ndarray,
    r_max_px: float = 120.0,
    r_min_px: float = 8.0,
    num_rays: int = 36,
    num_spline_points: int = 140,
    cellpose_model: Optional[Any] = None,
    intensity_threshold_offset: float = 18.0,
) -> Optional[np.ndarray]:
    """
    Grow a bubble / pore / fat-globule contour from a single clicked centre point.

    Step B (priority) — Multi-scale Cellpose AI on a WIDE window:
        The click is no longer assumed to be dark. A wide ROI around it is segmented on
        both direct and inverted CLAHE with diameters [28, 55, 100, 160] px
        (cellprob_threshold=-1.8, flow_threshold=0.8). As soon as Cellpose finds the
        object under the click, its Fourier-regularised contour is returned immediately.
    Step A (fallback) — Radial |dI/dr| search:
        Used only when Cellpose found nothing. Each ray takes the maximum ABSOLUTE
        brightness derivative, so dark crater walls and bright fat globules are treated
        equally (the old brightness-rise test stopped rays after ~8 px on bright fat).
        Radii are outlier-filtered, median-filtered (size=5, wrap), ellipse-fitted and
        Fourier-smoothed.

    Args:
        seed_xy: (sx, sy) clicked centre coordinates in image pixels.
        image_2d: 2D grayscale SEM micrograph array.
        r_max_px: Maximum radial search radius in pixels (also scales the AI window).
        r_min_px: Minimum radial search radius in pixels (defaults to 8.0).
        num_rays: Number of angular rays for the radial fallback (defaults to 36).
        num_spline_points: Number of output contour vertices (defaults to 140).
        cellpose_model: Optional initialized CellposeModel (loaded lazily when None).
        intensity_threshold_offset: Deprecated compatibility parameter (unused).

    Returns:
        np.ndarray: (num_spline_points, 2) float32 contour coordinates,
                    or None if detection fails.
    """
    sx, sy = float(seed_xy[0]), float(seed_xy[1])
    img_2d = image_2d.squeeze() if image_2d.ndim == 3 else image_2d
    if img_2d.ndim != 2:
        return None
    h, w = img_2d.shape[:2]
    if not (0 <= sx < w and 0 <= sy < h):
        return None

    r_max_eff = float(max(r_min_px + 8.0, min(r_max_px, min(h, w) * 0.48)))
    ray_angles = np.linspace(0.0, 2.0 * math.pi, num_rays, endpoint=False)

    # ── Step B (priority): Multi-scale Cellpose AI on a wide window ──────────
    model = cellpose_model
    if model is None:
        try:
            from cellpose_model import get_cellpose_model

            model = get_cellpose_model()
        except Exception:
            model = None

    if model is not None:
        try:
            from cellpose_model import apply_clahe, run_inference

            clahe_img = apply_clahe(img_2d)
            win = int(max(64.0, min(r_max_eff, 0.5 * min(h, w))))
            x1 = max(0, int(round(sx)) - win)
            y1 = max(0, int(round(sy)) - win)
            x2 = min(w, int(round(sx)) + win)
            y2 = min(h, int(round(sy)) + win)
            roi_clahe = clahe_img[y1:y2, x1:x2]
            roi_inv = np.clip(255 - roi_clahe, 0, 255).astype(np.uint8)
            cx_roi = int(np.clip(round(sx) - x1, 0, roi_clahe.shape[1] - 1))
            cy_roi = int(np.clip(round(sy) - y1, 0, roi_clahe.shape[0] - 1))
            roi_area = float(roi_clahe.size)

            if roi_clahe.shape[0] >= 16 and roi_clahe.shape[1] >= 16:
                for d_run in (28.0, 55.0, 100.0, 160.0):
                    contour = None
                    for test_img in (roi_clahe, roi_inv):
                        try:
                            m_res = run_inference(
                                model=model,
                                image=test_img,
                                diameter=float(d_run),
                                flow_threshold=0.8,
                                cellprob_threshold=-1.8,
                                enable_clahe=False,
                            )
                        except Exception:
                            m_res = None
                        if m_res is None or int(np.max(m_res)) <= 0:
                            continue

                        # Object under the click (or dominant neighbour within 6 px)
                        lbl = int(m_res[cy_roi, cx_roi])
                        if lbl == 0:
                            sub = m_res[
                                max(0, cy_roi - 6): cy_roi + 7,
                                max(0, cx_roi - 6): cx_roi + 7,
                            ]
                            nz = sub[sub > 0]
                            if nz.size:
                                lbl = int(np.bincount(nz).argmax())
                        if lbl <= 0:
                            continue

                        cand_mask = (m_res == lbl).astype(np.uint8)
                        cnts, _ = cv2.findContours(
                            cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                        )
                        if not cnts:
                            continue
                        best_cnt = max(cnts, key=cv2.contourArea)
                        area = float(cv2.contourArea(best_cnt))
                        if area < 25.0 or area > 0.9 * roi_area:
                            continue

                        pts = best_cnt.reshape(-1, 2).astype(np.float32)
                        pts[:, 0] += float(x1)
                        pts[:, 1] += float(y1)

                        perimeter = float(cv2.arcLength(best_cnt, True))
                        circ = (
                            4.0 * math.pi * area / (perimeter ** 2)
                            if perimeter > 0
                            else 1.0
                        )
                        n_harm = 3 if circ >= 0.72 else 5
                        contour = _smooth_contour_fourier(
                            pts, n_harmonics=n_harm, num_points=num_spline_points
                        )
                        break

                    if contour is not None and len(contour) >= 3:
                        return contour
        except Exception:
            pass

    # ── Step A (fallback): radial search on the maximum |dI/dr| ───────────────
    blurred = cv2.GaussianBlur(img_2d.astype(np.float32), (15, 15), 0)
    radii = []
    for angle in ray_angles:
        cos_a = float(math.cos(angle))
        sin_a = float(math.sin(angle))
        r_steps = np.arange(float(r_min_px), r_max_eff + 1.0, 1.0)
        ray_x = sx + r_steps * cos_a
        ray_y = sy + r_steps * sin_a

        valid = (ray_x >= 0) & (ray_x < w) & (ray_y >= 0) & (ray_y < h)
        if not np.any(valid):
            radii.append(float(r_min_px))
            continue

        r_valid = r_steps[valid]
        xs = np.clip(np.round(ray_x[valid]).astype(int), 0, w - 1)
        ys = np.clip(np.round(ray_y[valid]).astype(int), 0, h - 1)
        dI_dr = np.gradient(blurred[ys, xs].astype(np.float32))

        # |dI/dr| peak = wall of a dark crater OR the edge of a bright fat globule
        radii.append(float(r_valid[int(np.argmax(np.abs(dI_dr)))]))

    if not radii:
        return None

    med_r = float(np.median(radii))
    if med_r <= 1.0:
        return None

    # Outlier rays -> median radius, then circular median filter around the loop
    clean_radii = [r if abs(r - med_r) <= 0.35 * med_r else med_r for r in radii]
    clean_arr = median_filter(
        np.array(clean_radii, dtype=np.float32), size=5, mode="wrap"
    )

    rim_pts = np.column_stack(
        [
            sx + clean_arr * np.cos(ray_angles),
            sy + clean_arr * np.sin(ray_angles),
        ]
    ).astype(np.float32)

    # Ellipse fit + low-order Fourier smoothing guarantees a natural oval outline
    ell_pts = _fit_smooth_ellipse_contour(rim_pts, num_points=num_spline_points)
    return _smooth_contour_fourier(ell_pts, n_harmonics=3, num_points=num_spline_points)


def snap_contour_to_edges(
    points: np.ndarray,
    original_image: np.ndarray,
    expand_px: int = 18,
    method: str = "🧲 Smart Spline & Edge Snap (Irregular Shapes)",
    search_dist: int = 14,
) -> np.ndarray:
    """
    Refine sketched contour points to true SEM bubble/pore boundaries.

    Supports three modes:
    1) '🧲 Smart Spline & Edge Snap (Irregular Shapes)' (Default):
       - Smooth closed B-spline (N=160 points).
       - Macro-gradient map via cv2.GaussianBlur(img_2d, (15, 15), 0) + Sobel magnitude.
       - Snapping along outward normals within search_dist (14 px) with penalty score = grad_val - 0.6 * |offset|.
    2) '⭕ Fit Smooth Ellipse / Circle':
       - Fits an exact smooth parametric ellipse via cv2.fitEllipse.
    3) '📐 Smooth Spline Only (Follow My Points)':
       - Periodic cubic B-spline through user control points without image gradient snapping.

    Args:
        points: (N, 2) float array of contour coordinates.
        original_image: 2D grayscale SEM micrograph.
        expand_px: Fallback boundary search margin in pixels (defaults to 18).
        method: Refinement mode name.
        search_dist: Normal search radius in pixels (defaults to 14).

    Returns:
        np.ndarray: Refined (M, 2) float32 contour coordinates.
    """
    pts_raw = np.asarray(points, dtype=np.float32)
    if len(pts_raw) < 3:
        return pts_raw

    img_2d = original_image.squeeze() if original_image.ndim == 3 else original_image
    if img_2d.ndim != 2:
        return pts_raw
    h, w = img_2d.shape[:2]

    mode_str = str(method or "").strip()

    # 1. Fit Smooth Ellipse / Circle
    if "ellipse" in mode_str.lower() or "circle" in mode_str.lower() or "fit smooth" in mode_str.lower():
        fitted_ell = _fit_smooth_ellipse_contour(pts_raw, num_points=120)
        fitted_ell[:, 0] = np.clip(fitted_ell[:, 0], 0, w - 1)
        fitted_ell[:, 1] = np.clip(fitted_ell[:, 1], 0, h - 1)
        return fitted_ell

    # 2. Smooth Spline Only (Follow My Points)
    if (
        "smooth spline only" in mode_str.lower()
        or "follow my points" in mode_str.lower()
        or mode_str.lower() == "spline_only"
    ):
        spline_only = _generate_periodic_bspline(pts_raw, num_points=120)
        spline_only[:, 0] = np.clip(spline_only[:, 0], 0, w - 1)
        spline_only[:, 1] = np.clip(spline_only[:, 1], 0, h - 1)
        return spline_only

    # If method explicitly requests no snapping / None
    if mode_str.lower() in ("none", "false", ""):
        return pts_raw

    # 3. Smart Spline & Edge Snap (Irregular Shapes) [Default]
    # Step A: Compute macro-gradient map on blurred image
    img_f = img_2d.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (15, 15), 0)
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobel_x, sobel_y)
    max_grad = float(np.max(grad_mag))
    norm_grad = (grad_mag / (max_grad + 1e-6)) * 100.0

    # Step B: Select control points for snapping.
    # If the input already has few points (user-clicked polygon 3..24 pts),
    # use them directly as control nodes. For dense raster contours (> 24 pts),
    # thin down to K = 14 evenly-spaced control nodes along the perimeter.
    num_raw = len(pts_raw)
    K_TARGET = 14
    if num_raw <= 24:
        control_pts = pts_raw.copy()
    else:
        indices = np.round(np.linspace(0, num_raw - 1, K_TARGET)).astype(int)
        control_pts = pts_raw[indices]

    # Step C: Normal search radius — 14 px as instructed
    eff_search_dist = int(search_dist)

    # Step D: Snap each control point along its outward normal to the
    # nearest gradient peak, with distance penalty score = grad - 0.6 * |offset|
    K = len(control_pts)
    snapped_control_pts = np.zeros_like(control_pts)
    for i in range(K):
        prev_p = control_pts[(i - 1) % K]
        next_p = control_pts[(i + 1) % K]
        tangent = next_p - prev_p
        norm_t = float(np.linalg.norm(tangent))
        if norm_t < 1e-6:
            normal = np.array([0.0, 1.0], dtype=np.float32)
        else:
            normal = np.array([-tangent[1] / norm_t, tangent[0] / norm_t], dtype=np.float32)

        cur_p = control_pts[i]
        best_score = -1e9
        best_offset = 0

        for offset in range(-eff_search_dist, eff_search_dist + 1):
            px = cur_p[0] + offset * normal[0]
            py = cur_p[1] + offset * normal[1]
            ix = int(round(float(np.clip(px, 0, w - 1))))
            iy = int(round(float(np.clip(py, 0, h - 1))))
            grad_val = norm_grad[iy, ix]
            score = grad_val - 0.6 * abs(float(offset))
            if score > best_score:
                best_score = score
                best_offset = offset

        snapped_control_pts[i] = cur_p + best_offset * normal

    # Step E: AFTER snapping control points, generate the smooth closed spline.
    # This guarantees 100% smooth, rounded output — no jagged edges possible.
    result = _generate_periodic_bspline(snapped_control_pts, num_points=160)

    # Clip to micrograph bounds
    result[:, 0] = np.clip(result[:, 0], 0, w - 1)
    result[:, 1] = np.clip(result[:, 1], 0, h - 1)

    return result



def build_combined_training_mask(
    auto_masks: np.ndarray,
    manual_polygons: list,
    start_manual_id: Optional[int] = None,
) -> np.ndarray:
    """
    Merge Cellpose auto masks with manual polygon fills into one labeled mask
    suitable for Cellpose human-in-the-loop training (0=bg, 1..N=objects).
    """
    base = np.asarray(auto_masks).astype(np.int32, copy=True)
    if base.ndim != 2:
        base = base.squeeze()
    combined = base.copy()
    next_id = int(combined.max()) + 1 if combined.size else 1
    if start_manual_id is not None:
        next_id = max(next_id, int(start_manual_id))

    for mp in manual_polygons or []:
        pts = np.asarray(mp.get("points"), dtype=np.float32)
        if len(pts) < 3:
            continue
        pts_int = np.round(pts).astype(np.int32)
        cv2.fillPoly(combined, [pts_int], next_id)
        next_id += 1

    return combined


def calculate_manual_object_metrics(
    points: np.ndarray,
    original_image: np.ndarray,
    pixel_to_um_ratio: float = 1.0,
    obj_id: int = 10001,
) -> dict:
    """
    Calculate morphological and photometric metrics for a manually drawn contour.

    Args:
        points: (N, 2) array of coordinates [x, y] in original image pixel units.
        original_image: 2D numpy array containing the raw grayscale SEM image.
        pixel_to_um_ratio: Spatial resolution in micrometers per pixel (um/pixel).
        obj_id: Unique integer identifier for the manual object (>= 10000).

    Returns:
        dict: Dictionary containing metrics with keys:
            - 'id': Integer identifier.
            - 'area_um2': Area in square micrometers (um^2).
            - 'diameter_um': Equivalent circular diameter in micrometers (um).
            - 'mean_intensity': Mean pixel intensity inside the drawn shape.
            - 'circularity': Shape factor (4 * pi * area) / (perimeter^2).
            - 'centroid_x': Horizontal centroid coordinate (pixels).
            - 'centroid_y': Vertical centroid coordinate (pixels).
            - 'minor_axis_um': Minor axis of the fitted ellipse / minAreaRect in micrometers.
            - 'solidity': area / convex_hull_area (1.0 for a perfect convex shape).
            - 'aspect_ratio': major_axis_um / minor_axis_um (1.0 for round objects).
    """
    pts_arr = np.asarray(points, dtype=np.float32)
    if len(pts_arr) < 3:
        raise ValueError("Manual contour must have at least 3 points.")

    area_px = float(cv2.contourArea(pts_arr))
    pixel_area_scale = float(pixel_to_um_ratio) ** 2
    area_um2 = area_px * pixel_area_scale
    diameter_um = math.sqrt(4.0 * area_um2 / math.pi) if area_um2 > 0 else 0.0

    # Calculate centroid coordinates
    M = cv2.moments(pts_arr)
    if M["m00"] != 0:
        cx = float(M["m10"] / M["m00"])
        cy = float(M["m01"] / M["m00"])
    else:
        cx = float(np.mean(pts_arr[:, 0]))
        cy = float(np.mean(pts_arr[:, 1]))

    # Calculate circularity
    perimeter = float(cv2.arcLength(pts_arr, closed=True))
    circularity = (
        (4.0 * math.pi * area_px) / (perimeter ** 2)
        if perimeter > 0.0
        else 1.0
    )

    # Compute mean intensity on original_image
    img_2d = original_image.squeeze() if original_image.ndim == 3 else original_image
    h, w = img_2d.shape[:2]
    mask_poly = np.zeros((h, w), dtype=np.uint8)
    pts_int = np.round(pts_arr).astype(np.int32)
    cv2.fillPoly(mask_poly, [pts_int], 1)

    if np.any(mask_poly):
        mean_intensity = float(img_2d[mask_poly == 1].mean())
    else:
        mean_intensity = float(img_2d.mean())

    # Calculate major/minor axes of fitted ellipse (chord length for contact angle estimation)
    if len(pts_arr) >= 5:
        try:
            ellipse = cv2.fitEllipse(pts_arr)
            major_axis_px = max(float(ellipse[1][0]), float(ellipse[1][1]))
            minor_axis_px = min(float(ellipse[1][0]), float(ellipse[1][1]))
        except Exception:
            rect = cv2.minAreaRect(pts_arr)
            major_axis_px = max(float(rect[1][0]), float(rect[1][1]))
            minor_axis_px = min(float(rect[1][0]), float(rect[1][1]))
    else:
        rect = cv2.minAreaRect(pts_arr)
        major_axis_px = max(float(rect[1][0]), float(rect[1][1]))
        minor_axis_px = min(float(rect[1][0]), float(rect[1][1]))
    major_axis_um = float(major_axis_px) * float(pixel_to_um_ratio)
    minor_axis_um = float(minor_axis_px) * float(pixel_to_um_ratio)

    # Convexity (solidity): contour area / convex hull area (mirrors regionprops.solidity)
    try:
        hull_area_px = float(cv2.contourArea(cv2.convexHull(pts_arr)))
    except Exception:
        hull_area_px = 0.0
    solidity = float(area_px / max(hull_area_px, 1.0))

    aspect_ratio = (
        float(major_axis_um / max(minor_axis_um, 1e-6))
        if minor_axis_um > 0
        else 1.0
    )

    shape_desc = _contour_shape_descriptors(
        pts_arr,
        area_px_fallback=float(area_px),
        pixel_to_um_ratio=float(pixel_to_um_ratio),
    )
    rect_full = cv2.minAreaRect(pts_arr)
    rot_len_px = max(float(rect_full[1][0]), float(rect_full[1][1])) + 1.0
    rot_wid_px = min(float(rect_full[1][0]), float(rect_full[1][1])) + 1.0

    result_dict = {
        "id": obj_id,
        "area_um2": area_um2,
        "diameter_um": diameter_um,
        "major_axis_um": major_axis_um,
        "minor_axis_um": minor_axis_um,
        "solidity": solidity,
        "aspect_ratio": aspect_ratio,
        "mean_intensity": mean_intensity,
        "circularity": circularity,
        "centroid_x": cx,
        "centroid_y": cy,
        "rot_length_px": rot_len_px,
        "rot_width_px": rot_wid_px,
    }
    result_dict.update(shape_desc)
    return result_dict


def parse_canvas_manual_objects_from_raster(
    image_data: np.ndarray,
    original_image: np.ndarray,
    pixel_to_um_ratio: float,
    start_id: int = 10001,
    min_area_px: float = 25.0,
    auto_snap_mode: Optional[Union[str, bool]] = "🧲 Smart Spline & Edge Snap (Irregular Shapes)",
    invert_brightfield: bool = False,
    **kwargs,
) -> Tuple[list[dict], list[dict]]:
    """
    Extract manually drawn objects from a canvas RGBA raster (fallback for freedraw).

    Uses the alpha channel or drawn strokes, finds external contours, and computes
    morphological metrics scaled to the original analysis micrograph.

    Args:
        image_data: Canvas RGBA (or RGB) array from canvas_result.image_data.
        original_image: 2D analysis micrograph (target coordinate space).
        pixel_to_um_ratio: Micrometers per pixel calibration factor.
        start_id: Starting integer ID for manual objects (defaults to 10001).
        min_area_px: Ignore tiny contour noise below this area (canvas pixels).
        auto_snap_mode: Selected refinement mode string or bool.
        invert_brightfield: Brightfield-light-mode flag (accepted for API parity with
            ``parse_canvas_manual_objects``; the raster fallback performs no AI inference).

    Returns:
        Tuple[list[dict], list[dict]]: (metrics_list, polygons_list)
    """
    if image_data is None or not isinstance(image_data, np.ndarray) or image_data.size == 0:
        return [], []

    # Backward compatibility with auto_snap boolean argument
    if "auto_snap" in kwargs and kwargs["auto_snap"] is False:
        auto_snap_mode = "none"

    if auto_snap_mode is True:
        snap_mode = "🧲 Smart Spline & Edge Snap (Irregular Shapes)"
    elif auto_snap_mode is False or auto_snap_mode is None or str(auto_snap_mode).lower() == "none":
        snap_mode = "none"
    else:
        snap_mode = str(auto_snap_mode)

    img_2d = original_image.squeeze() if original_image.ndim == 3 else original_image
    if img_2d.ndim != 2:
        return [], []
    target_h, target_w = img_2d.shape[:2]

    canvas = image_data
    if canvas.ndim == 3 and canvas.shape[2] >= 4:
        draw_mask = (canvas[:, :, 3] > 0).astype(np.uint8) * 255
    elif canvas.ndim == 3:
        draw_mask = (np.any(canvas[:, :, :3] > 8, axis=2)).astype(np.uint8) * 255
    else:
        draw_mask = (canvas > 0).astype(np.uint8) * 255

    if not np.any(draw_mask):
        return [], []

    # Close thin freedraw strokes into solid filled regions before contour extraction
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    draw_mask = cv2.morphologyEx(draw_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(draw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], []

    canvas_h, canvas_w = draw_mask.shape[:2]
    sx = float(target_w) / float(max(canvas_w, 1))
    sy = float(target_h) / float(max(canvas_h, 1))

    metrics_list: list[dict] = []
    polygons_list: list[dict] = []
    curr_id = start_id

    for contour in contours:
        area_canvas = float(cv2.contourArea(contour))
        if area_canvas < float(min_area_px):
            continue

        # Detect thin unclosed strokes: if area / convexHull_area < 0.25, the contour
        # is an open line rather than a closed polygon.  Re-order points angularly around
        # the centroid (atan2) so they form a proper convex hull and represent the bubble.
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        is_thin_stroke = hull_area > 0 and (area_canvas / hull_area) < 0.25
        if is_thin_stroke:
            # Reorder raw contour points by angle around centroid → closed polygon
            pts_all = contour.reshape(-1, 2).astype(np.float32)
            cx_c = float(pts_all[:, 0].mean())
            cy_c = float(pts_all[:, 1].mean())
            angles = np.arctan2(pts_all[:, 1] - cy_c, pts_all[:, 0] - cx_c)
            order = np.argsort(angles)
            pts_ordered = pts_all[order].astype(np.int32)
            # Re-render the reordered polygon as a filled region and find its contour
            thin_canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
            cv2.fillPoly(thin_canvas, [pts_ordered], 255)
            new_contours, _ = cv2.findContours(
                thin_canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if new_contours:
                contour = max(new_contours, key=cv2.contourArea)
                area_canvas = float(cv2.contourArea(contour))
                if area_canvas < float(min_area_px):
                    continue

        filled_canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        cv2.fillPoly(filled_canvas, [contour], 1)
        filled_full = cv2.resize(
            filled_canvas, (target_w, target_h), interpolation=cv2.INTER_NEAREST
        )
        area_px = float(np.count_nonzero(filled_full))
        if area_px < 3:
            continue

        pts_canvas = contour.reshape(-1, 2).astype(np.float32)
        pts_arr = np.column_stack([
            pts_canvas[:, 0] * sx,
            pts_canvas[:, 1] * sy,
        ]).astype(np.float32)

        if len(pts_arr) < 3:
            continue

        # Boundary refinement using selected mode
        if snap_mode.lower() != "none":
            try:
                # Downsample dense pixel perimeter to control vertices for robust spline fitting
                epsilon = max(1.2, 0.007 * cv2.arcLength(contour, True))
                approx_c = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(np.float32)
                pts_to_snap = np.column_stack([approx_c[:, 0] * sx, approx_c[:, 1] * sy]).astype(np.float32)
                if len(pts_to_snap) >= 3:
                    pts_arr = snap_contour_to_edges(
                        points=pts_to_snap,
                        original_image=img_2d,
                        method=snap_mode,
                    )
                else:
                    pts_arr = snap_contour_to_edges(
                        points=pts_arr,
                        original_image=img_2d,
                        method=snap_mode,
                    )
            except Exception:
                pass

        try:
            metrics = calculate_manual_object_metrics(
                points=pts_arr,
                original_image=img_2d,
                pixel_to_um_ratio=pixel_to_um_ratio,
                obj_id=curr_id,
            )
            # Re-rasterize refined contour to get exact pixel-based metrics
            refined_mask = np.zeros((target_h, target_w), dtype=np.uint8)
            pts_int = np.round(pts_arr).astype(np.int32)
            cv2.fillPoly(refined_mask, [pts_int], 1)
            ref_area_px = float(np.count_nonzero(refined_mask))
            if ref_area_px > 0:
                pixel_area_scale = float(pixel_to_um_ratio) ** 2
                metrics["area_um2"] = ref_area_px * pixel_area_scale
                metrics["diameter_um"] = (
                    math.sqrt(4.0 * metrics["area_um2"] / math.pi)
                    if metrics["area_um2"] > 0
                    else 0.0
                )
                ys, xs = np.where(refined_mask > 0)
                if len(xs) > 0:
                    metrics["centroid_x"] = float(xs.mean())
                    metrics["centroid_y"] = float(ys.mean())
                    metrics["mean_intensity"] = float(img_2d[refined_mask > 0].mean())

            metrics_list.append(metrics)
            polygons_list.append({
                "id": curr_id,
                "points": pts_arr,
                "shape_type": "raster",
            })
            curr_id += 1
        except Exception:
            continue

    return metrics_list, polygons_list


def ai_segment_bubble_from_points(
    points_xy: np.ndarray,
    image_2d: np.ndarray,
    cellpose_model: Optional[Any] = None,
    num_spline_points: int = 140,
    invert_brightfield: bool = False,
) -> Optional[np.ndarray]:
    """
    Locally segment an air bubble/pore from user points using Local Normal Snapping,
    adaptive geometry (perfect ellipse for 2-5 points, faithful spline for >= 6 points),
    and low-order Fourier regularization.

    Args:
        points_xy: (N, 2) array of clicked points in micrograph pixel coordinates.
        image_2d: 2D grayscale SEM micrograph array.
        cellpose_model: Optional initialized CellposeModel instance.
        num_spline_points: Number of points on output smooth regularized contour (default: 140).
        invert_brightfield: When True (brightfield light microscopy), only the inverted
            ROI polarity is tested — the physically correct one for dark-rim droplets —
            which avoids a redundant second Cellpose pass.

    Returns:
        np.ndarray: (num_spline_points, 2) float32 coordinates of the refined contour, or None.
    """
    pts = np.asarray(points_xy, dtype=np.float32)
    if len(pts) < 1:
        return None

    img_2d = image_2d.squeeze() if image_2d.ndim == 3 else image_2d
    if img_2d.ndim != 2:
        return None
    h, w = img_2d.shape[:2]

    # Mode 1: Single point seed -> 1-Click Dark Pore detection
    if len(pts) == 1:
        cx, cy = float(pts[0, 0]), float(pts[0, 1])
        return auto_grow_dark_bubble_contour(
            seed_xy=(cx, cy),
            image_2d=img_2d,
            cellpose_model=cellpose_model,
            num_spline_points=num_spline_points,
        )

    # Mode 2: Multi-point (>= 2 points)
    center = pts.mean(axis=0)

    # Macro-gradient map for local normal snapping
    blurred = cv2.GaussianBlur(img_2d.astype(np.float32), (15, 15), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    # Local Normal Snap: shift each user click along its radial direction within ±10 px to max dI/dr
    snapped_pts = []
    for p in pts:
        dx = float(p[0] - center[0])
        dy = float(p[1] - center[1])
        dist = math.hypot(dx, dy)
        ux = dx / max(1e-6, dist)
        uy = dy / max(1e-6, dist)

        best_score = -1e9
        best_k = 0
        for k in range(-10, 11):
            xs = int(np.clip(round(p[0] + k * ux), 0, w - 1))
            ys = int(np.clip(round(p[1] + k * uy), 0, h - 1))
            sc = gmag[ys, xs] - 0.7 * abs(float(k))
            if sc > best_score:
                best_score = sc
                best_k = k

        snapped_pts.append([p[0] + best_k * ux, p[1] + best_k * uy])

    snapped_arr = np.array(snapped_pts, dtype=np.float32)
    angles = np.arctan2(snapped_arr[:, 1] - center[1], snapped_arr[:, 0] - center[0])
    order = np.argsort(angles)
    ordered_pts = snapped_arr[order]
    N_pts = len(ordered_pts)

    # Unified high-quality contour for ALL point counts (>= 2):
    # Step 1: Build initial dense spline through snapped user points (120 vertices).
    # Step 2: Run Cellpose on a wide ROI around the centroid to get the AI mask contour.
    # Step 3: Refine each of 120 spline points along its outward normal in an adaptive
    #         corridor: ±4 px near user-clicked points and ±14 px between clicks.
    #         Refinement combines Cellpose mask edge and Sobel gradient on global CLAHE.
    # Step 4: Apply _smooth_contour_fourier(n_harmonics=8, num_points=160) — same quality
    #         as automatic segment_air_bubbles_auto output.

    # Handle degenerate 2-point case: synthesise circle as initial spline
    if N_pts == 2:
        p1, p2 = ordered_pts[0], ordered_pts[1]
        c2 = (p1 + p2) / 2.0
        eff_r = max(8.0, float(np.linalg.norm(p1 - p2)) / 2.0)
        angles_circ = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        seed_pts = np.column_stack([
            c2[0] + eff_r * np.cos(angles_circ),
            c2[1] + eff_r * np.sin(angles_circ),
        ]).astype(np.float32)
    else:
        seed_pts = ordered_pts

    # Dense periodic spline from seed points (120 vertices)
    spline_pts = _generate_periodic_bspline(seed_pts, num_points=120)

    # Adaptive Cellpose + CLAHE gradient refinement
    from cellpose_model import apply_clahe  # local import to avoid circular at module level
    clahe_img = apply_clahe(img_2d)  # global CLAHE for Sobel gradient
    gx_c = cv2.Sobel(clahe_img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(clahe_img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gmag_clahe = np.hypot(gx_c, gy_c)

    # Build Cellpose AI mask for the whole estimated bubble region
    ai_mask_region = np.zeros(img_2d.shape[:2], dtype=np.uint8)
    if cellpose_model is not None:
        try:
            from cellpose_model import run_inference
            # Estimate bounding box from snapped points + generous margin
            all_x = spline_pts[:, 0]
            all_y = spline_pts[:, 1]
            margin = int(max(30, np.ptp(all_x) * 0.3, np.ptp(all_y) * 0.3))
            x1_roi = max(0, int(all_x.min()) - margin)
            y1_roi = max(0, int(all_y.min()) - margin)
            x2_roi = min(w, int(all_x.max()) + margin)
            y2_roi = min(h, int(all_y.max()) + margin)
            if (x2_roi - x1_roi) >= 16 and (y2_roi - y1_roi) >= 16:
                roi_clahe = clahe_img[y1_roi:y2_roi, x1_roi:x2_roi]
                roi_inv   = (255 - roi_clahe).astype(np.uint8)
                # Estimate bubble diameter from spline bounding box
                bub_diam = max(float(np.ptp(all_x)), float(np.ptp(all_y)))
                cx_roi = int(round(float(center[0]) - x1_roi))
                cy_roi = int(round(float(center[1]) - y1_roi))
                # Brightfield droplets: the inverted polarity is the physically correct
                # one, so skip the wrong polarity entirely in Light mode.
                test_images = [roi_inv] if invert_brightfield else [roi_clahe, roi_inv]
                for test_img in test_images:
                    m_res = run_inference(
                        model=cellpose_model,
                        image=test_img,
                        diameter=float(np.clip(bub_diam, 20.0, 400.0)),
                        flow_threshold=0.8,
                        cellprob_threshold=-1.8,
                        enable_clahe=False,
                    )
                    if m_res is not None and m_res.max() > 0:
                        cy_clip = min(cy_roi, m_res.shape[0] - 1)
                        cx_clip = min(cx_roi, m_res.shape[1] - 1)
                        target_lbl = m_res[cy_clip, cx_clip]
                        if target_lbl == 0:
                            sub = m_res[
                                max(0, cy_clip - 6):cy_clip + 7,
                                max(0, cx_clip - 6):cx_clip + 7,
                            ]
                            nz = sub[sub > 0]
                            if len(nz) > 0:
                                target_lbl = int(np.bincount(nz).argmax())
                        if target_lbl > 0:
                            ai_mask_roi = (m_res == target_lbl).astype(np.uint8)
                            # Embed ROI mask back into full-image array
                            ai_mask_region[y1_roi:y2_roi, x1_roi:x2_roi] = np.maximum(
                                ai_mask_region[y1_roi:y2_roi, x1_roi:x2_roi],
                                ai_mask_roi,
                            )
                            break  # found a good AI mask — no need to try inverted
        except Exception:
            pass

    # Build lookup: which spline vertices are "near" a user-clicked point?
    # Near = within the snap radius used when initially snapping clicked points.
    NEAR_CLICK_RADIUS = 12.0  # px — tighter corridor near actual click positions
    FAR_CORRIDOR      = 14    # px — generous corridor between clicks
    NEAR_CORRIDOR     = 4     # px — tight corridor right at click positions

    near_click = np.zeros(len(spline_pts), dtype=bool)
    for user_pt in ordered_pts:
        dists_to_user = np.hypot(
            spline_pts[:, 0] - float(user_pt[0]),
            spline_pts[:, 1] - float(user_pt[1]),
        )
        near_click |= (dists_to_user <= NEAR_CLICK_RADIUS)

    # Refine each spline point along its outward normal
    K = len(spline_pts)
    refined = spline_pts.copy()
    for i in range(K):
        prev_p = spline_pts[(i - 1) % K]
        next_p = spline_pts[(i + 1) % K]
        tangent = next_p - prev_p
        norm_t = float(np.linalg.norm(tangent))
        if norm_t < 1e-6:
            continue
        normal = np.array([-tangent[1] / norm_t, tangent[0] / norm_t], dtype=np.float32)

        # Adaptive corridor width
        corridor = NEAR_CORRIDOR if near_click[i] else FAR_CORRIDOR
        cur_p = spline_pts[i]

        best_score = -1e9
        best_offset = 0
        for offset in range(-corridor, corridor + 1):
            px = float(cur_p[0]) + offset * float(normal[0])
            py = float(cur_p[1]) + offset * float(normal[1])
            ix = int(round(np.clip(px, 0, w - 1)))
            iy = int(round(np.clip(py, 0, h - 1)))

            grad_val = float(gmag_clahe[iy, ix])
            # Bonus if point is on the AI mask boundary (edge pixel)
            ai_bonus = 30.0 if ai_mask_region[iy, ix] > 0 else 0.0
            score = grad_val + ai_bonus - 0.6 * abs(float(offset))
            if score > best_score:
                best_score = score
                best_offset = offset

        refined[i] = cur_p + best_offset * normal

    # Final Fourier smoothing — 8 harmonics for natural, non-rippled oval shape
    # same quality target as segment_air_bubbles_auto auto contours
    return _smooth_contour_fourier(refined, n_harmonics=8, num_points=160)


def segment_box_to_smooth_contour(
    box_xyxy: Tuple[float, float, float, float],
    image_2d: np.ndarray,
    target_phase: str = "air_bubbles",
    cellpose_model: Optional[Any] = None,
    num_points: int = 160,
    invert_brightfield: bool = False,
    sam_model_type: str = "vit_b",
    preserve_vertices: bool = False,
) -> Optional[np.ndarray]:
    """
    Convert a user-drawn bounding box ("Smart Box") into a smooth closed contour.

    The heavy lifting is delegated to ``cellpose_model.predict_interactive_box_mask``
    (SAM image embeddings with a Scale-Normalized Cellpose + GrabCut fallback). The
    largest external contour of the returned binary mask is then regularized with
    ``_smooth_contour_fourier`` so the final outline is a natural, ripple-free SEM
    pore/bubble boundary. If no contour can be extracted (or segmentation failed),
    a smooth ellipse inscribed in the box is returned instead, so a drawn rectangle
    always produces a usable object.

    Args:
        box_xyxy: Bounding box as (x1, y1, x2, y2) in analysis-image pixel coordinates.
        image_2d: 2D grayscale analysis micrograph.
        target_phase: Phase hint forwarded to the segmenter (default: "air_bubbles").
        cellpose_model: Optional preloaded CellposeModel used by the fallback path.
        num_points: Number of output contour vertices (default: 160).
        invert_brightfield: Forwarded to ``predict_interactive_box_mask``; when True the
            fallback tests only the inverted ROI polarity (brightfield dark-rim droplets).
        sam_model_type: SAM backbone forwarded to ``predict_interactive_box_mask``
            (``"vit_b"`` / ``"vit_l"`` / ``"vit_h"``).

    Returns:
        Optional[np.ndarray]: (num_points, 2) float32 closed contour, or None when the
        box/image inputs are invalid.
    """
    n_out = max(int(num_points), 16)

    if image_2d is None or not isinstance(image_2d, np.ndarray) or image_2d.size == 0:
        return None

    img_2d = image_2d.squeeze() if image_2d.ndim == 3 else image_2d
    if img_2d.ndim != 2:
        return None

    if box_xyxy is None or not isinstance(box_xyxy, (tuple, list)) or len(box_xyxy) != 4:
        return None

    try:
        x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None

    def _inscribed_ellipse() -> np.ndarray:
        """Smooth ellipse inscribed in the bounding box (fallback outline)."""
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        rx = max((x2 - x1) / 2.0, 0.5)
        ry = max((y2 - y1) / 2.0, 0.5)
        theta = np.linspace(0.0, 2.0 * math.pi, n_out, endpoint=False)
        return np.column_stack(
            [cx + rx * np.cos(theta), cy + ry * np.sin(theta)]
        ).astype(np.float32)

    # Local import to avoid a circular dependency at module import time.
    try:
        from cellpose_model import predict_interactive_box_mask
    except Exception:
        return _inscribed_ellipse()

    mask = None
    try:
        mask = predict_interactive_box_mask(
            image_2d=img_2d,
            box_xyxy=(x1, y1, x2, y2),
            target_phase=str(target_phase or "air_bubbles"),
            cellpose_model=cellpose_model,
            invert_brightfield=bool(invert_brightfield),
            sam_model_type=sam_model_type,
            preserve_vertices=bool(preserve_vertices),
        )
    except Exception:
        mask = None

    if mask is None or not isinstance(mask, np.ndarray) or mask.size == 0:
        return _inscribed_ellipse()

    mask_u8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return _inscribed_ellipse()

    cnt = max(contours, key=cv2.contourArea)
    if cnt is None or len(cnt) < 6:
        return _inscribed_ellipse()

    cnt_pts = cnt.reshape(-1, 2).astype(np.float32)
    area_px = float(abs(cv2.contourArea(cnt)))
    perimeter_px = float(cv2.arcLength(cnt, True))
    circularity = (
        4.0 * math.pi * area_px / (perimeter_px ** 2) if perimeter_px > 1e-6 else 1.0
    )

    _, _, cnt_w, cnt_h = cv2.boundingRect(cnt)
    bbox_area = float(max(int(cnt_w), 1) * max(int(cnt_h), 1))
    box_fill = area_px / max((x2 - x1) * (y2 - y1), 1.0)
    rectangularity = area_px / bbox_area if bbox_area > 0 else 1.0

    # Safety net: a contour that fills almost the entire drawn box AND almost its own
    # bounding box is the user's rectangle leaking through segmentation — never let it
    # masquerade as a particle (the inscribed ellipse is always a valid fallback).
    if box_fill >= 0.93 and rectangularity >= 0.93 and not preserve_vertices:
        return _inscribed_ellipse()

    if preserve_vertices:
        # Vertex-preserving mode (Self-Shaping Emulsion): never apply Fourier smoothing,
        # which rounds off sharp triangle tips, polygon vertices, and rod ends.
        eps = max(0.5, 0.004 * perimeter_px)
        approx = cv2.approxPolyDP(cnt, eps, True)
        if approx is not None and len(approx) >= 3:
            return approx.reshape(-1, 2).astype(np.float32)
        return cnt_pts

    # Small or highly circular objects need fewer harmonics (6) to stay round;
    # larger irregular pores keep 8 harmonics for the true SEM wall shape.
    is_small = area_px < 400.0 or max(int(cnt_w), int(cnt_h)) < 24
    n_harmonics = 6 if (is_small or circularity >= 0.78) else 8

    smooth = _smooth_contour_fourier(cnt_pts, n_harmonics=n_harmonics, num_points=n_out)
    if smooth is None or len(smooth) < 3:
        return _inscribed_ellipse()
    return np.asarray(smooth, dtype=np.float32)


def parse_canvas_manual_objects(
    canvas_json: Optional[dict],
    scale_ratio: float,
    original_image: np.ndarray,
    pixel_to_um_ratio: float,
    start_id: int = 10001,
    image_data: Optional[np.ndarray] = None,
    assist_mode: Optional[str] = "🎯 AI-Assisted Points (Click around bubble — AI snaps to real edge)",
    cellpose_model: Optional[Any] = None,
    target_phase: str = "air_bubbles",
    drawing_mode_label: Optional[str] = None,
    max_air_size_um: Optional[float] = None,
    auto_snap_mode: Optional[Union[str, bool]] = None,
    invert_brightfield: bool = False,
    sam_model_type: str = "vit_b",
    preserve_vertices: bool = False,
    straight_polygon_edges: bool = False,
    **kwargs,
) -> Tuple[list[dict], list[dict]]:
    """
    Parse manually drawn canvas objects into metrics + overlay polygons.

    Supports four responsive interactive modes:
    1) '🎯 AI-Assisted Points (Click around bubble — AI snaps to real edge)':
       - Employs local Cellpose inference + edge-constrained watershed to snap
         to the real physical SEM pore boundary, correcting user click inaccuracies.
    2) '🪄 1-Click Dark Pore Center (Auto-detect from 1 click)':
       - Treats each clicked point as a bubble seed, expanding 36 radial rays to detect
         the crater rim and generating a smooth closed spline.
    3) '📐 Exact Manual Points (No AI — connect my points smoothly)':
       - Strictly preserves user click points, constructing a smooth periodic B-spline without shifting.
    4) Smart Box rectangles (fabric.js `rect` objects):
       - Each drawn rectangle is sent to `segment_box_to_smooth_contour` (SAM image
         embeddings with Scale-Normalized Cellpose fallback) and the resulting mask
         contour is Fourier-smoothed (n_harmonics=8) before being committed.

    Args:
        canvas_json: Canvas JSON dictionary from canvas_result.json_data.
        scale_ratio: Responsive scale factor between display canvas and analysis micrograph.
        original_image: 2D analysis micrograph.
        pixel_to_um_ratio: Micrometers per pixel calibration factor.
        start_id: Starting integer ID for manual objects (defaults to 10001).
        image_data: Optional canvas RGBA image array for raster fallback.
        assist_mode: Selected Selection Method mode string.
        cellpose_model: Optional initialized CellposeModel instance for local AI snapping.
        target_phase: Phase hint forwarded to Smart Box segmentation (default: "air_bubbles").
        drawing_mode_label: Optional backward-compatible drawing mode string.
        max_air_size_um: Optional maximum air bubble size in um for bounding ray searches.
        auto_snap_mode: Optional backward-compatible snap mode.
        invert_brightfield: True for brightfield light microscopy; forwarded down the AI
            chain so only the inverted ROI polarity is evaluated (faster + more accurate
            for dark-rim droplets).
        sam_model_type: SAM backbone forwarded to ``segment_box_to_smooth_contour`` for
            Smart Box rectangles (``"vit_b"`` / ``"vit_l"`` / ``"vit_h"``).

    Returns:
        Tuple[list[dict], list[dict]]: (metrics_list, polygons_list)
    """
    eff_scale = max(float(scale_ratio), 1e-6)
    img_2d = original_image.squeeze() if original_image.ndim == 3 else original_image
    target_h, target_w = img_2d.shape[:2]

    metrics_list: list[dict] = []
    polygons_list: list[dict] = []
    curr_id = start_id

    objects = canvas_json.get("objects", []) if isinstance(canvas_json, dict) else []
    has_valid_json_objects = False

    # ── Smart Box pre-warm: one SAM embedding for a tight cluster of boxes ─────
    # Every rectangle is served from a padded local ROI anyway (never the full
    # micrograph). When several boxes sit close together their ROIs overlap, so a
    # single union embedding is encoded up-front and reused by all of them, turning
    # N ViT encoder passes into one.
    if objects and str(assist_mode or "").startswith("📦"):
        _rect_boxes = []
        for _obj in objects:
            if not isinstance(_obj, dict) or str(_obj.get("type", "")).lower() != "rect":
                continue
            try:
                _left = float(_obj.get("left", 0.0)) / eff_scale
                _top = float(_obj.get("top", 0.0)) / eff_scale
                _bw = float(_obj.get("width", 0.0)) * float(_obj.get("scaleX", 1.0)) / eff_scale
                _bh = float(_obj.get("height", 0.0)) * float(_obj.get("scaleY", 1.0)) / eff_scale
            except (TypeError, ValueError):
                continue
            if _bw < 5.0 or _bh < 5.0:
                continue
            _rect_boxes.append(
                (
                    max(0.0, _left),
                    max(0.0, _top),
                    min(float(target_w - 1), _left + _bw),
                    min(float(target_h - 1), _top + _bh),
                )
            )
        if len(_rect_boxes) > 1:
            try:
                from cellpose_model import prefetch_sam_roi_union

                prefetch_sam_roi_union(
                    img_2d, _rect_boxes, sam_model_type=sam_model_type
                )
            except Exception:
                # Pre-warming is a pure optimisation - never block the manual workflow.
                pass


    def _commit_contour(pts_arr: np.ndarray, shape_type: str) -> bool:
        nonlocal curr_id, has_valid_json_objects
        if pts_arr is None or len(pts_arr) < 3:
            return False
        try:
            metrics = calculate_manual_object_metrics(
                points=pts_arr,
                original_image=img_2d,
                pixel_to_um_ratio=pixel_to_um_ratio,
                obj_id=curr_id,
            )
            # Re-rasterize refined contour to get exact pixel-based metrics
            refined_mask = np.zeros((target_h, target_w), dtype=np.uint8)
            pts_int = np.round(pts_arr).astype(np.int32)
            cv2.fillPoly(refined_mask, [pts_int], 1)
            ref_area_px = float(np.count_nonzero(refined_mask))
            if ref_area_px > 0:
                pixel_area_scale = float(pixel_to_um_ratio) ** 2
                metrics["area_um2"] = ref_area_px * pixel_area_scale
                metrics["diameter_um"] = (
                    math.sqrt(4.0 * metrics["area_um2"] / math.pi)
                    if metrics["area_um2"] > 0
                    else 0.0
                )
                ys, xs = np.where(refined_mask > 0)
                if len(xs) > 0:
                    metrics["centroid_x"] = float(xs.mean())
                    metrics["centroid_y"] = float(ys.mean())
                    metrics["mean_intensity"] = float(img_2d[refined_mask > 0].mean())

            metrics_list.append(metrics)
            polygons_list.append({
                "id": curr_id,
                "points": pts_arr,
                "shape_type": shape_type,
            })
            curr_id += 1
            has_valid_json_objects = True
            return True
        except Exception:
            return False

    mode_tag = str(assist_mode or drawing_mode_label or "").lower()

    if objects:
        point_circles = []
        regular_objects = []

        for obj in objects:
            obj_type = str(obj.get("type", "")).lower()
            if obj_type == "circle":
                radius = float(obj.get("radius", 0.0))
                scale_x = float(obj.get("scaleX", 1.0))
                scale_y = float(obj.get("scaleY", 1.0))
                origin_x = obj.get("originX", "left")
                origin_y = obj.get("originY", "top")

                if origin_x == "center":
                    cx_canvas = float(obj.get("left", 0.0))
                else:
                    cx_canvas = float(obj.get("left", 0.0)) + radius * scale_x

                if origin_y == "center":
                    cy_canvas = float(obj.get("top", 0.0))
                else:
                    cy_canvas = float(obj.get("top", 0.0)) + radius * scale_y

                cx = cx_canvas / eff_scale
                cy = cy_canvas / eff_scale
                eff_r = (radius * (scale_x + scale_y) / 2.0) / eff_scale
                point_circles.append((cx, cy, eff_r, radius))
            else:
                regular_objects.append(obj)

        is_ai_mode = ("ai" in mode_tag) or ("assisted" in mode_tag) or ("rim" in mode_tag) or ("multi-point" in mode_tag)
        is_center_mode = ("1-click" in mode_tag) or ("pore center" in mode_tag) or ("auto-grow" in mode_tag) or ("dark pore" in mode_tag)
        is_exact_mode = ("exact" in mode_tag) or ("no ai" in mode_tag)
        is_geometric_mode = ("circle" in mode_tag) or ("ellipse" in mode_tag) or ("geometr" in mode_tag)

        # 1. AI-Assisted Mode (Default)
        if is_ai_mode and not is_center_mode and not is_exact_mode and point_circles:
            pts_xy = np.array([[c[0], c[1]] for c in point_circles], dtype=np.float32)
            refined_contour = ai_segment_bubble_from_points(
                points_xy=pts_xy,
                image_2d=img_2d,
                cellpose_model=cellpose_model,
                num_spline_points=140,
                invert_brightfield=bool(invert_brightfield),
            )
            if refined_contour is not None and len(refined_contour) >= 3:
                _commit_contour(refined_contour, "ai_bubble")

        # 2. 1-Click Dark Pore Center Mode
        elif is_center_mode and point_circles:
            if max_air_size_um is not None and float(pixel_to_um_ratio) > 0:
                r_max_calc = (float(max_air_size_um) / float(pixel_to_um_ratio)) / 2.0 * 1.25
                r_max = float(np.clip(r_max_calc, 15.0, min(target_h, target_w) * 0.48))
            else:
                r_max = 120.0

            for cx, cy, _, _ in point_circles:
                bubble_contour = auto_grow_dark_bubble_contour(
                    seed_xy=(cx, cy),
                    image_2d=img_2d,
                    r_max_px=r_max,
                    r_min_px=8.0,
                    num_rays=36,
                    num_spline_points=140,
                    cellpose_model=cellpose_model,
                )
                if bubble_contour is not None and len(bubble_contour) >= 3:
                    _commit_contour(bubble_contour, "center_seed")

        # 3. Exact Manual Points Mode (No AI — connect my points smoothly)
        elif is_exact_mode and point_circles:
            pts_xy = np.array([[c[0], c[1]] for c in point_circles], dtype=np.float32)
            if len(pts_xy) >= 3:
                mean_x = float(pts_xy[:, 0].mean())
                mean_y = float(pts_xy[:, 1].mean())
                angles = np.arctan2(pts_xy[:, 1] - mean_y, pts_xy[:, 0] - mean_x)
                ordered_pts = pts_xy[np.argsort(angles)]
                if bool(straight_polygon_edges):
                    refined_contour = ordered_pts.astype(np.float32)
                    _commit_contour(refined_contour, "exact_polygon")
                else:
                    # Interpolating periodic cubic spline: the curve passes EXACTLY through
                    # every user click (0.0 px offset) — no Fourier harmonics, no gradients.
                    if is_geometric_mode:
                        refined_contour = _fit_smooth_ellipse_contour(ordered_pts, num_points=160)
                    else:
                        refined_contour = _generate_periodic_bspline(ordered_pts, num_points=160)
                    _commit_contour(refined_contour, "exact_manual")
            elif len(pts_xy) == 2:
                p1, p2 = pts_xy[0], pts_xy[1]
                center = (p1 + p2) / 2.0
                eff_r = float(np.linalg.norm(p1 - p2)) / 2.0
                if eff_r > 0:
                    angles = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False)
                    circle_pts = np.column_stack([
                        center[0] + eff_r * np.cos(angles),
                        center[1] + eff_r * np.sin(angles),
                    ]).astype(np.float32)
                    # Geometric circle/ellipse through the 2 clicked points (no shifting).
                    refined_contour = _fit_smooth_ellipse_contour(circle_pts, num_points=160)
                    _commit_contour(refined_contour, "exact_circle")

        # Fallback for point circles
        elif point_circles:
            pts_xy = np.array([[c[0], c[1]] for c in point_circles], dtype=np.float32)
            refined_contour = ai_segment_bubble_from_points(
                points_xy=pts_xy,
                image_2d=img_2d,
                cellpose_model=cellpose_model,
                num_spline_points=140,
                invert_brightfield=bool(invert_brightfield),
            )
            if refined_contour is not None and len(refined_contour) >= 3:
                _commit_contour(refined_contour, "ai_bubble")

        # Process freehand paths and polygons
        for obj in regular_objects:
            obj_type = str(obj.get("type", "")).lower()

            if obj_type in ("path", "freedraw"):
                path = obj.get("path") or obj.get("points") or []
                pts_raw = []
                for item in path:
                    if isinstance(item, dict) and "x" in item and "y" in item:
                        pts_raw.append([float(item["x"]), float(item["y"])])
                    elif isinstance(item, (list, tuple)) and len(item) >= 3:
                        try:
                            pts_raw.append([float(item[-2]), float(item[-1])])
                        except (TypeError, ValueError):
                            continue
                if len(pts_raw) < 3:
                    continue

                scale_x = float(obj.get("scaleX", 1.0))
                scale_y = float(obj.get("scaleY", 1.0))
                left = float(obj.get("left", 0.0))
                top = float(obj.get("top", 0.0))
                path_offset = obj.get("pathOffset", {})
                po_x = float(path_offset.get("x", 0.0))
                po_y = float(path_offset.get("y", 0.0))

                pts = []
                for px, py in pts_raw:
                    c_x = left + (px - po_x) * scale_x
                    c_y = top + (py - po_y) * scale_y
                    pts.append([c_x / eff_scale, c_y / eff_scale])

                pts_arr = np.array(pts, dtype=np.float32)
                if len(pts_arr) < 3:
                    continue

                pts_arr = snap_contour_to_edges(
                    points=pts_arr,
                    original_image=img_2d,
                    search_dist=14,
                )
                _commit_contour(pts_arr, "freedraw")

            elif obj_type == "polygon":
                raw_pts = obj.get("points", [])
                if len(raw_pts) < 3:
                    continue

                scale_x = float(obj.get("scaleX", 1.0))
                scale_y = float(obj.get("scaleY", 1.0))
                path_offset = obj.get("pathOffset", {})
                po_x = float(path_offset.get("x", 0.0))
                po_y = float(path_offset.get("y", 0.0))

                origin_x = obj.get("originX", "left")
                origin_y = obj.get("originY", "top")

                if origin_x == "center":
                    center_x = float(obj.get("left", 0.0))
                else:
                    center_x = float(obj.get("left", 0.0)) + (float(obj.get("width", 0.0)) / 2.0) * scale_x

                if origin_y == "center":
                    center_y = float(obj.get("top", 0.0))
                else:
                    center_y = float(obj.get("top", 0.0)) + (float(obj.get("height", 0.0)) / 2.0) * scale_y

                pts = []
                for p in raw_pts:
                    c_x = center_x + (float(p["x"]) - po_x) * scale_x
                    c_y = center_y + (float(p["y"]) - po_y) * scale_y
                    pts.append([c_x / eff_scale, c_y / eff_scale])

                pts_arr = np.array(pts, dtype=np.float32)
                if len(pts_arr) < 3:
                    continue

                pts_arr = snap_contour_to_edges(
                    points=pts_arr,
                    original_image=img_2d,
                    search_dist=14,
                )
                _commit_contour(pts_arr, "polygon")

            elif obj_type == "rect":
                # 📦 Smart Box: convert the drawn rectangle into a SAM/Cellpose mask
                left = float(obj.get("left", 0.0)) / eff_scale
                top = float(obj.get("top", 0.0)) / eff_scale
                w_box = (float(obj.get("width", 0.0)) * float(obj.get("scaleX", 1.0))) / eff_scale
                h_box = (float(obj.get("height", 0.0)) * float(obj.get("scaleY", 1.0))) / eff_scale
                if w_box >= 5.0 and h_box >= 5.0:
                    x1, y1 = max(0.0, left), max(0.0, top)
                    x2, y2 = min(float(target_w - 1), left + w_box), min(float(target_h - 1), top + h_box)
                    box_contour = segment_box_to_smooth_contour(
                        box_xyxy=(x1, y1, x2, y2),
                        image_2d=img_2d,
                        target_phase=str(target_phase or "air_bubbles"),
                        cellpose_model=cellpose_model,
                        num_points=160,
                        invert_brightfield=bool(invert_brightfield),
                        sam_model_type=sam_model_type,
                        preserve_vertices=bool(preserve_vertices),
                    )
                    if box_contour is not None and len(box_contour) >= 3:
                        _commit_contour(box_contour, "smart_box")

    if not has_valid_json_objects and image_data is not None:
        raster_metrics, raster_polys = parse_canvas_manual_objects_from_raster(
            image_data=image_data,
            original_image=img_2d,
            pixel_to_um_ratio=pixel_to_um_ratio,
            start_id=start_id,
            invert_brightfield=bool(invert_brightfield),
        )
        if raster_metrics:
            return raster_metrics, raster_polys

    return metrics_list, polygons_list


def create_combined_training_mask(
    base_masks: Optional[np.ndarray],
    manual_polygons: Optional[list[dict]],
    target_shape: Optional[Tuple[int, int]] = None,
    fat_on_top: bool = True,
) -> np.ndarray:
    """
    Create a unified 2D integer label mask combining automated Cellpose masks and
    manual polygons for Cellpose retraining (Human-in-the-Loop).

    When fat_on_top is True, manual polygons are written only where base_masks == 0,
    ensuring that small fat particles residing inside large air pores are NEVER overwritten.

    Args:
        base_masks: Optional 2D integer mask from automated segmentation (0=bg, 1..N=objects).
        manual_polygons: Optional list of manual contour dicts ({'id': int, 'points': np.ndarray}).
        target_shape: (H, W) spatial dimensions if base_masks is None or empty.
        fat_on_top: Whether fine fat particles take priority over manual pores (defaults to True).

    Returns:
        np.ndarray: 2D uint16 array with 0=background, unique positive integers per particle.
    """
    if base_masks is not None and isinstance(base_masks, np.ndarray) and base_masks.size > 0:
        h, w = base_masks.shape[:2]
        combined = base_masks.astype(np.int32).copy()
    elif target_shape is not None:
        h, w = target_shape
        combined = np.zeros((h, w), dtype=np.int32)
    else:
        raise ValueError("Either base_masks or target_shape must be provided.")

    if manual_polygons:
        max_existing_id = int(combined.max()) if combined.size > 0 else 0
        next_label = max(max_existing_id + 1, 1)

        for mp in manual_polygons:
            pts = mp.get("points")
            if pts is None or len(pts) < 3:
                continue
            pts_int = np.round(np.asarray(pts, dtype=np.float32)).astype(np.int32)
            temp_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(temp_mask, [pts_int], 1)
            if np.any(temp_mask):
                if fat_on_top:
                    # Write manual pore ONLY on background to preserve fine overlying fat particles
                    target_zone = (temp_mask > 0) & (combined == 0)
                else:
                    target_zone = (temp_mask > 0)

                if np.any(target_zone):
                    combined[target_zone] = next_label
                    next_label += 1

    # Compact labels to ensure dense range [0, 1, 2, ..., N]
    unique_labels = np.unique(combined)
    unique_labels = unique_labels[unique_labels > 0]
    dense_mask = np.zeros_like(combined, dtype=np.uint16)
    for new_idx, old_id in enumerate(unique_labels, start=1):
        dense_mask[combined == old_id] = np.uint16(new_idx)

    return dense_mask


def prepare_cellpose_training_package(
    image: np.ndarray,
    base_masks: Optional[np.ndarray],
    manual_polygons: Optional[list[dict]],
    base_name: str = "micrograph",
    df: Optional[pd.DataFrame] = None,
) -> bytes:
    """
    Generate an in-memory ZIP package containing:
      1. {base_name}_img.tif: Original SEM micrograph (uint8 grayscale).
      2. {base_name}_masks.tif: Standard Cellpose unified mask (fat on top).
      3. {base_name}_masks_combined_fat_on_top.tif: Combined mask preserving internal fat inclusions.
      4. {base_name}_masks_air_only.tif: Air bubbles / pores only.
      5. {base_name}_masks_fat_only.tif: Fat particles only.

    Args:
        image: 2D or 3D grayscale/RGB array of the micrograph.
        base_masks: 2D array of automated masks.
        manual_polygons: List of manual polygon dicts.
        base_name: Base filename prefix for exported files.
        df: Optional classified DataFrame to separate air bubbles from fat particles.

    Returns:
        bytes: Compressed ZIP file buffer.
    """
    img_2d = image.squeeze() if image.ndim == 3 and image.shape[2] == 1 else image
    if img_2d.ndim == 3:
        img_2d = cv2.cvtColor(img_2d, cv2.COLOR_RGB2GRAY)
    if img_2d.dtype != np.uint8:
        min_v, max_v = float(img_2d.min()), float(img_2d.max())
        img_u8 = np.clip(((img_2d - min_v) / max(max_v - min_v, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    else:
        img_u8 = img_2d.copy()

    h, w = img_u8.shape[:2]

    # 1. Combined mask with fat on top (manual pores do not overwrite fat droplets)
    mask_fat_on_top = create_combined_training_mask(
        base_masks=base_masks,
        manual_polygons=manual_polygons,
        target_shape=(h, w),
        fat_on_top=True,
    )

    # 2. Air bubbles only mask
    air_mask = np.zeros((h, w), dtype=np.int32)
    next_air_label = 1
    air_ids = set()
    if df is not None and not df.empty and "phase_class" in df.columns:
        air_ids = set(df[df["phase_class"] == "air_bubbles"]["id"].tolist())

    if base_masks is not None and np.any(base_masks) and air_ids:
        for aid in air_ids:
            if np.any(base_masks == aid):
                air_mask[base_masks == aid] = next_air_label
                next_air_label += 1

    if manual_polygons:
        for mp in manual_polygons:
            poly_id = mp.get("id")
            # Include if classified as air or if no explicit classification exists
            is_air = (poly_id in air_ids) if air_ids else True
            if is_air:
                pts = mp.get("points")
                if pts is not None and len(pts) >= 3:
                    pts_int = np.round(np.asarray(pts, dtype=np.float32)).astype(np.int32)
                    temp_p = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(temp_p, [pts_int], 1)
                    if np.any(temp_p):
                        air_mask[temp_p > 0] = next_air_label
                        next_air_label += 1

    # Compact air mask
    air_unique = np.unique(air_mask)
    air_unique = air_unique[air_unique > 0]
    dense_air_mask = np.zeros_like(air_mask, dtype=np.uint16)
    for idx, old_id in enumerate(air_unique, start=1):
        dense_air_mask[air_mask == old_id] = np.uint16(idx)

    # 3. Fat particles only mask
    fat_mask = np.zeros((h, w), dtype=np.int32)
    next_fat_label = 1
    fat_ids = set()
    if df is not None and not df.empty and "phase_class" in df.columns:
        fat_ids = set(df[df["phase_class"] == "fat_particles"]["id"].tolist())

    if base_masks is not None and np.any(base_masks):
        if fat_ids:
            for fid in fat_ids:
                if np.any(base_masks == fid):
                    fat_mask[base_masks == fid] = next_fat_label
                    next_fat_label += 1
        else:
            # When df is not specified, all base_masks are assumed to be fat droplets
            unique_base = np.unique(base_masks)
            unique_base = unique_base[unique_base > 0]
            for ub in unique_base:
                fat_mask[base_masks == ub] = next_fat_label
                next_fat_label += 1

    if manual_polygons and fat_ids:
        for mp in manual_polygons:
            poly_id = mp.get("id")
            if poly_id in fat_ids:
                pts = mp.get("points")
                if pts is not None and len(pts) >= 3:
                    pts_int = np.round(np.asarray(pts, dtype=np.float32)).astype(np.int32)
                    temp_p = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(temp_p, [pts_int], 1)
                    if np.any(temp_p):
                        fat_mask[temp_p > 0] = next_fat_label
                        next_fat_label += 1

    # Compact fat mask
    fat_unique = np.unique(fat_mask)
    fat_unique = fat_unique[fat_unique > 0]
    dense_fat_mask = np.zeros_like(fat_mask, dtype=np.uint16)
    for idx, old_id in enumerate(fat_unique, start=1):
        dense_fat_mask[fat_mask == old_id] = np.uint16(idx)

    clean_base = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in str(base_name)).strip("_")
    if not clean_base:
        clean_base = "micrograph"

    # Encode files to in-memory TIFF buffers
    def _to_tif_bytes(arr: np.ndarray) -> bytes:
        b = io.BytesIO()
        tifffile.imwrite(b, arr, photometric="minisblack")
        return b.getvalue()

    img_bytes = _to_tif_bytes(img_u8)
    fat_on_top_bytes = _to_tif_bytes(mask_fat_on_top)
    air_only_bytes = _to_tif_bytes(dense_air_mask)
    fat_only_bytes = _to_tif_bytes(dense_fat_mask)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Standard Cellpose input pair
        zf.writestr(f"{clean_base}_img.tif", img_bytes)
        zf.writestr(f"{clean_base}_masks.tif", fat_on_top_bytes)
        # Dedicated specialized variants
        zf.writestr(f"{clean_base}_masks_combined_fat_on_top.tif", fat_on_top_bytes)
        zf.writestr(f"{clean_base}_masks_air_only.tif", air_only_bytes)
        zf.writestr(f"{clean_base}_masks_fat_only.tif", fat_only_bytes)

    return zip_buf.getvalue()



# Alias for backward compatibility
build_combined_training_mask = create_combined_training_mask


# ---------------------------------------------------------------------------
# Interfacial adsorption (Pickering) & matrix coalescence analysis
# ---------------------------------------------------------------------------


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert an arbitrary value to a finite float, falling back to ``default``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if np.isfinite(out) else float(default)


def _finite_or_none(value: Any) -> Optional[float]:
    """Return a finite float or None (used to detect missing DataFrame fields)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _polygon_points_array(polygon: Any) -> Optional[np.ndarray]:
    """Normalize a manual polygon record to an (N, 2) float32 array of (x, y) points."""
    if polygon is None:
        return None
    points = polygon.get("points") if isinstance(polygon, dict) else polygon
    if points is None:
        return None
    try:
        pts = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
        return None
    pts = pts[:, :2]
    if not np.all(np.isfinite(pts)):
        return None
    return pts


def _rasterize_manual_object(
    manual_polygons: Optional[list],
    obj_id: int,
    shape: Tuple[int, int],
) -> np.ndarray:
    """Rasterize every manual polygon whose 'id' equals ``obj_id`` into a uint8 mask."""
    canvas = np.zeros(shape, dtype=np.uint8)
    if not manual_polygons:
        return canvas
    target = float(int(obj_id))
    for polygon in manual_polygons:
        if not isinstance(polygon, dict):
            continue
        if _finite_or_none(polygon.get("id")) != target:
            continue
        pts = _polygon_points_array(polygon)
        if pts is None:
            continue
        cv2.fillPoly(canvas, [np.round(pts).astype(np.int32)], 1)
    return canvas


def _object_binary_mask(
    obj_id: int,
    shape: Tuple[int, int],
    manual_polygons: Optional[list],
    *mask_sources: Optional[np.ndarray],
) -> np.ndarray:
    """Build a single-object binary mask from labeled masks and/or manual polygons.

    Objects with id >= 10000 are always treated as manually drawn contours and are
    rasterized from ``manual_polygons``; automatic objects are looked up in every
    supplied labeled mask stack.
    """
    obj_id = int(obj_id)
    if obj_id >= 10000:
        return _rasterize_manual_object(manual_polygons, obj_id, shape)

    mask = np.zeros(shape, dtype=np.uint8)
    for source in mask_sources:
        if isinstance(source, np.ndarray) and source.ndim >= 2:
            src = source.squeeze() if source.ndim == 3 else source
            if src.shape[:2] == tuple(shape):
                mask |= (src == obj_id).astype(np.uint8)
    return mask


def _mask_contour_metrics(mask: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return (largest external contour perimeter in pixels, largest contour)."""
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return 0.0, np.empty((0, 2), dtype=np.float32)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0, np.empty((0, 2), dtype=np.float32)
    main = max(contours, key=cv2.contourArea)
    return float(cv2.arcLength(main, True)), main


def _mask_shape_descriptors(mask: np.ndarray) -> Tuple[float, float]:
    """Return (solidity, aspect_ratio) computed directly from a binary mask."""
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 1.0, 1.0
    main = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(main))
    hull_area_px = float(cv2.contourArea(cv2.convexHull(main)))
    solidity = area_px / max(hull_area_px, 1.0)
    try:
        if len(main) >= 5:
            ellipse = cv2.fitEllipse(main)
            w, h = float(ellipse[1][0]), float(ellipse[1][1])
        else:
            rect = cv2.minAreaRect(main)
            w, h = float(rect[1][0]), float(rect[1][1])
        major_axis, minor_axis = max(w, h), min(w, h)
        aspect_ratio = major_axis / minor_axis if minor_axis > 0 else 1.0
    except Exception:
        aspect_ratio = 1.0
    return float(np.clip(solidity, 0.0, 1.0)), float(aspect_ratio)


def _mask_circularity(mask: np.ndarray) -> float:
    """Return ``4 * pi * area / perimeter**2`` measured on a raw binary mask.

    The measurement-table ``circularity`` is computed on a smoothed object outline, so a
    thin CURVED rim-wall strip can look rounder than its pixels really are. This raw
    pixel-scale value is the conservative counterpart used by the v1.8.4 rim-shard gate: a
    chain-coded perimeter is long compared with the area of a crescent or a wall fragment,
    so the ratio collapses even when the smoothed outline looked compact. Perfect circle
    -> 1.0, thin strip -> far below 0.3, empty/degenerate mask -> 0.0.
    """
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    main = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(main))
    perimeter_px = float(cv2.arcLength(main, True))
    if area_px <= 0.0 or perimeter_px <= 0.0:
        return 0.0
    return float(np.clip(4.0 * math.pi * area_px / (perimeter_px ** 2), 0.0, 1.0))


def _mask_crop(mask: np.ndarray) -> Optional[dict]:
    """Crop a binary mask to its bounding box for fast pairwise gap tests."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return {
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "mask": (mask[y0:y1, x0:x1] > 0),
    }


def _masks_within_dilation(crop_a: dict, crop_b: dict, dilation_px: int) -> bool:
    """True if two cropped masks are separated by <= ``dilation_px`` pixels."""
    x0 = min(crop_a["x0"], crop_b["x0"])
    y0 = min(crop_a["y0"], crop_b["y0"])
    x1 = max(crop_a["x1"], crop_b["x1"])
    y1 = max(crop_a["y1"], crop_b["y1"])
    h, w = y1 - y0, x1 - x0
    if h <= 0 or w <= 0:
        return False

    canvas_a = np.zeros((h, w), dtype=np.uint8)
    canvas_b = np.zeros((h, w), dtype=np.uint8)
    canvas_a[
        crop_a["y0"] - y0:crop_a["y1"] - y0,
        crop_a["x0"] - x0:crop_a["x1"] - x0,
    ] = crop_a["mask"].astype(np.uint8)
    canvas_b[
        crop_b["y0"] - y0:crop_b["y1"] - y0,
        crop_b["x0"] - x0:crop_b["x1"] - x0,
    ] = crop_b["mask"].astype(np.uint8)

    if dilation_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)
        )
        canvas_a = cv2.dilate(canvas_a, kernel)

    return bool(np.any((canvas_a > 0) & (canvas_b > 0)))


# ---------------------------------------------------------------------------
# Corona globule completion (v1.8.5)
# ---------------------------------------------------------------------------
# A Pickering corona globule straddles the freeze-fractured bubble rim, so the fat
# segmenter frequently captures only the bright protruding cap of the particle: the
# buried half sits in the shadow of the evacuated crater and is not segmented. The
# result is a CRESCENT whose colour highlight covers only part of a globule that is
# clearly a full circle in the micrograph.
#
# Such a mask is a *circular segment*: its boundary is one arc of the true globule
# circle (radius R) closed by the straight interface cut. ``complete_circular_globule_mask``
# fits that arc with an algebraic (Kasa) least-squares circle and rebuilds the FULL
# disc, but only when the evidence is unambiguous:
#
#   * the visible area is 22-90 % of the fitted disc (a cap, not the whole globule),
#   * at least 38 % of the boundary points lie on the fitted circle (an arc, not a blob),
#   * that arc follows the circle to within 11.5 % of R (a real circle, not a strip),
#   * the fitted radius does not exceed 1.15 x the mask's largest extent (rejects long,
#     gently-curved rim-wall strips, whose fitted circle is far bigger than the strip).
#
# A rim-wall shard (thin curved annulus) has a tiny fill ratio AND a huge fitted radius,
# so it can never be "completed" into a false globule. The completion is a strict
# superset of the visible mask and is used for the corona geometry (D_i, L_c,i), for
# the compactness gates and for every overlay, so the rim-shard rejection keeps working
# on the completed, physically meaningful particle instead of on a crescent.
_CIRCLE_FIT_MIN_AREA_PX = 24
_CIRCLE_FIT_MIN_ARC_FRACTION = 0.38
_CIRCLE_FIT_MAX_RESIDUAL = 0.115
_CIRCLE_FIT_MIN_FILL = 0.22
_CIRCLE_FIT_MAX_FILL = 0.90
_CIRCLE_FIT_MAX_RADIUS_TO_EXTENT = 1.15
_CIRCLE_FIT_MIN_ARC_SPAN_DEG = 70.0
_CIRCLE_FIT_ARC_TOLERANCE = 0.09


def _fit_circle_least_squares(
    points: np.ndarray,
) -> Optional[Tuple[float, float, float]]:
    """Algebraic (Kasa) least-squares circle fit of a 2D point cloud.

    Args:
        points: ``(N, 2)`` array of ``(x, y)`` boundary points.

    Returns:
        Optional[Tuple[float, float, float]]: ``(cx, cy, radius)`` or ``None`` when the
        fit is degenerate (collinear points, fewer than three samples).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        return None
    x = pts[:, 0]
    y = pts[:, 1]
    design = np.column_stack([x, y, np.ones_like(x)])
    rhs = x * x + y * y
    try:
        solution, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    except Exception:
        return None
    cx = float(solution[0]) / 2.0
    cy = float(solution[1]) / 2.0
    radius_sq = float(solution[2]) + cx * cx + cy * cy
    if not np.isfinite(radius_sq) or radius_sq <= 0.0:
        return None
    return cx, cy, float(math.sqrt(radius_sq))


def complete_circular_globule_mask(
    local_mask: Optional[np.ndarray],
    x0: int = 0,
    y0: int = 0,
    shape: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[np.ndarray, int, int, float]]:
    """Rebuild the full disc of a globule whose mask is only a visible circular cap.

    A cryo-SEM freeze-fracture usually exposes a rim globule as a full circle in the
    micrograph while the fat segmenter only captures its bright protruding crescent
    (the buried part lies in the shadow of the crater). The crescent is a *circular
    segment*: an arc of the true globule circle closed by the straight interface cut.
    This helper fits that arc and returns the complete circular particle, so the
    particle is identified, measured and painted as one whole globule instead of a
    half-moon.

    Args:
        local_mask: Single-globule binary mask (any non-zero dtype) cropped to its bbox.
        x0: Global x offset of the crop origin.
        y0: Global y offset of the crop origin.
        shape: Optional full-image ``(height, width)`` used to clip the completed disc.

    Returns:
        Optional[Tuple[np.ndarray, int, int, float]]:
        ``(completed_mask, new_x0, new_y0, radius_px)``, or ``None`` when the mask is
        already a complete globule or cannot be fitted confidently. The returned array is
        a strict superset of ``local_mask``.
    """
    if local_mask is None:
        return None
    binary = (np.asarray(local_mask) > 0).astype(np.uint8)
    if binary.ndim != 2 or int(np.count_nonzero(binary)) < _CIRCLE_FIT_MIN_AREA_PX:
        return None
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    main = max(contours, key=cv2.contourArea)
    if len(main) < 8:
        return None
    pts = np.asarray(main, dtype=np.float64).reshape(-1, 2)
    fit = _fit_circle_least_squares(pts)
    if fit is None:
        return None
    # A crescent's straight interface cut pulls a raw least-squares fit towards the
    # chord (the fitted circle shrinks), so the fit is refined iteratively on the
    # boundary points that actually lie ON the unknown globule circle.
    for _ in range(4):
        cx, cy, radius = fit
        if not np.isfinite(radius) or radius <= 0.5:
            return None
        radii = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        on_arc = radii >= radius * (1.0 - _CIRCLE_FIT_ARC_TOLERANCE)
        if np.count_nonzero(on_arc) < 8:
            break
        refined = _fit_circle_least_squares(pts[on_arc])
        if refined is None:
            break
        if abs(refined[2] - radius) < 1e-3 and abs(refined[0] - cx) < 1e-3:
            fit = refined
            break
        fit = refined
    cx, cy, radius = fit
    if not np.isfinite(radius) or radius <= 0.5:
        return None

    area_px = float(cv2.contourArea(main))
    disc_area = float(math.pi * radius * radius)
    if disc_area <= 0.0:
        return None
    fill = area_px / disc_area
    if not (_CIRCLE_FIT_MIN_FILL <= fill <= _CIRCLE_FIT_MAX_FILL):
        # Already a full disc (fill >= 0.90) or far too small to be a cap.
        return None

    radii = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    on_arc = radii >= radius * (1.0 - _CIRCLE_FIT_ARC_TOLERANCE)
    arc_points = int(np.count_nonzero(on_arc))
    if arc_points < 8:
        return None
    arc_fraction = float(arc_points) / float(pts.shape[0])
    if arc_fraction < _CIRCLE_FIT_MIN_ARC_FRACTION:
        return None
    residual = float(np.mean(np.abs(radii[on_arc] - radius))) / radius
    if residual > _CIRCLE_FIT_MAX_RESIDUAL:
        return None

    # The arc points must form ONE contiguous run along the contour: a circular cap has
    # a single arc closed by the straight interface cut, while a rectangle or a shard
    # only touches its fitted circle in a few isolated corners.
    run_flags = on_arc.astype(np.int8)
    doubled = np.concatenate([run_flags, run_flags])
    edges = np.diff(np.concatenate(([0], doubled, [0])))
    run_starts = np.flatnonzero(edges == 1)
    run_ends = np.flatnonzero(edges == -1)
    if run_starts.size == 0:
        return None
    longest_run = min(int(pts.shape[0]), int((run_ends - run_starts).max()))
    if float(longest_run) / float(pts.shape[0]) < _CIRCLE_FIT_MIN_ARC_FRACTION:
        return None

    # The visible cap must span a contiguous arc: a circular cap of >= 70 deg is a
    # globule; a handful of scattered arc pixels is noise.
    angles = np.degrees(np.arctan2(pts[on_arc, 1] - cy, pts[on_arc, 0] - cx))
    angles.sort()
    if angles.size >= 3:
        gaps = np.diff(np.concatenate([angles, angles[:1] + 360.0]))
        if float(360.0 - gaps.max()) < _CIRCLE_FIT_MIN_ARC_SPAN_DEG:
            return None

    # A long, gently curved rim strip fits a huge circle: its radius dwarfs the strip.
    mask_h, mask_w = binary.shape[:2]
    extent = float(max(mask_w, mask_h))
    if extent <= 0.0 or radius > _CIRCLE_FIT_MAX_RADIUS_TO_EXTENT * extent:
        return None

    # The least-squares radius follows the pixel centres and can under-estimate a
    # discretised arc by a pixel; the median arc radius re-centres the rebuilt disc on
    # the visible outer edge so no uncoloured rim of the real particle is left over.
    render_radius = float(max(radius, float(np.median(radii[on_arc]))))

    # Rasterize the full disc in a canvas that contains both the disc and the crop.
    # ``(cx, cy)`` live in LOCAL crop coordinates, so the canvas is built in GLOBAL
    # image coordinates before it is clipped to ``shape``.
    global_cx = cx + float(x0)
    global_cy = cy + float(y0)
    canvas_x0 = int(math.floor(global_cx - render_radius)) - 1
    canvas_y0 = int(math.floor(global_cy - render_radius)) - 1
    canvas_x1 = int(math.ceil(global_cx + render_radius)) + 2
    canvas_y1 = int(math.ceil(global_cy + render_radius)) + 2
    if shape is not None and len(shape) >= 2:
        height, width = int(shape[0]), int(shape[1])
        canvas_x0 = max(0, canvas_x0)
        canvas_y0 = max(0, canvas_y0)
        canvas_x1 = min(width, canvas_x1)
        canvas_y1 = min(height, canvas_y1)
    if canvas_x1 - canvas_x0 <= 0 or canvas_y1 - canvas_y0 <= 0:
        return None

    completed = np.zeros((canvas_y1 - canvas_y0, canvas_x1 - canvas_x0), dtype=np.uint8)
    cv2.circle(
        completed,
        (int(round(global_cx - canvas_x0)), int(round(global_cy - canvas_y0))),
        int(round(render_radius)),
        1,
        -1,
        lineType=cv2.LINE_8,
    )
    # Union with the original crop so the result can never lose visible pixels.
    paste_x = int(x0) - canvas_x0
    paste_y = int(y0) - canvas_y0
    src_x0 = max(0, -paste_x)
    src_y0 = max(0, -paste_y)
    src_x1 = min(binary.shape[1], completed.shape[1] - paste_x)
    src_y1 = min(binary.shape[0], completed.shape[0] - paste_y)
    if src_x1 > src_x0 and src_y1 > src_y0:
        completed[
            paste_y + src_y0:paste_y + src_y1,
            paste_x + src_x0:paste_x + src_x1,
        ] |= binary[src_y0:src_y1, src_x0:src_x1]
    return completed, int(canvas_x0), int(canvas_y0), float(render_radius)


def _globule_local_mask(
    particle_id: int,
    shape: Tuple[int, int],
    fat_source: Optional[np.ndarray],
    fat_slices: Optional[list],
    manual_polygons: Optional[list],
    fat_masks: Optional[np.ndarray],
    air_masks: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], int, int]:
    """Rasterize one globule's own mask into its tight local crop.

    Corona contact-angle geometry needs the *individual* globule outline (not the
    union of all adsorbed masks), so every adsorbed globule is cropped out of the
    labeled fat stack with ``scipy.ndimage.find_objects`` slices — one O(area of the
    globule) gather instead of a full-image ``fat_source == id`` comparison.

    Args:
        particle_id: Object id of the globule (>= 10000 for manual contours).
        shape: Analysis image shape as (height, width).
        fat_source: Optional 2D integer fat/particle label stack.
        fat_slices: Optional ``find_objects(fat_source)`` slice table. scipy >= 1.18
            indexes it by ``label - 1`` while older releases index by the label, so both
            offsets are probed and the bbox that really contains the label wins.
        manual_polygons: Optional manual contour dicts ({'id': int, 'points': (N, 2)}).
        fat_masks: Optional labeled fat mask (fallback rasterization source).
        air_masks: Optional labeled air mask (fallback rasterization source).

    Returns:
        Tuple[Optional[np.ndarray], int, int]: (local uint8 mask, x0, y0). The mask is
        ``None`` when the globule cannot be rasterized from any supplied source.
    """
    particle_id = int(particle_id)

    def _crop_from_full(full_mask: np.ndarray) -> Tuple[Optional[np.ndarray], int, int]:
        ys, xs = np.nonzero(full_mask)
        if xs.size == 0:
            return None, 0, 0
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        return full_mask[y0:y1, x0:x1].astype(np.uint8), x0, y0

    if particle_id < 10000 and fat_source is not None and fat_slices is not None:
        # scipy >= 1.18 indexes ``find_objects`` by (label - 1) while older releases
        # index by the label itself, so both offsets are probed and the bbox that
        # actually contains this label wins.
        for index in (particle_id - 1, particle_id):
            if 0 <= index < len(fat_slices):
                window = fat_slices[index]
                if window is None:
                    continue
                local = (fat_source[window] == particle_id).astype(np.uint8)
                if np.any(local):
                    return local, int(window[1].start), int(window[0].start)
    full = _object_binary_mask(
        particle_id, shape, manual_polygons, fat_masks, air_masks
    )
    return _crop_from_full(full)


def _interface_strip(boundary: np.ndarray, half_width_px: int) -> np.ndarray:
    """Return a boolean band of ``half_width_px`` around a 1-px boundary raster."""
    half_width = max(int(half_width_px), 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * half_width + 1, 2 * half_width + 1)
    )
    return cv2.dilate(boundary.astype(np.uint8), kernel) > 0


def _chord_at_interface(
    local_mask: Optional[np.ndarray],
    x0: int,
    y0: int,
    contour_xy: np.ndarray,
    centroid: Tuple[float, float],
    half_band_px: float = 0.75,
) -> float:
    """Width (px) of a globule mask where it is cut by the bubble boundary.

    The interface is locally approximated by the tangent line through the contour
    point closest to the globule centroid, so the returned span is the mask's own
    chord at the interface (the 2D projection of the three-phase contact circle)
    rather than the extent of a wide rim band, which would inflate it.

    Args:
        local_mask: Cropped boolean/uint8 mask of the single globule.
        x0: Column offset of ``local_mask`` in the analysis image.
        y0: Row offset of ``local_mask`` in the analysis image.
        contour_xy: (N, 2) bubble contour points in (x, y) pixel coordinates.
        centroid: (x, y) globule centroid in analysis-image coordinates.
        half_band_px: Half-width of the sampling band around the tangent line.

    Returns:
        float: Chord length in pixels (0.0 when the mask does not reach the interface).
    """
    if (
        local_mask is None
        or local_mask.size == 0
        or not np.any(local_mask)
        or contour_xy is None
        or contour_xy.size < 3
    ):
        return 0.0

    rel_contour = contour_xy - np.asarray(centroid, dtype=np.float32)
    distances = np.hypot(rel_contour[:, 0], rel_contour[:, 1])
    nearest = int(np.argmin(distances))

    n_points = int(contour_xy.shape[0])
    tangent = contour_xy[(nearest + 2) % n_points] - contour_xy[(nearest - 2) % n_points]
    tangent_norm = float(np.hypot(tangent[0], tangent[1]))
    if tangent_norm <= 1e-6:
        return 0.0
    tangent = (tangent / tangent_norm).astype(np.float32)
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
    anchor = contour_xy[nearest]

    ys, xs = np.nonzero(local_mask)
    points = np.column_stack(
        [xs.astype(np.float32) + float(x0), ys.astype(np.float32) + float(y0)]
    )
    rel = points - anchor
    normal_offset = rel @ normal

    band = np.abs(normal_offset) <= half_band_px
    if not np.any(band):
        # The segmented mask may stop half a pixel short of the contour: widen once.
        band = np.abs(normal_offset) <= 2.0 * half_band_px
    if not np.any(band):
        return 0.0
    projections = rel[band] @ tangent
    return float(projections.max() - projections.min())


def _contact_angle_from_chord(chord_um: float, diam_um: float) -> float:
    """Apparent contact angle theta = arcsin(clip(L_c / D, 0, 1)) in degrees."""
    if not np.isfinite(chord_um) or not np.isfinite(diam_um) or diam_um <= 0:
        return float("nan")
    return float(
        np.degrees(np.arcsin(np.clip(chord_um / diam_um, 0.0, 1.0)))
    )


def _contact_angle_from_protrusion(
    centre_to_rim_px: float, radius_px: float
) -> Tuple[float, float]:
    """Radial-protrusion contact angle: cos(theta_i) = d_i / R_i -> [0, 90] degrees.

    ``d_i`` is the distance from the globule centre to the bubble boundary (the
    interface plane) and ``R_i`` its own radius, so theta = 90 deg means the centre
    sits exactly on the interface (hemisphere) and theta -> 0 a globule that just
    touches it.

    Returns:
        Tuple[float, float]: (contact angle in degrees, d_i / R_i ratio).
    """
    if not np.isfinite(centre_to_rim_px) or not np.isfinite(radius_px) or radius_px <= 0:
        return float("nan"), float("nan")
    ratio = float(np.clip(centre_to_rim_px / radius_px, 0.0, 1.0))
    return float(np.degrees(np.arccos(ratio))), ratio


def compute_interfacial_adsorption_metrics(
    df: pd.DataFrame,
    selected_bubble_ids: list[int],
    air_masks: Optional[np.ndarray],
    fat_masks: Optional[np.ndarray],
    manual_polygons: Optional[list[dict]],
    image_shape: Tuple[int, int],
    pixel_to_um_ratio: float,
    d_ref_um: Optional[float] = None,
    corona_margin_px: int = 0,
    contact_angle_mode: str = CONTACT_ANGLE_MODE_INDIVIDUAL,
    excluded_theta_particle_ids: Optional[Iterable[int]] = None,
    corona_min_circularity: float = 0.60,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Quantify Pickering-type interfacial adsorption of fat globules on selected air bubbles.

    For every bubble the function rasterizes its individual mask (automatic ids from
    ``air_masks`` / ``fat_masks`` or manual polygons with id >= 10000), then collects all
    fat globules (``phase_class`` in {'adsorbed_fat', 'corona_fat', 'fat_particles'})
    whose centroid lies
    inside that mask **or inside the dilated corona rim band** (``corona_margin_px``).
    Corona globules straddle the interface, so the segmented bubble contour often runs
    along their inner edge and their centroid lands a few pixels outside the mask; they
    are recovered when either

      a) the centroid falls inside the dilated band, or
      b) at least ``_CORONA_OVERLAP_MIN`` (15 %) of the globule's own segmented area
         overlaps that band.

    Every adsorbed globule is then split into one of two geometric roles, and the two
    roles feed **two different surfaces** of the freeze-fractured bubble (v1.8.0):

      * **Interior adsorbed globule** (``is_corona_globule = False``) — lies completely
        inside the eroded bubble crater, away from the perimeter, i.e. it sits on the
        **inner crater floor**. Only a 2D cap projection is visible there, so its true
        sphere diameter cannot be recovered and it must not enter the contact-angle
        statistics. These globules are the **only** population used for the 2D areal
        crater metrics::

            Surface Coverage (%)      = |Ω_b ∩ ∪ interior globule masks| / |Ω_b| * 100
            Packing Density (glob/µm²) = n_interior / Bubble Area (µm²)

      * **Corona rim globule** (``is_corona_globule = True``) — straddles, touches or
        overlaps the bubble perimeter boundary, i.e. it sits on the **fractured
        equatorial perimeter cross-section**. In the SEM projection these globules are
        seen in cross-section along the perimeter, so both their true individual diameter
        D_i and their interfacial contact chord L_c,i are directly visible. These globules
        are the **only** population used for the three-phase contact angle and for
        ``Rim Coverage (%)`` measured along the equatorial rim band. A candidate that
        reports no interfacial chord (``L_c,i = 0``) or a non-positive / non-finite θ is
        demoted back to an interior crater globule (``is_corona_globule = False``,
        ``contact_angle_deg = NaN``, v1.8.2), so particles that never really intersect
        the interface cannot create a 0° spike in the θ histogram.

    Mixing the two populations is physically meaningless: a corona globule straddles the
    fractured rim, so counting its area as crater area would inflate Surface Coverage /
    Packing Density with globules that do not sit on the crater floor at all. The split is
    therefore enforced here, not left to the UI. Both populations are still reported per
    bubble (``Interior Adsorbed Globules`` / ``Corona Globules``) and summed in
    ``Total Adsorbed Globules``; the per-globule table carries
    ``is_corona_globule`` + ``used_for_surface_coverage`` so every number is traceable.

    Contact angle (locked to ``CONTACT_ANGLE_MODE_INDIVIDUAL`` in v1.8.0):
        theta is evaluated **only** for corona rim globules and each globule uses its own
        measured size::

            D_i   = max(major_axis_um, diameter_um)          # true individual diameter
            L_c,i = chord of the globule mask cut by the bubble boundary contour (um)
            theta_i = arcsin(clip(L_c,i / D_i, 0, 1)) * 180 / pi   # in [0, 90] degrees

        L_c,i is measured on the globule's own mask inside a narrow strip centred on the
        bubble contour (half-width grows with the segmentation gap, capped at
        ``_CONTACT_STRIP_MAX_PX`` px). When the mask does not reach that strip, the exact
        circle/plane cross-section ``L_c = 2 * sqrt(R_i^2 - d_i^2)`` is used, where
        ``d_i`` is the measured centre-to-boundary distance. Both estimators satisfy
        ``L_c <= D_i``, so theta stays physically consistent in [0, 90] degrees. The
        independent radial-protrusion estimator
        ``theta_i = arccos(clip(d_i / R_i, 0, 1))`` is reported alongside as
        ``contact_angle_protrusion_deg`` for cross-checking.

        Interior globules receive ``contact_angle_deg = NaN`` so they never bias the mean.
        The bubble interface used for L_c,i is Fourier-regularised (5 harmonics,
        180 vertices) before the chord is measured, so jagged rim pixels dented by the
        globules themselves cannot tilt the local tangent. Corona globules whose ``aspect_ratio >
        _CORONA_MAX_ASPECT_RATIO`` (1.65) are cleaved / incomplete half-globules: they keep
        their corona role and rim coverage, but they are flagged ``excluded_from_theta`` so
        their distorted cross-section cannot bias θ. Since v1.8.4 the compactness gates
        below reject such a globule from the corona population outright, so this flag now
        only fires for an explicit ``corona_fat`` override.

    Rim-wall shard rejection (v1.8.4):
        A genuine Pickering corona globule is compact, CONVEX and short. Freeze-fracture
        rim-wall strips, however, are thin curved shards that can pass both the geometric
        interface test and a Fourier-smoothed circularity, which is why they used to
        appear as yellow corona particles (e.g. ``Bubble #54``). Every corona candidate is
        therefore re-measured directly on its raw pixel mask::

            raw_mask_circ = 4 * pi * area / perimeter**2        # chain-coded perimeter
            raw_solidity  = area / convex_hull_area             # crescents are concave
            eff_circ      = min(circularity, raw_mask_circ)
            eff_solidity  = min(solidity, raw_solidity)

        and ``is_corona_globule = True`` requires **all three** of
        ``eff_circ >= corona_min_circularity``, ``eff_solidity >= _CORONA_MIN_SOLIDITY``
        (0.78) and ``aspect_ratio <= _CORONA_MAX_ASPECT_RATIO`` (1.65). A particle that
        fails any gate is not corona and is therefore never drawn in
        ``👑 Contact Angle θ Mode``. When the failing particle is *also* an elongated shard
        (``eff_solidity < _SHARD_MAX_SOLIDITY`` 0.72 or ``aspect_ratio >
        _SHARD_MAX_ASPECT_RATIO`` 1.85) sitting on the outer rim band rather than inside
        the eroded crater core, it is a rim-edge artefact and is dropped from **both**
        populations — it is neither counted nor rasterised into the interior coverage
        union. Only an explicit ``phase_class = "corona_fat"`` assignment by the researcher
        bypasses these gates.

    Adsorbed area is measured as the union of the globule masks clipped by the bubble
    interior mask Ω_b (falling back to the summed row areas when no masks are available),
    which prevents double counting of overlapping globules; interior and corona unions are
    accumulated separately so the areal crater metrics can never absorb rim particles.

    Args:
        df: Classified metrics DataFrame (extract_metrics + 'phase_class').
        selected_bubble_ids: Bubble IDs selected by the user for interfacial analysis.
        air_masks: Optional labeled air-bubble mask (0 = background).
        fat_masks: Optional labeled fat/particle mask (0 = background).
        manual_polygons: Optional list of manual contour dicts ({'id': int, 'points': (N, 2)}).
        image_shape: Spatial shape of the analysis image as (height, width).
        pixel_to_um_ratio: Spatial calibration in micrometers per pixel (um/px).
        d_ref_um: Optional reference globule diameter in um. When None/<=0 it is derived
            from the mean diameter of free matrix fat globules. Since v1.8.0 it only sets
            the thickness of the equatorial rim band used for ``Rim Coverage (%)`` — the
            contact angle no longer uses a global reference diameter.
        corona_margin_px: Bubble-rim capture band in pixels (already converted from the
            ``👑 Corona Rim Capture Distance (µm)`` slider). 0 disables the band and
            restores the strict centroid-only behaviour.
        contact_angle_mode: Deprecated / ignored. v1.8.0 locks theta to
            ``CONTACT_ANGLE_MODE_INDIVIDUAL`` (corona rim globules only, each with its own
            D_i); the argument is kept so older scripts and exports keep running, but it
            can never re-mix interior crater globules into the contact angle.
        excluded_theta_particle_ids: Object ids the researcher excluded from the theta
            statistics in the ``🔍 Single Bubble Crop Inspector`` (freeze-fracture
            artefacts — globules cleaved off-centre or partially occluded, whose visible
            cross-section is not their true diameter). Such globules stay ``adsorbed_fat``
            (interior areal coverage, packed density, adsorbed count) but their theta is
            dropped from the mean / median / SD and they are flagged in the
            ``excluded_from_theta`` column so the UI can hide their theta label.
        corona_min_circularity: Minimum ``circularity`` (4·π·A / P²) a globule must
            reach to stay a corona rim globule. Elongated / curved rim-wall shards can
            touch the interface for purely geometric reasons without being adsorbed
            globules, so any particle below this threshold is treated as non-corona
            (``is_corona_globule = False``) and falls back to the interior crater
            population. Since v1.8.4 this is only the FIRST of three gates: the globule
            must also be convex (``eff_solidity >= 0.78``) and short
            (``aspect_ratio <= 1.65``), where ``eff_*`` is the WORST of the
            measurement-table value and the value re-measured on the raw pixel mask (see
            ``_mask_circularity`` / ``_mask_shape_descriptors``). A shard that fails a
            gate and lies on the outer rim band is dropped from the interior population
            as well. Particles whose ``phase_class`` is already ``corona_fat`` (an explicit
            manual assignment) bypass all three gates. Defaults to 0.60.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, dict]:
            1) per-bubble table (one row per bubble that produced a non-empty mask) with
               the interior crater metrics (``Interior Adsorbed Globules``,
               ``Interior Adsorbed Area (µm²)``, ``Surface Coverage (%)``,
               ``Packing Density (glob/µm²)``), the corona rim metrics
               (``Corona Globules``, ``Corona Valid for θ``, ``Rim Coverage (%)``,
               ``Mean Contact Angle θ (°)``) and the combined ``Total Adsorbed Globules``,
            2) table of every adsorbed globule with its parent bubble, its corona/interior
               role, ``used_for_surface_coverage``, ``corona_chord_um``,
               ``globule_diam_um``, ``contact_angle_deg`` and the ``excluded_from_theta``
               flag (True for interior crater globules and for ids passed in
               ``excluded_theta_particle_ids``),
            3) summary dictionary of overall Pickering metrics (interior-only areal
               coverage / packing density, corona-only theta and rim statistics) with the
               two population counts, the used d_ref_um and the contact-angle mode.
    """
    per_bubble_columns = [
        "Bubble ID",
        "Bubble Diam (µm)",
        "Bubble Area (µm²)",
        # Interior crater globules → 2D areal crater metrics
        "Interior Adsorbed Globules",
        "Interior Adsorbed Area (µm²)",
        "Surface Coverage (%)",
        "Packing Density (glob/µm²)",
        # Corona rim globules → three-phase contact angle + rim coverage
        "Corona Globules",
        "Corona Valid for θ",
        "Excluded from θ",
        "Rim Coverage (%)",
        "Mean Contact Angle θ (°)",
        "Mean Corona Chord (µm)",
        "Mean Corona Globule Diam (µm)",
        # Combined context (never used as an areal or theta denominator)
        "Total Adsorbed Globules",
    ]
    ads_columns = [
        "id",
        "parent_bubble_id",
        "is_corona_globule",
        "used_for_surface_coverage",
        "diameter_um",
        "major_axis_um",
        "globule_diam_um",
        "corona_chord_um",
        "area_um2",
        "circularity",
        "contact_angle_deg",
        "excluded_from_theta",
        "protrusion_ratio",
        "protrusion_distance_um",
        "contact_angle_protrusion_deg",
    ]

    # v1.8.0 — the theta recipe is locked. ``contact_angle_mode`` is still accepted so an
    # older script/export can call this function unchanged, but the value is ignored: a
    # global-D_ref recipe would have to mix interior crater globules into the contact
    # angle, which is exactly what v1.8.0 removes.
    angle_mode = CONTACT_ANGLE_MODE_INDIVIDUAL

    excluded_theta_ids: set = set()
    for raw_excluded in excluded_theta_particle_ids or ():
        try:
            excluded_theta_ids.add(int(raw_excluded))
        except (TypeError, ValueError):
            continue

    shape = (
        (int(image_shape[0]), int(image_shape[1]))
        if image_shape is not None
        else (0, 0)
    )
    ratio = _safe_float(pixel_to_um_ratio, 1.0)
    if ratio <= 0:
        ratio = 1.0
    pixel_area_um2 = ratio ** 2
    d_ref = _finite_or_none(d_ref_um)
    if d_ref is not None and d_ref <= 0:
        d_ref = None

    summary = {
        "Selected Bubbles": 0,
        "Total Bubble Area (µm²)": 0.0,
        # --- Interior crater globules (areal crater metrics) -------------------
        "Interior Adsorbed Globules": 0,
        "Total Interior Adsorbed Area (µm²)": 0.0,
        "Overall Surface Coverage (%)": 0.0,
        "Mean Packing Density (glob/µm²)": 0.0,
        "Overall Packing Density (glob/µm²)": 0.0,
        # --- Corona rim globules (three-phase contact angle + rim coverage) ----
        "Corona Globules": 0,
        "Corona Globules (Valid for θ)": 0,
        "Excluded from θ Globules": 0,
        "Mean Rim Coverage (%)": 0.0,
        "Mean Contact Angle θ (°)": 0.0,
        "Median Contact Angle θ (°)": 0.0,
        "Contact Angle SD (°)": 0.0,
        "Contact Angle Mode": angle_mode,
        "Mean Corona Chord (µm)": 0.0,
        "Mean Corona Globule Diam (µm)": 0.0,
        # --- Combined context --------------------------------------------------
        "Total Adsorbed Globules": 0,
        "Corona Globule Fraction (%)": 0.0,
        "Mean Bubble Perimeter (µm)": 0.0,
        "d_ref_um": float(d_ref) if d_ref is not None else 0.0,
    }

    if shape[0] <= 0 or shape[1] <= 0:
        return (
            pd.DataFrame(columns=per_bubble_columns),
            pd.DataFrame(columns=ads_columns),
            summary,
        )
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "id" not in df.columns:
        return (
            pd.DataFrame(columns=per_bubble_columns),
            pd.DataFrame(columns=ads_columns),
            summary,
        )

    work = df.copy()
    if "phase_class" not in work.columns:
        work["phase_class"] = ""
    work["phase_class"] = work["phase_class"].astype(str).str.lower()
    for col in (
        "centroid_x",
        "centroid_y",
        "diameter_um",
        "area_um2",
        "major_axis_um",
        "circularity",
    ):
        if col not in work.columns:
            work[col] = np.nan
    work["id"] = pd.to_numeric(work["id"], errors="coerce")
    work = work[work["id"].notna()].copy()
    if work.empty:
        return (
            pd.DataFrame(columns=per_bubble_columns),
            pd.DataFrame(columns=ads_columns),
            summary,
        )
    work["id"] = work["id"].astype(int)

    if d_ref is None:
        fat_vals = pd.to_numeric(
            work.loc[work["phase_class"] == "fat_particles", "diameter_um"],
            errors="coerce",
        ).to_numpy(dtype=float)
        fat_vals = fat_vals[np.isfinite(fat_vals) & (fat_vals > 0)]
        if fat_vals.size == 0:
            adsorbed_vals = pd.to_numeric(
                work.loc[
                    work["phase_class"].isin(["adsorbed_fat", "corona_fat"]),
                    "diameter_um",
                ],
                errors="coerce",
            ).to_numpy(dtype=float)
            fat_vals = adsorbed_vals[np.isfinite(adsorbed_vals) & (adsorbed_vals > 0)]
        d_ref = float(fat_vals.mean()) if fat_vals.size > 0 else 1.0
    d_ref = max(float(d_ref), 1e-6)
    summary["d_ref_um"] = float(d_ref)

    # Pre-extract candidate adsorbed/matrix globules once (avoids repeated iterrows).
    # ``corona_fat`` is an explicit rim-wall adsorption class produced by the phase
    # classifier and is treated exactly like ``adsorbed_fat`` here.
    particle_df = work[
        work["phase_class"].isin(["adsorbed_fat", "corona_fat", "fat_particles"])
    ]
    particles = []
    for _, prow in particle_df.iterrows():
        px = _finite_or_none(prow.get("centroid_x"))
        py = _finite_or_none(prow.get("centroid_y"))
        if px is None or py is None:
            continue
        particles.append({
            "id": int(prow["id"]),
            "cx": float(px),
            "cy": float(py),
            "diameter_um": _safe_float(prow.get("diameter_um"), 0.0),
            "area_um2": _safe_float(prow.get("area_um2"), 0.0),
            "major_axis_um": _finite_or_none(prow.get("major_axis_um")),
            "circularity": _safe_float(prow.get("circularity"), 0.0),
            # Convexity of the segmented globule (area / convex hull area). Carried
            # through so the v1.8.4 rim-shard gate can combine it with the raw-mask
            # solidity instead of trusting the smoothed contour alone.
            "solidity": _safe_float(prow.get("solidity"), 1.0),
            # Elongation of the globule: the primary flag for a cleaved half-globule.
            # Read from the measurement table when available, with a mask-based
            # fallback computed in the per-bubble loop below.
            "aspect_ratio": _finite_or_none(prow.get("aspect_ratio")),
            "minor_axis_um": _finite_or_none(prow.get("minor_axis_um")),
            # Carried through so the corona gate can honour an explicit
            # ``corona_fat`` classification (see below).
            "phase_class": str(prow.get("phase_class") or ""),
        })

    per_bubble_rows: list[dict] = []
    ads_rows: list[dict] = []
    perimeters_um: list[float] = []
    processed_ids: set = set()

    # Per-label pixel areas of the segmented fat mask, computed once: the corona
    # overlap test needs "how much of THIS globule sits in the rim band", and a
    # dense LUT keeps that a gather instead of a per-particle mask walk.
    # ``find_objects`` supplies one bounding-box slice per label so the per-globule
    # contact geometry (chord, own-mask sliver) never allocates a full-image mask.
    fat_source = None
    fat_area_lut = None
    fat_slices = None
    if isinstance(fat_masks, np.ndarray) and fat_masks.ndim >= 2 and fat_masks.size:
        fat_2d = fat_masks.squeeze() if fat_masks.ndim == 3 else fat_masks
        if fat_2d.shape[:2] == shape:
            fat_int = (
                fat_2d
                if np.issubdtype(fat_2d.dtype, np.integer)
                else fat_2d.astype(np.int32)
            )
            max_label = int(fat_int.max())
            if max_label > 0:
                fat_source = fat_int
                fat_area_lut = np.bincount(fat_int.ravel(), minlength=max_label + 1)
                try:
                    fat_slices = find_objects(fat_int)
                except Exception:
                    fat_slices = None

    corona_px = max(0, int(corona_margin_px))

    for raw_id in selected_bubble_ids or []:
        try:
            b_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if b_id in processed_ids:
            continue
        processed_ids.add(b_id)

        # 1) Rasterize the single bubble mask (manual polygons or labeled masks)
        b_mask = _object_binary_mask(b_id, shape, manual_polygons, air_masks, fat_masks)
        bubble_area_px = float(np.count_nonzero(b_mask))
        if bubble_area_px <= 0:
            continue
        bubble_area_um2 = bubble_area_px * pixel_area_um2

        # 2) Perimeter and equivalent diameter in physical units
        bubble_perimeter_px, bubble_contour = _mask_contour_metrics(b_mask)
        bubble_perimeter_um = bubble_perimeter_px * ratio
        perimeters_um.append(bubble_perimeter_um)
        bubble_diam_um = math.sqrt(4.0 * bubble_area_um2 / math.pi)
        b_rows = work.loc[work["id"] == b_id]
        if not b_rows.empty:
            row_diam = _finite_or_none(b_rows.iloc[0].get("diameter_um"))
            if row_diam is not None and row_diam > 0:
                bubble_diam_um = float(row_diam)

        # Contour points in (x, y) order: the reference for every centre-to-interface
        # distance used by the individual corona contact-angle geometry.
        bubble_contour_xy = (
            np.asarray(bubble_contour, dtype=np.float32).reshape(-1, 2)
            if np.size(bubble_contour)
            else np.empty((0, 2), dtype=np.float32)
        )

        # Smoothed copy of the same closed interface, used to measure the corona
        # contact chord L_c,i. The raw segmentation contour is jagged exactly where rim
        # globules eat into the evacuated interface, and those pixel steps bias the
        # local tangent (hence the chord). Fourier regularisation keeps only 5
        # low-order harmonics (180 uniformly spaced vertices), so the interface line is
        # a smooth, natural curve instead of a stair-cased pixel path.
        bubble_contour_smooth_xy = bubble_contour_xy
        if bubble_contour_xy.shape[0] >= 3:
            try:
                smoothed = np.asarray(
                    _smooth_contour_fourier(
                        bubble_contour_xy, n_harmonics=5, num_points=180
                    ),
                    dtype=np.float32,
                ).reshape(-1, 2)
                if smoothed.shape[0] >= 3:
                    bubble_contour_smooth_xy = smoothed
            except Exception:
                # Never let contour regularisation break the metric: fall back to raw.
                bubble_contour_smooth_xy = bubble_contour_xy

        # 3) Globules whose centroid falls inside this bubble — or inside its dilated
        #    corona rim band. A Pickering corona globule straddles the interface, so
        #    the segmented bubble contour runs along its inner edge and the centroid
        #    can land a few pixels OUTSIDE the mask. Such globules are recovered from
        #    the dilated band + the 15 % pixel-overlap test below.
        ys_all, xs_all = np.nonzero(b_mask)
        bx0, bx1 = int(xs_all.min()), int(xs_all.max())
        by0, by1 = int(ys_all.min()), int(ys_all.max())

        b_mask_bool = b_mask > 0
        if corona_px > 0:
            corona_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * corona_px + 1, 2 * corona_px + 1)
            )
            corona_bool = cv2.dilate(b_mask_bool.astype(np.uint8), corona_kernel) > 0
        else:
            corona_bool = b_mask_bool

        # One bincount pass per bubble gives every globule's in-band pixel count, so
        # the 15 % overlap rule stays O(N) instead of O(particles x area).
        band_overlap_lut = None
        if corona_px > 0 and fat_source is not None and fat_area_lut is not None:
            band_mask = corona_bool & (fat_source > 0)
            band_overlap_lut = np.bincount(
                fat_source[band_mask], minlength=int(fat_area_lut.size)
            )
        band_max_label = int(fat_area_lut.size) - 1 if fat_area_lut is not None else 0

        inside: list[dict] = []
        # Capture reach (px) accepted for an EXPLICIT ``corona_fat`` assignment: the
        # researcher already decided that this particle sits on the rim, so it may lie
        # on the interface with a small segmentation gap instead of overlapping the
        # dilated band. Without this, manually added rim globules that do not touch the
        # segmented bubble contour were silently dropped from every interfacial metric
        # and from the inspection overlays.
        manual_reach_px = max(
            float(corona_px),
            float(_CONTACT_REACH_MAX_PX),
        )
        for particle in particles:
            if particle["id"] == b_id:
                continue
            ix = int(round(particle["cx"]))
            iy = int(round(particle["cy"]))
            particle_phase = str(particle.get("phase_class") or "").strip().lower()
            explicit_corona = particle_phase == "corona_fat"
            # Explicit corona rows may be captured from up to one own radius beyond the
            # rim (their mask can sit fully outside the segmented bubble).
            explicit_margin_px = 0.0
            if explicit_corona:
                explicit_axis = particle.get("major_axis_um")
                explicit_diam = particle.get("diameter_um")
                explicit_size_um = max(
                    float(explicit_axis) if _finite_or_none(explicit_axis) else 0.0,
                    float(explicit_diam) if _finite_or_none(explicit_diam) else 0.0,
                )
                explicit_margin_px = explicit_size_um / (2.0 * ratio) + manual_reach_px
            bbox_margin_px = max(float(corona_px), explicit_margin_px)
            if (
                ix < bx0 - bbox_margin_px
                or ix > bx1 + bbox_margin_px
                or iy < by0 - bbox_margin_px
                or iy > by1 + bbox_margin_px
            ):
                continue

            captured = False
            if 0 <= iy < shape[0] and 0 <= ix < shape[1] and corona_bool[iy, ix]:
                captured = True
            elif band_overlap_lut is not None:
                p_id = int(particle["id"])
                if 0 < p_id <= band_max_label:
                    p_area = int(fat_area_lut[p_id])
                    if p_area > 0:
                        captured = (
                            float(band_overlap_lut[p_id]) / float(p_area)
                        ) >= _CORONA_OVERLAP_MIN
            if not captured and explicit_corona:
                # Explicit ``corona_fat``: also accept the particle when its own mask
                # overlaps the rim band or when its centre lies within one own radius
                # (+ segmentation reach) of the bubble interface.
                if bubble_contour_xy.size and explicit_margin_px > 0.0:
                    centre_to_rim_px = float(
                        np.min(
                            np.hypot(
                                bubble_contour_xy[:, 0] - particle["cx"],
                                bubble_contour_xy[:, 1] - particle["cy"],
                            )
                        )
                    )
                    if np.isfinite(centre_to_rim_px) and (
                        centre_to_rim_px <= explicit_margin_px
                    ):
                        captured = True
                if not captured:
                    manual_local, manual_x0, manual_y0 = _globule_local_mask(
                        int(particle["id"]),
                        shape,
                        fat_source,
                        fat_slices,
                        manual_polygons,
                        fat_masks,
                        air_masks,
                    )
                    if manual_local is not None and manual_local.size:
                        band_crop = corona_bool[
                            manual_y0:manual_y0 + manual_local.shape[0],
                            manual_x0:manual_x0 + manual_local.shape[1],
                        ]
                        if band_crop.shape == manual_local.shape:
                            own_px = float(np.count_nonzero(manual_local))
                            if own_px > 0:
                                captured = (
                                    float(
                                        np.count_nonzero(
                                            (manual_local > 0) & band_crop
                                        )
                                    )
                                    / own_px
                                ) >= _CORONA_OVERLAP_MIN
            if captured:
                inside.append(particle)

        # 1-px inner boundary of the bubble mask: the interface on which the
        # individual corona chords are measured. Interface strips of increasing
        # half-width are built lazily and reused by every globule of this bubble.
        b_binary = b_mask_bool.astype(np.uint8)
        boundary = (
            b_binary
            & (1 - cv2.erode(b_binary, np.ones((3, 3), np.uint8)))
        ).astype(bool)
        if not np.any(boundary):
            boundary = b_binary.astype(bool)
        strip_cache: dict[int, np.ndarray] = {}

        def _strip_for(half_width: int) -> np.ndarray:
            width = int(np.clip(half_width, 1, _CONTACT_STRIP_MAX_PX))
            if width not in strip_cache:
                strip_cache[width] = _interface_strip(boundary, width)
            return strip_cache[width]

        # Segmentation gap still accepted as interfacial contact (px).
        contact_reach_px = max(1, min(corona_px, _CONTACT_REACH_MAX_PX))

        # 4) Globule-level geometry, collected per population because the two roles feed
        #    two different surfaces of the freeze-fractured bubble:
        #      interior globules → areal Surface Coverage / Packing Density,
        #      corona rim globules → three-phase contact angle + Rim Coverage.
        angles: list[float] = []
        interior_auto_ids: list[int] = []
        interior_manual_ids: list[int] = []
        corona_auto_ids: list[int] = []
        corona_manual_ids: list[int] = []
        interior_row_area_um2 = 0.0
        corona_count = 0
        corona_valid_for_theta = 0
        excluded_from_theta_count = 0
        # Non-globule rim-wall shards rejected by the v1.8.4 compactness gates. They are
        # neither corona nor interior globules, so they are excluded from every count.
        rejected_rim_shard_count = 0
        corona_chords_um: list[float] = []
        corona_diams_um: list[float] = []
        for particle in inside:
            p_id = int(particle["id"])
            # An explicit ``corona_fat`` phase assignment is the researcher's decision and
            # is authoritative everywhere below (capture, role, gates, θ).
            _phase_key = str(particle.get("phase_class") or "").strip().lower()
            _manual_corona = _phase_key == "corona_fat"

            # --- Individual (own-mask) globule geometry ------------------------
            # A corona globule is cut by the interface, so its own major axis IS its
            # true diameter D_i (no dependence on a global reference globule).
            major_axis_um = particle["major_axis_um"]
            major_axis_val = float(major_axis_um) if major_axis_um is not None else 0.0
            diameter_val = float(particle["diameter_um"])
            globule_diam_um = max(major_axis_val, diameter_val)
            radius_px = globule_diam_um / (2.0 * ratio) if globule_diam_um > 0 else 0.0

            if bubble_contour_xy.size:
                centre_to_rim_px = float(
                    np.min(
                        np.hypot(
                            bubble_contour_xy[:, 0] - particle["cx"],
                            bubble_contour_xy[:, 1] - particle["cy"],
                        )
                    )
                )
            else:
                centre_to_rim_px = float("nan")

            gap_px = (
                max(centre_to_rim_px - radius_px, 0.0)
                if np.isfinite(centre_to_rim_px)
                else 0.0
            )
            local_mask, local_x0, local_y0 = _globule_local_mask(
                p_id, shape, fat_source, fat_slices,
                manual_polygons, fat_masks, air_masks,
            )
            # --- v1.8.5: complete a clipped (crescent) globule into its full disc -----
            # A rim globule is frequently segmented only as its bright protruding cap
            # while the micrograph clearly shows a full circle. That cap is a circular
            # segment, so its visible arc is fitted and the whole disc is rebuilt: the
            # particle is then measured and painted as ONE globule instead of a
            # half-moon. The completion is a strict superset of the mask and only fires
            # when the arc evidence is unambiguous (see complete_circular_globule_mask),
            # so intact globules and rim-wall shards are returned untouched.
            completed_mask = None
            if local_mask is not None:
                cap_area_px = int(np.count_nonzero(local_mask))
                try:
                    completed = complete_circular_globule_mask(
                        local_mask, local_x0, local_y0, shape
                    )
                except Exception:
                    completed = None
                if completed is not None:
                    completed_mask, local_x0, local_y0, completed_radius_px = completed
                    local_mask = completed_mask
                    completed_diam_um = 2.0 * float(completed_radius_px) * ratio
                    if completed_diam_um > globule_diam_um:
                        globule_diam_um = completed_diam_um
                        radius_px = float(completed_radius_px)
                    logger.debug(
                        "Bubble #%s: globule #%s completed from a %d px cap to a "
                        "%.1f px radius disc (D=%.2f um)",
                        b_id,
                        p_id,
                        cap_area_px,
                        float(completed_radius_px),
                        float(globule_diam_um),
                    )
            # Elongation of THIS globule, used to recognise cleaved half-globules.
            # Priority: measurement table -> fitted major/minor axes -> own mask shape.
            aspect_ratio_val = particle.get("aspect_ratio")
            if (
                aspect_ratio_val is None
                or not np.isfinite(aspect_ratio_val)
                or aspect_ratio_val <= 0
            ):
                minor_axis_val = particle.get("minor_axis_um")
                if (
                    minor_axis_val is not None
                    and np.isfinite(minor_axis_val)
                    and minor_axis_val > 0
                    and major_axis_val > 0
                ):
                    aspect_ratio_val = float(major_axis_val / minor_axis_val)
            if (
                aspect_ratio_val is None
                or not np.isfinite(aspect_ratio_val)
                or aspect_ratio_val <= 0
            ) and local_mask is not None:
                try:
                    _, aspect_ratio_val = _mask_shape_descriptors(local_mask)
                except Exception:
                    aspect_ratio_val = None
            if (
                aspect_ratio_val is None
                or not np.isfinite(aspect_ratio_val)
                or aspect_ratio_val <= 0
            ):
                # Unknown elongation must never silently exclude a globule.
                aspect_ratio_val = 1.0
            else:
                aspect_ratio_val = float(max(aspect_ratio_val, 1.0))
            if completed_mask is not None:
                # The completed disc, not the visible crescent, is the particle: its
                # roundness decides whether the globule is a cleaved half-globule.
                try:
                    _, aspect_ratio_val = _mask_shape_descriptors(completed_mask)
                    aspect_ratio_val = float(max(aspect_ratio_val, 1.0))
                except Exception:
                    aspect_ratio_val = 1.0
            strip_fraction = 0.0
            if local_mask is not None:
                strip_half = int(
                    np.clip(np.ceil(gap_px) + 1.0, 1, _CONTACT_STRIP_MAX_PX)
                )
                strip_full = _strip_for(strip_half)
                strip_crop = strip_full[
                    local_y0:local_y0 + local_mask.shape[0],
                    local_x0:local_x0 + local_mask.shape[1],
                ]
                own_px = float(np.count_nonzero(local_mask))
                strip_fraction = (
                    float(np.count_nonzero((local_mask > 0) & strip_crop)) / own_px
                    if own_px > 0
                    else 0.0
                )
            chord_px = _chord_at_interface(
                local_mask,
                local_x0,
                local_y0,
                bubble_contour_smooth_xy,
                (particle["cx"], particle["cy"]),
            )

            if chord_px <= 0.0 and np.isfinite(centre_to_rim_px):
                # The mask stops short of the interface strip (segmentation gap), so
                # use the exact circle/plane cross-section of this very globule.
                chord_px = 2.0 * math.sqrt(
                    max(radius_px ** 2 - centre_to_rim_px ** 2, 0.0)
                )
            chord_um = (
                float(min(chord_px * ratio, globule_diam_um))
                if globule_diam_um > 0
                else 0.0
            )

            # Corona rim globule: straddles / touches / overlaps the perimeter, i.e.
            # its centre lies within one own radius of the interface (plus the
            # segmentation tolerance) or >= 15 % of its own area sits in the strip.
            is_corona = bool(
                _manual_corona
                or strip_fraction >= _CORONA_OVERLAP_MIN
                or (
                    np.isfinite(centre_to_rim_px)
                    and centre_to_rim_px <= radius_px + contact_reach_px
                )
            )
            manual_corona_without_chord = False
            if is_corona:
                # A candidate without a measurable interfacial cross-section has no
                # three-phase contact angle: theta_i = arcsin(L_c,i / D_i) collapses to
                # 0 deg (or NaN) when the particle does not actually intersect the
                # interface. Such a globule is NOT a corona globule — demote it to an
                # interior crater globule (contact_angle_deg = NaN) so a non-intersecting
                # particle can never inject a spurious 0 deg spike into the contact
                # angle histogram or the mean θ.
                #
                # An explicit ``corona_fat`` assignment is the only exception: the
                # researcher placed this particle on the rim, so it stays in the corona
                # population (Rim Coverage, counts, θ overlay) with a NaN θ instead of
                # being silently demoted to an interior crater globule.
                candidate_theta_deg = _contact_angle_from_chord(chord_um, globule_diam_um)
                if (
                    not np.isfinite(candidate_theta_deg)
                    or chord_um <= 0.0
                    or candidate_theta_deg <= 0.0
                ):
                    if _manual_corona:
                        manual_corona_without_chord = True
                    else:
                        is_corona = False
            # --- Compactness gates (v1.8.4): reject rim-wall shards ----------------
            # A genuine corona globule is a compact, roundish, CONVEX fat globule sitting
            # on the fractured equatorial rim. Curved / elongated rim-wall strips
            # (freeze-fracture debris, wall fragments) can satisfy the geometric
            # interface test above — and even a Fourier-smoothed circularity, because
            # smoothing rounds a thin curved strip — so both descriptors are re-measured
            # on the raw pixel mask and the WORST of the two values is kept. An explicit
            # ``corona_fat`` phase assignment by the researcher always wins.
            _particle_circ = float(particle["circularity"])
            _particle_solidity = _safe_float(particle.get("solidity"), 1.0)
            _raw_mask_circ = float("nan")
            _raw_solidity = float("nan")
            if local_mask is not None:
                try:
                    _raw_mask_circ = _mask_circularity(local_mask)
                    _raw_solidity = float(_mask_shape_descriptors(local_mask)[0])
                except Exception:
                    _raw_mask_circ = float("nan")
                    _raw_solidity = float("nan")
            # A completed (rebuilt) disc is measured on the completed mask only: the
            # crescent's smoothed table descriptors describe half a particle and must
            # never re-introduce the rejection the completion just removed.
            eff_circ = (
                _raw_mask_circ
                if completed_mask is not None and np.isfinite(_raw_mask_circ)
                else (
                    min(_particle_circ, _raw_mask_circ)
                    if np.isfinite(_raw_mask_circ)
                    else _particle_circ
                )
            )
            eff_solidity = (
                _raw_solidity
                if completed_mask is not None and np.isfinite(_raw_solidity)
                else (
                    min(_particle_solidity, _raw_solidity)
                    if np.isfinite(_raw_solidity)
                    else _particle_solidity
                )
            )
            if is_corona and not _manual_corona:
                # ALL THREE gates must hold: compact (circularity), convex (solidity) and
                # short (aspect ratio). A curved crescent rim strip passes none of the
                # last two, and an elongated rim-wall segment fails the third, so neither
                # can ever inject a spurious three-phase contact angle.
                is_corona = bool(
                    np.isfinite(eff_circ)
                    and eff_circ >= float(corona_min_circularity)
                    and np.isfinite(eff_solidity)
                    and eff_solidity >= _CORONA_MIN_SOLIDITY
                    and aspect_ratio_val <= _CORONA_MAX_ASPECT_RATIO
                )
            # An elongated shard that lies ON the outer rim band instead of inside the
            # eroded crater core is a rim-edge artefact, not an adsorbed globule: it is
            # dropped from the interior crater population as well (coverage, packing
            # density, counts, inspection overlays) so it can pollute neither mode.
            _rim_band_px = max(float(_SHARD_RIM_BAND_MIN_PX), float(corona_px))
            _on_outer_rim_band = bool(
                strip_fraction >= _SHARD_STRIP_FRACTION_MIN
                or (
                    np.isfinite(centre_to_rim_px)
                    and centre_to_rim_px <= _rim_band_px
                )
            )
            is_rim_shard = bool(
                not is_corona
                and not _manual_corona
                and (
                    eff_solidity < _SHARD_MAX_SOLIDITY
                    or aspect_ratio_val > _SHARD_MAX_ASPECT_RATIO
                )
                and _on_outer_rim_band
            )
            if is_rim_shard:
                rejected_rim_shard_count += 1
                logger.debug(
                    "Bubble #%s: rim shard #%s rejected (eff_circ=%.3f, "
                    "eff_solidity=%.3f, aspect_ratio=%.2f, strip_fraction=%.2f)",
                    b_id,
                    p_id,
                    eff_circ,
                    eff_solidity,
                    aspect_ratio_val,
                    strip_fraction,
                )
                continue
            if is_corona:
                corona_count += 1
                corona_chords_um.append(chord_um)
                corona_diams_um.append(globule_diam_um)
                (corona_manual_ids if p_id >= 10000 else corona_auto_ids).append(p_id)
            else:
                (interior_manual_ids if p_id >= 10000 else interior_auto_ids).append(p_id)
                interior_row_area_um2 += float(particle["area_um2"])

            protrusion_angle, _ = _contact_angle_from_protrusion(
                centre_to_rim_px, radius_px
            )

            if is_corona:
                # Corona rim globule: its own cross-section at the interface gives
                # theta_i = arcsin(L_c,i / D_i) with D_i its own measured diameter.
                theta_deg = _contact_angle_from_chord(chord_um, globule_diam_um)
                if manual_corona_without_chord:
                    # Explicit ``corona_fat`` with no measurable interface cross-section:
                    # it stays a corona globule (counts, Rim Coverage, θ-mode overlay)
                    # but contributes no angle to the θ statistics.
                    theta_deg = float("nan")
                protrusion_ratio = (
                    float(min(chord_um / globule_diam_um, 1.0))
                    if globule_diam_um > 0
                    else float("nan")
                )
                reported_chord_um = chord_um
                protrusion_angle_out = protrusion_angle
                # Cleaved / incomplete half-globule: a freeze-fractured globule that was
                # cleaved off-centre keeps only an elongated cross-section, so neither
                # its D_i nor its chord is the true equatorial geometry. Such a globule
                # stays a corona globule (rim coverage, counts) but its theta is dropped
                # from the mean / median / SD instead of biasing them. Since v1.8.4 an
                # auto-detected globule above this ratio never reaches this point (it is
                # rejected outright by the compactness gate), and since v1.8.5 a clipped
                # cap is completed into its full disc, so ``aspect_ratio_val`` already
                # describes the whole particle.
                excluded_from_theta = bool(
                    p_id in excluded_theta_ids
                    or manual_corona_without_chord
                    or aspect_ratio_val > _CORONA_MAX_ASPECT_RATIO
                )
            else:
                # Interior crater globule: only a 2D cap projection is visible, so
                # neither a true diameter nor a contact angle exists. It still counts
                # for the areal Surface Coverage / Packing Density of the crater floor.
                theta_deg = float("nan")
                protrusion_ratio = float("nan")
                reported_chord_um = float("nan")
                protrusion_angle_out = float("nan")
                # Interior globules are never valid for theta by construction.
                excluded_from_theta = True

            if np.isfinite(theta_deg) and not excluded_from_theta:
                angles.append(float(theta_deg))
                corona_valid_for_theta += 1
            elif np.isfinite(theta_deg) and excluded_from_theta:
                # A real angle that the researcher removed from the statistics.
                excluded_from_theta_count += 1
            ads_rows.append({
                "id": p_id,
                "parent_bubble_id": b_id,
                "is_corona_globule": is_corona,
                # Explicit role split: only interior crater globules are inside the
                # areal Surface Coverage / Packing Density numerators.
                "used_for_surface_coverage": not is_corona,
                "diameter_um": diameter_val,
                "major_axis_um": major_axis_val if major_axis_val > 0 else float("nan"),
                "globule_diam_um": globule_diam_um,
                "corona_chord_um": reported_chord_um,
                "area_um2": float(particle["area_um2"]),
                "circularity": float(particle["circularity"]),
                "contact_angle_deg": float(theta_deg),
                "excluded_from_theta": bool(excluded_from_theta),
                "protrusion_ratio": float(protrusion_ratio),
                "protrusion_distance_um": (
                    float(centre_to_rim_px * ratio)
                    if np.isfinite(centre_to_rim_px)
                    else float("nan")
                ),
                "contact_angle_protrusion_deg": float(protrusion_angle_out),
            })

        # 5) Separate union masks, each clipped by the bubble interior mask Ω_b
        #    (``b_mask``). A corona globule straddles the fractured rim, so clipping its
        #    mask to Ω_b can never turn it into crater area — and it is excluded from the
        #    interior union altogether.
        crop_y0, crop_y1 = by0, by1 + 1
        crop_x0, crop_x1 = bx0, bx1 + 1
        bubble_crop = b_mask[crop_y0:crop_y1, crop_x0:crop_x1] > 0

        def _accumulate_union(
            target: np.ndarray,
            auto_id_list: list[int],
            manual_id_list: list[int],
        ) -> None:
            """Rasterize one globule population into ``target``, clipped by Ω_b."""
            if auto_id_list:
                # Vectorized label union restricted to the bubble bbox.
                for source in (fat_masks, air_masks):
                    if not isinstance(source, np.ndarray) or source.ndim < 2:
                        continue
                    src = source.squeeze() if source.ndim == 3 else source
                    if src.shape[:2] != shape:
                        continue
                    region = src[crop_y0:crop_y1, crop_x0:crop_x1]
                    union_crop = np.isin(region, auto_id_list) & bubble_crop
                    target[crop_y0:crop_y1, crop_x0:crop_x1] |= union_crop.astype(
                        np.uint8
                    )
            for p_id in manual_id_list:
                # Manual globules: rasterize their contour directly.
                p_mask = _object_binary_mask(
                    p_id, shape, manual_polygons, fat_masks, air_masks
                )
                if np.any(p_mask):
                    target |= (p_mask & b_mask)

        interior_union_mask = np.zeros(shape, dtype=np.uint8)
        corona_union_mask = np.zeros(shape, dtype=np.uint8)
        _accumulate_union(
            interior_union_mask, interior_auto_ids, interior_manual_ids
        )
        _accumulate_union(corona_union_mask, corona_auto_ids, corona_manual_ids)

        # 6) Interior crater metrics — INTERIOR globules only. Corona rim globules sit on
        #    the equatorial perimeter cross-section, so they are never part of the crater
        #    areal coverage or the areal packing density.
        interior_count = len(inside) - corona_count - rejected_rim_shard_count
        interior_px = float(np.count_nonzero(interior_union_mask))
        interior_area_um2 = (
            interior_px * pixel_area_um2 if interior_px > 0 else interior_row_area_um2
        )
        surface_coverage_pct = min(
            100.0,
            (interior_area_um2 / max(bubble_area_um2, 1e-6)) * 100.0,
        )
        packing_density = interior_count / max(bubble_area_um2, 1e-6)

        # Perimeter ring of thickness max(3, d_ref) px measured inwards from the edge.
        # Rim Coverage (%) is measured on the CORONA union only: the equatorial rim band is
        # exactly the fractured cross-section those globules sit on.
        rim_thickness_px = max(3, int(round(d_ref / max(ratio, 1e-6))))
        rim_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * rim_thickness_px + 1, 2 * rim_thickness_px + 1),
        )
        eroded = cv2.erode(b_mask, rim_kernel)
        rim_mask = (b_mask > 0) & (eroded == 0)
        if not np.any(rim_mask):
            rim_mask = b_mask > 0
        rim_px = float(np.count_nonzero(rim_mask))
        rim_coverage_pct = min(
            100.0,
            float(np.count_nonzero(rim_mask & (corona_union_mask > 0)))
            / max(rim_px, 1e-6)
            * 100.0,
        )

        mean_theta = float(np.mean(angles)) if angles else float("nan")
        mean_corona_chord = (
            float(np.mean(corona_chords_um)) if corona_chords_um else float("nan")
        )
        mean_corona_diam = (
            float(np.mean(corona_diams_um)) if corona_diams_um else float("nan")
        )

        per_bubble_rows.append({
            "Bubble ID": b_id,
            "Bubble Diam (µm)": bubble_diam_um,
            "Bubble Area (µm²)": bubble_area_um2,
            # Interior crater globules → 2D areal crater metrics
            "Interior Adsorbed Globules": interior_count,
            "Interior Adsorbed Area (µm²)": interior_area_um2,
            "Surface Coverage (%)": surface_coverage_pct,
            "Packing Density (glob/µm²)": packing_density,
            # Corona rim globules → three-phase contact angle + rim coverage
            "Corona Globules": corona_count,
            "Corona Valid for θ": corona_valid_for_theta,
            "Excluded from θ": excluded_from_theta_count,
            "Rim Coverage (%)": rim_coverage_pct,
            "Mean Contact Angle θ (°)": mean_theta,
            "Mean Corona Chord (µm)": mean_corona_chord,
            "Mean Corona Globule Diam (µm)": mean_corona_diam,
            # Combined context only (rejected rim shards are globules of neither role)
            "Total Adsorbed Globules": len(inside) - rejected_rim_shard_count,
        })

    per_bubble_df = pd.DataFrame(per_bubble_rows, columns=per_bubble_columns)
    ads_particles_df = pd.DataFrame(ads_rows, columns=ads_columns)

    total_bubble_area = float(per_bubble_df["Bubble Area (µm²)"].sum())
    total_interior_area = float(per_bubble_df["Interior Adsorbed Area (µm²)"].sum())
    total_interior_count = int(per_bubble_df["Interior Adsorbed Globules"].sum())
    total_ads_count = int(per_bubble_df["Total Adsorbed Globules"].sum())

    # Contact-angle statistics. Only corona rim globules can carry a finite theta, and
    # globules the researcher excluded in the crop inspector are flagged in
    # excluded_from_theta, so both interior globules (NaN) and exclusions stay out of
    # every theta statistic.
    theta_all = pd.to_numeric(
        ads_particles_df.get("contact_angle_deg", pd.Series(dtype=float)),
        errors="coerce",
    ).to_numpy(dtype=float)
    excluded_flags = (
        ads_particles_df.get("excluded_from_theta", pd.Series(dtype=bool))
        .fillna(False)
        .astype(bool)
        .to_numpy()
        if not ads_particles_df.empty
        else np.zeros(0, dtype=bool)
    )
    theta_values = theta_all[np.isfinite(theta_all) & ~excluded_flags]
    excluded_theta_total = int(
        np.count_nonzero(np.isfinite(theta_all) & excluded_flags)
    )
    corona_flags = (
        ads_particles_df.get("is_corona_globule", pd.Series(dtype=bool))
        .fillna(False)
        .astype(bool)
        .to_numpy()
        if not ads_particles_df.empty
        else np.zeros(0, dtype=bool)
    )
    corona_count_total = int(np.count_nonzero(corona_flags))
    corona_chord_values = np.zeros(0, dtype=float)
    corona_diam_values = np.zeros(0, dtype=float)
    if corona_count_total:
        corona_chord_values = pd.to_numeric(
            ads_particles_df.loc[corona_flags, "corona_chord_um"], errors="coerce"
        ).to_numpy(dtype=float)
        corona_chord_values = corona_chord_values[np.isfinite(corona_chord_values)]
        corona_diam_values = pd.to_numeric(
            ads_particles_df.loc[corona_flags, "globule_diam_um"], errors="coerce"
        ).to_numpy(dtype=float)
        corona_diam_values = corona_diam_values[np.isfinite(corona_diam_values)]

    summary.update({
        "Selected Bubbles": int(len(per_bubble_df)),
        "Total Bubble Area (µm²)": round(total_bubble_area, 3),
        # --- Interior crater globules (areal crater metrics) -------------------
        "Interior Adsorbed Globules": int(total_interior_count),
        "Total Interior Adsorbed Area (µm²)": round(total_interior_area, 3),
        "Overall Surface Coverage (%)": round(
            min(100.0, total_interior_area / max(total_bubble_area, 1e-6) * 100.0), 3
        ),
        "Mean Packing Density (glob/µm²)": round(
            float(per_bubble_df["Packing Density (glob/µm²)"].mean())
            if not per_bubble_df.empty
            else 0.0,
            4,
        ),
        "Overall Packing Density (glob/µm²)": round(
            total_interior_count / max(total_bubble_area, 1e-6), 4
        ),
        # --- Corona rim globules (three-phase contact angle + rim coverage) ----
        "Corona Globules": corona_count_total,
        "Corona Globules (Valid for θ)": int(theta_values.size),
        "Excluded from θ Globules": excluded_theta_total,
        "Mean Rim Coverage (%)": round(
            float(per_bubble_df["Rim Coverage (%)"].mean())
            if not per_bubble_df.empty
            else 0.0,
            3,
        ),
        "Mean Contact Angle θ (°)": (
            round(float(theta_values.mean()), 3) if theta_values.size else 0.0
        ),
        "Median Contact Angle θ (°)": (
            round(float(np.median(theta_values)), 3) if theta_values.size else 0.0
        ),
        "Contact Angle SD (°)": (
            round(float(np.std(theta_values, ddof=1)), 3)
            if theta_values.size > 1
            else 0.0
        ),
        "Contact Angle Mode": angle_mode,
        "Mean Corona Chord (µm)": (
            round(float(corona_chord_values.mean()), 4)
            if corona_chord_values.size
            else 0.0
        ),
        "Mean Corona Globule Diam (µm)": (
            round(float(corona_diam_values.mean()), 4)
            if corona_diam_values.size
            else 0.0
        ),
        # --- Combined context --------------------------------------------------
        "Total Adsorbed Globules": total_ads_count,
        "Corona Globule Fraction (%)": (
            round(100.0 * corona_count_total / max(total_ads_count, 1), 2)
            if total_ads_count
            else 0.0
        ),
        "Mean Bubble Perimeter (µm)": round(
            float(np.mean(perimeters_um)) if perimeters_um else 0.0, 3
        ),
        "d_ref_um": round(float(d_ref), 4),
    })

# Publication-grade aggregation classes used by the ``📊 Cluster Size (N_agg)
# Distribution`` chart.  Boundaries are inclusive; ``None`` = open-ended upper bound.
CLUSTER_SIZE_CLASSES: Tuple[Tuple[str, int, Optional[int]], ...] = (
    ("Monomers (N = 1, Free)", 1, 1),
    ("Dimers (N = 2)", 2, 2),
    ("Trimers (N = 3)", 3, 3),
    ("Small Clusters (N = 4–9)", 4, 9),
    ("Large Flocs (N ≥ 10)", 10, None),
)

CLUSTER_SIZE_EXTENDED_BASE: Tuple[Tuple[str, int, Optional[int]], ...] = (
    ("Monomers (N = 1)", 1, 1),
    ("Dimers (N = 2)", 2, 2),
    ("Trimers (N = 3)", 3, 3),
    ("Small (N = 4–9)", 4, 9),
)

CLUSTER_SIZE_EXTENDED_FLOCS: Tuple[Tuple[str, int, Optional[int]], ...] = (
    ("10–19", 10, 19),
    ("20–49", 20, 49),
    ("50–99", 50, 99),
    ("100–199", 100, 199),
    ("200–499", 200, 499),
    ("≥ 500", 500, None),
)

CLUSTER_SIZE_COLUMNS: Tuple[str, ...] = (
    "Cluster Class",
    "Cluster Count",
    "Total Particles in Class",
    "Share of Particles (%)",
)


def build_cluster_size_distribution(
    component_sizes: Sequence[int],
    binning_mode: str = "extended",
    custom_step: int = 10,
    max_cutoff: Optional[int] = None,
) -> pd.DataFrame:
    """
    Group connected-component sizes ``N_agg`` into aggregation size classes.

    Supports three binning modes:
      * ``"compact"``: legacy 5 classes (1, 2, 3, 4–9, ≥ 10).
      * ``"extended"``: detailed multi-scale breakdown for ``N >= 10``
        (``10–19``, ``20–49``, ``50–99``, ``100–199``, ``200–499``, ``≥ 500``),
        dynamically capped at the highest populated interval so no trailing
        empty bars are generated.
      * ``"custom_step"``: keeps ``1``, ``2``, ``3``, ``4–9`` and generates
        uniform intervals of width ``custom_step`` starting at ``10`` up to
        ``max_cutoff`` (with an overflow ``≥ max_cutoff`` bin when
        ``max_cutoff < max(N_agg)``) or up to ``max(N_agg)`` when auto-fitted.

    Args:
        component_sizes: Sequence of aggregation numbers ``N_agg >= 1`` for every
            connected component (monomers ``N = 1`` included).
        binning_mode: One of ``"compact"``, ``"extended"``, or ``"custom_step"``.
        custom_step: Uniform bin width ``ΔN >= 1`` for ``N >= 10`` in
            ``"custom_step"`` mode.
        max_cutoff: Optional upper cutoff ``N_max`` for ``"custom_step"`` mode;
            ``None`` or ``<= 0`` auto-fits up to ``max(component_sizes)``.

    Returns:
        pd.DataFrame: Columns ``Cluster Class``, ``Cluster Count``,
        ``Total Particles in Class``, and ``Share of Particles (%)``.
    """
    mode = str(binning_mode or "extended").strip().lower()
    if mode not in {"compact", "extended", "custom_step"}:
        raise ValueError(
            f"Unsupported binning_mode={binning_mode!r}; expected 'compact', "
            "'extended', or 'custom_step'."
        )

    sizes: list[int] = []
    for raw_size in component_sizes:
        try:
            numeric_val = float(raw_size)
            if not math.isfinite(numeric_val):
                continue
            int_val = int(numeric_val)
        except (TypeError, ValueError, OverflowError):
            continue
        if int_val >= 1:
            sizes.append(int_val)

    total_particles = int(sum(sizes))
    max_n = max(sizes) if sizes else 0

    if mode == "compact":
        bins: list[Tuple[str, int, Optional[int]]] = list(CLUSTER_SIZE_CLASSES)
    elif mode == "extended":
        bins = list(CLUSTER_SIZE_EXTENDED_BASE)
        if max_n >= 10:
            last_idx = 0
            for idx, (_lbl, lower, _upper) in enumerate(CLUSTER_SIZE_EXTENDED_FLOCS):
                if lower <= max_n:
                    last_idx = idx
            bins.extend(CLUSTER_SIZE_EXTENDED_FLOCS[: last_idx + 1])
    else:
        try:
            step = int(custom_step)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid custom_step={custom_step!r}.") from exc
        if step < 1:
            raise ValueError(f"custom_step must be >= 1, got {step}.")

        cutoff: Optional[int] = None
        if max_cutoff is not None:
            try:
                parsed_cutoff = int(max_cutoff)
                if parsed_cutoff > 0:
                    cutoff = parsed_cutoff
            except (TypeError, ValueError, OverflowError):
                cutoff = None

        bins = list(CLUSTER_SIZE_EXTENDED_BASE)
        if max_n >= 10:
            if cutoff is not None and cutoff < max_n:
                eff_cutoff = max(cutoff, 10)
                lo = 10
                while lo < eff_cutoff:
                    hi = min(lo + step - 1, eff_cutoff - 1)
                    label = f"{lo}" if lo == hi else f"{lo}–{hi}"
                    bins.append((label, lo, hi))
                    lo += step
                bins.append((f"≥ {eff_cutoff}", eff_cutoff, None))
            else:
                lo = 10
                while lo <= max_n:
                    hi = lo + step - 1
                    label = f"{lo}" if lo == hi else f"{lo}–{hi}"
                    bins.append((label, lo, hi))
                    lo += step

    records = []
    for class_label, lower, upper in bins:
        if upper is None:
            members = [size for size in sizes if size >= lower]
        else:
            members = [size for size in sizes if lower <= size <= upper]
        particles_in_class = int(sum(members))
        records.append({
            "Cluster Class": class_label,
            "Cluster Count": int(len(members)),
            "Total Particles in Class": particles_in_class,
            "Share of Particles (%)": (
                round(100.0 * particles_in_class / total_particles, 3)
                if total_particles > 0
                else 0.0
            ),
        })
    return pd.DataFrame(records, columns=list(CLUSTER_SIZE_COLUMNS))


def _build_cluster_size_distribution(
    cluster_sizes: Iterable[int],
    columns: Iterable[str],
) -> pd.DataFrame:
    """Compatibility wrapper forwarding legacy callers to ``build_cluster_size_distribution``."""
    df_dist = build_cluster_size_distribution(
        list(cluster_sizes), binning_mode="compact"
    )
    return df_dist[list(columns)]


def compute_matrix_coalescence_metrics(
    df: pd.DataFrame,
    fat_masks: np.ndarray,
    roi_box_px: Optional[Tuple[int, int, int, int]] = None,
    pixel_to_um_ratio: float = 1.0,
    contact_dilation_px: int = 3,
    bubble_mask: Optional[np.ndarray] = None,
    binning_mode: str = "compact",
    custom_step: int = 10,
    max_cutoff: Optional[int] = None,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, list[Tuple[int, int]], dict, pd.DataFrame
]:
    """
    Quantify aggregation / partial coalescence through a contact network (RAG).

    Only objects of the dispersed particle population are considered:
    ``phase_class == 'fat_particles'`` (free matrix fat outside the bubbles in SEM /
    Light) or ``phase_class == 'silica'`` (the single phase of a Confocal
    Fluorescence silica dispersion). Two particles are linked when their masks are separated by
    at most ``contact_dilation_px`` pixels (physical neck / contact) or when their centroid
    distance satisfies ``d <= 0.55 * (d_i + d_j) + contact_dilation_px * pixel_to_um_ratio``.
    Connected components of this graph are the coalescence clusters; the per-globule degree
    is the coordination number Z. When the DataFrame has no 'phase_class' column, every row
    is treated as a matrix globule.

    Args:
        df: Classified metrics DataFrame (extract_metrics + 'phase_class').
        fat_masks: Labeled fat/particle mask (0 = background) used for contact detection.
        roi_box_px: Optional region of interest (x1, y1, x2, y2) in pixels; only globules
            whose centroid falls inside the box are analysed.
        pixel_to_um_ratio: Spatial calibration in micrometers per pixel (um/px).
        contact_dilation_px: Maximum mask gap (pixels) still counted as physical contact.
        bubble_mask: Optional binary/labeled air-bubble mask. Any globule whose centroid
            falls inside a bubble is adsorbed fat and is excluded from the matrix network,
            regardless of its (possibly stale) phase_class.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, list[Tuple[int, int]], dict, pd.DataFrame]:
            1) per-globule table with Z, cluster id, cluster size and topological role,
            2) cluster table for agglomerates with N_agg >= 2 (sorted by N_agg
               descending) carrying the particle-id list, the cluster equivalent
               diameter, the radius of gyration R_g and the cluster aspect ratio,
            3) list of contact edges (id_1, id_2) for drawing coalescence bridges,
            4) summary dictionary of matrix coalescence metrics - including the
               number-average <N_agg>_n, the weight-average <N_agg>_w and the
               estimated 2D fractal dimension D_f of the aggregation process,
            5) plot-data table of the aggregation classes (Monomers, Dimers,
               Trimers, 4-9, >=10) behind the ``N_agg`` distribution bar chart.
    """
    particle_columns = [
        "id",
        "diameter_um",
        "area_um2",
        "circularity",
        "solidity",
        "aspect_ratio",
        "coordination_number",
        "cluster_id",
        "cluster_size",
        "network_role",
        "centroid_x",
        "centroid_y",
    ]
    cluster_columns = [
        "Cluster ID",
        "Particles in Cluster (N_agg)",
        "Particle IDs",
        "Mean Particle Ø (µm)",
        "Cluster Equivalent Ø (µm)",
        "Radius of Gyration R_g (µm)",
        "Cluster Aspect Ratio",
        "Total Cluster Area (µm²)",
        "Mean Coordination Z",
        "Mean Solidity",
    ]
    # Publication-grade aggregation classes: monomers -> large flocs.  They drive
    # the ``📊 Cluster Size (N_agg) Distribution`` bar chart and its CSV export.
    cluster_size_columns = [
        "Cluster Class",
        "Cluster Count",
        "Total Particles in Class",
        "Share of Particles (%)",
    ]

    ratio = _safe_float(pixel_to_um_ratio, 1.0)
    if ratio <= 0:
        ratio = 1.0
    dilation_px = max(int(_safe_float(contact_dilation_px, 3)), 0)
    dilation_um = dilation_px * ratio

    summary = {
        "Total Matrix Globules": 0,
        "Coalesced Fraction (%)": 0.0,
        "Isolated Monomers (%)": 0.0,
        "Branching Nodes Z>=3 (%)": 0.0,
        "Mean Coordination Number (Z)": 0.0,
        "Mean Aggregation Number (N_agg)": 0.0,
        "Mean Particles per Cluster <N_agg>_n": 0.0,
        "Weight-Average Cluster Size <N_agg>_w": 0.0,
        "Estimated 2D Fractal Dimension D_f": 0.0,
        "Mean Solidity": 0.0,
        "Mean Aspect Ratio": 0.0,
        "Contact Edges": 0,
        "Clusters (N>=2)": 0,
    }

    empty_particles = pd.DataFrame(columns=particle_columns)
    empty_clusters = pd.DataFrame(columns=cluster_columns)
    empty_dist = build_cluster_size_distribution(
        [],
        binning_mode=binning_mode,
        custom_step=custom_step,
        max_cutoff=max_cutoff,
    )[cluster_size_columns]

    if (
        df is None
        or not isinstance(df, pd.DataFrame)
        or df.empty
        or "id" not in df.columns
    ):
        return empty_particles, empty_clusters, [], summary, empty_dist

    masks = None
    if isinstance(fat_masks, np.ndarray) and fat_masks.ndim >= 2:
        masks = fat_masks.squeeze() if fat_masks.ndim == 3 else fat_masks
        if not np.issubdtype(masks.dtype, np.integer):
            masks = masks.astype(np.int32)
    max_label = int(masks.max()) if masks is not None and masks.size > 0 else 0
    label_slices = None
    if masks is not None and max_label > 0:
        try:
            label_slices = find_objects(masks)
        except (RuntimeError, TypeError, ValueError):
            label_slices = None

    work = df.copy()
    if "phase_class" in work.columns:
        # The dispersed particle population is ``fat_particles`` in SEM / Light and
        # ``silica`` in Confocal Fluorescence, so both labels feed the same
        # contact-network analytics.
        work = work[
            work["phase_class"]
            .astype(str)
            .str.lower()
            .isin(["fat_particles", "silica", *SELF_SHAPING_CLASSES])
        ].copy()
    work["id"] = pd.to_numeric(work["id"], errors="coerce")
    work = work[work["id"].notna()].copy()
    if work.empty:
        return empty_particles, empty_clusters, [], summary, empty_dist
    work["id"] = work["id"].astype(int)
    for col in (
        "centroid_x",
        "centroid_y",
        "diameter_um",
        "area_um2",
        "circularity",
        "solidity",
        "aspect_ratio",
    ):
        if col not in work.columns:
            work[col] = np.nan

    if roi_box_px is not None:
        try:
            rx1, ry1, rx2, ry2 = (float(v) for v in roi_box_px)
            lo_x, hi_x = sorted((rx1, rx2))
            lo_y, hi_y = sorted((ry1, ry2))
            roi_x = pd.to_numeric(work["centroid_x"], errors="coerce")
            roi_y = pd.to_numeric(work["centroid_y"], errors="coerce")
            work = work[
                (roi_x >= lo_x) & (roi_x <= hi_x) & (roi_y >= lo_y) & (roi_y <= hi_y)
            ].copy()
        except (TypeError, ValueError):
            pass
    if work.empty:
        return empty_particles, empty_clusters, [], summary, empty_dist


    # Build graph nodes (one per matrix globule inside the ROI)
    nodes: list[dict] = []
    for _, row in work.iterrows():
        p_id = int(row["id"])
        cx = _finite_or_none(row.get("centroid_x"))
        cy = _finite_or_none(row.get("centroid_y"))
        if cx is None or cy is None:
            continue

        # Hard geometric guard: a globule whose centroid lies INSIDE an air bubble is
        # adsorbed fat and must never enter the matrix coalescence network, even if its
        # phase_class became stale through manual edits or delayed Streamlit state.
        if isinstance(bubble_mask, np.ndarray) and bubble_mask.size > 0:
            bubble_2d = bubble_mask.squeeze() if bubble_mask.ndim == 3 else bubble_mask
            if bubble_2d.ndim > 2:
                bubble_2d = bubble_2d[..., 0]
            iy_check = int(round(cy))
            ix_check = int(round(cx))
            if (
                0 <= iy_check < bubble_2d.shape[0]
                and 0 <= ix_check < bubble_2d.shape[1]
                and bubble_2d[iy_check, ix_check] > 0
            ):
                continue

        area_um2 = _safe_float(row.get("area_um2"), 0.0)
        diameter_um = _finite_or_none(row.get("diameter_um"))
        if diameter_um is None or diameter_um <= 0:
            diameter_um = math.sqrt(4.0 * area_um2 / math.pi) if area_um2 > 0 else 0.0
        if diameter_um <= 0:
            continue

        crop = None
        if masks is not None and 0 < p_id <= max_label:
            if label_slices is not None and p_id - 1 < len(label_slices):
                sl = label_slices[p_id - 1]
                if sl is not None:
                    local = (masks[sl] == p_id).astype(np.uint8)
                    if np.any(local):
                        rows_sl, cols_sl = sl
                        crop = {
                            "x0": int(cols_sl.start),
                            "y0": int(rows_sl.start),
                            "x1": int(cols_sl.stop),
                            "y1": int(rows_sl.stop),
                            "mask": local.astype(bool),
                        }
            else:
                candidate = masks == p_id
                if np.any(candidate):
                    crop = _mask_crop(candidate.astype(np.uint8))
        local_mask = crop["mask"] if crop is not None else None

        solidity = _finite_or_none(row.get("solidity"))
        aspect_ratio = _finite_or_none(row.get("aspect_ratio"))
        if local_mask is not None and (solidity is None or aspect_ratio is None):
            mask_solidity, mask_aspect = _mask_shape_descriptors(local_mask)
            if solidity is None:
                solidity = mask_solidity
            if aspect_ratio is None:
                aspect_ratio = mask_aspect
        solidity = float(np.clip(solidity if solidity is not None else 1.0, 0.0, 1.0))
        aspect_ratio = float(
            max(aspect_ratio if aspect_ratio is not None else 1.0, 1.0)
        )

        if crop is not None:
            bbox_w = float(crop["x1"] - crop["x0"])
            bbox_h = float(crop["y1"] - crop["y0"])
        else:
            bbox_w = float(diameter_um / ratio)
            bbox_h = bbox_w

        nodes.append({
            "id": p_id,
            "cx": float(cx),
            "cy": float(cy),
            "diameter_um": float(diameter_um),
            "area_um2": float(area_um2),
            "circularity": _safe_float(row.get("circularity"), 0.0),
            "solidity": solidity,
            "aspect_ratio": aspect_ratio,
            "crop": crop,
            "bbox_w": bbox_w,
            "bbox_h": bbox_h,
        })

    if not nodes:
        return empty_particles, empty_clusters, [], summary, empty_dist

    # Contact network (RAG): spatial hashing + mask-gap / centroid contact criteria
    n_nodes = len(nodes)
    adjacency: list[set] = [set() for _ in range(n_nodes)]
    edges: list[Tuple[int, int]] = []

    if n_nodes > 1:
        max_span = max(max(nd["bbox_w"], nd["bbox_h"]) for nd in nodes)
        cell_size = max(8.0, float(max_span) + float(dilation_px) + 1.0)
        grid: dict = {}
        for idx, nd in enumerate(nodes):
            key = (int(nd["cx"] // cell_size), int(nd["cy"] // cell_size))
            grid.setdefault(key, []).append(idx)

        checked: set = set()
        for (gx, gy), bucket in grid.items():
            for ox in range(-2, 3):
                for oy in range(-2, 3):
                    neighbours = grid.get((gx + ox, gy + oy))
                    if not neighbours:
                        continue
                    for i in bucket:
                        for j in neighbours:
                            if i >= j:
                                continue
                            pair = (i, j)
                            if pair in checked:
                                continue
                            checked.add(pair)

                            nd_i, nd_j = nodes[i], nodes[j]
                            dx = abs(nd_i["cx"] - nd_j["cx"])
                            dy = abs(nd_i["cy"] - nd_j["cy"])

                            contact = False
                            crop_i, crop_j = nd_i["crop"], nd_j["crop"]
                            if crop_i is not None and crop_j is not None:
                                x_gap = max(crop_i["x0"], crop_j["x0"]) - min(
                                    crop_i["x1"], crop_j["x1"]
                                )
                                y_gap = max(crop_i["y0"], crop_j["y0"]) - min(
                                    crop_i["y1"], crop_j["y1"]
                                )
                                if x_gap <= dilation_px and y_gap <= dilation_px:
                                    contact = _masks_within_dilation(
                                        crop_i, crop_j, dilation_px
                                    )

                            if not contact:
                                centroid_dist_um = math.hypot(dx, dy) * ratio
                                contact = centroid_dist_um <= (
                                    0.55
                                    * (nd_i["diameter_um"] + nd_j["diameter_um"])
                                    + dilation_um
                                )

                            if contact:
                                adjacency[i].add(j)
                                adjacency[j].add(i)
                                edges.append((int(nd_i["id"]), int(nd_j["id"])))

    coordination = np.array([len(adjacency[i]) for i in range(n_nodes)], dtype=int)


    # Connected clusters via BFS/DFS over the contact graph
    cluster_ids = np.zeros(n_nodes, dtype=int)
    cluster_members: dict = {}
    current_cluster = 0
    for start in range(n_nodes):
        if cluster_ids[start] != 0:
            continue
        current_cluster += 1
        cluster_ids[start] = current_cluster
        stack = [start]
        members: list[int] = []
        while stack:
            node_idx = stack.pop()
            members.append(node_idx)
            for neighbour in sorted(adjacency[node_idx]):
                if cluster_ids[neighbour] == 0:
                    cluster_ids[neighbour] = current_cluster
                    stack.append(neighbour)
        cluster_members[current_cluster] = members

    cluster_sizes = np.zeros(n_nodes, dtype=int)
    for members in cluster_members.values():
        for idx in members:
            cluster_sizes[idx] = len(members)

    records = []
    for idx, nd in enumerate(nodes):
        z = int(coordination[idx])
        if z <= 0:
            role = "Isolated Monomer (Z=0)"
        elif z == 1:
            role = "Dimer / Chain End (Z=1)"
        elif z == 2:
            role = "Chain Link (Z=2)"
        else:
            role = "Network Branch Node (Z>=3)"
        records.append({
            "id": int(nd["id"]),
            "diameter_um": float(nd["diameter_um"]),
            "area_um2": float(nd["area_um2"]),
            "circularity": float(nd["circularity"]),
            "solidity": float(nd["solidity"]),
            "aspect_ratio": float(nd["aspect_ratio"]),
            "coordination_number": z,
            "cluster_id": int(cluster_ids[idx]),
            "cluster_size": int(cluster_sizes[idx]),
            "network_role": role,
            "centroid_x": float(nd["cx"]),
            "centroid_y": float(nd["cy"]),
        })
    particles_coal_df = pd.DataFrame(records, columns=particle_columns)

    cluster_records = []
    # Per-cluster (N_agg, R_g [µm], mean particle radius [µm]) triples used for the
    # 2D fractal-dimension fit, where r_0 is the primary particle radius.
    fractal_points: list[Tuple[int, float, float]] = []
    for cluster_id, members in cluster_members.items():
        if len(members) < 2:
            continue
        member_nodes = [nodes[i] for i in members]
        n_agg = int(len(members))
        total_area = float(sum(nd["area_um2"] for nd in member_nodes))
        mean_diam = float(np.mean([nd["diameter_um"] for nd in member_nodes]))

        # Area-weighted centre of mass and radius of gyration of the particle
        # centres: R_g = sqrt(Σ A_i |r_i - r_cm|² / Σ A_i), reported in µm.
        weights = np.array(
            [max(float(nd["area_um2"]), 1e-12) for nd in member_nodes], dtype=float
        )
        xs = np.array([float(nd["cx"]) for nd in member_nodes], dtype=float)
        ys = np.array([float(nd["cy"]) for nd in member_nodes], dtype=float)
        weight_sum = float(weights.sum())
        cx_cm = float(np.dot(weights, xs) / weight_sum)
        cy_cm = float(np.dot(weights, ys) / weight_sum)
        rg_px = float(
            np.sqrt(
                np.dot(weights, (xs - cx_cm) ** 2 + (ys - cy_cm) ** 2) / weight_sum
            )
        )
        rg_um = rg_px * ratio

        # Cluster envelope: spans of the particle centres along the principal axis
        # and its orthogonal minor axis, each widened by one mean particle
        # diameter (a two-sphere dimer is 2d x d -> 2.0, a linear trimer 3.0, a
        # compact triangle 1.0).
        centred = np.vstack([xs - cx_cm, ys - cy_cm])
        try:
            _eigvals, eigvecs = np.linalg.eigh(np.cov(centred, aweights=weights))
            major_vec = eigvecs[:, -1]
            minor_vec = eigvecs[:, 0]
            proj_major = centred[0] * major_vec[0] + centred[1] * major_vec[1]
            proj_minor = centred[0] * minor_vec[0] + centred[1] * minor_vec[1]
            span_major = float(proj_major.max() - proj_major.min()) + mean_diam
            span_minor = float(proj_minor.max() - proj_minor.min()) + mean_diam
            aspect = span_major / max(span_minor, 1e-6)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            aspect = 1.0

        cluster_records.append({
            "Cluster ID": int(cluster_id),
            "Particles in Cluster (N_agg)": n_agg,
            "Particle IDs": ", ".join(str(int(nd["id"])) for nd in member_nodes),
            "Mean Particle Ø (µm)": mean_diam,
            "Cluster Equivalent Ø (µm)": (
                math.sqrt(4.0 * total_area / math.pi) if total_area > 0 else 0.0
            ),
            "Radius of Gyration R_g (µm)": rg_um,
            "Cluster Aspect Ratio": float(aspect),
            "Total Cluster Area (µm²)": total_area,
            "Mean Coordination Z": float(
                np.mean([coordination[i] for i in members])
            ),
            "Mean Solidity": float(np.mean([nd["solidity"] for nd in member_nodes])),
        })
        fractal_points.append((n_agg, rg_um, 0.5 * mean_diam))

    clusters_df = pd.DataFrame(cluster_records, columns=cluster_columns)
    if not clusters_df.empty:
        # Biggest agglomerates first - the researcher immediately sees how many
        # silica microspheres are cemented together in the worst cluster.
        clusters_df = clusters_df.sort_values(
            "Particles in Cluster (N_agg)", ascending=False, kind="mergesort"
        ).reset_index(drop=True)


    # Aggregation classes (compact / extended / custom_step)
    cluster_sizes_all = [int(len(members)) for members in cluster_members.values()]
    cluster_size_dist_df = build_cluster_size_distribution(
        cluster_sizes_all,
        binning_mode=binning_mode,
        custom_step=custom_step,
        max_cutoff=max_cutoff,
    )[cluster_size_columns]

    total_globules = int(n_nodes)
    multi_sizes = [size for size in cluster_sizes_all if size >= 2]
    sizes_array = np.asarray(cluster_sizes_all, dtype=float)
    # <N_agg>_w = Σ N_k² / Σ N_k over every group (monomers included): the standard
    # weight-average aggregation number of the whole dispersion.
    weight_average_n = (
        float(np.dot(sizes_array, sizes_array) / sizes_array.sum())
        if sizes_array.size and sizes_array.sum() > 0
        else 0.0
    )

    # 2D fractal dimension: N_agg ∝ (R_g / r_0)^D_f, so D_f is the slope of
    # ln(N_agg) against ln(R_g / r_0) fitted over clusters with N_agg >= 3 and
    # clipped to the physically meaningful 2D range [1.0, 2.0].
    d_f = 0.0
    fit_points = [
        (n_agg, rg_um, r0)
        for n_agg, rg_um, r0 in fractal_points
        if n_agg >= 3 and rg_um > 0 and r0 > 0
    ]
    if len(fit_points) >= 2:
        x_fit = np.log(
            np.array([rg_um / r0 for _, rg_um, r0 in fit_points], dtype=float)
        )
        y_fit = np.log(np.array([n_agg for n_agg, _, _ in fit_points], dtype=float))
        if np.all(np.isfinite(x_fit)) and float(np.ptp(x_fit)) > 1e-6:
            slope = float(np.polyfit(x_fit, y_fit, 1)[0])
            if np.isfinite(slope):
                d_f = float(np.clip(slope, 1.0, 2.0))

    summary.update({
        "Total Matrix Globules": total_globules,
        "Coalesced Fraction (%)": round(
            float(np.mean(coordination >= 1)) * 100.0, 3
        ),
        "Isolated Monomers (%)": round(
            float(np.mean(coordination == 0)) * 100.0, 3
        ),
        "Branching Nodes Z>=3 (%)": round(
            float(np.mean(coordination >= 3)) * 100.0, 3
        ),
        "Mean Coordination Number (Z)": round(float(coordination.mean()), 4),
        "Mean Aggregation Number (N_agg)": round(
            float(np.mean(multi_sizes)) if multi_sizes else 0.0, 3
        ),
        "Mean Particles per Cluster <N_agg>_n": round(
            float(np.mean(multi_sizes)) if multi_sizes else 0.0, 3
        ),
        "Weight-Average Cluster Size <N_agg>_w": round(weight_average_n, 3),
        "Estimated 2D Fractal Dimension D_f": round(d_f, 3),
        "Mean Solidity": round(
            float(np.mean([nd["solidity"] for nd in nodes])), 4
        ),
        "Mean Aspect Ratio": round(
            float(np.mean([nd["aspect_ratio"] for nd in nodes])), 4
        ),
        "Contact Edges": int(len(edges)),
        "Clusters (N>=2)": int(len(multi_sizes)),
    })

    return (
        particles_coal_df,
        clusters_df,
        edges,
        summary,
        cluster_size_dist_df,
    )


if __name__ == "__main__":
    # Self-test block to verify metrics calculation and formulas
    print("Running analyzer.py verification test...")

    # Create synthetic test data
    img_test = np.array([
        [100, 100, 10],
        [100, 100, 10],
        [10,  10,  200],
    ], dtype=np.float32)

    mask_test = np.array([
        [1, 1, 0],
        [1, 1, 0],
        [0, 0, 2],
    ], dtype=np.int32)

    ratio = 0.5  # 0.5 um per pixel
    df_result = extract_metrics(
        original_image=img_test,
        mask=mask_test,
        pixel_to_um_ratio=ratio,
    )

    print("Result DataFrame:")
    print(df_result)

    # Verification: Object 1 has 4 pixels of intensity 100
    # Area px = 4 -> Area um2 = 4 * (0.5^2) = 1.0
    # Diameter um = sqrt(4 * 1.0 / pi)
    expected_area_1 = 4.0 * (0.5 ** 2)
    expected_diam_1 = math.sqrt(4.0 * expected_area_1 / math.pi)
    expected_mean_1 = 100.0

    row_1 = df_result.loc[df_result["id"] == 1].iloc[0]
    assert math.isclose(row_1["area_um2"], expected_area_1, rel_tol=1e-5), "Area calculation mismatch"
    assert math.isclose(row_1["diameter_um"], expected_diam_1, rel_tol=1e-5), "Diameter formula mismatch"
    assert math.isclose(row_1["mean_intensity"], expected_mean_1, rel_tol=1e-5), "Mean intensity mismatch"
    assert "circularity" in df_result.columns, "Missing circularity column"
    assert "centroid_x" in df_result.columns, "Missing centroid_x column"
    assert "centroid_y" in df_result.columns, "Missing centroid_y column"
    assert row_1["circularity"] > 0, "Circularity should be positive"
    assert math.isclose(row_1["centroid_x"], 0.5, rel_tol=1e-5), "Centroid X mismatch"
    assert math.isclose(row_1["centroid_y"], 0.5, rel_tol=1e-5), "Centroid Y mismatch"

    # Granulometry metrics verification
    # Two particles: d = [2.0, 4.0]
    # sum(d^2) = 4 + 16 = 20
    # sum(d^3) = 8 + 64 = 72 => D[3,2] = 72 / 20 = 3.6
    # sum(d^4) = 16 + 256 = 272 => D[4,3] = 272 / 72 = 3.78
    test_granulo_df = pd.DataFrame({
        "id": [1, 2],
        "diameter_um": [2.0, 4.0],
        "phase_class": ["fat_particles", "fat_particles"],
    })
    g_res = calculate_granulometry_metrics(test_granulo_df)
    print("Granulometry test result:")
    print(g_res)
    fat_row = g_res.loc[g_res["Phase"] == "Fat Particles"].iloc[0]
    assert math.isclose(fat_row["D[3,2] (µm)"], 3.6, rel_tol=1e-2), "D[3,2] formula mismatch"
    assert math.isclose(fat_row["D[4,3] (µm)"], 3.78, rel_tol=1e-2), "D[4,3] formula mismatch"
    assert math.isclose(fat_row["D50 (µm)"], 3.0, rel_tol=1e-2), "D50 median mismatch"

    print("All mathematical checks and assertions passed successfully!")
