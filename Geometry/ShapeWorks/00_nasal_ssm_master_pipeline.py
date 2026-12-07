# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
# =========================================================================
# 0. IMPORTS & ENVIRONMENT SETUP
# =========================================================================
import os
import gc
import glob
import json
import sys
import time
import shutil
import subprocess
import numpy as np
import pandas as pd
import SimpleITK as sitk
import shapeworks as sw
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from skimage import measure
from skimage.measure import label, euler_number
from skimage.morphology import convex_hull_image

sw.setup_console_logging(show_progress=True)

# %%
# +
# =========================================================================
# 1. MASTER CONFIGURATION, SANDBOXED OUTPUT DIR & FINALIZED EXCLUSION LIST
# =========================================================================
WORKING_DIR = os.getcwd()
LABELS_DIR = os.path.abspath(os.path.join(WORKING_DIR, "..", "labels"))  # Read-only raw NasalSeg labels

# Isolated output directory — protects all legacy 01~05 files from being overwritten
RUN_NAME = "master_pipeline_v1"
RUN_DIR = os.path.join(WORKING_DIR, RUN_NAME)

INPUT_DIR = os.path.join(RUN_DIR, "processed_domains")
OPT_DIR = os.path.join(RUN_DIR, "optimization_ready")
MASTER_AUDIT_DIR = os.path.join(OPT_DIR, "visual_audits_master")
AUDIT_2D_DIR = os.path.join(MASTER_AUDIT_DIR, "stage2_2d_sheets")
AUDIT_3D_DIR = os.path.join(MASTER_AUDIT_DIR, "stage2_3d_individual")
TEMPLATE_DIR = os.path.join(OPT_DIR, "phase0_consensus_scaffold_particles")
PHASE0_BACKUP_DIR = os.path.join(OPT_DIR, "phase0_backup_raw")

for _d in (RUN_DIR, INPUT_DIR, OPT_DIR, MASTER_AUDIT_DIR, AUDIT_2D_DIR, AUDIT_3D_DIR, PHASE0_BACKUP_DIR):
    os.makedirs(_d, exist_ok=True)

# --- STAGE COMPUTE SWITCHES (Stages 1-3 cached; Stages 4-5 active) ---
RUN_STAGE_1_REGISTER = False   # Raw ../labels -> 0.5mm isotropic, 6-DOF align to P011, 8mm cutoff
RUN_STAGE_2_REPAIR   = False   # Choana backstop, perf weld, roof/valve bites, anti-donut, internal bubbles, NCAI CSVs
RUN_STAGE_3_PHASE0   = False   # Post-repair 35% consensus -> regional closing -> Genus-0 SDF mesh -> Phase-0 particles
RUN_STAGE_4_INIT     = True    # Isotropic 0.16 SDF meshing + 05c-guardrail Selective Flip-Rescue initialization
RUN_STAGE_5_OPTIMIZE = True    # Domain-separated geodesic optimization -> unified 3-domain .swproj

# --- STAGE VISUALIZATION SWITCHES ---
VIS_STAGE_1 = False
VIS_STAGE_2 = False
VIS_STAGE_3 = True
VIS_STAGE_4 = True
VIS_STAGE_5 = True

# Master 3D controls (keep False during compute runs to prevent Jupyter RAM/WebGL crashes)
ENABLE_3D_VISUALS             = False  # False = 2D verification only; True = export 3D .html files to disk
ENABLE_INTERACTIVE_3D_BROWSER = False  # False = skip live ipywidgets 3D selector; True = enable dropdown browser
SHOW_HEAVY_3D_INLINE          = False  # False = save 3D .html for browser viewing only; True = render inline

# --- STAGE 1 PARAMETERS (RETAINED VERBATIM FROM 02_automated_registration.py) ---
LABEL_RIGHT_CAVITY    = 3
LABEL_LEFT_CAVITY     = 4
LABEL_NASOPHARYNX     = 5
TARGET_REFERENCE_ID   = "P011"
TARGET_SPACING_MM     = 0.5
PAD_VOXELS_REG        = 30
REG_QUARANTINE_METRIC = 15.0
CUTOFF_Z_MM           = 8.0
CONSENSUS_THRESHOLD   = 0.35
CLOSING_Z_INF_MM      = 45.0
CLOSING_Z_SUP_MM      = 55.0
CLOSING_R_INF         = 5
CLOSING_R_SUP         = 1

# --- STAGE 2 REPAIR & FEATURE TOGGLES ---
ENABLE_FLAT_CHOANA_SEAL     = True
ENABLE_ROOF_BITE_REPAIR     = True
ENABLE_VALVE_BITE_REPAIR    = True
ENABLE_INTERNAL_BUBBLE_FILL = True
SEAL_INTENSITY              = "medium"

# --- STAGE 3 & 4 MESHING, WARPING & RESCUE TOGGLES ---
APPLY_REGIONAL_CLOSING_STAGE3 = True
USE_SDF_MESH_FOR_PHASE0       = True
RUN_PHASE0_OPTIMIZE_INLINE    = True
TARGET_MAX_CURVATURE          = 1.0
FORCE_REMESH                  = True   # Rebuilds _target.vtk once with uniform equilateral triangles
ENABLE_SDF_SMOOTH_MESHING     = True
TARGET_SDF_SMOOTH_SIGMA_VOX   = 0.45   # 0.225 mm sub-voxel smoothing
TARGET_REMESH_PCT             = 0.16   # ~9k equilateral verts: fast geodesics, well-sampled crevices
TARGET_REMESH_ADAPTIVITY      = 0.00   # Uniform equilateral triangles (eliminates ACVD sliver triangles)
ENABLE_TURBINATE_GROOVE_WARP  = False  # Matches 05c's clean Z(y) envelope warp without extra Z distortion
ENABLE_VALVE_Y_WARP           = False
ENABLE_SELECTIVE_FLIP_RESCUE  = True

# --- STAGE 5 OPTIMIZATION CONTROLS ---
REVOKE_FROZEN_ANCHORS    = True
VALIDATION_SUBSET_ONLY   = False
VALIDATION_EXTRA_TARGETS = 2

# --- FINALIZED 56-SUBJECT EXCLUSION LIST (55 legacy + P013 posterior floor dropout -> N=73) ---
EXCLUDE_LIST = [
    "P002", "P005", "P009", "P015", "P016", "P021",
    "P025", "P026", "P028", "P031", "P033", "P039",
    "P040", "P042", "P043", "P046", "P047", "P048",
    "P049", "P053", "P056", "P060", "P061", "P067",
    "P073", "P074", "P076", "P077", "P078", "P079",
    "P080", "P081", "P083", "P087", "P089", "P090",
    "P093", "P096", "P100", "P101", "P103", "P105",
    "P108", "P110", "P111", "P114", "P117", "P118",
    "P121", "P122", "P124", "P126", "P127", "P129",
    "P130", "P013"
]

DEEP_CLEFT_CASES = {
    "P010", "P014", "P023", "P024", "P029", "P034",
    "P038", "P041", "P058", "P068", "P069", "P086",
    "P088", "P097", "P099", "P123"
}

VERBOSE_AUDIT_SUBJECTS = {"P001", "P010", "P020", "P022", "P034", "P052", "P097", "P116"}
PRIORITY_SUBJECT = "P020"
INDIVIDUAL_3D_AUDIT_SUBJECTS = ["P020", "P001", "P010"]

ACTIVE_EXCLUDE = set(EXCLUDE_LIST)
domain_order = ["right", "left", "pharynx"]


def discover_active_subjects():
    raw_right = sorted(glob.glob(os.path.join(INPUT_DIR, "P*_right.nrrd")))
    avail = [
        os.path.basename(f).split("_")[0] for f in raw_right
        if os.path.basename(f).split("_")[0] not in ACTIVE_EXCLUDE
        and all(os.path.exists(os.path.join(INPUT_DIR, f"{os.path.basename(f).split('_')[0]}_{d}.nrrd")) for d in domain_order)
    ]
    avail = sorted(avail)
    if VALIDATION_SUBSET_ONLY and avail:
        val_set = []
        for pid in [PRIORITY_SUBJECT, "P001", "P010", "P052", "P116", "P030", "P036", "P045", "P055", "P071", "P082", "P107", "P125"]:
            if pid in avail and pid not in val_set:
                val_set.append(pid)
        extra = [p for p in avail if p not in val_set and p not in DEEP_CLEFT_CASES]
        val_set.extend(extra[:VALIDATION_EXTRA_TARGETS])
        return val_set
    if PRIORITY_SUBJECT in avail:
        return [PRIORITY_SUBJECT] + [p for p in avail if p != PRIORITY_SUBJECT]
    return avail


def _add_binary_mesh_trace(fig, arr_bin, ref_img, color, opacity, name, row=None, col=None,
                           step_size=2, showlegend=True, visible=True):
    """Shared helper to render any 3D binary mask in physical mm coordinates."""
    if arr_bin is None or np.max(arr_bin) == 0:
        return
    try:
        v_zyx, fc, _, _ = measure.marching_cubes((arr_bin > 0).astype(np.uint8), level=0.5, step_size=step_size)
        ijk = np.column_stack((v_zyx[:, 2], v_zyx[:, 1], v_zyx[:, 0])).astype(np.float64)
        org = np.array(ref_img.GetOrigin(), dtype=np.float64)
        spc = np.array(ref_img.GetSpacing(), dtype=np.float64)
        dr = np.array(ref_img.GetDirection(), dtype=np.float64).reshape(3, 3)
        phys = org + np.dot(ijk * spc, dr.T)
        tr = go.Mesh3d(
            x=phys[:, 0], y=phys[:, 1], z=phys[:, 2], i=fc[:, 0], j=fc[:, 1], k=fc[:, 2],
            color=color, opacity=opacity, name=name, flatshading=True, showlegend=showlegend, visible=visible
        )
        if row is not None and col is not None:
            fig.add_trace(tr, row=row, col=col)
        else:
            fig.add_trace(tr)
    except Exception:
        pass


def render_3plane_population_density_heatmap(prob_dict, title_prefix, out_html_name, threshold=CONSENSUS_THRESHOLD):
    """
    Renders a 3-Plane (Coronal, Sagittal-Right, Axial) Population Density Heatmap
    with a crisp white 35% occupancy contour overlay for registration & repair verification.
    """
    p_r = prob_dict.get("right")
    p_l = prob_dict.get("left")
    p_p = prob_dict.get("pharynx")
    if p_r is None:
        return

    comb = np.clip(
        p_r + (p_l if p_l is not None else 0.0) + (p_p if p_p is not None else 0.0),
        0.0, 1.0
    )
    Z, Y, X = comb.shape

    cav_union = np.clip(p_r + (p_l if p_l is not None else 0.0), 0.0, 1.0)
    cz, cy, cx = np.where(cav_union >= 0.20)
    if len(cz) == 0:
        z_mid, y_mid = Z // 2, Y // 2
    else:
        z_mid = int(np.median(cz))
        y_mid = int(np.median(cy))

    cor_slab = np.max(comb[:, max(0, y_mid - 5):min(Y, y_mid + 6), :], axis=1)
    sag_slab = np.max(p_r, axis=2)
    ax_slab = np.max(comb[max(0, z_mid - 5):min(Z, z_mid + 6), :, :], axis=0)

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            f"Coronal Slab (Y≈{y_mid} ±5)<br><sup>All 3 Domains | White Line = {int(threshold*100)}%</sup>",
            "Sagittal MIP (Right Cavity)<br><sup>Vestibule/Roof/Choana Density</sup>",
            f"Axial Slab (Z≈{z_mid} ±5)<br><sup>Bilateral Turbinate Symmetry</sup>"
        ],
        horizontal_spacing=0.06
    )

    for col_i, slab in enumerate((cor_slab, sag_slab, ax_slab), start=1):
        fig.add_trace(go.Heatmap(
            z=slab, colorscale="Turbo", zmin=0.0, zmax=1.0,
            showscale=(col_i == 3),
            colorbar=dict(title="Pop.<br>Overlap", tickformat=".0%") if col_i == 3 else None,
            hovertemplate="Overlap: %{z:.1%}<extra></extra>"
        ), row=1, col=col_i)
        fig.add_trace(go.Contour(
            z=slab, showscale=False,
            contours=dict(start=threshold, end=threshold, size=0.01, coloring="lines"),
            line=dict(color="white", width=2), hoverinfo="skip"
        ), row=1, col=col_i)

    fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1, title_text="Z (Inf→Sup)")
    fig.update_xaxes(title_text="X (Med/Lat)", row=1, col=1)
    fig.update_yaxes(scaleanchor="x2", scaleratio=1, row=1, col=2, title_text="Z (Inf→Sup)")
    fig.update_xaxes(title_text="Y (Ant/Post)", row=1, col=2)
    fig.update_yaxes(scaleanchor="x3", scaleratio=1, row=1, col=3, title_text="Y (Ant/Post)")
    fig.update_xaxes(title_text="X (Med/Lat)", row=1, col=3)

    fig.update_layout(
        title=f"{title_prefix} — 3-Plane Population Density Heatmap",
        height=490, margin=dict(l=40, r=30, t=90, b=45)
    )
    out_p = os.path.join(MASTER_AUDIT_DIR, out_html_name)
    fig.write_html(out_p, include_plotlyjs="cdn")
    fig.show(config={"displayModeBar": True, "scrollZoom": True})
    print(f"  -> Saved 3-Plane Density Heatmap: {out_p}")


def render_consensus_before_after_closing(raw_dict, closed_dict, ref_img, title_prefix, out_html_name):
    """
    Side-by-side 3D + Sagittal YZ verification of the Consensus Mask BEFORE vs. AFTER
    region_specific_closing (Z < 45mm r=5, 45-55mm untouched, Z > 55mm r=1).
    """
    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}], [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=[
            "3D BEFORE Closing (Raw 35%)",
            "3D AFTER Closing (Gold = Added)",
            "Right YZ (Green=Raw, Gold=Added, Red=Holes)",
            "Left YZ (Green=Raw, Gold=Added, Red=Holes)"
        ],
        horizontal_spacing=0.08, vertical_spacing=0.09
    )

    colors_3d = {"right": "mediumseagreen", "left": "cornflowerblue", "pharynx": "salmon"}
    for dom in domain_order:
        r_arr = raw_dict.get(dom)
        c_arr = closed_dict.get(dom)
        if r_arr is None or c_arr is None:
            continue
        _add_binary_mesh_trace(fig, r_arr, ref_img, colors_3d[dom], 0.85, f"{dom.capitalize()} Raw 35%", row=1, col=1, step_size=2)
        _add_binary_mesh_trace(fig, r_arr, ref_img, colors_3d[dom], 0.55, f"{dom.capitalize()} Base", row=1, col=2, step_size=2, showlegend=False)
        added = (c_arr > 0) & (r_arr == 0)
        if np.any(added):
            _add_binary_mesh_trace(fig, added, ref_img, "gold", 0.95, f"{dom.capitalize()} Closing Added", row=1, col=2, step_size=2)

    z_sp = float(ref_img.GetSpacing()[2])
    z_inf_idx = int(CLOSING_Z_INF_MM / z_sp)
    z_sup_idx = int(CLOSING_Z_SUP_MM / z_sp)

    for col_i, dom in enumerate(("right", "left"), start=1):
        r_arr = raw_dict.get(dom)
        c_arr = closed_dict.get(dom)
        if r_arr is None or c_arr is None:
            continue
        r_yz = np.any(r_arr > 0, axis=2)
        c_yz = np.any(c_arr > 0, axis=2)
        add_yz = c_yz & (~r_yz)
        pre_holes = ndimage.binary_fill_holes(r_yz) & (~r_yz)

        H, W = r_yz.shape
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[r_yz] = [55, 175, 90]
        rgb[pre_holes] = [255, 45, 45]
        rgb[add_yz] = [255, 215, 0]
        fig.add_trace(go.Image(z=rgb[::-1, :]), row=2, col=col_i)

        y_inf_plot = H - 1 - z_inf_idx
        y_sup_plot = H - 1 - z_sup_idx
        fig.add_trace(go.Scatter(
            x=[0, W - 1], y=[y_inf_plot, y_inf_plot],
            mode="lines+text",
            line=dict(color="cyan", dash="dash", width=2),
            text=[f" Inf Close (Z<{CLOSING_Z_INF_MM:.0f}mm, r={CLOSING_R_INF})", ""],
            textposition="bottom right", textfont=dict(color="cyan", size=10),
            name=f"Inf Close (Z<{CLOSING_Z_INF_MM:.0f}mm, r={CLOSING_R_INF})",
            showlegend=(col_i == 1)
        ), row=2, col=col_i)
        fig.add_trace(go.Scatter(
            x=[0, W - 1], y=[y_sup_plot, y_sup_plot],
            mode="lines+text",
            line=dict(color="magenta", dash="dash", width=2),
            text=[f" Sup Close (Z>{CLOSING_Z_SUP_MM:.0f}mm, r={CLOSING_R_SUP})", ""],
            textposition="top right", textfont=dict(color="magenta", size=10),
            name=f"Sup Close (Z>{CLOSING_Z_SUP_MM:.0f}mm, r={CLOSING_R_SUP})",
            showlegend=(col_i == 1)
        ), row=2, col=col_i)

    cam = dict(eye=dict(x=-1.6, y=-1.3, z=0.45))
    fig.update_layout(
        title=f"{title_prefix}: Consensus Mask Before vs. After Regional Morphological Correction",
        scene=dict(aspectmode="data", camera=cam),
        scene2=dict(aspectmode="data", camera=cam),
        height=920, margin=dict(l=20, r=20, t=80, b=20)
    )
    out_p = os.path.join(MASTER_AUDIT_DIR, out_html_name)
    fig.write_html(out_p, include_plotlyjs="cdn")
    if SHOW_HEAVY_3D_INLINE:
        fig.show(config={"displayModeBar": True, "scrollZoom": True})
    del fig
    gc.collect()
    print(f"  -> Saved Consensus Before/After Audit (open in browser): {out_p}")


print("==========================================================================")
print(" MASTER PIPELINE: FULL-VERIFICATION NASALSEG -> SSM ENGINE                ")
print("==========================================================================")
print(f"  -> Isolated Output   : {RUN_DIR}")
print(f"  -> Raw Labels (RO)   : {LABELS_DIR}")
print(f"  -> Excluded Subjects : {len(ACTIVE_EXCLUDE)}")
print(f"  -> Target Remesh     : pct={TARGET_REMESH_PCT}, adapt={TARGET_REMESH_ADAPTIVITY} (Force={FORCE_REMESH})")
print(f"  -> Compute Switches  : S1={RUN_STAGE_1_REGISTER} | S2={RUN_STAGE_2_REPAIR} | "
      f"S3={RUN_STAGE_3_PHASE0} | S4={RUN_STAGE_4_INIT} | S5={RUN_STAGE_5_OPTIMIZE}")
print(f"  -> Visual Switches   : V1={VIS_STAGE_1} | V2={VIS_STAGE_2} | V3={VIS_STAGE_3} | V4={VIS_STAGE_4} | V5={VIS_STAGE_5}")


# %%
# +
# =========================================================================
# 2A. STAGE 1 COMPUTE: ISOTROPIC RESAMPLING, 6-DOF REGISTRATION & 8MM CUTOFF
#     (Retains exact validated tuning from 02_automated_registration.py;
#      consensus mask generation is deferred to Stage 3 post-repair!)
# =========================================================================
def make_isotropic(image, target_spacing=TARGET_SPACING_MM):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(round(original_size[0] * (original_spacing[0] / target_spacing))),
        int(round(original_size[1] * (original_spacing[1] / target_spacing))),
        int(round(original_size[2] * (original_spacing[2] / target_spacing)))
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing([target_spacing, target_spacing, target_spacing])
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    return resampler.Execute(image)


def pad_image(image, pad_voxels=PAD_VOXELS_REG):
    pad_filter = sitk.ConstantPadImageFilter()
    pad_filter.SetConstant(0)
    pad_filter.SetPadLowerBound([pad_voxels, pad_voxels, pad_voxels])
    pad_filter.SetPadUpperBound([pad_voxels, pad_voxels, pad_voxels])
    return pad_filter.Execute(image)


def keep_largest_component(binary_image):
    cc = sitk.ConnectedComponent(binary_image)
    relabeled = sitk.RelabelComponent(cc)
    return sitk.BinaryThreshold(relabeled, lowerThreshold=1, upperThreshold=1, insideValue=1, outsideValue=0)


def extract_and_clean_mask(full_img, label_id):
    mask = sitk.BinaryThreshold(full_img, lowerThreshold=label_id, upperThreshold=label_id, insideValue=1, outsideValue=0)
    mask = keep_largest_component(mask)
    mask = make_isotropic(mask, target_spacing=TARGET_SPACING_MM)
    mask = pad_image(mask, pad_voxels=PAD_VOXELS_REG)
    return mask


def generate_distance_map(l_mask, r_mask, p_mask):
    combined = sitk.Or(sitk.Or(l_mask, r_mask), p_mask)
    dist_map = sitk.SignedMaurerDistanceMap(combined, squaredDistance=False, useImageSpacing=True)
    return sitk.Cast(dist_map, sitk.sitkFloat32)


def calculate_rigid_registration(fixed_dt, moving_dt):
    initial_transform = sitk.CenteredTransformInitializer(
        fixed_dt, moving_dt, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMeanSquares()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=500, gradientMagnitudeTolerance=1e-8
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(initial_transform, inPlace=False)
    final_transform = reg.Execute(fixed_dt, moving_dt)
    final_metric = reg.GetMetricValue()
    print(f"      -> Finished (Metric={final_metric:.4f}): {reg.GetOptimizerStopConditionDescription()}")
    return final_transform, final_metric


def apply_transform(image, transform, reference_image):
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_image)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    resampler.SetTransform(transform)
    return resampler.Execute(image)


def apply_z_cutoff(sitk_img, subject_str, cutoff_mm=CUTOFF_Z_MM):
    arr = sitk.GetArrayFromImage(sitk_img)
    z_idx_cutoff = int(cutoff_mm / float(sitk_img.GetSpacing()[2]))
    arr[:z_idx_cutoff, :, :] = 0
    clipped_img = sitk.GetImageFromArray(arr)
    clipped_img.CopyInformation(sitk_img)
    return clipped_img


def region_specific_closing(consensus_mask, z_inferior_cutoff=CLOSING_Z_INF_MM,
                            z_superior_cutoff=CLOSING_Z_SUP_MM,
                            radius_inferior=CLOSING_R_INF, radius_superior=CLOSING_R_SUP):
    """Exact 'Three-Layer Cake' regional closing retained from 02_automated_registration.py (invoked in Stage 3)."""
    z_spacing = float(consensus_mask.GetSpacing()[2])
    z_idx_inf = int(z_inferior_cutoff / z_spacing)
    z_idx_sup = int(z_superior_cutoff / z_spacing)
    arr_light = sitk.GetArrayFromImage(consensus_mask)

    closing_inf = sitk.BinaryMorphologicalClosingImageFilter()
    closing_inf.SetKernelRadius([radius_inferior, radius_inferior, radius_inferior])
    closing_inf.SetKernelType(sitk.sitkBall)
    closing_inf.SetForegroundValue(1)
    arr_inf = sitk.GetArrayFromImage(closing_inf.Execute(consensus_mask))

    closing_sup = sitk.BinaryMorphologicalClosingImageFilter()
    closing_sup.SetKernelRadius([radius_superior, radius_superior, radius_superior])
    closing_sup.SetKernelType(sitk.sitkBall)
    closing_sup.SetForegroundValue(1)
    arr_sup = sitk.GetArrayFromImage(closing_sup.Execute(consensus_mask))

    arr_composite = np.copy(arr_light)
    arr_composite[:z_idx_inf, :, :] = arr_inf[:z_idx_inf, :, :]
    arr_composite[z_idx_sup:, :, :] = arr_sup[z_idx_sup:, :, :]

    final_mask = sitk.GetImageFromArray(arr_composite)
    final_mask.CopyInformation(consensus_mask)
    return final_mask


stage1_audit_cache = {}

if RUN_STAGE_1_REGISTER:
    print("\n==========================================================================")
    print(" STAGE 1: ISOTROPIC RESAMPLING, 6-DOF REGISTRATION & 8MM PHARYNX CUTOFF   ")
    print("==========================================================================")
    subject_data, reg_log_rows, project_rows = {}, [], []

    for idx in range(1, 131):
        sid = f"P{idx:03d}"
        if sid in ACTIVE_EXCLUDE:
            continue
        fp = os.path.join(LABELS_DIR, f"{sid}_seg.nrrd")
        if not os.path.exists(fp):
            continue
        try:
            raw_img = sitk.DICOMOrient(sitk.ReadImage(fp), "LPS")
        except Exception:
            continue

        # Read-only orientation & native spacing audit (from Script 01 criteria, zero alteration)
        raw_sp = raw_img.GetSpacing()
        raw_arr = sitk.GetArrayFromImage(raw_img)
        rc_i = np.argwhere(raw_arr == LABEL_RIGHT_CAVITY)
        lc_i = np.argwhere(raw_arr == LABEL_LEFT_CAVITY)
        np_i = np.argwhere(raw_arr == LABEL_NASOPHARYNX)
        if len(rc_i) == 0 or len(lc_i) == 0 or len(np_i) == 0:
            continue
        upright_ok = bool(np.mean(np_i[:, 0]) < 0.5 * (np.mean(rc_i[:, 0]) + np.mean(lc_i[:, 0])))
        lr_ok = bool(np.mean(rc_i[:, 2]) < np.mean(lc_i[:, 2]))

        l_mask = extract_and_clean_mask(raw_img, LABEL_LEFT_CAVITY)
        r_mask = extract_and_clean_mask(raw_img, LABEL_RIGHT_CAVITY)
        p_mask = extract_and_clean_mask(raw_img, LABEL_NASOPHARYNX)
        if sitk.GetArrayViewFromImage(l_mask).max() == 0:
            continue

        if sid == PRIORITY_SUBJECT:
            stage1_audit_cache["iso_sample_id"] = sid
            stage1_audit_cache["iso_raw_img"] = sitk.BinaryThreshold(raw_img, LABEL_RIGHT_CAVITY, LABEL_RIGHT_CAVITY, 1, 0)
            stage1_audit_cache["iso_res_img"] = r_mask

        subject_data[sid] = {
            "left": l_mask, "right": r_mask, "pharynx": p_mask,
            "dt": generate_distance_map(l_mask, r_mask, p_mask),
            "raw_sp": raw_sp, "upright_ok": upright_ok, "lr_ok": lr_ok
        }

    if TARGET_REFERENCE_ID not in subject_data:
        raise ValueError(f"Target Reference {TARGET_REFERENCE_ID} missing from {LABELS_DIR}.")

    fixed_dt = subject_data[TARGET_REFERENCE_ID]["dt"]
    fixed_ref_grid = subject_data[TARGET_REFERENCE_ID]["left"]
    print(f"  -> Aligning {len(subject_data)} raw subjects to {TARGET_REFERENCE_ID}...")

    for sid, data in subject_data.items():
        print(f"  Aligning {sid}...")
        if sid == TARGET_REFERENCE_ID:
            final_tf, metric = sitk.Euler3DTransform(), 0.0
            print("      -> Identity transform (Target Reference).")
        else:
            final_tf, metric = calculate_rigid_registration(fixed_dt, data["dt"])

        quarantined = bool(metric > REG_QUARANTINE_METRIC)
        reg_log_rows.append({
            "Subject": sid,
            "Raw_dx_mm": round(float(data["raw_sp"][0]), 3),
            "Raw_dy_mm": round(float(data["raw_sp"][1]), 3),
            "Raw_dz_mm": round(float(data["raw_sp"][2]), 3),
            "Iso_Spacing_mm": TARGET_SPACING_MM,
            "LPS_Upright_OK": data["upright_ok"],
            "LPS_LR_Order_OK": data["lr_ok"],
            "Reg_Metric": round(float(metric), 4),
            "Quarantined": quarantined
        })
        if quarantined:
            print(f"      [QUARANTINE] Metric {metric:.4f} > {REG_QUARANTINE_METRIC}. Skipped.")
            continue

        for dom, m_im in (("left", data["left"]), ("right", data["right"]), ("pharynx", data["pharynx"])):
            sitk.WriteImage(apply_transform(m_im, final_tf, fixed_ref_grid), os.path.join(INPUT_DIR, f"{sid}_{dom}.nrrd"))
        project_rows.append({
            "subject_id": sid,
            "shape_left": os.path.abspath(os.path.join(INPUT_DIR, f"{sid}_left.nrrd")),
            "shape_right": os.path.abspath(os.path.join(INPUT_DIR, f"{sid}_right.nrrd")),
            "shape_pharynx": os.path.abspath(os.path.join(INPUT_DIR, f"{sid}_pharynx.nrrd"))
        })

    pd.DataFrame(reg_log_rows).to_csv(os.path.join(MASTER_AUDIT_DIR, "stage1_isotropic_and_registration_audit.csv"), index=False)
    if project_rows:
        pd.DataFrame(project_rows).to_excel(os.path.join(INPUT_DIR, "nasal_airway_project.xlsx"), index=False)

    # Accumulate read-only alignment density maps for Checkpoints 1B & 1C (NO consensus mask created here)
    prob_pre_dict = {}
    ref_im = None
    for dom in ("left", "right", "pharynx"):
        flist = [
            f for f in sorted(glob.glob(os.path.join(INPUT_DIR, f"P*_{dom}.nrrd")))
            if os.path.basename(f).split("_")[0] not in ACTIVE_EXCLUDE
        ]
        if not flist:
            continue
        ref_im = sitk.ReadImage(flist[0])
        acc = sitk.Image(ref_im.GetSize(), sitk.sitkFloat32); acc.CopyInformation(ref_im)
        res = sitk.ResampleImageFilter(); res.SetReferenceImage(ref_im); res.SetInterpolator(sitk.sitkNearestNeighbor); res.SetDefaultPixelValue(0.0)
        for fp in flist:
            acc = sitk.Add(acc, sitk.Cast(res.Execute(sitk.ReadImage(fp)), sitk.sitkFloat32))
        prob_pre_dict[dom] = sitk.GetArrayFromImage(sitk.Multiply(acc, 1.0 / len(flist)))

    # Capture pre-cutoff pharynx density for Checkpoint 1C, then apply universal 8.0 mm guillotine
    stage1_audit_cache["pharynx_prob_pre_cut"] = prob_pre_dict["pharynx"].copy() if "pharynx" in prob_pre_dict else None
    p_files = sorted(glob.glob(os.path.join(INPUT_DIR, "P*_pharynx.nrrd")))
    for fp in p_files:
        sitk.WriteImage(apply_z_cutoff(sitk.ReadImage(fp), os.path.basename(fp), CUTOFF_Z_MM), fp)

    if "pharynx" in prob_pre_dict and ref_im is not None:
        z_cut_idx = int(CUTOFF_Z_MM / float(ref_im.GetSpacing()[2]))
        post_p = prob_pre_dict["pharynx"].copy()
        post_p[:z_cut_idx, :, :] = 0.0
        prob_pre_dict["pharynx"] = post_p

    stage1_audit_cache.update(prob_pre=prob_pre_dict, ref_img=ref_im)
    print(f"  [SUCCESS] Stage 1 Completed: {len(project_rows)} aligned subjects saved | {len(p_files)} pharynx masks cut at {CUTOFF_Z_MM}mm.")
else:
    print("\n--- STAGE 1 COMPUTE SKIPPED (Using cached masks in processed_domains/) ---")

target_patients = discover_active_subjects()
total_targets = len(target_patients)
print(f"  -> Active Subjects Discovered: {total_targets} ({target_patients[:8]}{'...' if total_targets > 8 else ''})")


# %%
# +
# =========================================================================
# 2B. STAGE 1 VERIFICATION CHECKPOINTS (1A ISOTROPIC, 1B DENSITY, 1C CUTOFF)
#     (Consensus mask verification moved exclusively to Stage 3 post-repair)
# =========================================================================
def run_stage1_verification_visuals():
    print("\n--- STAGE 1 VISUAL VERIFICATION SUITE (Checkpoints 1A - 1C) ---")

    # --- CHECKPOINT 1A: ISOTROPIC VOXEL & 6-DOF REGISTRATION AUDIT ---
    s1_csv = os.path.join(MASTER_AUDIT_DIR, "stage1_isotropic_and_registration_audit.csv")
    if os.path.exists(s1_csv):
        df_s1 = pd.read_csv(s1_csv)
        fig_iso = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Native CT Spacing (dx, dy, dz) vs. 0.5 mm Target", "6-DOF Registration Metric (Quarantine > 15.0)"]
        )
        fig_iso.add_trace(go.Box(y=df_s1["Raw_dx_mm"], name="Native dx", marker_color="royalblue"), row=1, col=1)
        fig_iso.add_trace(go.Box(y=df_s1["Raw_dy_mm"], name="Native dy", marker_color="mediumseagreen"), row=1, col=1)
        fig_iso.add_trace(go.Box(y=df_s1["Raw_dz_mm"], name="Native dz", marker_color="darkorange"), row=1, col=1)
        fig_iso.add_hline(y=TARGET_SPACING_MM, line_dash="dash", line_color="red", annotation_text="Target 0.5mm Iso", row=1, col=1)

        df_s1_s = df_s1.sort_values("Reg_Metric", ascending=False)
        fig_iso.add_trace(go.Bar(
            x=df_s1_s["Subject"], y=df_s1_s["Reg_Metric"],
            marker_color=np.where(df_s1_s["Quarantined"], "crimson", "steelblue"), name="MeanSquares Metric"
        ), row=1, col=2)
        fig_iso.add_hline(y=REG_QUARANTINE_METRIC, line_dash="dash", line_color="crimson", annotation_text="Quarantine=15.0", row=1, col=2)
        fig_iso.update_layout(title="Checkpoint 1A-1: Cohort Native Spacing & 6-DOF Registration Metrics", height=440, showlegend=False)
        fig_iso.write_html(os.path.join(MASTER_AUDIT_DIR, "stage1_chk1A_spacing_and_reg_metrics.html"), include_plotlyjs="cdn")
        fig_iso.show(config={"displayModeBar": True})

        bad_orient = df_s1[(~df_s1["LPS_Upright_OK"]) | (~df_s1["LPS_LR_Order_OK"])]
        print(f"  [1A ORIENTATION AUDIT] LPS Upright & L/R Order Valid: {len(df_s1) - len(bad_orient)}/{len(df_s1)} "
              f"{'(Flags: ' + str(bad_orient['Subject'].tolist()) + ')' if not bad_orient.empty else '(ALL CLEAN)'}")

    # Before vs. After Isotropic Resampling Physical-mm Slice Comparison on PRIORITY_SUBJECT
    raw_seg_p = os.path.join(LABELS_DIR, f"{PRIORITY_SUBJECT}_seg.nrrd")
    reg_iso_p = os.path.join(INPUT_DIR, f"{PRIORITY_SUBJECT}_right.nrrd")
    if "iso_raw_img" in stage1_audit_cache and "iso_res_img" in stage1_audit_cache:
        im_raw_s, im_iso_s = stage1_audit_cache["iso_raw_img"], stage1_audit_cache["iso_res_img"]
    elif os.path.exists(raw_seg_p) and os.path.exists(reg_iso_p):
        im_full = sitk.DICOMOrient(sitk.ReadImage(raw_seg_p), "LPS")
        im_raw_s = sitk.BinaryThreshold(im_full, LABEL_RIGHT_CAVITY, LABEL_RIGHT_CAVITY, 1, 0)
        im_iso_s = sitk.ReadImage(reg_iso_p)
    else:
        im_raw_s, im_iso_s = None, None

    if im_raw_s is not None and im_iso_s is not None:
        a_r, a_i = sitk.GetArrayFromImage(im_raw_s) > 0, sitk.GetArrayFromImage(im_iso_s) > 0
        sp_r, sp_i = im_raw_s.GetSpacing(), im_iso_s.GetSpacing()
        xr_m = int(np.median(np.where(a_r)[2])) if np.any(a_r) else a_r.shape[2] // 2
        xi_m = int(np.median(np.where(a_i)[2])) if np.any(a_i) else a_i.shape[2] // 2
        sl_r = a_r[:, :, xr_m].astype(np.uint8)
        sl_i = a_i[:, :, xi_m].astype(np.uint8)

        fig_sl = make_subplots(
            rows=1, cols=2,
            subplot_titles=[
                f"BEFORE: Raw Native Grid ({PRIORITY_SUBJECT} Right)<br><sup>Spacing=({sp_r[0]:.2f}, {sp_r[1]:.2f}, {sp_r[2]:.2f}) mm | Shape={sl_r.shape}</sup>",
                f"AFTER: Isotropic 0.5mm + Padded Grid ({PRIORITY_SUBJECT} Right)<br><sup>Spacing=({sp_i[0]:.2f}, {sp_i[1]:.2f}, {sp_i[2]:.2f}) mm | Shape={sl_i.shape}</sup>"
            ]
        )
        fig_sl.add_trace(go.Heatmap(
            z=sl_r, x=np.arange(sl_r.shape[1]) * sp_r[1], y=np.arange(sl_r.shape[0]) * sp_r[2],
            colorscale=[[0, "black"], [1, "mediumseagreen"]], showscale=False
        ), row=1, col=1)
        fig_sl.add_trace(go.Heatmap(
            z=sl_i, x=np.arange(sl_i.shape[1]) * sp_i[1], y=np.arange(sl_i.shape[0]) * sp_i[2],
            colorscale=[[0, "black"], [1, "mediumseagreen"]], showscale=False
        ), row=1, col=2)
        fig_sl.update_yaxes(scaleanchor="x", scaleratio=1, title_text="Physical Z [mm]", row=1, col=1)
        fig_sl.update_xaxes(title_text="Physical Y [mm]", row=1, col=1)
        fig_sl.update_yaxes(scaleanchor="x2", scaleratio=1, title_text="Physical Z [mm]", row=1, col=2)
        fig_sl.update_xaxes(title_text="Physical Y [mm]", row=1, col=2)
        fig_sl.update_layout(title=f"Checkpoint 1A-2: Isotropic Voxel Conversion Verification ({PRIORITY_SUBJECT})", height=480)
        fig_sl.write_html(os.path.join(MASTER_AUDIT_DIR, "stage1_chk1A_isotropic_slice_compare.html"), include_plotlyjs="cdn")
        fig_sl.show(config={"displayModeBar": True})

    # --- CHECKPOINT 1B: 3-PLANE REGISTRATION DENSITY HEATMAP (ALIGNMENT AUDIT ONLY) ---
    prob_pre = stage1_audit_cache.get("prob_pre")
    ref_im = stage1_audit_cache.get("ref_img")
    if prob_pre is None and target_patients:
        prob_pre = {}
        ref_fp = os.path.join(INPUT_DIR, f"{target_patients[0]}_right.nrrd")
        if os.path.exists(ref_fp):
            ref_im = sitk.ReadImage(ref_fp)
            sh = sitk.GetArrayFromImage(ref_im).shape
            for dom in domain_order:
                acc = np.zeros(sh, dtype=np.float32); cnt = 0
                for p in target_patients:
                    fp = os.path.join(INPUT_DIR, f"{p}_{dom}.nrrd")
                    if os.path.exists(fp):
                        im = sitk.ReadImage(fp)
                        if im.GetSize() != ref_im.GetSize():
                            im = sitk.Resample(im, ref_im, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, sitk.sitkUInt8)
                        acc += (sitk.GetArrayFromImage(im) > 0).astype(np.float32); cnt += 1
                if cnt > 0:
                    prob_pre[dom] = acc / float(cnt)

    if prob_pre:
        render_3plane_population_density_heatmap(
            prob_pre, f"Checkpoint 1B: Pre-Repair Registered Alignment Density (N={total_targets})",
            "stage1_chk1B_registration_density_heatmap.html", threshold=CONSENSUS_THRESHOLD
        )

    # --- CHECKPOINT 1C: 8.0 MM UNIVERSAL PHARYNX CUTOFF AUDIT ---
    p_pre_cut = stage1_audit_cache.get("pharynx_prob_pre_cut")
    p_post_cut = prob_pre.get("pharynx") if prob_pre else None
    if p_post_cut is not None and ref_im is not None and p_pre_cut is not None:
        z_cut_idx = int(CUTOFF_Z_MM / float(ref_im.GetSpacing()[2]))
        fig_cut = make_subplots(rows=1, cols=2, subplot_titles=["Pharynx Density BEFORE 8mm Guillotine", "Pharynx Density AFTER 8mm Guillotine"])
        fig_cut.add_trace(go.Heatmap(z=np.max(p_pre_cut, axis=2), colorscale="Turbo", zmin=0, zmax=1, showscale=False), row=1, col=1)
        fig_cut.add_hline(y=z_cut_idx, line_dash="dash", line_color="red", annotation_text=f"Cut Z={CUTOFF_Z_MM}mm (idx={z_cut_idx})", row=1, col=1)
        fig_cut.add_trace(go.Heatmap(z=np.max(p_post_cut, axis=2), colorscale="Turbo", zmin=0, zmax=1), row=1, col=2)
        fig_cut.add_hline(y=z_cut_idx, line_dash="dash", line_color="red", annotation_text="Flat Outlet Plane", row=1, col=2)
        fig_cut.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1); fig_cut.update_yaxes(scaleanchor="x2", scaleratio=1, row=1, col=2)
        fig_cut.update_layout(title="Checkpoint 1C: Universal 8.0 mm Pharynx Outlet Guillotine Verification", height=450)
        fig_cut.write_html(os.path.join(MASTER_AUDIT_DIR, "stage1_chk1C_pharynx_cutoff.html"), include_plotlyjs="cdn")
        fig_cut.show(config={"displayModeBar": True})


if VIS_STAGE_1:
    run_stage1_verification_visuals()

# %%
# +
# =========================================================================
# 3A. STAGE 2 COMPUTE: PATIENT-INTRINSIC CHOANA, PERF, BITE & BUBBLE ENGINE
#     (Runs BEFORE consensus mask generation — zero circularity!)
# =========================================================================
SEAL_PRESETS = {
    "light":  {"overlap_iters": 1, "collar_width_px": 2.5, "weld_lat_reach_vox": 5.0, "max_bridge_vox": 4, "patch_half_thick": 1, "seam_close_radius": 1, "seam_zone_dilate": 1, "second_pass": False},
    "medium": {"overlap_iters": 2, "collar_width_px": 3.0, "weld_lat_reach_vox": 5.5, "max_bridge_vox": 5, "patch_half_thick": 1, "seam_close_radius": 2, "seam_zone_dilate": 2, "second_pass": False},
    "strong": {"overlap_iters": 2, "collar_width_px": 3.5, "weld_lat_reach_vox": 6.5, "max_bridge_vox": 6, "patch_half_thick": 1, "seam_close_radius": 2, "seam_zone_dilate": 2, "second_pass": True},
}
SEAL_CFG = dict(SEAL_PRESETS[SEAL_INTENSITY])

# --- UPDATED CELL 3A THRESHOLD CONSTANTS ---
SUPERIOR_CUT_MIN_VOX, SUPERIOR_CUT_MAX_VOX, ARCH_RELAX_VOX = 2, 4, 2.5
MIN_ROOF_AREA_MM2, MIN_ROOF_DEPTH_MM, MIN_ROOF_SHOULDER_PROM_MM = 4.5, 2.5, 1.8
MIN_ROOF_FLANK_ROWS, MIN_ROOF_CENTROID_Z_NORM = 3, 0.58
MAX_ROOF_CHORD_SLOPE, MIN_MOUTH_OPEN_FULL_FRAC, MIN_BITE_OPEN_FULL_FRAC, FLOOR_CUTOFF_Z_FRAC = 1.15, 0.55, 0.45, 0.42
# High-crown gentle-slope roof-bite rescue (catches P075 L / P012 while blocking Slope>=1.0 choanal drop-offs)
CROWN_ROOF_MAX_SLOPE = 0.75
CROWN_ROOF_MIN_Z_NORM = 0.72
CROWN_ROOF_MIN_SH_PROM_MM = 0.4
CROWN_ROOF_MIN_DEPTH_MM = 2.0

VALVE_Z_LO_FRAC, VALVE_Z_HI_FRAC, VALVE_Y_MAX_FRAC = 0.04, 0.70, 0.45
MIN_VALVE_AREA_MM2, MIN_VALVE_DEPTH_MM, MIN_VALVE_LOW_PROM_MM, MIN_VALVE_HIGH_PROM_MM = 4.0, 2.2, 2.0, 1.4
MAX_VALVE_CHORD_TILT = 1.15
# Slope-invariant anterior valve collapse rule (catches sloped-bridge bites like P085/P082/P027/P128/P084;
# lower SLOPED_VALVE_MIN_DEPTH_MM to 2.5 if you also want shallower vestibule notches like P107/P091 filled)
SLOPED_VALVE_MIN_DEPTH_MM = 3.2
SLOPED_VALVE_MIN_LOW_PROM_MM = 5.0
SLOPED_VALVE_MAX_TILT = 0.85  # Raised from 0.65 to capture 0.70 sloped-bridge collapses like P001_R


def make_spherical_selem(radius):
    r = max(1, int(radius))
    zz, yy, xx = np.ogrid[-r:r+1, -r:r+1, -r:r+1]
    return (zz**2 + yy**2 + xx**2) <= (r**2)


def make_disk_selem_2d(radius):
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r:r+1, -r:r+1]
    return (yy**2 + xx**2) <= (r**2)


def compute_betti_3d_exact(arr_bin):
    fg = (arr_bin > 0)
    if not np.any(fg):
        return 0, 0, 0, 0
    _, b0 = label(fg, return_num=True, connectivity=3)
    padded_bg = np.pad(~fg, pad_width=1, mode="constant", constant_values=True)
    _, n_bg = label(padded_bg, return_num=True, connectivity=1)
    b2 = max(0, int(n_bg) - 1)
    chi = int(euler_number(fg, connectivity=3))
    return int(b0), int(b0 + b2 - chi), b2, chi


def upper_convex_hull_1d(xs, ys):
    hull = []
    for x_val, y_val in zip(xs, ys):
        pt = (float(x_val), float(y_val))
        while len(hull) >= 2:
            x1, y1 = hull[-2]; x2, y2 = hull[-1]; x3, y3 = pt
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) >= 0.0:
                hull.pop()
            else:
                break
        hull.append(pt)
    return np.array([p[0] for p in hull], dtype=np.float64), np.array([p[1] for p in hull], dtype=np.float64)


def _write_slab_avoiding_neighbors(arr_out, grafted_mask, aux_mask, zi, yi, x0, x1,
                                   med_is_min, arr_other_cav, arr_pharynx, max_nudge=4):
    X = arr_out.shape[2]
    x0 = max(0, min(int(x0), X - 1))
    x1 = max(x0 + 1, min(int(x1), X))
    lat_dir = 1 if med_is_min else -1

    def _is_clear(a, b):
        if a < 0 or b > X or b <= a:
            return False
        if arr_other_cav is not None and np.any(arr_other_cav[zi, yi, a:b] > 0):
            return False
        if arr_pharynx is not None and np.any(arr_pharynx[zi, yi, a:b] > 0):
            return False
        return True

    best_a, best_b = x0, x1
    if not _is_clear(x0, x1):
        found = False
        for shift in range(1, max_nudge + 1):
            na, nb = x0 + shift * lat_dir, x1 + shift * lat_dir
            if _is_clear(na, nb):
                best_a, best_b, found = na, nb, True
                break
        if not found:
            na = max(0, min(x0 + lat_dir, X - 1))
            best_a, best_b = na, max(na + 1, min(x1 + lat_dir, X))

    wrote = False
    for xc in range(best_a, best_b):
        if (arr_other_cav is not None and arr_other_cav[zi, yi, xc] > 0) or (arr_pharynx is not None and arr_pharynx[zi, yi, xc] > 0):
            continue
        if arr_out[zi, yi, xc] == 0:
            arr_out[zi, yi, xc] = 1
            grafted_mask[zi, yi, xc] = 1
            if aux_mask is not None:
                aux_mask[zi, yi, xc] = 1
            wrote = True
    return wrote


def fit_septal_reference_surface(arr_raw, domain):
    z_occ, y_occ, x_occ = np.where(arr_raw > 0)
    if len(z_occ) == 0:
        return np.zeros(arr_raw.shape[:2], dtype=np.float32), (domain == "left")
    z_p75, z_p25 = np.percentile(z_occ, 75), np.percentile(z_occ, 25)
    x_top, x_mid = np.median(x_occ[z_occ >= z_p75]), np.median(x_occ[(z_occ >= z_p25) & (z_occ < z_p75)])
    med_min = bool(x_top < x_mid) if abs(x_top - x_mid) > 1.0 else (domain == "left")
    zy_z, zy_y = np.where(np.any(arr_raw > 0, axis=2))
    x_edge = np.argmax(arr_raw[zy_z, zy_y, :] > 0, axis=1).astype(np.float64) if med_min else (arr_raw.shape[2] - 1 - np.argmax(arr_raw[zy_z, zy_y, ::-1] > 0, axis=1)).astype(np.float64)
    z_m, z_s = float(np.mean(zy_z)), max(float(np.std(zy_z)), 1.0)
    y_m, y_s = float(np.mean(zy_y)), max(float(np.std(zy_y)), 1.0)
    zn, yn, w = (zy_z - z_m) / z_s, (zy_y - y_m) / y_s, np.where(zy_z >= z_p75, 4.0, 1.0)
    A1 = np.column_stack([np.ones_like(zn), zn, yn])
    inl = (x_edge <= np.percentile(x_edge, 65)) if med_min else (x_edge >= np.percentile(x_edge, 35))
    if int(np.sum(inl)) < 25:
        inl = np.ones_like(x_edge, dtype=bool)
    c1 = np.zeros(3)
    for tol in (6.0, 3.5, 2.5):
        wc = w[inl]
        c1, _, _, _ = np.linalg.lstsq(A1[inl] * wc[:, None], x_edge[inl] * wc, rcond=None)
        ld = (x_edge - (A1 @ c1)) if med_min else ((A1 @ c1) - x_edge)
        nm = (ld >= -3.5) & (ld <= tol)
        if int(np.sum(nm)) >= 25:
            inl = nm
    zn_i, yn_i, x_i, w_i = zn[inl], yn[inl], x_edge[inl], w[inl]
    A2 = np.column_stack([np.ones_like(zn_i), zn_i, yn_i, zn_i**2, yn_i**2, zn_i * yn_i])
    Aw = A2 * w_i[:, None]
    c2 = np.linalg.solve(Aw.T @ Aw + np.diag([0.0, 0.0, 0.0, 25.0, 25.0, 25.0]), Aw.T @ (x_i * w_i))
    gz, gy = np.meshgrid(np.arange(arr_raw.shape[0], dtype=np.float64), np.arange(arr_raw.shape[1], dtype=np.float64), indexing="ij")
    gzn, gyn = (gz - z_m) / z_s, (gy - y_m) / y_s
    X_pl = c1[0] + c1[1] * gzn + c1[2] * gyn
    X_qd = c2[0] + c2[1] * gzn + c2[2] * gyn + c2[3] * gzn**2 + c2[4] * gyn**2 + c2[5] * gzn * gyn
    return np.clip(X_pl + np.clip(X_qd - X_pl, -3.5, 3.5), 0.0, float(arr_raw.shape[2] - 1)).astype(np.float32), med_min


def detect_septal_offset_cut_depth(arr_raw, X_sep, med_min, min_depth=3, max_depth=8):
    zv, yv, xv = np.where(arr_raw > 0)
    if len(xv) == 0:
        return min_depth
    dv = (xv.astype(np.float32) - X_sep[zv, yv]) if med_min else (X_sep[zv, yv] - xv.astype(np.float32))
    d_max = max(max_depth + 4, int(np.ceil(np.percentile(dv, 98))))
    sm = ndimage.gaussian_filter1d(np.bincount(np.clip(np.round(dv).astype(int), 0, d_max), minlength=d_max + 1).astype(np.float64), sigma=1.0, mode="nearest")
    dA = np.diff(sm)
    peak_d = int(np.argmax(sm[:min(6, len(sm) - 1) + 1]))
    for i in range(1, min(6, len(sm) - 1)):
        if dA[i - 1] > 0.0 and dA[i] <= 0.0:
            peak_d = i; break
    cut_d = None
    for i in range(max(peak_d + 1, min_depth), min(max_depth, len(dA) - 1) + 1):
        if dA[i - 1] < 0.0 and dA[i] >= 0.0:
            cut_d = i; break
    if cut_d is None:
        lo, hi = min(max(peak_d + 2, min_depth), len(sm) - 1), min(max_depth + 1, len(sm))
        cut_d = lo + int(np.argmin(sm[lo:hi])) if hi > lo else min_depth
    return int(np.clip(cut_d, min_depth, max_depth))


def detect_superior_cut_depth(arr, X_sep, med_min, z_start, min_depth=SUPERIOR_CUT_MIN_VOX, max_depth=SUPERIOR_CUT_MAX_VOX):
    zv, yv, xv = np.where(arr[z_start:, :, :] > 0)
    if len(xv) == 0:
        return min_depth
    zv = zv + z_start
    dv = (xv.astype(np.float32) - X_sep[zv, yv]) if med_min else (X_sep[zv, yv] - xv.astype(np.float32))
    d_max = max(max_depth + 4, int(np.ceil(np.percentile(dv, 98))))
    sm = ndimage.gaussian_filter1d(np.bincount(np.clip(np.round(dv).astype(int), 0, d_max), minlength=d_max + 1).astype(np.float64), sigma=0.8, mode="nearest")
    dA = np.diff(sm)
    peak_d = int(np.argmax(sm[:min(4, len(sm) - 1) + 1]))
    for i in range(1, min(4, len(sm) - 1)):
        if dA[i - 1] > 0.0 and dA[i] <= 0.0:
            peak_d = i; break
    cut_d = None
    for i in range(max(peak_d + 1, min_depth), min(max_depth, len(dA) - 1) + 1):
        if dA[i - 1] < 0.0 and dA[i] >= 0.0:
            cut_d = i; break
    if cut_d is None:
        lo, hi = min(max(peak_d + 1, min_depth), len(sm) - 1), min(max_depth + 1, len(sm))
        cut_d = lo + int(np.argmin(sm[lo:hi])) if hi > lo else min_depth
    return int(np.clip(cut_d, min_depth, max_depth))


def detect_ant_is_min_y(arr_cur, arr_pharynx):
    _, cy, _ = np.where(arr_cur > 0)
    if len(cy) == 0:
        return True
    if arr_pharynx is not None and np.max(arr_pharynx) > 0:
        _, py, _ = np.where(arr_pharynx > 0)
        if len(py) > 0:
            return bool(np.median(py) > np.median(cy))
    cz, _, _ = np.where(arr_cur > 0)
    return bool(np.min(cz[cy <= np.percentile(cy, 25)]) <= np.min(cz[cy >= np.percentile(cy, 75)]))


def count_2d_enclosed_holes(binary_2d, use_closing=True, min_px=4, max_px=15000):
    b2d = (binary_2d > 0)
    if not np.any(b2d):
        return np.zeros_like(b2d, dtype=bool), 0
    base = ndimage.binary_closing(b2d, structure=np.ones((3, 3), dtype=bool)) if use_closing else b2d
    holes = ndimage.binary_fill_holes(base) & (~base)
    if not np.any(holes):
        return np.zeros_like(b2d, dtype=bool), 0
    lbl, nc = label(holes, return_num=True, connectivity=2)
    kept, nk = np.zeros_like(b2d, dtype=bool), 0
    for cid in range(1, nc + 1):
        cm = (lbl == cid)
        if min_px <= int(np.sum(cm)) <= max_px:
            kept |= cm; nk += 1
    return kept, nk


def repair_flat_choana_backstop(arr_out, arr_raw, arr_pharynx, arr_other_cav,
                                subject_id, domain, wall_thickness=3, verbose=False):
    Z, Y, X = arr_out.shape
    cho_mask = np.zeros_like(arr_out, dtype=np.uint8)
    if arr_pharynx is None or np.max(arr_pharynx) == 0 or np.max(arr_raw) == 0:
        return cho_mask, False
    raw_b, pha_b = (arr_raw > 0), (arr_pharynx > 0)
    _, cy, _ = np.where(raw_b); _, py, _ = np.where(pha_b)
    if len(cy) == 0 or len(py) == 0:
        return cho_mask, False
    post_step = 1 if float(np.median(py)) > float(np.median(cy)) else -1
    touch = np.zeros_like(raw_b)
    for sh in range(0, 7):
        shifted = pha_b if sh == 0 else np.zeros_like(pha_b)
        if sh > 0:
            if post_step == 1:
                shifted[:, :-sh, :] = pha_b[:, sh:, :]
            else:
                shifted[:, sh:, :] = pha_b[:, :-sh, :]
        hit = raw_b & shifted
        if np.any(hit):
            touch |= hit
            if int(np.sum(touch)) >= 30 and sh >= 2:
                break
    if int(np.sum(touch)) < 8:
        return cho_mask, False

    tz, ty, tx = np.where(touch)
    y_med = float(np.median(ty))
    inl = np.abs(ty - y_med) <= 6.0
    if int(np.sum(inl)) >= 8:
        tz, ty, tx = tz[inl], ty[inl], tx[inl]
    y_plane = np.full((Z, X), y_med, dtype=np.float32)
    if len(tz) >= 12 and np.std(tz) > 1.0 and np.std(tx) > 1.0:
        z_m, x_m = float(np.mean(tz)), float(np.mean(tx))
        A = np.column_stack([np.ones_like(tz, dtype=np.float64), tz - z_m, tx - x_m])
        co, _, _, _ = np.linalg.lstsq(A, ty.astype(np.float64), rcond=None)
        tight = np.abs(ty.astype(np.float64) - (A @ co)) <= 3.0
        if int(np.sum(tight)) >= 12:
            co, _, _, _ = np.linalg.lstsq(A[tight], ty[tight].astype(np.float64), rcond=None)
        gz, gx = np.meshgrid(np.arange(Z, dtype=np.float32), np.arange(X, dtype=np.float32), indexing="ij")
        y_plane = np.clip(float(co[0]) + float(np.clip(co[1], -0.35, 0.35)) * (gz - z_m) + float(np.clip(co[2], -0.35, 0.35)) * (gx - x_m), 0.0, float(Y - 1))

    y_lo, y_hi = max(0, int(np.floor(np.min(y_plane))) - 6), min(Y, int(np.ceil(np.max(y_plane))) + 7)
    d_pha = (np.arange(y_lo, y_hi, dtype=np.float32)[None, :, None] - y_plane[:, None, :]) * float(post_step)
    pha_xz = np.any(pha_b[:, y_lo:y_hi, :] & (d_pha >= -1.0) & (d_pha <= 5.0), axis=1)
    cav_xz = np.any(raw_b[:, y_lo:y_hi, :] & (d_pha <= 1.0) & (d_pha >= -5.0), axis=1)
    if not np.any(pha_xz) or not np.any(cav_xz):
        return cho_mask, False

    forb_xz = np.zeros((Z, X), dtype=bool)
    if arr_other_cav is not None and arr_other_cav.shape == arr_raw.shape:
        oxz = np.any((arr_other_cav[:, y_lo:y_hi, :] > 0) & (d_pha <= 2.0) & (d_pha >= -6.0), axis=1)
        if np.any(oxz):
            forb_xz = ndimage.binary_dilation(oxz, iterations=1)

    pha_zone = ndimage.binary_dilation(pha_xz, iterations=2)
    lbl_c, n_c = label(cav_xz & pha_zone & (~forb_xz), return_num=True, connectivity=2)
    clean_core = np.zeros((Z, X), dtype=bool)
    for cid in range(1, n_c + 1):
        cm = (lbl_c == cid)
        if int(np.sum(cm)) >= 8:
            clean_core |= cm
    if int(np.sum(clean_core)) < 12:
        return cho_mask, False

    cz_c, cx_c = np.where(clean_core)
    b_xz = np.zeros((Z, X), dtype=bool)
    b_xz[int(np.min(cz_c)):int(np.max(cz_c)) + 1, int(np.min(cx_c)):int(np.max(cx_c)) + 1] = True
    seed = clean_core | (pha_xz & b_xz & (~forb_xz))
    try:
        hull_xz = convex_hull_image(seed)
    except Exception:
        hull_xz = ndimage.binary_fill_holes(ndimage.binary_closing(seed, structure=make_disk_selem_2d(4)))

    added = 0
    for zi, xi in zip(*np.where(hull_xz & pha_zone & (~forb_xz))):
        yc = int(np.clip(round(float(y_plane[zi, xi])), 0, Y - 1))
        tries = 0
        while 0 <= yc < Y and pha_b[zi, yc, xi] and tries < 3:
            yc -= post_step; tries += 1
        yn = yc + post_step
        if 0 <= yn < Y and not pha_b[zi, yn, xi] and 0 <= yn + post_step < Y and pha_b[zi, yn + post_step, xi]:
            yc = yn
        for k in range(int(wall_thickness)):
            y_cur = yc - k * post_step
            if not (0 <= y_cur < Y) or pha_b[zi, y_cur, xi] or (arr_other_cav is not None and arr_other_cav[zi, y_cur, xi] > 0):
                continue
            if arr_out[zi, y_cur, xi] == 0:
                arr_out[zi, y_cur, xi] = 1; cho_mask[zi, y_cur, xi] = 1; added += 1
    return cho_mask, (added > 0)


def repair_oblique_45_hinge_pass(arr_out, grafted_mask, hinge_corridor_3d,
                                 arr_other_cav, arr_pharynx, sign_mode, seal_cfg, subject_id, domain, verbose=False):
    Z, Y, X = arr_out.shape
    u_size = ((Z + X - 1) // 2) + 1
    zv, yv, xv = np.where((arr_out > 0) & hinge_corridor_3d)
    if len(zv) == 0:
        return 0
    ub = (zv + xv) // 2 if sign_mode > 0 else (zv - xv + (X - 1)) // 2
    proj = np.zeros((u_size, Y), dtype=bool); proj[ub, yv] = True
    holes, _ = count_2d_enclosed_holes(proj, True, 3, 4000)
    if not np.any(holes):
        return 0
    sx_arr, cx_arr = np.zeros((u_size, Y), dtype=np.float64), np.zeros((u_size, Y), dtype=np.int32)
    np.add.at(sx_arr, (ub, yv), xv.astype(np.float64)); np.add.at(cx_arr, (ub, yv), 1)
    mx = np.divide(sx_arr, np.maximum(cx_arr, 1))
    safe_z = ndimage.binary_dilation(hinge_corridor_3d, iterations=1)
    selem_2d = np.ones((3, 3), dtype=bool)
    lbl_d, n_d = label(holes, return_num=True, connectivity=2)
    n_p = 0
    for did in range(1, n_d + 1):
        hm = (lbl_d == did); hu, hy = np.where(hm)
        rim = ndimage.binary_dilation(hm, structure=selem_2d, iterations=2) & (~hm) & proj
        if int(np.sum(rim)) < 5:
            continue
        ru, ry = np.where(rim)
        if not (np.any(ru < np.mean(hu)) and np.any(ru > np.mean(hu)) and np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy))):
            continue
        vr = rim & (cx_arr > 0)
        if int(np.sum(vr)) < 4 or float(np.std(mx[vr])) > 5.5:
            continue
        _, nni = ndimage.distance_transform_edt(~vr, return_indices=True)
        ix = ndimage.gaussian_filter(mx[nni[0], nni[1]], sigma=1.2)
        wrote = False
        for ui, yi in zip(*np.where(ndimage.binary_dilation(hm, structure=selem_2d, iterations=int(seal_cfg["overlap_iters"])) & (hm | rim))):
            xc = int(round(float(ix[ui, yi])))
            for ue in (2 * ui, 2 * ui + 1):
                for dx in (-1, 0, 1):
                    x_c = xc + dx
                    z_c = (ue - x_c) if sign_mode > 0 else (ue - (X - 1) + x_c)
                    if 0 <= z_c < Z and 0 <= x_c < X and safe_z[z_c, yi, x_c]:
                        if (arr_other_cav is not None and arr_other_cav[z_c, yi, x_c] > 0) or (arr_pharynx is not None and arr_pharynx[z_c, yi, x_c] > 0):
                            continue
                        if arr_out[z_c, yi, x_c] == 0:
                            arr_out[z_c, yi, x_c] = 1; grafted_mask[z_c, yi, x_c] = 1; wrote = True
        if wrote:
            n_p += 1
    return n_p


def repair_superior_roof_bites(arr_out, grafted_mask, X_sep, med_is_min, d_grid,
                               arr_other_cav, arr_pharynx, spacing, subject_id, domain, verbose=False):
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    px_area, yz_px = sy * sz, 0.5 * (sy + sz)
    Z, Y, X = arr_out.shape
    rm3, rm2 = np.zeros_like(arr_out, dtype=np.uint8), np.zeros((Z, Y), dtype=bool)
    meta = {"n_bites": 0, "area_mm2": 0.0, "max_depth_mm": 0.0, "max_mouth_mm": 0.0, "sup_cut_vox": -1}
    z_all = np.where(arr_out > 0)[0]
    if len(z_all) == 0:
        return rm3, rm2, meta
    z_min, z_max = int(np.min(z_all)), int(np.max(z_all))
    z_span = max(1, z_max - z_min)
    z_floor = z_min + int(FLOOR_CUTOFF_Z_FRAC * z_span)
    d_cut_s = detect_superior_cut_depth(arr_out, X_sep, med_is_min, z_min + int(0.45 * z_span))
    meta["sup_cut_vox"] = d_cut_s

    z_nv = (np.arange(Z, dtype=np.float32) - float(z_min)) / float(z_span)
    arch_r = np.clip((z_nv - 0.78) / 0.10, 0.0, 1.0)
    d_lim = (float(d_cut_s) + ARCH_RELAX_VOX * arch_r)[:, None, None]
    sup_peel = (arr_out > 0) & (d_grid >= -3.0) & (d_grid <= d_lim)
    wld_band = (arr_out > 0) & (d_grid >= -4.0) & (d_grid <= (d_lim + 2.5))
    pm_raw = np.any(sup_peel, axis=2)
    if int(np.sum(pm_raw)) < 80:
        return rm3, rm2, meta
    lm, nm = label(pm_raw, return_num=True, connectivity=2)
    pm = (lm == (int(np.argmax([int(np.sum(lm == i)) for i in range(1, nm + 1)])) + 1)) if nm > 1 else pm_raw
    rep_full = ndimage.binary_fill_holes(np.any(arr_out > 0, axis=2))
    ys_v = np.where(np.any(pm, axis=0))[0]
    if len(ys_v) < 10:
        return rm3, rm2, meta
    z_rf = np.full(Y, -1.0); z_rv = (Z - 1) - np.argmax(pm[::-1, ys_v], axis=0); z_rf[ys_v] = z_rv
    hy, hz = upper_convex_hull_1d(ys_v, z_rv)
    zh = np.interp(np.arange(Y, dtype=np.float64), hy, hz)
    uh = (np.arange(Z, dtype=np.float64)[:, None] <= np.floor(zh[None, :])) & (np.arange(Z, dtype=np.float64)[:, None] >= float(z_floor)) & ((np.arange(Y) >= ys_v[0]) & (np.arange(Y) <= ys_v[-1]))[None, :]
    bays = uh & (~ndimage.binary_fill_holes(pm))
    if not np.any(bays):
        return rm3, rm2, meta
    selem = np.ones((3, 3), dtype=bool)
    chord = uh & ndimage.binary_dilation(~uh, structure=selem, iterations=1)
    chord[max(0, z_floor - 1):min(Z, z_floor + 2), :] = False

    lb, nb = label(bays, return_num=True, connectivity=2)
    n_acc, max_d, max_m = 0, 0.0, 0.0
    for bid in range(1, nb + 1):
        bm = (lb == bid)
        if float(np.sum(bm)) * px_area < MIN_ROOF_AREA_MM2:
            continue
        bz, by = np.where(bm); mpx = bm & chord
        if int(np.sum(mpx)) < 3:
            continue
        mz, my = np.where(mpx)
        if float(np.mean(mz)) <= float(np.mean(bz)) + 0.3:
            continue
        d_mm = float(np.max(ndimage.distance_transform_edt(~mpx)[bm])) * yz_px
        oy = np.argsort(my)
        slope = (abs(float(mz[oy[-1]] - mz[oy[0]])) * sz) / max(abs(float(my[oy[-1]] - my[oy[0]])) * sy, 1e-4)
        lsl, rsl = z_rf[max(0, int(np.min(by)) - 4):min(Y, int(np.min(by)) + 2)], z_rf[max(0, int(np.max(by)) - 1):min(Y, int(np.max(by)) + 5)]
        prom = min((float(np.max(lsl)) if len(lsl) else -1.0) - float(np.min(bz)), (float(np.max(rsl)) if len(rsl) else -1.0) - float(np.min(bz))) * sz
        flanked = sum(1 for zr in np.unique(bz) if (int(np.min(by[bz == zr])) > 0 and np.any(pm[zr, :int(np.min(by[bz == zr]))])) and (int(np.max(by[bz == zr])) + 1 < Y and np.any(pm[zr, int(np.max(by[bz == zr])) + 1:])))
        cz_n = (float(np.mean(bz)) - z_min) / z_span

        if float(np.mean(~rep_full[mpx])) < MIN_MOUTH_OPEN_FULL_FRAC or float(np.mean(~rep_full[bm])) < MIN_BITE_OPEN_FULL_FRAC:
            continue

        # Standard two-shoulder roof bite OR high-crown gentle-slope roof collapse (e.g., P075 L, P012)
        std_pass = (d_mm >= MIN_ROOF_DEPTH_MM and cz_n >= MIN_ROOF_CENTROID_Z_NORM and
                    prom >= MIN_ROOF_SHOULDER_PROM_MM and slope <= MAX_ROOF_CHORD_SLOPE and flanked >= MIN_ROOF_FLANK_ROWS)
        crown_pass = (d_mm >= CROWN_ROOF_MIN_DEPTH_MM and cz_n >= CROWN_ROOF_MIN_Z_NORM and
                      prom >= CROWN_ROOF_MIN_SH_PROM_MM and slope <= CROWN_ROOF_MAX_SLOPE and flanked >= 2)
        if not (std_pass or crown_pass):
            continue

        rim = ndimage.binary_dilation(bm, structure=selem, iterations=2) & (~bm) & pm
        rz, ry = np.where(rim)
        if len(rz) < 6:
            continue
        thks, rdc, vc = [], np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
        rdw, vw, nrx = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool), np.full((Z, Y), np.nan, dtype=np.float32)
        for zi, yi in zip(rz, ry):
            xs = np.where(sup_peel[zi, yi, :])[0]
            if len(xs):
                xe = xs[0] if med_is_min else xs[-1]
                cl = xs[xs <= xe + 3] if med_is_min else xs[xs >= xe - 3]
                thks.append(len(cl)); xm = float(np.median(cl))
                rdc[zi, yi], vc[zi, yi] = ((xm - float(X_sep[zi, yi])) if med_is_min else (float(X_sep[zi, yi]) - xm)), True
            xw = np.where(wld_band[zi, yi, :])[0]
            if len(xw):
                xe = xw[0] if med_is_min else xw[-1]
                xm = float(np.median(xw[xw <= xe + 3] if med_is_min else xw[xw >= xe - 3]))
                rdw[zi, yi], vw[zi, yi], nrx[zi, yi] = ((xm - float(X_sep[zi, yi])) if med_is_min else (float(X_sep[zi, yi]) - xm)), True, xm
        if int(np.sum(vc)) < 5:
            continue
        mt = float(np.clip(np.median(thks), 2.0, float(d_cut_s) + 1.0))
        hl, hh = int(np.floor((mt - 1.0) / 2.0)), int(np.ceil((mt - 1.0) / 2.0))
        _, nnc = ndimage.distance_transform_edt(~vc, return_indices=True)
        idc = np.clip(ndimage.gaussian_filter(rdc[nnc[0], nnc[1]], sigma=1.8), -2.0, (2.0 + ARCH_RELAX_VOX * arch_r)[:, None])
        if int(np.sum(vw)) >= 4:
            _, nnw = ndimage.distance_transform_edt(~vw, return_indices=True)
            idw = np.clip(ndimage.gaussian_filter(rdw[nnw[0], nnw[1]], sigma=1.2), -3.5, (float(d_cut_s) + 1.5 + ARCH_RELAX_VOX * arch_r)[:, None])
        else:
            idw = idc
        cw = np.clip(1.0 - (ndimage.distance_transform_edt(bm) / 3.0), 0.0, 1.0)
        ix = (X_sep + (1.0 - cw) * idc + cw * idw) if med_is_min else (X_sep - ((1.0 - cw) * idc + cw * idw))
        ov_r = ndimage.binary_dilation(bm, structure=selem, iterations=2) & (~bm) & vw
        wrote = False
        for zi, yi in zip(*np.where(bm | ov_r)):
            xc = int(np.clip(round(float(ix[zi, yi])), 0, X - 1))
            x0, x1 = max(0, xc - hl), min(X, xc + hh + 1)
            if ov_r[zi, yi] and not np.isnan(nrx[zi, yi]) and abs(int(round(float(nrx[zi, yi]))) - xc) <= 4:
                xn = int(round(float(nrx[zi, yi])))
                x0, x1 = max(0, min(x0, xn)), min(X, max(x1, xn + 1))
            if _write_slab_avoiding_neighbors(arr_out, grafted_mask, rm3, zi, yi, x0, x1, med_is_min, arr_other_cav, arr_pharynx, 4):
                wrote = True
        if wrote:
            rm2 |= bm; n_acc += 1; max_d = max(max_d, d_mm)
            max_m = max(max_m, float(np.hypot((np.max(mz) - np.min(mz)) * sz, (np.max(my) - np.min(my)) * sy)))
    meta.update(n_bites=n_acc, area_mm2=round(float(np.sum(rm2)) * px_area, 2), max_depth_mm=round(max_d, 2), max_mouth_mm=round(max_m, 2))
    return rm3, rm2, meta


def repair_anterior_valve_bites(arr_out, grafted_mask, arr_pharynx, arr_other_cav,
                                med_is_min, spacing, subject_id, domain, verbose=False):
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    px_area, yz_px = sy * sz, 0.5 * (sy + sz)
    Z, Y, X = arr_out.shape
    vm3, vm2 = np.zeros_like(arr_out, dtype=np.uint8), np.zeros((Z, Y), dtype=bool)
    meta = {"n_bites": 0, "area_mm2": 0.0, "max_depth_mm": 0.0}
    rf = ndimage.binary_fill_holes(np.any(arr_out > 0, axis=2))
    if int(np.sum(rf)) < 100:
        return vm3, vm2, meta
    lf, nf = label(rf, return_num=True, connectivity=2)
    pf = (lf == (int(np.argmax([int(np.sum(lf == i)) for i in range(1, nf + 1)])) + 1)) if nf > 1 else rf
    cz, cy = np.where(pf)
    z_min, z_max, y_min, y_max = int(np.min(cz)), int(np.max(cz)), int(np.min(cy)), int(np.max(cy))
    z_span, y_span = max(1, z_max - z_min), max(1, y_max - y_min)
    ant_min = detect_ant_is_min_y(arr_out, arr_pharynx)
    zlo, zhi = z_min + int(VALVE_Z_LO_FRAC * z_span), z_min + int(VALVE_Z_HI_FRAC * z_span)
    if zhi <= zlo + 6:
        return vm3, vm2, meta
    ya_full, zs_v = np.full(Z, np.nan), []
    for zr in range(zlo, zhi + 1):
        row_f = pf[zr, :]
        if np.any(row_f):
            ya_full[zr] = float(int(np.argmax(row_f)) if ant_min else int((Y - 1) - np.argmax(row_f[::-1])))
            zs_v.append(zr)
    if len(zs_v) < 8:
        return vm3, vm2, meta
    zs_v = np.array(zs_v, dtype=np.int32)
    if ant_min:
        hz, nhy = upper_convex_hull_1d(zs_v, -ya_full[zs_v]); hy = -nhy
        y_lim = y_min + int(VALVE_Y_MAX_FRAC * y_span)
        ah = ((np.arange(Z) >= zs_v[0]) & (np.arange(Z) <= zs_v[-1]))[:, None] & (np.arange(Y, dtype=np.float64)[None, :] >= np.ceil(np.interp(np.arange(Z), hz, hy)[:, None])) & (np.arange(Y, dtype=np.float64)[None, :] <= float(y_lim))
    else:
        hz, hy = upper_convex_hull_1d(zs_v, ya_full[zs_v])
        y_lim = y_max - int(VALVE_Y_MAX_FRAC * y_span)
        ah = ((np.arange(Z) >= zs_v[0]) & (np.arange(Z) <= zs_v[-1]))[:, None] & (np.arange(Y, dtype=np.float64)[None, :] <= np.floor(np.interp(np.arange(Z), hz, hy)[:, None])) & (np.arange(Y, dtype=np.float64)[None, :] >= float(y_lim))
    bays = ah & (~pf)
    if not np.any(bays):
        return vm3, vm2, meta
    selem = np.ones((3, 3), dtype=bool)
    chord = ah & ndimage.binary_dilation(~ah, structure=selem, iterations=1)
    chord[max(0, zs_v[0] - 1):min(Z, zs_v[0] + 2), :] = False; chord[max(0, zs_v[-1] - 1):min(Z, zs_v[-1] + 2), :] = False
    chord[:, max(0, int(y_lim) - 1):min(Y, int(y_lim) + 2)] = False

    lv, nv = label(bays, return_num=True, connectivity=2)
    n_acc, max_d = 0, 0.0
    for vid in range(1, nv + 1):
        vm = (lv == vid)
        if float(np.sum(vm)) * px_area < MIN_VALVE_AREA_MM2:
            continue
        vz, vy = np.where(vm); mpx = vm & chord
        if int(np.sum(mpx)) < 3:
            continue
        mz, my = np.where(mpx)
        d_mm = float(np.max(ndimage.distance_transform_edt(~mpx)[vm])) * yz_px
        oz = np.argsort(mz)
        tilt = (abs(float(my[oz[-1]] - my[oz[0]])) * sy) / max(abs(float(mz[oz[-1]] - mz[oz[0]])) * sz, 1e-4)
        lr = ya_full[max(0, int(np.min(vz)) - 4):min(Z, int(np.min(vz)) + 2)]; lr = lr[~np.isnan(lr)]
        hr = ya_full[max(0, int(np.max(vz)) - 1):min(Z, int(np.max(vz)) + 5)]; hr = hr[~np.isnan(hr)]
        if len(lr) == 0 or len(hr) == 0:
            continue
        if ant_min:
            lp, hp = (float(np.max(vy)) - float(np.min(lr))) * sy, (float(np.max(vy)) - float(np.min(hr))) * sy
            oa = float(np.mean(my)) < float(np.mean(vy)) - 0.3
        else:
            lp, hp = (float(np.max(lr)) - float(np.min(vy))) * sy, (float(np.max(hr)) - float(np.min(vy))) * sy
            oa = float(np.mean(my)) > float(np.mean(vy)) + 0.3
        if not oa:
            continue

        # Tier 1: Classic vertical overhang bite | Tier 2: Slope-invariant deep concave valve collapse
        overhang_pass = (d_mm >= MIN_VALVE_DEPTH_MM and lp >= MIN_VALVE_LOW_PROM_MM and
                         hp >= MIN_VALVE_HIGH_PROM_MM and tilt <= MAX_VALVE_CHORD_TILT)
        sloped_pass = (d_mm >= SLOPED_VALVE_MIN_DEPTH_MM and lp >= SLOPED_VALVE_MIN_LOW_PROM_MM and
                       tilt <= SLOPED_VALVE_MAX_TILT)
        if not (overhang_pass or sloped_pass):
            continue

        rim = ndimage.binary_dilation(vm, structure=selem, iterations=2) & (~vm) & pf
        rz, ry = np.where(rim)
        if len(rz) < 6:
            continue
        rxc, rxh, vr = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
        for zi, yi in zip(rz, ry):
            xv = np.where(arr_out[zi, yi, :] > 0)[0]
            if len(xv):
                rxc[zi, yi] = float(np.median(xv))
                rxh[zi, yi] = float(np.clip(0.5 * (np.percentile(xv, 85) - np.percentile(xv, 15)), 1.0, 3.0))
                vr[zi, yi] = True
        if int(np.sum(vr)) < 5:
            continue
        _, nnr = ndimage.distance_transform_edt(~vr, return_indices=True)
        ixc, ixh = ndimage.gaussian_filter(rxc[nnr[0], nnr[1]], sigma=1.5), ndimage.gaussian_filter(rxh[nnr[0], nnr[1]], sigma=1.5)
        wrote = False
        for zi, yi in zip(*np.where(vm | (ndimage.binary_dilation(vm, structure=selem, iterations=1) & (~vm) & vr))):
            xc, xh = int(np.clip(round(float(ixc[zi, yi])), 0, X - 1)), int(np.clip(round(float(ixh[zi, yi])), 1, 3))
            if _write_slab_avoiding_neighbors(arr_out, grafted_mask, vm3, zi, yi, xc - xh, xc + xh + 1, med_is_min, arr_other_cav, arr_pharynx, 4):
                wrote = True
        if wrote:
            vm2 |= vm; n_acc += 1; max_d = max(max_d, d_mm)
    meta.update(n_bites=n_acc, area_mm2=round(float(np.sum(vm2)) * px_area, 2), max_depth_mm=round(max_d, 2))
    return vm3, vm2, meta


def enforce_no_holes_in_patches(arr_out, grafted_mask, X_sep, med_is_min, medial_corridor_3d, weld_reach_3d,
                                arr_other_cav, arr_pharynx, subject_id, domain, verbose=False):
    if not np.any(grafted_mask > 0):
        return 0
    Z, Y, X = arr_out.shape
    selem = np.ones((3, 3), dtype=bool)
    n_plug = 0
    for proj in (np.any(arr_out > 0, axis=2), np.any((arr_out > 0) & medial_corridor_3d, axis=2)):
        g_yz = np.any(grafted_mask > 0, axis=2)
        h2d, nh = count_2d_enclosed_holes(proj, False, 1, 2000)
        if nh == 0:
            continue
        lh, nc = label(h2d, return_num=True, connectivity=2)
        for cid in range(1, nc + 1):
            hm = (lh == cid)
            bdr = ndimage.binary_dilation(hm, structure=selem, iterations=1) & (~hm) & proj
            if int(np.sum(bdr)) == 0 or float(np.mean(g_yz[bdr])) < 0.15:
                continue
            rx, vr = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
            for zi, yi in zip(*np.where(bdr)):
                xv = np.where((arr_out[zi, yi, :] > 0) & weld_reach_3d[zi, yi, :])[0]
                if len(xv) == 0:
                    xv = np.where(arr_out[zi, yi, :] > 0)[0]
                if len(xv):
                    xe = xv[0] if med_is_min else xv[-1]
                    rx[zi, yi], vr[zi, yi] = float(np.median(xv[xv <= xe + 2] if med_is_min else xv[xv >= xe - 2])), True
            if np.any(vr):
                _, nn_r = ndimage.distance_transform_edt(~vr, return_indices=True)
                ix = ndimage.gaussian_filter(rx[nn_r[0], nn_r[1]], sigma=1.0)
            else:
                ix = X_sep
            wrote = False
            for zi, yi in zip(*np.where(hm | bdr)):
                xc = int(np.clip(round(float(ix[zi, yi])), 0, X - 1))
                if _write_slab_avoiding_neighbors(arr_out, grafted_mask, None, zi, yi, xc - 1, xc + 2, med_is_min, arr_other_cav, arr_pharynx, 4):
                    wrote = True
            if wrote:
                n_plug += 1
    return n_plug


def repair_perforations_and_bites(arr_raw, arr_pharynx, arr_other_cav, spacing, subject_id, domain, seal_cfg=None):
    if seal_cfg is None:
        seal_cfg = SEAL_CFG
    arr_out = np.copy(arr_raw)
    grafted = np.zeros_like(arr_raw, dtype=np.uint8)
    cho_m, roof_m3, valv_m3, bub_m3 = [np.zeros_like(arr_raw, dtype=np.uint8) for _ in range(4)]
    roof_m2, valv_m2 = np.zeros(arr_raw.shape[:2], dtype=bool), np.zeros(arr_raw.shape[:2], dtype=bool)
    n_yz = n_xy = n_diag = n_don = 0
    cho_app, cut_info = False, None
    r_meta = {"n_bites": 0, "area_mm2": 0.0, "max_depth_mm": 0.0, "max_mouth_mm": 0.0, "sup_cut_vox": -1}
    v_meta = {"n_bites": 0, "area_mm2": 0.0, "max_depth_mm": 0.0}
    verbose = subject_id in VERBOSE_AUDIT_SUBJECTS
    if np.max(arr_raw) == 0:
        return (arr_out, grafted, cho_m, roof_m3, valv_m3, bub_m3, roof_m2, valv_m2, 0, 0, 0, 0, False, r_meta, v_meta, None)

    selem = np.ones((3, 3), dtype=bool)
    ov_i, cw_px, wld_r, m_br, h_thk = int(seal_cfg["overlap_iters"]), float(seal_cfg["collar_width_px"]), float(seal_cfg["weld_lat_reach_vox"]), int(seal_cfg["max_bridge_vox"]), int(seal_cfg["patch_half_thick"])

    if domain in ("left", "right"):
        if ENABLE_FLAT_CHOANA_SEAL:
            cho_m, cho_app = repair_flat_choana_backstop(arr_out, arr_raw, arr_pharynx, arr_other_cav, subject_id, domain, 3, verbose)
            grafted = np.maximum(grafted, cho_m)

        X_sep, med_min = fit_septal_reference_surface(arr_out, domain)
        d_cut = detect_septal_offset_cut_depth(arr_out, X_sep, med_min, 3, 8)
        xg = np.arange(arr_raw.shape[2], dtype=np.float32)[None, None, :]
        d_grid = (xg - X_sep[:, :, None]) if med_min else (X_sep[:, :, None] - xg)
        med_corr = (d_grid >= -3.0) & (d_grid <= float(d_cut))
        sep_band = (d_grid >= -2.5) & (d_grid <= 3.0)
        wld_band = (d_grid >= -3.5) & (d_grid <= wld_r)
        zo = np.where(arr_out > 0)[0]
        z0, z1 = int(np.min(zo)), int(np.max(zo))
        zf_end = max(z0 + 4, z0 + int((z1 - z0) * 0.14))
        fl_band = np.zeros_like(arr_raw, dtype=bool); fl_band[z0:zf_end, :, :] = True
        h_corr = med_corr | fl_band
        cut_info = {"d_cut": d_cut, "medial_is_min_x": med_min, "X_septum_map": X_sep, "medial_corridor_3d": med_corr, "hinge_corridor_3d": h_corr}

        # Pass 1: Dual-Silhouette YZ Septal Perforations (100% patient-intrinsic enclosed holes)
        pf_yz = np.any(arr_out > 0, axis=2); hf_yz, _ = count_2d_enclosed_holes(pf_yz, True, 4, 15000)
        pm_yz = np.any((arr_out > 0) & med_corr, axis=2); hm_yz, _ = count_2d_enclosed_holes(pm_yz, True, 4, 12000)
        asb, awb = (arr_out > 0) & sep_band, (arr_out > 0) & wld_band
        for hmap, refp in ((hf_yz, pf_yz), (hm_yz & (~hf_yz), pm_yz)):
            if not np.any(hmap):
                continue
            lh, nh = label(hmap, return_num=True, connectivity=2)
            for hid in range(1, nh + 1):
                hm = (lh == hid); hz, hy = np.where(hm)
                rim = ndimage.binary_dilation(hm, structure=selem, iterations=2) & (~hm) & refp
                if int(np.sum(rim)) < 6:
                    continue
                rz, ry = np.where(rim)
                if not (np.any(rz < np.mean(hz)) and np.any(rz > np.mean(hz)) and np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy))):
                    continue
                rdc, vc = np.zeros_like(refp, dtype=np.float32), np.zeros_like(refp, dtype=bool)
                rdw, vw, nrx = np.zeros_like(refp, dtype=np.float32), np.zeros_like(refp, dtype=bool), np.full(refp.shape, np.nan, dtype=np.float32)
                for zi, yi in zip(rz, ry):
                    xs = np.where(asb[zi, yi, :])[0]
                    if len(xs):
                        xe = xs[0] if med_min else xs[-1]
                        xm = float(np.median(xs[xs <= xe + 2] if med_min else xs[xs >= xe - 2]))
                        rdc[zi, yi], vc[zi, yi] = ((xm - float(X_sep[zi, yi])) if med_min else (float(X_sep[zi, yi]) - xm)), True
                    xw = np.where(awb[zi, yi, :])[0]
                    if len(xw):
                        xe = xw[0] if med_min else xw[-1]
                        xm = float(np.median(xw[xw <= xe + 2] if med_min else xw[xw >= xe - 2]))
                        rdw[zi, yi], vw[zi, yi], nrx[zi, yi] = ((xm - float(X_sep[zi, yi])) if med_min else (float(X_sep[zi, yi]) - xm)), True, xm
                if int(np.sum(vc)) < 4:
                    continue
                _, nnc = ndimage.distance_transform_edt(~vc, return_indices=True)
                dc = np.clip(ndimage.gaussian_filter(rdc[nnc[0], nnc[1]], sigma=1.8), -1.5, 2.0)
                if int(np.sum(vw)) >= 4:
                    _, nnw = ndimage.distance_transform_edt(~vw, return_indices=True)
                    dw = np.clip(ndimage.gaussian_filter(rdw[nnw[0], nnw[1]], sigma=1.2), -3.0, wld_r - 0.5)
                else:
                    dw = dc
                cw = np.clip(1.0 - (ndimage.distance_transform_edt(hm) / max(cw_px, 1.0)), 0.0, 1.0)
                ix = (X_sep + (1.0 - cw) * dc + cw * dw) if med_min else (X_sep - ((1.0 - cw) * dc + cw * dw))
                ov_r = ndimage.binary_dilation(hm, structure=selem, iterations=ov_i) & (~hm) & vw
                wrote = False
                for zi, yi in zip(*np.where(hm | ov_r)):
                    xc = int(np.clip(round(float(ix[zi, yi])), 0, arr_raw.shape[2] - 1))
                    x0, x1 = max(0, xc - h_thk), min(arr_raw.shape[2], xc + h_thk + 1)
                    if ov_r[zi, yi] and not np.isnan(nrx[zi, yi]) and abs(int(round(float(nrx[zi, yi]))) - xc) <= m_br:
                        xn = int(round(float(nrx[zi, yi])))
                        x0, x1 = max(0, min(x0, xn)), min(arr_raw.shape[2], max(x1, xn + 1))
                    if _write_slab_avoiding_neighbors(arr_out, grafted, None, zi, yi, x0, x1, med_min, arr_other_cav, arr_pharynx, 4):
                        wrote = True
                if wrote:
                    n_yz += 1

        # Pass 2: Bottom-14% XY Floor
        f_slab = arr_out[z0:zf_end, :, :]; pf_xy = np.any(f_slab > 0, axis=0)
        h_xy, _ = count_2d_enclosed_holes(pf_xy, True, 4, 1200)
        if np.any(h_xy):
            lf, nf = label(h_xy, return_num=True, connectivity=2)
            for fid in range(1, nf + 1):
                fm = (lf == fid)
                rf = ndimage.binary_dilation(fm, structure=selem, iterations=2) & (~fm) & pf_xy
                if int(np.sum(rf)) < 6:
                    continue
                ry, rx = np.where(rf); hy, hx = np.where(fm)
                if not (np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy)) and np.any(rx < np.mean(hx)) and np.any(rx > np.mean(hx))):
                    continue
                rz_m, vrf = np.zeros_like(pf_xy, dtype=np.float32), np.zeros_like(pf_xy, dtype=bool)
                for yi, xi in zip(ry, rx):
                    zv = np.where(f_slab[:, yi, xi] > 0)[0]
                    if len(zv):
                        rz_m[yi, xi], vrf[yi, xi] = z0 + float(np.median(zv[zv <= zv[0] + 3])), True
                if int(np.sum(vrf)) < 4:
                    continue
                _, nnf = ndimage.distance_transform_edt(~vrf, return_indices=True)
                iz_m = ndimage.gaussian_filter(rz_m[nnf[0], nnf[1]], sigma=1.5)
                for yi, xi in zip(*np.where(fm | (ndimage.binary_dilation(fm, structure=selem, iterations=ov_i) & (~fm) & vrf))):
                    zc = int(np.clip(round(float(iz_m[yi, xi])), z0, zf_end - 1))
                    for zc_i in range(max(z0, zc - h_thk), min(zf_end, zc + h_thk + 1)):
                        if (arr_other_cav is not None and arr_other_cav[zc_i, yi, xi] > 0) or (arr_pharynx is not None and arr_pharynx[zc_i, yi, xi] > 0):
                            continue
                        arr_out[zc_i, yi, xi] = 1; grafted[zc_i, yi, xi] = 1
                n_xy += 1

        # Pass 3: +/-45° Hinge Shear
        n_diag += repair_oblique_45_hinge_pass(arr_out, grafted, h_corr, arr_other_cav, arr_pharynx, +1, seal_cfg, subject_id, domain, verbose)
        n_diag += repair_oblique_45_hinge_pass(arr_out, grafted, h_corr, arr_other_cav, arr_pharynx, -1, seal_cfg, subject_id, domain, verbose)

        # Passes 4A & 4B: Superior Roof & Anterior Valve/Vestibule Bites (100% patient-intrinsic)
        if ENABLE_ROOF_BITE_REPAIR:
            roof_m3, roof_m2, r_meta = repair_superior_roof_bites(arr_out, grafted, X_sep, med_min, d_grid, arr_other_cav, arr_pharynx, spacing, subject_id, domain, verbose)
        if ENABLE_VALVE_BITE_REPAIR:
            valv_m3, valv_m2, v_meta = repair_anterior_valve_bites(arr_out, grafted, arr_pharynx, arr_other_cav, med_min, spacing, subject_id, domain, verbose)

        # Pass 5: Seam-Only Closing + Inter-Domain Guardrails + Anti-Donut Plug
        if np.any(grafted > 0):
            szz = ndimage.binary_dilation(grafted > 0, iterations=int(seal_cfg["seam_zone_dilate"]))
            ns = (ndimage.binary_closing(arr_out > 0, structure=make_spherical_selem(int(seal_cfg["seam_close_radius"]))) > 0) & (arr_out == 0) & szz
            arr_out[ns] = 1; grafted[ns] = 1
            if np.any(roof_m3 > 0):
                roof_m3[ns & ndimage.binary_dilation(roof_m3 > 0, iterations=2)] = 1
            if np.any(valv_m3 > 0):
                valv_m3[ns & ndimage.binary_dilation(valv_m3 > 0, iterations=2) & (roof_m3 == 0)] = 1
        for blk in (arr_pharynx, arr_other_cav):
            if blk is not None and blk.shape == arr_raw.shape:
                ov = (blk > 0) & (arr_raw == 0)
                arr_out[ov] = 0; grafted[ov] = 0; cho_m[ov] = 0; roof_m3[ov] = 0; valv_m3[ov] = 0

        n_don = enforce_no_holes_in_patches(arr_out, grafted, X_sep, med_min, med_corr, wld_band, arr_other_cav, arr_pharynx, subject_id, domain, verbose)
        if n_don > 0:
            add_d = (ndimage.binary_closing(arr_out > 0, structure=np.ones((3, 3, 3), dtype=bool)) > 0) & (arr_out == 0) & ndimage.binary_dilation(grafted > 0, iterations=1)
            if arr_pharynx is not None and arr_pharynx.shape == arr_raw.shape:
                add_d &= (arr_pharynx == 0)
            if arr_other_cav is not None and arr_other_cav.shape == arr_raw.shape:
                add_d &= (arr_other_cav == 0)
            arr_out[add_d] = 1; grafted[add_d] = 1

        # Pass 6: Strictly Internal 3D Air Bubbles (b2 -> 0, zero exterior ribs)
        if ENABLE_INTERNAL_BUBBLE_FILL:
            bub = ndimage.binary_fill_holes(arr_out > 0) & (arr_out == 0)
            if arr_pharynx is not None and arr_pharynx.shape == arr_raw.shape:
                bub &= (arr_pharynx == 0)
            if arr_other_cav is not None and arr_other_cav.shape == arr_raw.shape:
                bub &= (arr_other_cav == 0)
            arr_out[bub] = 1; bub_m3[bub] = 1
    else:
        arr_out = ndimage.binary_fill_holes(arr_out > 0).astype(np.uint8)

    arr_rep = np.maximum(arr_raw, arr_out)
    arr_don = ((arr_rep > 0) & (arr_raw == 0)).astype(np.uint8)
    cho_a = ((cho_m > 0) & (arr_don > 0)).astype(np.uint8)
    roof_a = ((roof_m3 > 0) & (arr_don > 0) & (cho_a == 0)).astype(np.uint8)
    valv_a = ((valv_m3 > 0) & (arr_don > 0) & (cho_a == 0) & (roof_a == 0)).astype(np.uint8)
    bub_a = ((bub_m3 > 0) & (arr_don > 0) & (cho_a == 0) & (roof_a == 0) & (valv_a == 0)).astype(np.uint8)
    return (arr_rep, arr_don, cho_a, roof_a, valv_a, bub_a, roof_m2, valv_m2, n_yz, n_xy, n_diag, n_don, cho_app, r_meta, v_meta, cut_info)


diagnostics_rows, audit_2d_snapshots = [], {}

if RUN_STAGE_2_REPAIR:
    print("\n==========================================================================")
    print(" STAGE 2: PATIENT-INTRINSIC REPAIR & NASAL-CYCLE FEATURE EXTRACTION       ")
    print("==========================================================================")
    t_s2 = time.time()
    for idx, p in enumerate(target_patients):
        print(f"---> [{idx+1}/{total_targets}] Repairing {p}...")
        audit_2d_snapshots[p] = {}
        pha_p = os.path.join(INPUT_DIR, f"{p}_pharynx.nrrd")
        for dom in domain_order:
            orig_p = os.path.join(INPUT_DIR, f"{p}_{dom}.nrrd")
            oth_dom = "left" if dom == "right" else ("right" if dom == "left" else None)
            oth_p = os.path.join(INPUT_DIR, f"{p}_{oth_dom}.nrrd") if oth_dom else None
            if not os.path.exists(orig_p):
                continue
            orig_im = sitk.ReadImage(orig_p)
            arr_raw = (sitk.GetArrayFromImage(orig_im) > 0).astype(np.uint8)
            arr_pha = (sitk.GetArrayFromImage(sitk.ReadImage(pha_p)) > 0).astype(np.uint8) if (dom in ("left", "right") and os.path.exists(pha_p)) else None
            if arr_pha is not None and arr_pha.shape != arr_raw.shape:
                arr_pha = None
            arr_oth = (sitk.GetArrayFromImage(sitk.ReadImage(oth_p)) > 0).astype(np.uint8) if (oth_p and os.path.exists(oth_p)) else None
            if arr_oth is not None and arr_oth.shape != arr_raw.shape:
                arr_oth = None

            (arr_rep, arr_don, cho_a, roof_a, valv_a, bub_a, r2d, v2d, n_yz, n_xy, n_dg, n_dn, cho_app, r_m, v_m, cinfo) = repair_perforations_and_bites(
                arr_raw, arr_pha, arr_oth, orig_im.GetSpacing(), p, dom, SEAL_CFG
            )
            ri = sitk.GetImageFromArray(arr_rep); ri.CopyInformation(orig_im); sitk.WriteImage(ri, os.path.join(OPT_DIR, f"{p}_{dom}_repaired.nrrd"))
            di = sitk.GetImageFromArray(arr_don); di.CopyInformation(orig_im); sitk.WriteImage(di, os.path.join(OPT_DIR, f"{p}_{dom}_donated_patches.nrrd"))

            sp = orig_im.GetSpacing(); vv = float(sp[0] * sp[1] * sp[2])
            raw_v, don_v = float(np.sum(arr_raw > 0)) * vv, float(np.sum(arr_don > 0)) * vv
            cho_v, roof_v, valv_v, bub_v = [float(np.sum(m > 0)) * vv for m in (cho_a, roof_a, valv_a, bub_a)]
            perf_v = max(0.0, don_v - cho_v - roof_v - valv_v - bub_v)
            tot_c = perf_v + roof_v + valv_v
            b0r, b1r, b2r, eur = compute_betti_3d_exact(arr_raw)
            b0p, b1p, b2p, eup = compute_betti_3d_exact(arr_rep)
            rfm, rf = count_2d_enclosed_holes(np.any(arr_rep > 0, axis=2), False, 4)
            rmm, rm, rd45, dcv = np.zeros_like(rfm), 0, 0, -1
            if cinfo is not None:
                dcv = int(cinfo["d_cut"])
                rmm, rm = count_2d_enclosed_holes(np.any((arr_rep > 0) & cinfo["medial_corridor_3d"], axis=2), False, 6)
                Zs, Ys, Xs = arr_rep.shape
                zv, yv, xv = np.where((arr_rep > 0) & cinfo["hinge_corridor_3d"])
                if len(zv):
                    usz = ((Zs + Xs - 1) // 2) + 1
                    for sgn in (+1, -1):
                        pdc = np.zeros((usz, Ys), dtype=bool)
                        pdc[(zv + xv) // 2 if sgn > 0 else (zv - xv + (Xs - 1)) // 2, yv] = True
                        rd45 += count_2d_enclosed_holes(pdc, False, 4, 4000)[1]
            fl = ";".join([x for x in (f"REM_HOLES(F={rf},M={rm},D45={rd45})" if (rf + rm + rd45) else "", "DEEP_CLEFT" if p in DEEP_CLEFT_CASES else "", f"MULTI_COMP({b0p})" if b0p > 1 else "") if x]) or "CLEAN"
            diagnostics_rows.append({
                "Subject": p, "Domain": dom, "Septal_Cut_Depth_Vox": dcv, "Raw_Vol_mm3": round(raw_v, 2),
                "Perf_Patch_Vol_mm3": round(perf_v, 2), "Roof_Bite_Vol_mm3": round(roof_v, 2), "Valve_Bite_Vol_mm3": round(valv_v, 2),
                "Internal_Bubble_Vol_mm3": round(bub_v, 2), "Choana_FlatCap_Vol_mm3": round(cho_v, 2),
                "Total_Cycle_Collapse_Vol_mm3": round(tot_c, 2), "Patch_Donuts_Plugged": int(n_dn),
                "B1_Raw": b1r, "B1_Repaired": b1p, "B2_Raw": b2r, "B2_Repaired": b2p,
                "Rem_Holes_FullYZ": int(rf), "Rem_Holes_MedialYZ": int(rm), "Rem_Holes_Diag45": int(rd45), "Diagnostic_Flags": fl
            })
            audit_2d_snapshots[p][dom] = {
                "rep_yz": np.any(arr_rep > 0, axis=2), "don_yz": np.any((arr_don > 0) & (roof_a == 0) & (valv_a == 0) & (bub_a == 0), axis=2),
                "roof_yz": np.any(roof_a > 0, axis=2) | r2d, "valve_yz": np.any(valv_a > 0, axis=2) | v2d,
                "rem_holes_yz": rfm | rmm, "flags": fl, "roof_vol": round(roof_v, 2), "valve_vol": round(valv_v, 2), "total_cycle": round(tot_c, 2)
            }
            print(f"   [{dom.upper():7s}] b1:{b1r:2d}->{b1p:2d} b2:{b2r:2d}->{b2p:2d} | Cyc:{tot_c:5.1f}mm³ | Rem:{rf}/{rm}/{rd45}")

    df_diag = pd.DataFrame(diagnostics_rows)
    df_diag.to_csv(os.path.join(RUN_DIR, "nasal_cycle_topological_features.csv"), index=False)
    s_rows = []
    for p, grp in df_diag[df_diag["Domain"].isin(["right", "left"])].groupby("Subject"):
        rr, lr = grp[grp["Domain"] == "right"], grp[grp["Domain"] == "left"]
        if rr.empty or lr.empty:
            continue
        rc, lc = float(rr["Total_Cycle_Collapse_Vol_mm3"].iloc[0]), float(lr["Total_Cycle_Collapse_Vol_mm3"].iloc[0])
        rv, lv = float(rr["Raw_Vol_mm3"].iloc[0]), float(lr["Raw_Vol_mm3"].iloc[0])
        s_rows.append({
            "Subject": p, "Right_Total_Collapse_mm3": rc, "Left_Total_Collapse_mm3": lc,
            "Bilateral_Total_Collapse_mm3": round(rc + lc, 2),
            "NCAI_Collapse_Index": round((rc - lc) / max(rc + lc, 1e-6) if (rc + lc) > 10.0 else 0.0, 3),
            "NCAI_Volume_Index": round((rv - lv) / max(rv + lv, 1e-6), 3)
        })
    pd.DataFrame(s_rows).sort_values("Bilateral_Total_Collapse_mm3", ascending=False).to_csv(
        os.path.join(RUN_DIR, "nasal_cycle_subject_summary.csv"), index=False
    )
    print(f"  [SUCCESS] Stage 2 Completed in {time.time() - t_s2:.1f}s (CSVs saved inside {RUN_DIR})")
else:
    print("\n--- STAGE 2 COMPUTE SKIPPED (Using cached *_repaired.nrrd & CSVs in RUN_DIR) ---")
    d_csv = os.path.join(RUN_DIR, "nasal_cycle_topological_features.csv")
    df_diag = pd.read_csv(d_csv) if os.path.exists(d_csv) else pd.DataFrame()

# %%
# +
# =========================================================================
# 3B. STAGE 2 VERIFICATION CHECKPOINTS (2A 2D SHEETS, 2B 3D + COHORT BROWSER, 2C BETTI/NCAI)
# =========================================================================
ENABLE_INTERACTIVE_3D_BROWSER = True   # Launches full-cohort Subject/View selector below Checkpoint 2B


def _get_diag_lookup():
    """Builds a fast (Subject, Domain) -> metrics dict from df_diag (in-memory or CSV)."""
    lookup = {}
    df_src = df_diag if ("df_diag" in globals() and not df_diag.empty) else pd.DataFrame()
    if df_src.empty:
        csv_p = os.path.join(RUN_DIR, "nasal_cycle_topological_features.csv")
        if os.path.exists(csv_p):
            df_src = pd.read_csv(csv_p)
    if not df_src.empty:
        for _, row in df_src.iterrows():
            lookup[(row["Subject"], row["Domain"])] = row.to_dict()
    return lookup


def build_subject_3d_figure(subject_id, domains=("right", "left", "pharynx"), step_size=2, diag_lookup=None):
    """
    Constructs an interactive 3D repair audit figure for any subject in physical mm:
      - Crimson (translucent) : Original Raw Geometry
      - Gold (solid)          : Isolated Added / Donated Patches
      - Green (legend-toggle) : Final Repaired Geometry (Full)
    """
    if diag_lookup is None:
        diag_lookup = _get_diag_lookup()

    fig = go.Figure()
    summary_parts = []

    for dom in domains:
        d_info = diag_lookup.get((subject_id, dom), {})
        if d_info:
            cyc_v = float(d_info.get("Total_Cycle_Collapse_Vol_mm3", 0.0))
            rf = d_info.get("Rem_Holes_FullYZ", "?")
            rm = d_info.get("Rem_Holes_MedialYZ", "?")
            rd = d_info.get("Rem_Holes_Diag45", "?")
            fl = d_info.get("Diagnostic_Flags", "N/A")
            summary_parts.append(f"{dom.upper()}: Cyc={cyc_v:.1f}mm³ | Rem(F/M/D45)={rf}/{rm}/{rd} [{fl}]")

        for fp, col, nm, op, vis in (
            (os.path.join(INPUT_DIR, f"{subject_id}_{dom}.nrrd"), "crimson", f"{dom.capitalize()} Raw", 0.30, True),
            (os.path.join(OPT_DIR, f"{subject_id}_{dom}_donated_patches.nrrd"), "gold", f"{dom.capitalize()} Added Patches", 0.95, True),
            (os.path.join(OPT_DIR, f"{subject_id}_{dom}_repaired.nrrd"), "mediumseagreen", f"{dom.capitalize()} Repaired (Full)", 0.35, "legendonly"),
        ):
            if os.path.exists(fp) and not (dom == "pharynx" and "donated" in fp):
                im = sitk.ReadImage(fp)
                _add_binary_mesh_trace(
                    fig, sitk.GetArrayFromImage(im), im, col, op, nm,
                    step_size=step_size, visible=vis
                )

    subtitle = "  ||  ".join(summary_parts) if summary_parts else "Toggle legend items to isolate Raw, Patches, or Repaired surfaces"
    fig.update_layout(
        title=f"Checkpoint 2B: 3D Individual Repair Verification ({subject_id})<br><sup>{subtitle}</sup>",
        scene=dict(
            xaxis_title="X (Med/Lat) [mm]",
            yaxis_title="Y (Ant/Post) [mm]",
            zaxis_title="Z (Inf/Sup) [mm]",
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=-1.4, z=0.4))
        ),
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.88)", bordercolor="lightgray", borderwidth=1),
        height=660, margin=dict(l=10, r=10, t=75, b=10)
    )
    return fig


def inspect_subject_3d(subject_id, domains=("right", "left", "pharynx"), step_size=1, save_html=False):
    """On-demand 3D inspector for any subject (callable from any notebook cell, e.g. inspect_subject_3d('P013'))."""
    fig = build_subject_3d_figure(subject_id, domains=domains, step_size=step_size)
    if save_html:
        out_p = os.path.join(AUDIT_3D_DIR, f"stage2_chk2B_3d_repair_{subject_id}.html")
        fig.write_html(out_p, include_plotlyjs="cdn")
        print(f"  -> Saved 3D audit HTML: {out_p}")
    fig.show(config={"displayModeBar": True, "scrollZoom": True})


def launch_full_cohort_3d_browser(subject_list):
    """
    Launches an interactive Jupyter dropdown selector (Subject, Domain View, Mesh Resolution)
    covering the full cohort. Falls back to an interactive text prompt if ipywidgets is unavailable.
    """
    sorted_subjs = sorted(subject_list)
    if not sorted_subjs:
        return
    default_subj = PRIORITY_SUBJECT if PRIORITY_SUBJECT in sorted_subjs else sorted_subjs[0]
    diag_lookup = _get_diag_lookup()

    print("\n--- INTERACTIVE FULL-COHORT 3D REPAIR BROWSER ---")
    print(f"  -> Select any of the {len(sorted_subjs)} active subjects below (e.g., P013) to inspect in 3D.")

    try:
        import ipywidgets as widgets

        @widgets.interact(
            subject=widgets.Dropdown(options=sorted_subjs, value=default_subj, description="Subject:"),
            view_mode=widgets.Dropdown(
                options=[
                    ("All 3 Domains", ("right", "left", "pharynx")),
                    ("Right Only", ("right",)),
                    ("Left Only", ("left",)),
                    ("Right + Pharynx", ("right", "pharynx")),
                    ("Left + Pharynx", ("left", "pharynx")),
                ],
                value=("right", "left", "pharynx"),
                description="View:"
            ),
            resolution=widgets.Dropdown(
                options=[("Full Res (step=1)", 1), ("Fast Preview (step=2)", 2)],
                value=1,
                description="Mesh Res:"
            ),
            save_html=widgets.Checkbox(value=False, description="Export HTML")
        )
        def _browse_3d(subject, view_mode, resolution, save_html):
            fig = build_subject_3d_figure(subject, domains=view_mode, step_size=resolution, diag_lookup=diag_lookup)
            if save_html:
                out_p = os.path.join(AUDIT_3D_DIR, f"stage2_chk2B_3d_repair_{subject}.html")
                fig.write_html(out_p, include_plotlyjs="cdn")
                print(f"  -> Exported 3D audit HTML: {out_p}")
            fig.show(config={"displayModeBar": True, "scrollZoom": True})

    except ImportError:
        print("  [INFO] ipywidgets not installed — using interactive text prompt.")
        print(f"  Available IDs: {sorted_subjs[0]} .. {sorted_subjs[-1]} ({len(sorted_subjs)} subjects)")
        while True:
            sel = input("\n  Enter Subject ID to inspect in 3D (e.g. P013), or press ENTER to continue: ").strip().upper()
            if not sel:
                break
            if sel not in sorted_subjs:
                print(f"  [WARNING] '{sel}' is not in the active cohort.")
                continue
            dom_in = input("  Domain [all / right / left] (default: all): ").strip().lower()
            dom_sel = ("right",) if dom_in == "right" else (("left",) if dom_in == "left" else ("right", "left", "pharynx"))
            inspect_subject_3d(sel, domains=dom_sel, step_size=1, save_html=True)


def run_stage2_verification_visuals():
    print("\n--- STAGE 2 VISUAL VERIFICATION SUITE (Checkpoints 2A - 2C) ---")
    diag_lookup = _get_diag_lookup()

    # Checkpoint 2A: 2D Cohort Sheets (rendered when Stage 2 ran in-memory)
    if audit_2d_snapshots:
        for dom in ("left", "right"):
            subjs = [s for s in target_patients if s in audit_2d_snapshots and dom in audit_2d_snapshots[s]]
            if not subjs:
                continue
            cols = 6; rows = int(np.ceil(len(subjs) / cols))
            v_sp = 0.06 if rows <= 1 else min(0.032, 0.35 / (rows - 1))
            titles = [
                f"<b>{s}</b> R:+{audit_2d_snapshots[s][dom]['roof_vol']:.0f} V:+{audit_2d_snapshots[s][dom]['valve_vol']:.0f}<br>"
                f"Cyc:{audit_2d_snapshots[s][dom]['total_cycle']:.0f}"
                for s in subjs
            ]
            fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, horizontal_spacing=0.015, vertical_spacing=v_sp)
            for i_s, s in enumerate(subjs):
                sn = audit_2d_snapshots[s][dom]
                ryz = sn["rep_yz"][::-1, :]
                rgb = np.zeros((*ryz.shape, 3), dtype=np.uint8)
                rgb[ryz] = [55, 175, 90]; rgb[sn["don_yz"][::-1, :]] = [255, 215, 0]
                rgb[sn["roof_yz"][::-1, :]] = [0, 230, 255]; rgb[sn["valve_yz"][::-1, :]] = [220, 80, 255]
                if np.any(sn["rem_holes_yz"]):
                    rgb[ndimage.binary_dilation(sn["rem_holes_yz"][::-1, :], iterations=1)] = [255, 25, 25]
                fig.add_trace(go.Image(z=rgb, name=s), row=(i_s // cols) + 1, col=(i_s % cols) + 1)
            fig.update_xaxes(showticklabels=False); fig.update_yaxes(showticklabels=False); fig.update_annotations(font_size=9)
            fig.update_layout(title=f"Checkpoint 2A: Full-Cohort 2D Repair Audit ({dom.upper()} YZ)", height=max(500, rows * 210), showlegend=False)
            fig.write_html(os.path.join(AUDIT_2D_DIR, f"stage2_chk2A_2d_audit_{dom}.html"), include_plotlyjs="cdn")
            fig.show(config={"displayModeBar": True})

    # Checkpoint 2B: Pre-selected Benchmark 3D Repair Audits (P020, P001, P010)
    for sid in INDIVIDUAL_3D_AUDIT_SUBJECTS:
        if sid not in target_patients:
            continue
        fig = build_subject_3d_figure(sid, domains=tuple(domain_order), step_size=2, diag_lookup=diag_lookup)
        fig.write_html(os.path.join(AUDIT_3D_DIR, f"stage2_chk2B_3d_repair_{sid}.html"), include_plotlyjs="cdn")
        fig.show(config={"displayModeBar": True, "scrollZoom": True})

    # Checkpoint 2C: Betti Bubble Elimination & Nasal-Cycle Asymmetry Summary
    sub_csv = os.path.join(RUN_DIR, "nasal_cycle_subject_summary.csv")
    if not df_diag.empty and "B2_Raw" in df_diag.columns and os.path.exists(sub_csv):
        cav = df_diag[df_diag["Domain"].isin(["right", "left"])]
        df_nc = pd.read_csv(sub_csv).head(25)
        fig_c = make_subplots(rows=1, cols=2, subplot_titles=["Internal Bubbles (b2): Raw vs. Repaired", "Top 25 Bilateral Nasal-Cycle Collapse Volumes"])
        fig_c.add_trace(go.Bar(x=["Raw Bubbles (Sum)", "Repaired Bubbles (Sum)"], y=[int(cav["B2_Raw"].sum()), int(cav["B2_Repaired"].sum())], marker_color=["crimson", "mediumseagreen"]), row=1, col=1)
        fig_c.add_trace(go.Bar(x=df_nc["Subject"], y=df_nc["Right_Total_Collapse_mm3"], name="Right Collapse [mm³]", marker_color="goldenrod"), row=1, col=2)
        fig_c.add_trace(go.Bar(x=df_nc["Subject"], y=df_nc["Left_Total_Collapse_mm3"], name="Left Collapse [mm³]", marker_color="steelblue"), row=1, col=2)
        fig_c.update_layout(barmode="stack", title="Checkpoint 2C: Topological Bubble Elimination & Nasal-Cycle Biomarker Summary", height=440)
        fig_c.write_html(os.path.join(MASTER_AUDIT_DIR, "stage2_chk2C_betti_and_ncai.html"), include_plotlyjs="cdn")
        fig_c.show(config={"displayModeBar": True})

    # Interactive Full-Cohort 3D Selector (runs directly from disk — no Stage 2 recompute needed)
    if ENABLE_INTERACTIVE_3D_BROWSER:
        launch_full_cohort_3d_browser(target_patients)


if VIS_STAGE_2:
    run_stage2_verification_visuals()

# %%
# +
# =========================================================================
# STAGE 2 DIAGNOSTIC AUDIT: BITE-REJECTION REASONS & HIDDEN INFERIOR MEATUS
# =========================================================================
print("=========================================================================")
print(" DIAGNOSTIC AUDIT: MISSED BITES & HIDDEN INFERIOR-MEATUS PERFORATIONS    ")
print("=========================================================================")

SPOTLIGHT_SUBJS = {
    "P011", "P012", "P027", "P038", "P070", "P075", "P082", "P084",
    "P085", "P091", "P094", "P107", "P115", "P120", "P125", "P128"
}

valve_diag_rows = []
roof_diag_rows = []
hidden_im_rows = []
hidden_im_vis = []

selem_2d = np.ones((3, 3), dtype=bool)

for p in target_patients:
    pha_p = os.path.join(INPUT_DIR, f"{p}_pharynx.nrrd")
    arr_pha = (sitk.GetArrayFromImage(sitk.ReadImage(pha_p)) > 0).astype(np.uint8) if os.path.exists(pha_p) else None

    for dom in ("right", "left"):
        rep_p = os.path.join(OPT_DIR, f"{p}_{dom}_repaired.nrrd")
        if not os.path.exists(rep_p):
            continue
        im = sitk.ReadImage(rep_p)
        sp = im.GetSpacing()
        sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
        px_area, yz_px = sy * sz, 0.5 * (sy + sz)
        arr = (sitk.GetArrayFromImage(im) > 0).astype(np.uint8)
        Z, Y, X = arr.shape
        if np.max(arr) == 0:
            continue

        # --- PART A: HIDDEN INFERIOR-MEATUS PERFORATION AUDIT (XY FLOOR + LATERAL d > d_cut) ---
        X_sep, med_min = fit_septal_reference_surface(arr, dom)
        d_cut = detect_septal_offset_cut_depth(arr, X_sep, med_min, 3, 8)
        xg = np.arange(X, dtype=np.float32)[None, None, :]
        d_grid = (xg - X_sep[:, :, None]) if med_min else (X_sep[:, :, None] - xg)

        zo = np.where(arr > 0)[0]
        z0, z1 = int(np.min(zo)), int(np.max(zo))
        z_span = max(1, z1 - z0)
        zf_end = max(z0 + 4, z0 + int(0.14 * z_span))
        z_im_hi = z0 + int(0.45 * z_span)

        # 1) Surviving top-down XY floor holes (bottom 14%)
        floor_xy = np.any(arr[z0:zf_end, :, :] > 0, axis=0)
        xy_holes, n_xy_h = count_2d_enclosed_holes(floor_xy, use_closing=False, min_px=4, max_px=1200)

        # 2) Surviving lateral-scroll YZ holes hidden behind septum (d > d_cut)
        lat_peel_yz = np.any((arr > 0) & (d_grid > float(d_cut)), axis=2)
        lat_holes_all, _ = count_2d_enclosed_holes(lat_peel_yz, use_closing=False, min_px=6, max_px=4000)

        # Split lateral holes into Inferior Meatus (Z_norm < 0.45) vs Upper/Middle
        im_zone_yz = np.zeros((Z, Y), dtype=bool)
        im_zone_yz[z0:z_im_hi, :] = True
        lat_im_holes = lat_holes_all & im_zone_yz
        _, n_lat_im = label(lat_im_holes, return_num=True, connectivity=2)
        lat_im_area_mm2 = float(np.sum(lat_im_holes)) * px_area
        xy_area_mm2 = float(np.sum(xy_holes)) * px_area

        hidden_im_rows.append({
            "Subject": p, "Domain": dom,
            "XY_Floor_Holes": int(n_xy_h), "XY_Floor_Area_mm2": round(xy_area_mm2, 1),
            "Lat_IM_Holes": int(n_lat_im), "Lat_IM_Area_mm2": round(lat_im_area_mm2, 1),
            "Total_Lat_Hole_mm2": round(float(np.sum(lat_holes_all)) * px_area, 1)
        })
        if lat_im_area_mm2 > 0 or xy_area_mm2 > 0:
            hidden_im_vis.append((lat_im_area_mm2 + xy_area_mm2, p, dom, lat_peel_yz, lat_im_holes, lat_holes_all, floor_xy, xy_holes, z_im_hi))

        # --- PART B: MISSED BITE AUDIT ON SPOTLIGHT CASES (POST-REPAIR RESIDUAL BITES) ---
        if p not in SPOTLIGHT_SUBJS:
            continue

        # B1. Residual Anterior Valve Bays with EXPANDED Z-window [0.02, 0.72]
        rf = ndimage.binary_fill_holes(np.any(arr > 0, axis=2))
        lf, nf = label(rf, return_num=True, connectivity=2)
        pf = (lf == (int(np.argmax([int(np.sum(lf == i)) for i in range(1, nf + 1)])) + 1)) if nf > 1 else rf
        cz, cy = np.where(pf)
        z_min, z_max, y_min, y_max = int(np.min(cz)), int(np.max(cz)), int(np.min(cy)), int(np.max(cy))
        z_sp, y_sp = max(1, z_max - z_min), max(1, y_max - y_min)
        ant_min = detect_ant_is_min_y(arr, arr_pha)

        zlo_exp, zhi_exp = z_min + int(0.02 * z_sp), z_min + int(0.72 * z_sp)
        zlo_cur = z_min + int(VALVE_Z_LO_FRAC * z_sp)
        ya_full, zs_v = np.full(Z, np.nan), []
        for zr in range(zlo_exp, zhi_exp + 1):
            row_f = pf[zr, :]
            if np.any(row_f):
                ya_full[zr] = float(int(np.argmax(row_f)) if ant_min else int((Y - 1) - np.argmax(row_f[::-1])))
                zs_v.append(zr)
        if len(zs_v) >= 8:
            zs_v = np.array(zs_v, dtype=np.int32)
            if ant_min:
                hz, nhy = upper_convex_hull_1d(zs_v, -ya_full[zs_v]); hy = -nhy
                y_lim = y_min + int(VALVE_Y_MAX_FRAC * y_sp)
                ah = ((np.arange(Z) >= zs_v[0]) & (np.arange(Z) <= zs_v[-1]))[:, None] & (np.arange(Y)[None, :] >= np.ceil(np.interp(np.arange(Z), hz, hy)[:, None])) & (np.arange(Y)[None, :] <= float(y_lim))
            else:
                hz, hy = upper_convex_hull_1d(zs_v, ya_full[zs_v])
                y_lim = y_max - int(VALVE_Y_MAX_FRAC * y_sp)
                ah = ((np.arange(Z) >= zs_v[0]) & (np.arange(Z) <= zs_v[-1]))[:, None] & (np.arange(Y)[None, :] <= np.floor(np.interp(np.arange(Z), hz, hy)[:, None])) & (np.arange(Y)[None, :] >= float(y_lim))
            bays = ah & (~pf)
            chord = ah & ndimage.binary_dilation(~ah, structure=selem_2d, iterations=1)
            chord[max(0, zs_v[0] - 1):min(Z, zs_v[0] + 2), :] = False
            chord[max(0, zs_v[-1] - 1):min(Z, zs_v[-1] + 2), :] = False
            chord[:, max(0, int(y_lim) - 1):min(Y, int(y_lim) + 2)] = False
            lv, nv = label(bays, return_num=True, connectivity=2)
            for vid in range(1, nv + 1):
                vm = (lv == vid)
                area = float(np.sum(vm)) * px_area
                if area < 2.5:
                    continue
                vz, vy = np.where(vm); mpx = vm & chord
                if int(np.sum(mpx)) < 3:
                    continue
                mz, my = np.where(mpx)
                d_mm = float(np.max(ndimage.distance_transform_edt(~mpx)[vm])) * yz_px
                oz = np.argsort(mz)
                tilt = (abs(float(my[oz[-1]] - my[oz[0]])) * sy) / max(abs(float(mz[oz[-1]] - mz[oz[0]])) * sz, 1e-4)
                lr = ya_full[max(0, int(np.min(vz)) - 4):min(Z, int(np.min(vz)) + 2)]; lr = lr[~np.isnan(lr)]
                hr = ya_full[max(0, int(np.max(vz)) - 1):min(Z, int(np.max(vz)) + 5)]; hr = hr[~np.isnan(hr)]
                if len(lr) == 0 or len(hr) == 0:
                    continue
                if ant_min:
                    lp, hp = (float(np.max(vy)) - float(np.min(lr))) * sy, (float(np.max(vy)) - float(np.min(hr))) * sy
                else:
                    lp, hp = (float(np.max(lr)) - float(np.min(vy))) * sy, (float(np.max(hr)) - float(np.min(vy))) * sy
                z_lo_u = round((int(np.min(vz)) - z_min) / z_sp, 2)
                z_hi_u = round((int(np.max(vz)) - z_min) / z_sp, 2)
                fails = []
                if int(np.min(vz)) < zlo_cur: fails.append("CLIPPED_BY_ZLO_0.12")
                if area < MIN_VALVE_AREA_MM2: fails.append(f"AREA({area:.1f}<{MIN_VALVE_AREA_MM2})")
                if d_mm < MIN_VALVE_DEPTH_MM: fails.append(f"DEPTH({d_mm:.1f}<{MIN_VALVE_DEPTH_MM})")
                if lp < MIN_VALVE_LOW_PROM_MM: fails.append(f"LOW_P({lp:.1f}<{MIN_VALVE_LOW_PROM_MM})")
                if hp < MIN_VALVE_HIGH_PROM_MM: fails.append(f"HI_P({hp:.1f}<{MIN_VALVE_HIGH_PROM_MM})")
                if tilt > MAX_VALVE_CHORD_TILT: fails.append(f"TILT({tilt:.2f}>{MAX_VALVE_CHORD_TILT})")
                valve_diag_rows.append({
                    "Subj": p, "Dom": dom[0].upper(), "Z_u": f"{z_lo_u:.2f}-{z_hi_u:.2f}",
                    "Area": round(area, 1), "Depth": round(d_mm, 2), "LowP": round(lp, 1),
                    "HiP": round(hp, 1), "Tilt": round(tilt, 2), "Failing_Gates": ", ".join(fails) or "WOULD_PASS_IF_Z_EXPANDED"
                })

        # B2. Residual Superior Roof Bays on Full Silhouette (catches tilted/dorsal bites too)
        ys_v = np.where(np.any(pf, axis=0))[0]
        if len(ys_v) >= 10:
            z_floor = z_min + int(FLOOR_CUTOFF_Z_FRAC * z_sp)
            z_rf = np.full(Y, -1.0); z_rv = (Z - 1) - np.argmax(pf[::-1, ys_v], axis=0); z_rf[ys_v] = z_rv
            hy, hz = upper_convex_hull_1d(ys_v, z_rv)
            zh = np.interp(np.arange(Y, dtype=np.float64), hy, hz)
            uh = (np.arange(Z)[:, None] <= np.floor(zh[None, :])) & (np.arange(Z)[:, None] >= float(z_floor)) & ((np.arange(Y) >= ys_v[0]) & (np.arange(Y) <= ys_v[-1]))[None, :]
            rbays = uh & (~pf)
            rchord = uh & ndimage.binary_dilation(~uh, structure=selem_2d, iterations=1)
            rchord[max(0, z_floor - 1):min(Z, z_floor + 2), :] = False
            lb, nb = label(rbays, return_num=True, connectivity=2)
            for bid in range(1, nb + 1):
                bm = (lb == bid)
                area = float(np.sum(bm)) * px_area
                if area < 3.0:
                    continue
                bz, by = np.where(bm); mpx = bm & rchord
                if int(np.sum(mpx)) < 3:
                    continue
                mz, my = np.where(mpx)
                if float(np.mean(mz)) <= float(np.mean(bz)) + 0.3:
                    continue
                d_mm = float(np.max(ndimage.distance_transform_edt(~mpx)[bm])) * yz_px
                oy = np.argsort(my)
                slope = (abs(float(mz[oy[-1]] - mz[oy[0]])) * sz) / max(abs(float(my[oy[-1]] - my[oy[0]])) * sy, 1e-4)
                lsl = z_rf[max(0, int(np.min(by)) - 4):min(Y, int(np.min(by)) + 2)]
                rsl = z_rf[max(0, int(np.max(by)) - 1):min(Y, int(np.max(by)) + 5)]
                prom_l = (float(np.max(lsl)) - float(np.min(bz))) * sz if len(lsl) else -1.0
                prom_r = (float(np.max(rsl)) - float(np.min(bz))) * sz if len(rsl) else -1.0
                cz_n = (float(np.mean(bz)) - z_min) / z_sp
                fails = []
                if area < MIN_ROOF_AREA_MM2: fails.append(f"AREA({area:.1f})")
                if d_mm < MIN_ROOF_DEPTH_MM: fails.append(f"DEPTH({d_mm:.1f})")
                if cz_n < MIN_ROOF_CENTROID_Z_NORM: fails.append(f"Z_NORM({cz_n:.2f})")
                if min(prom_l, prom_r) < MIN_ROOF_SHOULDER_PROM_MM: fails.append(f"SH_PROM({min(prom_l, prom_r):.1f})")
                if slope > MAX_ROOF_CHORD_SLOPE: fails.append(f"SLOPE({slope:.2f})")
                roof_diag_rows.append({
                    "Subj": p, "Dom": dom[0].upper(), "Area": round(area, 1), "Depth": round(d_mm, 2),
                    "Z_Norm": round(cz_n, 2), "ShL_mm": round(prom_l, 1), "ShR_mm": round(prom_r, 1),
                    "Slope": round(slope, 2), "Failing_Gates": ", ".join(fails) or "PASSED_FULL_YZ_(SEP_PEEL_BLOCKED)"
                })

# --- PRINT SUMMARIES ---
df_im = pd.DataFrame(hidden_im_rows)
print(f"\n=== 1. HIDDEN INFERIOR-MEATUS PERFORATION AUDIT (N={len(df_im)} cavities) ===")
print(f"  -> Bottom-14% XY Floor Holes (Surviving) : {int((df_im['XY_Floor_Holes'] > 0).sum())}/{len(df_im)} cavities (Max Area={df_im['XY_Floor_Area_mm2'].max():.1f} mm²)")
print(f"  -> Hidden Lateral IM Holes (d>d_cut YZ)  : {int((df_im['Lat_IM_Holes'] > 0).sum())}/{len(df_im)} cavities (Med Area={df_im.loc[df_im['Lat_IM_Area_mm2']>0, 'Lat_IM_Area_mm2'].median() if (df_im['Lat_IM_Area_mm2']>0).any() else 0:.1f} mm², Max={df_im['Lat_IM_Area_mm2'].max():.1f} mm²)")
print("\n  Top 12 Cavities With Largest Surviving XY-Floor or Lateral Inferior-Meatus Holes:")
print(df_im.sort_values(["Lat_IM_Area_mm2", "XY_Floor_Area_mm2"], ascending=False).head(12).to_string(index=False))

print(f"\n=== 2. SPOTLIGHT MISSED ANTERIOR VALVE BITES (Z_EXP = [0.02, 0.72]) ===")
if valve_diag_rows:
    print(pd.DataFrame(valve_diag_rows).sort_values("Area", ascending=False).head(22).to_string(index=False))

print(f"\n=== 3. SPOTLIGHT MISSED SUPERIOR ROOF / DORSAL BITES ===")
if roof_diag_rows:
    print(pd.DataFrame(roof_diag_rows).sort_values("Area", ascending=False).head(18).to_string(index=False))

# --- VISUAL SHEET: TOP 8 CAVITIES WITH HIDDEN LATERAL IM / FLOOR HOLES ---
hidden_im_vis.sort(key=lambda x: x[0], reverse=True)
top_vis = hidden_im_vis[:8]
if top_vis:
    fig_im = make_subplots(
        rows=len(top_vis), cols=2,
        subplot_titles=[
            t for _, p, d, _, lh, _, _, xh, _ in top_vis
            for t in (f"{p} {d.upper()} — Lateral Peel (d>d_cut) YZ | Red=IM Holes", f"{p} {d.upper()} — Top-Down XY Floor | Red=Floor Holes")
        ],
        horizontal_spacing=0.04, vertical_spacing=0.04
    )
    for r_i, (_, p, d, lat_yz, im_h, all_lh, fl_xy, xy_h, z_im_hi) in enumerate(top_vis, start=1):
        rgb_lat = np.zeros((*lat_yz.shape, 3), dtype=np.uint8)
        rgb_lat[lat_yz] = [90, 165, 110]
        rgb_lat[all_lh] = [255, 190, 0]   # Yellow = Upper/Middle lateral hole
        rgb_lat[im_h] = [255, 30, 30]     # Red = Inferior-Meatus lateral hole
        fig_im.add_trace(go.Image(z=rgb_lat[::-1, :]), row=r_i, col=1)

        rgb_xy = np.zeros((*fl_xy.shape, 3), dtype=np.uint8)
        rgb_xy[fl_xy] = [70, 140, 200]
        if np.any(xy_h):
            rgb_xy[ndimage.binary_dilation(xy_h, iterations=1)] = [255, 30, 30]
        fig_im.add_trace(go.Image(z=rgb_xy), row=r_i, col=2)

    fig_im.update_xaxes(showticklabels=False); fig_im.update_yaxes(showticklabels=False); fig_im.update_annotations(font_size=10)
    fig_im.update_layout(
        title="Hidden Inferior-Meatus Perforation Audit (Top 8 Cavities)<br>"
              "<sup>Left: Lateral Scroll Only (d>d_cut, septum peeled) — Red=Inferior Meatus Holes, Yellow=Middle Meatus Holes | Right: Bottom-14% XY Floor</sup>",
        height=230 * len(top_vis), showlegend=False, margin=dict(l=15, r=15, t=75, b=15)
    )
    out_im = os.path.join(MASTER_AUDIT_DIR, "stage2_hidden_inferior_meatus_audit.html")
    fig_im.write_html(out_im, include_plotlyjs="cdn")
    fig_im.show(config={"displayModeBar": True})
    print(f"\n  -> Saved Hidden Inferior-Meatus Audit: {out_im}")


# %%
# +
# =========================================================================
# 4A. STAGE 3 COMPUTE: POST-REPAIR CONSENSUS & PHASE-0 TEMPLATE GENERATION
#     (Retains 02's 0.35 + regional closing & 03's deep-dive Phase-0 physics)
# =========================================================================
def sdf_or_binary_mesh_convert(binary_path, output_path, use_sdf=True,
                               sdf_sigma=TARGET_SDF_SMOOTH_SIGMA_VOX,
                               remesh_pct=TARGET_REMESH_PCT, remesh_adapt=TARGET_REMESH_ADAPTIVITY):
    if use_sdf:
        s_img = sitk.ReadImage(binary_path)
        arr = (sitk.GetArrayFromImage(s_img) > 0)
        if np.any(arr):
            lbl, nc = label(arr, return_num=True, connectivity=3)
            if nc > 1:
                sz = np.bincount(lbl.ravel()); sz[0] = 0
                arr = (lbl == int(np.argmax(sz)))
            del lbl

            # Tight foreground crop + 8-voxel margin (eliminates double-padding; ~5x smaller array)
            zs, ys, xs = np.where(arr)
            z0, z1 = int(zs.min()), int(zs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            x0, x1 = int(xs.min()), int(xs.max())
            del zs, ys, xs

            pad_w = 8
            arr_crop = arr[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
            del arr
            arr_pad = np.pad(arr_crop, pad_width=pad_w, mode="constant", constant_values=False)
            del arr_crop

            sp_xyz = s_img.GetSpacing()
            sp_zyx = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))
            h_half = np.float32(0.5 * float(np.mean(sp_zyx)))

            # Sequential float32 EDTs (never hold two float64 3D arrays simultaneously)
            d_in = ndimage.distance_transform_edt(arr_pad, sampling=sp_zyx).astype(np.float32)
            d_in -= h_half
            d_out = ndimage.distance_transform_edt(~arr_pad, sampling=sp_zyx).astype(np.float32)
            d_out -= h_half
            sdf = np.where(arr_pad, d_in, -d_out)
            del d_in, d_out, arr_pad

            if sdf_sigma > 0.0:
                sdf = ndimage.gaussian_filter(sdf, sigma=float(sdf_sigma))

            org = np.array(s_img.GetOrigin(), dtype=np.float64)
            dr = np.array(s_img.GetDirection(), dtype=np.float64).reshape(3, 3)
            idx_shift_xyz = np.array([x0 - pad_w, y0 - pad_w, z0 - pad_w], dtype=np.float64)
            new_org = org + dr @ (idx_shift_xyz * np.array(sp_xyz, dtype=np.float64))

            sdf_im = sitk.GetImageFromArray(sdf)
            del sdf
            sdf_im.SetSpacing(sp_xyz)
            sdf_im.SetDirection(s_img.GetDirection())
            sdf_im.SetOrigin(tuple(new_org))

            tmp_sdf = output_path + ".tmp_sdf.nrrd"
            sitk.WriteImage(sdf_im, tmp_sdf)
            del sdf_im, s_img

            try:
                sw_im = sw.Image(tmp_sdf)
                mesh = sw_im.toMesh(0.0)
                del sw_im
                mesh.smoothSinc(iterations=10, passband=0.1)
                mesh.remeshPercent(percentage=float(remesh_pct), adaptivity=float(remesh_adapt))
                mesh.write(output_path)
                del mesh
            finally:
                if os.path.exists(tmp_sdf):
                    os.remove(tmp_sdf)
            gc.collect()
            return output_path

    img = sw.Image(binary_path); img.isolate(); img.pad(40, 0.0)
    mesh = img.toMesh(0.5); del img
    mesh.smoothSinc(iterations=30, passband=0.1)
    mesh.remeshPercent(percentage=float(remesh_pct), adaptivity=float(remesh_adapt))
    mesh.write(output_path)
    del mesh
    gc.collect()
    return output_path


def quick_vtk_topology_metrics(vtk_path):
    m = sw.Mesh(vtk_path)
    v, f = np.array(m.points(), dtype=np.float64), np.array(m.faces(), dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return 0.0, 0.0, 0, 0
    es = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    ue, uv = np.unique(es, axis=0), np.unique(f)
    adj = csr_matrix((np.ones(2 * len(ue), dtype=np.uint8), (np.concatenate([ue[:, 0], ue[:, 1]]), np.concatenate([ue[:, 1], ue[:, 0]]))), shape=(len(v), len(v)))
    _, cl = connected_components(adj, directed=False)
    genus = float(len(np.unique(cl[uv]))) - 0.5 * float(len(uv) - len(ue) + len(f))
    e_med = float(np.median(np.linalg.norm(v[ue[:, 1]] - v[ue[:, 0]], axis=1)))
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    ord_e = np.lexsort((es[:, 1], es[:, 0]))
    eo, fo = es[ord_e], np.tile(np.arange(len(f)), 3)[ord_e]
    same = np.all(eo[:-1] == eo[1:], axis=1)
    ang = np.degrees(np.arccos(np.clip(np.sum(fn_u[fo[:-1][same]] * fn_u[fo[1:][same]], axis=1), -1.0, 1.0)))
    return round(genus, 1), round(e_med, 2), int(np.sum(ang > 120.0)), len(v)


stage3_audit_cache = {}

if RUN_STAGE_3_PHASE0:
    print("\n==========================================================================")
    print(" STAGE 3: POST-REPAIR CONSENSUS & PHASE-0 TEMPLATE PARTICLE GENERATION    ")
    print("==========================================================================")
    for dom in domain_order:
        old_v = os.path.join(OPT_DIR, f"consensus_scaffold_{dom}.vtk")
        if os.path.exists(old_v) and not os.path.exists(os.path.join(PHASE0_BACKUP_DIR, os.path.basename(old_v))):
            shutil.copy2(old_v, PHASE0_BACKUP_DIR)
    if os.path.isdir(TEMPLATE_DIR) and not os.path.exists(os.path.join(PHASE0_BACKUP_DIR, "phase0_consensus_scaffold_particles")):
        shutil.copytree(TEMPLATE_DIR, os.path.join(PHASE0_BACKUP_DIR, "phase0_consensus_scaffold_particles"))

    ref_rep = next((os.path.join(OPT_DIR, f"{p}_right_repaired.nrrd") for p in target_patients if os.path.exists(os.path.join(OPT_DIR, f"{p}_right_repaired.nrrd"))), None)
    if ref_rep is None:
        raise FileNotFoundError("No *_right_repaired.nrrd files found. Run Stage 2 first.")
    ref_grid = sitk.ReadImage(ref_rep)
    sh = sitk.GetArrayFromImage(ref_grid).shape

    prob_post = {dom: np.zeros(sh, dtype=np.float32) for dom in domain_order}
    cnts = {dom: 0 for dom in domain_order}
    for p in target_patients:
        for dom in domain_order:
            fp = os.path.join(OPT_DIR, f"{p}_{dom}_repaired.nrrd")
            if not os.path.exists(fp):
                continue
            im = sitk.ReadImage(fp)
            if im.GetSize() != ref_grid.GetSize() or im.GetOrigin() != ref_grid.GetOrigin():
                im = sitk.Resample(im, ref_grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0, sitk.sitkUInt8)
            prob_post[dom] += (sitk.GetArrayFromImage(im) > 0).astype(np.float32); cnts[dom] += 1
    for dom in domain_order:
        if cnts[dom] > 0:
            prob_post[dom] /= float(cnts[dom])

    p_stack = np.stack([prob_post[d] for d in domain_order], axis=0)
    winner, max_p = np.argmax(p_stack, axis=0), np.max(p_stack, axis=0)
    raw_post_masks, closed_post_masks = {}, {}
    for d_idx, dom in enumerate(domain_order):
        r_bin = ((max_p >= CONSENSUS_THRESHOLD) & (winner == d_idx)).astype(np.uint8)
        raw_post_masks[dom] = r_bin
        r_im = sitk.GetImageFromArray(r_bin); r_im.CopyInformation(ref_grid)
        sitk.WriteImage(r_im, os.path.join(MASTER_AUDIT_DIR, f"stage3_consensus_repaired_{dom}_raw_preclose.nrrd"))

        m_im = region_specific_closing(r_im) if (dom != "pharynx" and APPLY_REGIONAL_CLOSING_STAGE3) else r_im
        arr_m = (sitk.GetArrayFromImage(m_im) > 0)
        lbl, nc = label(arr_m, return_num=True, connectivity=3)
        if nc > 1:
            sz = np.bincount(lbl.ravel()); sz[0] = 0
            arr_m = (lbl == int(np.argmax(sz)))
        closed_post_masks[dom] = ndimage.binary_fill_holes(arr_m)

    for d_idx, dom in enumerate(domain_order):
        oth_u = np.zeros(sh, dtype=bool)
        for o_dom in domain_order:
            if o_dom != dom:
                oth_u |= closed_post_masks[o_dom]
        ov = closed_post_masks[dom] & oth_u
        if np.any(ov):
            closed_post_masks[dom][ov & (winner != d_idx)] = False

    orig_rel, vtk_rel, clearance_rows = [], [], []
    for dom in domain_order:
        out_nrrd = os.path.join(OPT_DIR, f"consensus_repaired_{dom}.nrrd")
        c_arr = closed_post_masks[dom].astype(np.uint8)
        c_im = sitk.GetImageFromArray(c_arr); c_im.CopyInformation(ref_grid)
        sitk.WriteImage(c_im, out_nrrd)

        zi, yi, xi = np.where(c_arr > 0)
        min_clr = int(min(np.min(zi), c_arr.shape[0] - 1 - np.max(zi), np.min(yi), c_arr.shape[1] - 1 - np.max(yi), np.min(xi), c_arr.shape[2] - 1 - np.max(xi))) if len(zi) else 0

        out_vtk = os.path.join(OPT_DIR, f"consensus_scaffold_{dom}.vtk")
        sdf_or_binary_mesh_convert(out_nrrd, out_vtk, use_sdf=USE_SDF_MESH_FOR_PHASE0)
        g_val, med_e, s120, n_v = quick_vtk_topology_metrics(out_vtk)
        clearance_rows.append({"Domain": dom, "Clearance_Vox": min_clr, "Verts": n_v, "Genus": g_val, "MedEdge_mm": med_e, "Sharp120": s120})
        orig_rel.append(os.path.relpath(out_nrrd, OPT_DIR).replace("\\", "/"))
        vtk_rel.append(os.path.relpath(out_vtk, OPT_DIR).replace("\\", "/"))

    print("\n=== STAGE 3 POST-REPAIR CONSENSUS SCAFFOLD & CLEARANCE AUDIT ===")
    print(pd.DataFrame(clearance_rows).to_string(index=False))

    stage3_audit_cache.update(prob_post=prob_post, raw_post=raw_post_masks, closed_post={k: v.astype(np.uint8) for k, v in closed_post_masks.items()}, ref_img=ref_grid)

    # Exact Script 03 "Deep Dive" Phase-0 Gas-Repulsion Physics
    proj0 = sw.Project()
    sub0 = sw.Subject(); sub0.set_number_of_domains(3); sub0.set_display_name("consensus_scaffold")
    sub0.set_original_filenames(orig_rel); sub0.set_groomed_filenames(vtk_rel)
    proj0.set_subjects([sub0])

    p0_params = sw.Parameters()
    for k, v in {
        "multiscale": 0, "iterations_per_split": 3000, "optimization_iterations": 2000,
        "starting_regularization": 10.0, "ending_regularization": 1.0, "relative_weighting": 1.0,
        "initial_relative_weighting": 0.0001, "use_normals": [1, 1, 1], "normals_strength": [2.0, 2.0, 2.0],
        "use_geodesic_distance": 1, "procrustes_interval": 0, "procrustes_scaling": 0, "narrow_band": 32.0, "verbosity": 1
    }.items():
        p0_params.set(k, sw.Variant(v))
    p0_params.set("number_of_particles", sw.Variant([1024, 1024, 512]))
    proj0.set_parameters("optimize", p0_params)
    phase0_proj_file = os.path.join(OPT_DIR, "phase0_consensus_scaffold.swproj")
    proj0.save(phase0_proj_file)

    if RUN_PHASE0_OPTIMIZE_INLINE:
        p0_cmd = ["shapeworks", "optimize", "--progress", "--name", os.path.basename(phase0_proj_file)]
        print(f"\n  -> Executing Phase-0 Template Sampling: {' '.join(p0_cmd)} (cwd={OPT_DIR})")
        proc0 = subprocess.Popen(p0_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1, cwd=OPT_DIR)
        for line in proc0.stdout:
            print(line, end="")
        proc0.wait()
        if proc0.returncode != 0:
            raise subprocess.CalledProcessError(proc0.returncode, p0_cmd)
        print(f"  [SUCCESS] Repaired Phase-0 particles generated in: {TEMPLATE_DIR}")
else:
    print("\n--- STAGE 3 COMPUTE SKIPPED (Using existing Phase-0 scaffold & particles) ---")


# %%
# +
# =========================================================================
# 4B. STAGE 3 VERIFICATION CHECKPOINTS (2D-FIRST, MEMORY-SAFE, NO VTK CURVATURE)
# =========================================================================
def render_consensus_2d_before_after_closing(raw_dict, closed_dict, ref_img, title_prefix, out_html_name):
    """Lightweight 2D-only YZ verification of Before vs. After regional closing (zero marching_cubes RAM)."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            "Right YZ (Green=Raw 35%, Gold=Closing Added, Red=Pre-Holes)",
            "Left YZ (Green=Raw 35%, Gold=Closing Added, Red=Pre-Holes)"
        ],
        horizontal_spacing=0.06
    )
    z_sp = float(ref_img.GetSpacing()[2])
    z_inf_idx = int(CLOSING_Z_INF_MM / z_sp)
    z_sup_idx = int(CLOSING_Z_SUP_MM / z_sp)

    for col_i, dom in enumerate(("right", "left"), start=1):
        r_arr, c_arr = raw_dict.get(dom), closed_dict.get(dom)
        if r_arr is None or c_arr is None:
            continue
        r_yz = np.any(r_arr > 0, axis=2)
        c_yz = np.any(c_arr > 0, axis=2)
        add_yz = c_yz & (~r_yz)
        pre_holes = ndimage.binary_fill_holes(r_yz) & (~r_yz)

        H, W = r_yz.shape
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[r_yz] = [55, 175, 90]
        rgb[pre_holes] = [255, 45, 45]
        rgb[add_yz] = [255, 215, 0]
        fig.add_trace(go.Image(z=rgb[::-1, :]), row=1, col=col_i)

        y_inf_plot = H - 1 - z_inf_idx
        y_sup_plot = H - 1 - z_sup_idx
        fig.add_trace(go.Scatter(
            x=[0, W - 1], y=[y_inf_plot, y_inf_plot], mode="lines+text",
            line=dict(color="cyan", dash="dash", width=2),
            text=[f" Inf Close (Z<{CLOSING_Z_INF_MM:.0f}mm, r={CLOSING_R_INF})", ""],
            textposition="bottom right", textfont=dict(color="cyan", size=10),
            showlegend=False
        ), row=1, col=col_i)
        fig.add_trace(go.Scatter(
            x=[0, W - 1], y=[y_sup_plot, y_sup_plot], mode="lines+text",
            line=dict(color="magenta", dash="dash", width=2),
            text=[f" Sup Close (Z>{CLOSING_Z_SUP_MM:.0f}mm, r={CLOSING_R_SUP})", ""],
            textposition="top right", textfont=dict(color="magenta", size=10),
            showlegend=False
        ), row=1, col=col_i)

    fig.update_layout(
        title=f"{title_prefix}: 2D Consensus Before vs. After Regional Morphological Closing",
        height=470, margin=dict(l=20, r=20, t=75, b=20)
    )
    out_p = os.path.join(MASTER_AUDIT_DIR, out_html_name)
    fig.write_html(out_p, include_plotlyjs="cdn")
    fig.show(config={"displayModeBar": True})
    del fig
    gc.collect()
    print(f"  -> Saved 2D Consensus Before/After Audit: {out_p}", flush=True)


def run_stage3_verification_visuals():
    print("\n--- STAGE 3 VISUAL VERIFICATION SUITE (Checkpoints 3A & 3B) ---", flush=True)

    prob_p = stage3_audit_cache.get("prob_post")
    raw_p = stage3_audit_cache.get("raw_post")
    cls_p = stage3_audit_cache.get("closed_post")
    ref_im = stage3_audit_cache.get("ref_img")

    if ref_im is None and os.path.exists(os.path.join(OPT_DIR, "consensus_repaired_right.nrrd")):
        ref_im = sitk.ReadImage(os.path.join(OPT_DIR, "consensus_repaired_right.nrrd"))
    if raw_p is None and ref_im is not None:
        raw_p, cls_p = {}, {}
        for dom in domain_order:
            rp = os.path.join(MASTER_AUDIT_DIR, f"stage3_consensus_repaired_{dom}_raw_preclose.nrrd")
            cp = os.path.join(OPT_DIR, f"consensus_repaired_{dom}.nrrd")
            if os.path.exists(rp) and os.path.exists(cp):
                raw_p[dom] = sitk.GetArrayFromImage(sitk.ReadImage(rp))
                cls_p[dom] = sitk.GetArrayFromImage(sitk.ReadImage(cp))

    # 1. Lightweight 2D Checkpoint 3A-1 (3-Plane Density Heatmap)
    if prob_p:
        render_3plane_population_density_heatmap(
            prob_p, f"Checkpoint 3A-1: Post-Repair Cohort (N={total_targets} | Filled Vestibules & Roofs)",
            "stage3_chk3A_post_repair_density_heatmap.html", threshold=CONSENSUS_THRESHOLD
        )

    # 2. Lightweight 2D Checkpoint 3A-2 (YZ Before vs. After Regional Closing — zero 3D RAM!)
    if raw_p and cls_p and ref_im is not None:
        render_consensus_2d_before_after_closing(
            raw_p, cls_p, ref_im, "Checkpoint 3A-2 (Post-Repair Phase-0 Consensus)",
            "stage3_chk3A_2d_consensus_before_after.html"
        )
        if ENABLE_3D_VISUALS:
            render_consensus_before_after_closing(
                raw_p, cls_p, ref_im, "Checkpoint 3A-2 3D (Post-Repair Phase-0 Consensus)",
                "stage3_chk3A_3d_consensus_before_after.html"
            )

    # 3. Optional 3D Checkpoint 3B (Pure-NumPy sharpness — never calls VTK m.curvature()!)
    if ENABLE_3D_VISUALS:
        fig = make_subplots(
            rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
            subplot_titles=["Phase-0 Scaffold Surface Sharpness (Pure-NumPy)", "Phase-0 Template Particle Coverage (1024/1024/512)"],
            horizontal_spacing=0.02
        )
        p_cols = {"right": "gold", "left": "crimson", "pharynx": "dodgerblue"}
        for dom in domain_order:
            vp = os.path.join(OPT_DIR, f"consensus_scaffold_{dom}.vtk")
            pp = os.path.join(TEMPLATE_DIR, f"consensus_scaffold_{dom}_local.particles")
            if os.path.exists(vp):
                m = sw.Mesh(vp)
                v = np.array(m.points(), dtype=np.float32)
                f = np.array(m.faces(), dtype=np.int32)
                del m
                # Crash-safe pure-NumPy local normal variance (0=smooth, 1=sharp crease)
                fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
                fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                vn = np.zeros_like(v, dtype=np.float32)
                vc = np.zeros(len(v), dtype=np.float32)
                for c in range(3):
                    np.add.at(vn, f[:, c], fn_u)
                    np.add.at(vc, f[:, c], 1.0)
                sharp = 1.0 - np.clip(np.linalg.norm(vn, axis=1) / np.maximum(vc, 1.0), 0.0, 1.0)

                fig.add_trace(go.Mesh3d(
                    x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                    intensity=sharp, colorscale="Turbo", cmin=0.0, cmax=0.35,
                    name=f"{dom.capitalize()} Sharpness", showscale=(dom == "right")
                ), row=1, col=1)
                fig.add_trace(go.Mesh3d(
                    x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                    color="lightgray", opacity=0.35, flatshading=True, showlegend=False
                ), row=1, col=2)
                del v, f, fn, fn_u, vn, vc, sharp
            if os.path.exists(pp):
                pts = np.loadtxt(pp, dtype=np.float32)
                fig.add_trace(go.Scatter3d(
                    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
                    marker=dict(size=2.5, color=p_cols[dom]), name=f"{dom.capitalize()} Phase-0 ({len(pts)} pts)"
                ), row=1, col=2)
                del pts

        cam = dict(eye=dict(x=1.55, y=-1.45, z=0.35))
        fig.update_layout(
            title="Checkpoint 3B: Repaired Phase-0 Scaffold Sharpness & Template Particle Coverage",
            scene=dict(aspectmode="data", camera=cam), scene2=dict(aspectmode="data", camera=cam),
            height=640, margin=dict(l=10, r=10, t=70, b=10)
        )
        out_3b = os.path.join(MASTER_AUDIT_DIR, "stage3_chk3B_phase0_sharpness_and_particles.html")
        fig.write_html(out_3b, include_plotlyjs="cdn")
        if SHOW_HEAVY_3D_INLINE:
            fig.show(config={"displayModeBar": True, "scrollZoom": True})
        del fig
        print(f"  -> Saved 3D Phase-0 Scaffold Audit (open in browser): {out_3b}", flush=True)
    else:
        print("  -> [3D SKIPPED] ENABLE_3D_VISUALS=False (2D Checkpoints 3A-1 & 3A-2 completed cleanly).", flush=True)

    # Flush all 3D stage caches before Stage 4
    stage3_audit_cache.clear()
    if "stage1_audit_cache" in globals():
        stage1_audit_cache.clear()
    if "audit_2d_snapshots" in globals():
        audit_2d_snapshots.clear()
    if "subject_data" in globals():
        globals()["subject_data"].clear()
    gc.collect()
    print("  -> [RAM CLEANUP] Released prior 3D array caches.", flush=True)


if VIS_STAGE_3:
    run_stage3_verification_visuals()

# %%
# +
# =========================================================================
# 5A. STAGE 4 COMPUTE: ISOTROPIC SDF MESHING, HOMOLOGY WARP & 05c FLIP-RESCUE
# =========================================================================
MIN_DOT_KEEP, MAX_KEEP_DIST_MM, MIN_DOT_RESCUE = 0.25, 3.5, 0.35
MAX_SNAP_CAVITY_MM, MAX_SNAP_PHARYNX_MM, ANTI_CLUMP_SPACING_MM = 4.0, 5.0, 0.85

for dom in domain_order:
    vp = os.path.join(OPT_DIR, f"consensus_scaffold_{dom}.vtk")
    pp = os.path.join(TEMPLATE_DIR, f"consensus_scaffold_{dom}_local.particles")
    g, e, s120, nv = quick_vtk_topology_metrics(vp)
    npts = len(np.loadtxt(pp)) if os.path.exists(pp) else 0
    print(f"  [PHASE-0 {dom.upper():7s}] V={nv:5d} | Genus={g:4.1f} | MedEdge={e:.2f}mm | Sharp120={s120:3d} | TemplatePts={npts}")


def load_mesh_verts_and_outward_normals(vtk_path):
    m = sw.Mesh(vtk_path)
    v, f = np.array(m.points(), dtype=np.float64), np.array(m.faces(), dtype=np.int64)
    del m
    if len(v) == 0 or len(f) == 0:
        return v, np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if float(np.sum(v[f[:, 0]] * fn)) / 6.0 < 0.0:
        fn = -fn
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn); np.add.at(vn, f[:, 1], fn); np.add.at(vn, f[:, 2], fn)
    return v, vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def extract_turbinate_z_landmarks_from_nrrd(nrrd_path, domain, return_profile=False):
    if domain not in ("left", "right") or not os.path.exists(nrrd_path):
        return (None, None, None) if return_profile else None
    im = sitk.ReadImage(nrrd_path)
    arr = (sitk.GetArrayFromImage(im) > 0).astype(np.uint8)
    z_all = np.where(arr > 0)[0]
    if len(z_all) < 100:
        return (None, None, None) if return_profile else None
    X_sep, med_min = fit_septal_reference_surface(arr, domain)
    d_cut = detect_septal_offset_cut_depth(arr, X_sep, med_min, 3, 8)
    xg = np.arange(arr.shape[2], dtype=np.float32)[None, None, :]
    dg = (xg - X_sep[:, :, None]) if med_min else (X_sep[:, :, None] - xg)
    lat = (arr > 0) & (dg > float(d_cut))
    if not np.any(lat):
        return (None, None, None) if return_profile else None
    z0, z1 = int(np.min(z_all)), int(np.max(z_all))
    z_sp = max(1, z1 - z0)
    prof = ndimage.gaussian_filter1d(np.sum(lat, axis=(1, 2)).astype(np.float64), sigma=2.0, mode="nearest")
    u_vec = (np.arange(z0, z1 + 1) - z0) / float(z_sp)
    p_vec = prof[z0:z1 + 1] / max(float(np.max(prof[z0:z1 + 1])), 1e-6)
    z_il, z_md, z_mh = z0 + int(0.10 * z_sp), z0 + int(0.45 * z_sp), z0 + int(0.85 * z_sp)
    lm = None
    if z_md > z_il + 2 and z_mh > z_md + 2:
        z_im = z_il + int(np.argmax(prof[z_il:z_md]))
        z_mm = z_md + int(np.argmax(prof[z_md:z_mh]))
        if z_mm > z_im + 3:
            z_tr = z_im + int(np.argmin(prof[z_im:z_mm + 1]))
            if float(prof[z_tr] / max(min(prof[z_im], prof[z_mm]), 1e-6)) < 0.85:
                ui, ut, um = (z_im - z0) / z_sp, (z_tr - z0) / z_sp, (z_mm - z0) / z_sp
                if float(im.GetDirection()[8]) < 0.0:
                    ui, ut, um = 1.0 - um, 1.0 - ut, 1.0 - ui
                if 0.08 < ui < ut < um < 0.92:
                    lm = (float(ui), float(ut), float(um))
    if float(im.GetDirection()[8]) < 0.0:
        u_vec, p_vec = 1.0 - u_vec[::-1], p_vec[::-1]
    return (lm, u_vec, p_vec) if return_profile else lm


def build_smooth_1d_envelope(c_ind, c_dep, grid, p_lo=0.5, p_hi=99.5, sig=0.8):
    hw = max(1.5, (grid[-1] - grid[0]) / max(12.0, float(len(grid)) * 0.75))
    lo, hi = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    for i, cv in enumerate(grid):
        m = (c_ind >= cv - hw) & (c_ind <= cv + hw)
        if np.sum(m) >= 6:
            lo[i], hi[i] = np.percentile(c_dep[m], p_lo), np.percentile(c_dep[m], p_hi)
    v = ~np.isnan(lo)
    if not np.any(v):
        return np.zeros(len(grid)), np.ones(len(grid))
    return (
        ndimage.gaussian_filter1d(np.interp(grid, grid[v], lo[v]), sigma=sig, mode="nearest"),
        ndimage.gaussian_filter1d(np.interp(grid, grid[v], hi[v]), sigma=sig, mode="nearest")
    )


def warp_axis_by_2d_grid(warped, ref_al, clean_tar, tp1, tp99, nz=16, ny=16, p_lo=0.5, p_hi=99.5, sig=1.0):
    zc, yc = np.linspace(tp1[2], tp99[2], nz), np.linspace(tp1[1], tp99[1], ny)
    wz, wy = max(3.0, (tp99[2] - tp1[2]) / max(6.0, nz * 0.45)), max(3.5, (tp99[1] - tp1[1]) / max(6.0, ny * 0.45))
    rlo, rhi, tlo, thi = [np.full((nz, ny), np.nan) for _ in range(4)]
    for iz, z_v in enumerate(zc):
        rzm, tzm = np.abs(ref_al[:, 2] - z_v) <= wz, np.abs(clean_tar[:, 2] - z_v) <= wz
        for iy, y_v in enumerate(yc):
            rm, tm = rzm & (np.abs(ref_al[:, 1] - y_v) <= wy), tzm & (np.abs(clean_tar[:, 1] - y_v) <= wy)
            if np.sum(rm) >= 6 and np.sum(tm) >= 6:
                rlo[iz, iy], rhi[iz, iy] = np.percentile(ref_al[rm, 0], p_lo), np.percentile(ref_al[rm, 0], p_hi)
                tlo[iz, iy], thi[iz, iy] = np.percentile(clean_tar[tm, 0], p_lo), np.percentile(clean_tar[tm, 0], p_hi)
    for g in (rlo, rhi, tlo, thi):
        inv = np.isnan(g)
        if np.any(inv) and not np.all(inv):
            _, nn = ndimage.distance_transform_edt(inv, return_indices=True)
            g[inv] = g[nn[0][inv], nn[1][inv]]
        g[:, :] = ndimage.gaussian_filter(g, sigma=sig, mode="nearest")
    c2d = np.vstack([
        np.clip((warped[:, 2] - zc[0]) / max(zc[-1] - zc[0], 1e-4) * (nz - 1), 0, nz - 1),
        np.clip((warped[:, 1] - yc[0]) / max(yc[-1] - yc[0], 1e-4) * (ny - 1), 0, ny - 1)
    ])
    prl, prh = ndimage.map_coordinates(rlo, c2d, order=1, mode="nearest"), ndimage.map_coordinates(rhi, c2d, order=1, mode="nearest")
    ptl, pth = ndimage.map_coordinates(tlo, c2d, order=1, mode="nearest"), ndimage.map_coordinates(thi, c2d, order=1, mode="nearest")
    warped[:, 0] = ptl + ((warped[:, 0] - prl) / np.maximum(prh - prl, 1.5)) * (pth - ptl)
    return warped


def apply_monotonic_turbinate_z_warp(z_coords, z_lo, z_hi, ref_lm, tar_lm, max_shift_u=0.14):
    span = max(float(z_hi - z_lo), 1e-4); u = (z_coords - z_lo) / span
    rk = np.array([0.0, ref_lm[0], ref_lm[1], ref_lm[2], 1.0], dtype=np.float64)
    tk = np.clip(np.array([0.0, tar_lm[0], tar_lm[1], tar_lm[2], 1.0], dtype=np.float64), rk - max_shift_u, rk + max_shift_u)
    tk[0], tk[-1] = 0.0, 1.0
    for k in range(1, 4):
        tk[k] = max(tk[k], tk[k - 1] + 0.075)
    for k in range(3, 0, -1):
        tk[k] = min(tk[k], tk[k + 1] - 0.075)
    if not np.all(np.diff(rk) > 0.02) or not np.all(np.diff(tk) > 0.02):
        return z_coords
    pchip = PchipInterpolator(rk, tk, extrapolate=False)
    return z_lo + np.where((u >= 0.0) & (u <= 1.0), pchip(np.clip(u, 0.0, 1.0)), u) * span


def slice_profiled_homology_warp(pts, ref_pts, tar_pts, domain, ref_z_lm=None, tar_z_lm=None, margin_mm=8.0):
    warped = np.array(pts, dtype=np.float64, copy=True)
    rp1, rp99 = np.percentile(ref_pts, 0.5, axis=0), np.percentile(ref_pts, 99.5, axis=0)
    vt = np.all((tar_pts >= rp1 - margin_mm) & (tar_pts <= rp99 + margin_mm), axis=1)
    ct = tar_pts[vt] if np.sum(vt) >= 50 else tar_pts
    tp1, tp99 = np.percentile(ct, 0.5, axis=0), np.percentile(ct, 99.5, axis=0)
    gs = np.maximum(tp99 - tp1, 1e-4) / np.maximum(rp99 - rp1, 1e-4)
    warped = tp1 + (warped - rp1) * gs
    ref_al = tp1 + (ref_pts - rp1) * gs

    if domain in ("left", "right"):
        # Exact 05c cavity warp: smooth unclamped 1-99% Z(y) envelope + 16x16 2D X-grid (zero Y(z) shear)
        yg = np.linspace(tp1[1], tp99[1], 28)
        rzl, rzh = build_smooth_1d_envelope(ref_al[:, 1], ref_al[:, 2], yg, 1.0, 99.0, 1.4)
        tzl, tzh = build_smooth_1d_envelope(ct[:, 1], ct[:, 2], yg, 1.0, 99.0, 1.4)
        for a in (warped, ref_al):
            p_rzl, p_rzh = np.interp(a[:, 1], yg, rzl), np.interp(a[:, 1], yg, rzh)
            p_tzl, p_tzh = np.interp(a[:, 1], yg, tzl), np.interp(a[:, 1], yg, tzh)
            a[:, 2] = p_tzl + ((a[:, 2] - p_rzl) / np.maximum(p_rzh - p_rzl, 1.5)) * (p_tzh - p_tzl)

        warped = warp_axis_by_2d_grid(warped, ref_al, ct, tp1, tp99, 16, 16, 1.0, 99.0, 1.2)
    else:
        zg = np.linspace(tp1[2], tp99[2], 22)
        ryl, ryh = build_smooth_1d_envelope(ref_al[:, 2], ref_al[:, 1], zg, 0.5, 99.5, 1.0)
        tyl, tyh = build_smooth_1d_envelope(ct[:, 2], ct[:, 1], zg, 0.5, 99.5, 1.0)
        for a in (warped, ref_al):
            p_ryl, p_ryh = np.interp(a[:, 2], zg, ryl), np.interp(a[:, 2], zg, ryh)
            p_tyl, p_tyh = np.interp(a[:, 2], zg, tyl), np.interp(a[:, 2], zg, tyh)
            a[:, 1] = p_tyl + ((a[:, 1] - p_ryl) / np.maximum(p_ryh - p_ryl, 1.5)) * (p_tyh - p_tyl)

        yg = np.linspace(tp1[1], tp99[1], 22)
        rzl, rzh = build_smooth_1d_envelope(ref_al[:, 1], ref_al[:, 2], yg, 0.5, 99.5, 1.0)
        tzl, tzh = build_smooth_1d_envelope(ct[:, 1], ct[:, 2], yg, 0.5, 99.5, 1.0)
        for a in (warped, ref_al):
            p_rzl, p_rzh = np.interp(a[:, 1], yg, rzl), np.interp(a[:, 1], yg, rzh)
            p_tzl, p_tzh = np.interp(a[:, 1], yg, tzl), np.interp(a[:, 1], yg, tzh)
            a[:, 2] = p_tzl + ((a[:, 2] - p_rzl) / np.maximum(p_rzh - p_rzl, 1.5)) * (p_tzh - p_tzl)

        warped = warp_axis_by_2d_grid(warped, ref_al, ct, tp1, tp99, 18, 18, 0.5, 99.5, 0.85)
    return warped


def selective_flip_rescue_snap(warped_pts, ref_pt_normals, tar_verts, tar_normals,
                               min_dot_keep=MIN_DOT_KEEP, min_dot_rescue=MIN_DOT_RESCUE,
                               max_keep_dist_mm=MAX_KEEP_DIST_MM, max_snap_mm=MAX_SNAP_CAVITY_MM,
                               min_spacing_mm=ANTI_CLUMP_SPACING_MM, k_cand=96):
    """
    05c-Verified Selective Flip-Rescue Snap:
      - Keeps well-aligned particles (dot >= 0.25 & dist <= 3.5 mm) in smooth Stage-A warp
        positions so lateral scroll particles are never snapped across the turbinate bone gap.
      - Rescues ONLY inverted or >3.5 mm suspended particles within a strict 4.0 mm cap
        (no wide fallback radius).
    """
    tree = cKDTree(tar_verts)
    raw_d, raw_i = tree.query(warped_pts, k=1)
    dots_pre = np.sum(ref_pt_normals * tar_normals[raw_i], axis=1)
    flips_pre = int(np.sum(dots_pre < 0.0))
    clumps_pre = int(np.sum(cKDTree(warped_pts).query(warped_pts, k=2)[0][:, 1] < 0.60))
    snapped = np.array(warped_pts, dtype=np.float64, copy=True)
    n_res = 0

    if ENABLE_SELECTIVE_FLIP_RESCUE:
        r_idx = np.where((dots_pre < min_dot_keep) | (raw_d > max_keep_dist_mm))[0]
        if len(r_idx):
            r_ord = r_idx[np.argsort(dots_pre[r_idx])]
            ku = min(k_cand, len(tar_verts))
            cd_a, ci_a = tree.query(warped_pts[r_ord], k=ku)
            if ku == 1:
                cd_a, ci_a = cd_a[:, None], ci_a[:, None]
            for ri, pi in enumerate(r_ord):
                ii, di = ci_a[ri], cd_a[ri]
                dti = tar_normals[ii] @ ref_pt_normals[pi]
                comp = (dti >= min_dot_rescue) & (di <= max_snap_mm)
                if not np.any(comp):
                    comp = (dti >= min_dot_keep) & (di <= max_snap_mm)
                if not np.any(comp):
                    continue
                ci, cd, cdot = ii[comp], di[comp], dti[comp]
                if len(ci) > 32:
                    tk = np.argsort(cd)[:32]
                    ci, cd, cdot = ci[tk], cd[tk], cdot[tk]
                da = np.linalg.norm(tar_verts[ci][:, None, :] - snapped[None, :, :], axis=2)
                da[:, pi] = np.inf
                mnb = np.min(da, axis=1)
                scores = cd + 0.50 * (1.0 - cdot) + np.where(mnb < min_spacing_mm, 6.0 * (min_spacing_mm - mnb), 0.0)
                snapped[pi] = tar_verts[ci[int(np.argmin(scores))]]
                n_res += 1

    post_d, post_i = tree.query(snapped, k=1)
    dots_post = np.sum(ref_pt_normals * tar_normals[post_i], axis=1)
    return snapped, {
        "flips_before": flips_pre, "flips_after": int(np.sum(dots_post < 0.0)),
        "clumps_before": clumps_pre, "clumps_after": int(np.sum(cKDTree(snapped).query(snapped, k=2)[0][:, 1] < 0.60)),
        "n_rescued": n_res, "mean_dist_after": float(np.mean(post_d)),
        "dists_after": post_d, "dots_after": dots_post
    }


project2 = sw.Project()
subjects_list2, init_normal_audit, cohort_init_rows = [], {}, []
test_subject = target_patients[0] if target_patients else PRIORITY_SUBJECT

if RUN_STAGE_4_INIT:
    print("\n==========================================================================")
    print(f" STAGE 4: ISOTROPIC {TARGET_REMESH_PCT} MESHING, WARP & 05c FLIP-RESCUE  ")
    print("==========================================================================")
    tpl_paths = [os.path.join(TEMPLATE_DIR, f"consensus_scaffold_{d}_local.particles") for d in domain_order]
    for tp in tpl_paths:
        if not os.path.exists(tp):
            raise FileNotFoundError(f"Missing Phase-0 template: {tp}. Run Stage 3 first.")

    cons_ref_pts, cons_pt_norms, cons_z_lm = {}, {}, {}
    for d_idx, dom in enumerate(domain_order):
        cn = os.path.join(OPT_DIR, f"consensus_repaired_{dom}.nrrd")
        if not os.path.exists(cn):
            cn = os.path.join(INPUT_DIR, f"consensus_mask_{dom}.nrrd")
        cons_z_lm[dom] = extract_turbinate_z_landmarks_from_nrrd(cn, dom) if ENABLE_TURBINATE_GROOVE_WARP else None
        cv, cn_n = load_mesh_verts_and_outward_normals(os.path.join(OPT_DIR, f"consensus_scaffold_{dom}.vtk"))
        cons_ref_pts[dom] = cv
        _, nn3 = cKDTree(cv).query(np.loadtxt(tpl_paths[d_idx]), k=min(3, len(cv)))
        an = np.mean(cn_n[nn3], axis=1) if nn3.ndim > 1 else cn_n[nn3]
        cons_pt_norms[dom] = an / np.maximum(np.linalg.norm(an, axis=1, keepdims=True), 1e-12)

    for idx, p in enumerate(target_patients):
        print(f"  -> [{idx+1}/{total_targets}] Preparing {p}...")
        sub = sw.Subject(); sub.set_number_of_domains(3); sub.set_display_name(p)
        of, vf, pf = [], [], []
        init_normal_audit[p] = {}
        for d_idx, dom in enumerate(domain_order):
            ro = os.path.join(OPT_DIR, f"{p}_{dom}_repaired.nrrd")
            if not os.path.exists(ro):
                ro = os.path.join(INPUT_DIR, f"{p}_{dom}.nrrd")
            vp, pp = os.path.join(OPT_DIR, f"{p}_{dom}_target.vtk"), os.path.join(OPT_DIR, f"{p}_{dom}_init.particles")
            if FORCE_REMESH or not os.path.exists(vp):
                sdf_or_binary_mesh_convert(
                    ro, vp, use_sdf=ENABLE_SDF_SMOOTH_MESHING,
                    sdf_sigma=TARGET_SDF_SMOOTH_SIGMA_VOX,
                    remesh_pct=TARGET_REMESH_PCT, remesh_adapt=TARGET_REMESH_ADAPTIVITY
                )
            vg, ve, vs120, _ = quick_vtk_topology_metrics(vp)
            tv, tn = load_mesh_verts_and_outward_normals(vp)
            t_lm = extract_turbinate_z_landmarks_from_nrrd(ro, dom) if (ENABLE_TURBINATE_GROOVE_WARP and dom in ("left", "right")) else None
            wpts = slice_profiled_homology_warp(np.loadtxt(tpl_paths[d_idx]), cons_ref_pts[dom], tv, dom, cons_z_lm[dom], t_lm, 8.0)
            wpts, nst = selective_flip_rescue_snap(
                wpts, cons_pt_norms[dom], tv, tn,
                max_snap_mm=MAX_SNAP_CAVITY_MM if dom in ("left", "right") else MAX_SNAP_PHARYNX_MM
            )
            init_normal_audit[p][dom] = nst
            cohort_init_rows.append({
                "Subject": p, "Domain": dom, "VTK_Genus": vg, "MedEdge_mm": ve, "Sharp120": vs120,
                "GrooveWarped": bool(t_lm is not None), "Rescued_Pts": nst["n_rescued"],
                "Flips90_Pre": nst["flips_before"], "Flips90_Post": nst["flips_after"],
                "Clumps_Post": nst["clumps_after"], "MeanDist_mm": round(nst["mean_dist_after"], 2)
            })
            if idx == 0 or p in VERBOSE_AUDIT_SUBJECTS:
                print(f"       [{dom.upper():7s}] Genus={vg:4.1f} Edge={ve:.2f}mm S120={vs120:3d} | "
                      f"Rescued={nst['n_rescued']:3d} | Flips90:{nst['flips_before']:3d}->{nst['flips_after']:2d} | Clumps:{nst['clumps_after']:2d}")
            np.savetxt(pp, wpts)
            of.append(os.path.relpath(ro, OPT_DIR).replace("\\", "/"))
            vf.append(os.path.relpath(vp, OPT_DIR).replace("\\", "/"))
            pf.append(os.path.relpath(pp, OPT_DIR).replace("\\", "/"))
        sub.set_original_filenames(of); sub.set_groomed_filenames(vf)
        sub.set_landmarks_filenames(pf); sub.set_local_particle_filenames(pf); sub.set_world_particle_filenames(pf)
        sub.set_extra_values({"fixed": "no"})
        subjects_list2.append(sub)

    project2.set_subjects(subjects_list2)
    df_init_sum = pd.DataFrame(cohort_init_rows)
    df_init_sum.to_csv(os.path.join(MASTER_AUDIT_DIR, "stage4_pre_phase7_init_audit.csv"), index=False)
    print("\n=== STAGE 4 PRE-PHASE-7 VTK GENUS, SHARPNESS & INIT-FLIP SUMMARY ===")
    for dom in domain_order:
        sd = df_init_sum[df_init_sum["Domain"] == dom]
        if not sd.empty:
            print(f"  [{dom.upper():7s}] Genus Med={sd['VTK_Genus'].median():4.1f} Max={sd['VTK_Genus'].max():5.1f} (G=0: {int((sd['VTK_Genus']==0).sum())}/{len(sd)}) | "
                  f"MedEdge={sd['MedEdge_mm'].median():.2f}mm | Sharp120={sd['Sharp120'].median():4.1f} | "
                  f"MedRescued={sd['Rescued_Pts'].median():4.1f} | Flips90:{sd['Flips90_Pre'].median():4.1f}->{sd['Flips90_Post'].median():4.1f} | Clumps={sd['Clumps_Post'].median():.1f}")
else:
    print("\n--- STAGE 4 COMPUTE SKIPPED ---")


# %%
# =========================================================================
# 5B. STAGE 4 VERIFICATION CHECKPOINTS (4A COHORT GENUS/GROOVE, 4B COVERAGE, 4C FLIPS)
# =========================================================================
def run_stage4_verification_visuals(subject_id=test_subject):
    print(f"\n--- STAGE 4 VISUAL VERIFICATION SUITE (Checkpoints 4A - 4C | Focus: {subject_id}) ---")

    # Checkpoint 4A: Cohort VTK Genus, Sharp120, Iter-0 Flips + Turbinate Z-Groove Alignment Curve
    init_csv = os.path.join(MASTER_AUDIT_DIR, "stage4_pre_phase7_init_audit.csv")
    if os.path.exists(init_csv):
        df_i = pd.read_csv(init_csv)
        cav_i = df_i[df_i["Domain"].isin(["right", "left"])]
        fig_4a = make_subplots(
            rows=1, cols=3,
            subplot_titles=["VTK Genus After SDF 0.30 Meshing", "Iter-0 Normal Flips (Pre vs. Post Rescue)", f"Turbinate Z-Groove Profile ({subject_id} Right)"]
        )
        for dom, col in (("right", "goldenrod"), ("left", "steelblue")):
            sd = cav_i[cav_i["Domain"] == dom]
            fig_4a.add_trace(go.Box(y=sd["VTK_Genus"], name=f"{dom.capitalize()} Genus", marker_color=col), row=1, col=1)
        fig_4a.add_trace(go.Box(y=cav_i["Flips90_Pre"], name="Pre-Rescue", marker_color="crimson"), row=1, col=2)
        fig_4a.add_trace(go.Box(y=cav_i["Flips90_Post"], name="Post-Rescue", marker_color="mediumseagreen"), row=1, col=2)

        c_fp = os.path.join(OPT_DIR, "consensus_repaired_right.nrrd")
        t_fp = os.path.join(OPT_DIR, f"{subject_id}_right_repaired.nrrd")
        c_lm, cu, cp = extract_turbinate_z_landmarks_from_nrrd(c_fp, "right", return_profile=True)
        t_lm, tu, tp = extract_turbinate_z_landmarks_from_nrrd(t_fp, "right", return_profile=True)
        if cu is not None and tu is not None:
            fig_4a.add_trace(go.Scatter(x=cp, y=cu, mode="lines", name="Consensus Lateral Profile", line=dict(color="gray", dash="dash")), row=1, col=3)
            fig_4a.add_trace(go.Scatter(x=tp, y=tu, mode="lines", name=f"{subject_id} Lateral Profile", line=dict(color="darkorange")), row=1, col=3)
            if t_lm is not None:
                for lbl_k, uv_k in zip(("IM Peak", "Trough", "MM Peak"), t_lm):
                    fig_4a.add_hline(y=uv_k, line_dash="dot", line_color="darkorange", annotation_text=lbl_k, row=1, col=3)
        fig_4a.update_yaxes(title_text="Normalized Height u [0-1]", row=1, col=3)
        fig_4a.update_layout(title="Checkpoint 4A: SDF Meshing Genus, Flip-Rescue & Turbinate Groove Alignment", height=450)
        fig_4a.write_html(os.path.join(MASTER_AUDIT_DIR, "stage4_chk4A_genus_flips_grooves.html"), include_plotlyjs="cdn")
        fig_4a.show(config={"displayModeBar": True})

    # Checkpoints 4B & 4C: 3D Homology Coverage & Surface Offset / Iter-0 Normal-Flip Audit
    fig_b, fig_c = go.Figure(), go.Figure()
    all_pts, all_d, all_dot = [], [], []
    for dom in domain_order:
        vp, pp = os.path.join(OPT_DIR, f"{subject_id}_{dom}_target.vtk"), os.path.join(OPT_DIR, f"{subject_id}_{dom}_init.particles")
        if not (os.path.exists(vp) and os.path.exists(pp)):
            continue
        m = sw.Mesh(vp); v, f = np.array(m.points()), np.array(m.faces()); pts = np.loadtxt(pp)
        for fg in (fig_b, fig_c):
            fg.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], color="lightgray", opacity=0.35, flatshading=True, name=f"{dom.capitalize()} Mesh"))
        fig_b.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", marker=dict(size=3.0, color=pts[:, 1], colorscale="Turbo"), name=f"{dom.capitalize()} Init ({len(pts)})"))
        st = init_normal_audit.get(subject_id, {}).get(dom)
        if st is not None:
            all_pts.append(pts); all_d.append(st["dists_after"]); all_dot.append(st["dots_after"])

    cam = dict(eye=dict(x=1.6, y=-1.35, z=0.35))
    fig_b.update_layout(title=f"Checkpoint 4B: Initialized Homology Coverage ({subject_id} — Verify Vestibules & Meatuses)", scene=dict(aspectmode="data", camera=cam), height=620)
    fig_b.write_html(os.path.join(MASTER_AUDIT_DIR, f"stage4_chk4B_coverage_{subject_id}.html"), include_plotlyjs="cdn")
    fig_b.show(config={"displayModeBar": True, "scrollZoom": True})

    if all_pts:
        P, D, DOT = np.vstack(all_pts), np.concatenate(all_d), np.concatenate(all_dot)
        m_fl = DOT < 0.0; m_sp = (~m_fl) & (D > 3.5); m_md = (~m_fl) & (D > 2.0) & (D <= 3.5); m_ok = (~m_fl) & (D <= 2.0)
        for mk, col, sym, sz, lb in (
            (m_ok, "forestgreen", "circle", 3.0, f"Snapped & Aligned (<=2.0mm) [{int(np.sum(m_ok))}]"),
            (m_md, "orange", "circle", 3.5, f"Moderate Offset (2.0-3.5mm) [{int(np.sum(m_md))}]"),
            (m_sp, "red", "circle", 4.5, f"Suspended (>3.5mm) [{int(np.sum(m_sp))}]"),
            (m_fl, "deeppink", "diamond", 5.5, f"Iter-0 Normal Flips (>90°) [{int(np.sum(m_fl))}]"),
        ):
            if np.any(mk):
                fig_c.add_trace(go.Scatter3d(x=P[mk, 0], y=P[mk, 1], z=P[mk, 2], mode="markers", marker=dict(size=sz, color=col, symbol=sym), name=lb))
    fig_c.update_layout(title=f"Checkpoint 4C: Surface Offset & Iter-0 Normal-Flip Audit ({subject_id})", scene=dict(aspectmode="data", camera=cam), height=640)
    fig_c.write_html(os.path.join(MASTER_AUDIT_DIR, f"stage4_chk4C_flips_{subject_id}.html"), include_plotlyjs="cdn")
    fig_c.show(config={"displayModeBar": True, "scrollZoom": True})


if VIS_STAGE_4:
    run_stage4_verification_visuals(test_subject)

# %%
# +
# =========================================================================
# 10-SECOND ROOT-CAUSE ISOLATION: 00 CONSENSUS vs. 00 WARP vs. 05c BASELINE
# (Read-only — modifies nothing on disk)
# =========================================================================
import os
import numpy as np
import SimpleITK as sitk
import shapeworks as sw
from scipy import ndimage
from scipy.spatial import cKDTree
import plotly.graph_objects as go
from plotly.subplots import make_subplots

LEGACY_OPT_DIR = os.path.join(WORKING_DIR, "optimization_ready")
LEGACY_TPL_DIR = os.path.join(LEGACY_OPT_DIR, "phase0_consensus_scaffold_particles")


def _warp_05c_exact(pts, ref_pts, tar_pts, margin_mm=8.0):
    """Exact Stage-4 cavity warp from 05c_phase02_See-Through.py (no VALVE_Y_WARP, no clipping, 1-99%)."""
    warped = np.array(pts, dtype=np.float64, copy=True)
    rp1, rp99 = np.percentile(ref_pts, 0.5, axis=0), np.percentile(ref_pts, 99.5, axis=0)
    vt = np.all((tar_pts >= rp1 - margin_mm) & (tar_pts <= rp99 + margin_mm), axis=1)
    ct = tar_pts[vt] if np.sum(vt) >= 50 else tar_pts
    tp1, tp99 = np.percentile(ct, 0.5, axis=0), np.percentile(ct, 99.5, axis=0)
    gs = np.maximum(tp99 - tp1, 1e-4) / np.maximum(rp99 - rp1, 1e-4)
    warped = tp1 + (warped - rp1) * gs
    ref_al = tp1 + (ref_pts - rp1) * gs

    yg = np.linspace(tp1[1], tp99[1], 28)
    rzl, rzh = build_smooth_1d_envelope(ref_al[:, 1], ref_al[:, 2], yg, 1.0, 99.0, 1.4)
    tzl, tzh = build_smooth_1d_envelope(ct[:, 1], ct[:, 2], yg, 1.0, 99.0, 1.4)
    for a in (warped, ref_al):
        p_rzl, p_rzh = np.interp(a[:, 1], yg, rzl), np.interp(a[:, 1], yg, rzh)
        p_tzl, p_tzh = np.interp(a[:, 1], yg, tzl), np.interp(a[:, 1], yg, tzh)
        a[:, 2] = p_tzl + ((a[:, 2] - p_rzl) / np.maximum(p_rzh - p_rzl, 1.5)) * (p_tzh - p_tzl)

    return warp_axis_by_2d_grid(warped, ref_al, ct, tp1, tp99, 16, 16, 1.0, 99.0, 1.2)


def _eval_config(label_name, ref_vtk, ref_pts_p, tar_vtk, warp_mode, dom):
    if not (os.path.exists(ref_vtk) and os.path.exists(ref_pts_p) and os.path.exists(tar_vtk)):
        print(f"  [{label_name:34s}] SKIPPED (missing file)")
        return
    cv, cn = load_mesh_verts_and_outward_normals(ref_vtk)
    tv, tn = load_mesh_verts_and_outward_normals(tar_vtk)
    pts = np.loadtxt(ref_pts_p)
    _, nn3 = cKDTree(cv).query(pts, k=min(3, len(cv)))
    ref_n = np.mean(cn[nn3], axis=1)
    ref_n /= np.maximum(np.linalg.norm(ref_n, axis=1, keepdims=True), 1e-12)

    if warp_mode == "00":
        w = slice_profiled_homology_warp(pts, cv, tv, dom, None, None, 8.0)
    else:
        w = _warp_05c_exact(pts, cv, tv, 8.0)

    w_snap, st = selective_flip_rescue_snap(w, ref_n, tv, tn, min_dot_keep=0.25, min_dot_rescue=0.35, max_keep_dist_mm=3.5, max_snap_mm=4.0, k_cand=96)
    z_lo_cut = np.percentile(tv[:, 2], 35)
    im_flips = int(np.sum((st["dots_after"] < 0.0) & (w_snap[:, 2] <= z_lo_cut)))
    susp_35  = int(np.sum(st["dists_after"] > 3.5))
    print(f"  [{label_name:34s}] Flips(>90°): {st['flips_before']:3d}->{st['flips_after']:2d} (Lower-35% IM={im_flips:2d}) | "
          f"Rescued={st['n_rescued']:3d} | Susp(>3.5mm)={susp_35:2d} | MeanDist={st['mean_dist_after']:.2f}mm")


print("=== A/B ISOLATION ON P020 (USING 00'S P020_*_target.vtk) ===")
for dom in ("right", "left"):
    print(f"\n--- P020 {dom.upper()} ---")
    tar_vtk = os.path.join(OPT_DIR, f"P020_{dom}_target.vtk")
    v00, p00 = os.path.join(OPT_DIR, f"consensus_scaffold_{dom}.vtk"), os.path.join(TEMPLATE_DIR, f"consensus_scaffold_{dom}_local.particles")
    v5c, p5c = os.path.join(LEGACY_OPT_DIR, f"consensus_scaffold_{dom}.vtk"), os.path.join(LEGACY_TPL_DIR, f"consensus_scaffold_{dom}_local.particles")

    _eval_config("A: 00 Consensus + 00 Warp",       v00, p00, tar_vtk, "00",  dom)
    _eval_config("B: 00 Consensus + 05c Exact Warp", v00, p00, tar_vtk, "05c", dom)
    _eval_config("C: 05c Consensus + 05c Exact Warp", v5c, p5c, tar_vtk, "05c", dom)

# --- CORONAL (X, Z) CHECK: DID CLOSING_R_INF=5 BLOAT 00'S STAGE-3 INFERIOR MEATUS? ---
p_pre  = os.path.join(MASTER_AUDIT_DIR, "stage3_consensus_repaired_right_raw_preclose.nrrd")
p_post = os.path.join(OPT_DIR, "consensus_repaired_right.nrrd")
p_leg  = os.path.join(WORKING_DIR, "processed_domains", "consensus_mask_right.nrrd")

if os.path.exists(p_pre) and os.path.exists(p_post):
    a_pre  = sitk.GetArrayFromImage(sitk.ReadImage(p_pre)) > 0
    a_post = sitk.GetArrayFromImage(sitk.ReadImage(p_post)) > 0
    a_leg  = (sitk.GetArrayFromImage(sitk.ReadImage(p_leg)) > 0) if os.path.exists(p_leg) else None
    ys_occ = np.where(np.any(a_post, axis=(0, 2)))[0]
    y_sls  = [int(np.percentile(ys_occ, q)) for q in (35, 55, 75)]
    z_inf_idx = int(CLOSING_Z_INF_MM / TARGET_SPACING_MM)

    n_rows = 3 if a_leg is not None else 2
    row_names = ["00 Pre-Close (Raw 35%)", "00 Post-Close (r=5 below Z=90)", "Legacy 05c Consensus"][:n_rows]
    fig = make_subplots(rows=n_rows, cols=3, subplot_titles=[f"{rn} (Y={y})" for rn in row_names for y in y_sls], horizontal_spacing=0.03, vertical_spacing=0.06)

    for r_i, arr_show in enumerate(([a_pre, a_post, a_leg] if a_leg is not None else [a_pre, a_post]), start=1):
        for c_i, y_sl in enumerate(y_sls, start=1):
            sl = arr_show[:, y_sl, :].astype(np.uint8)
            fig.add_trace(go.Heatmap(z=sl, colorscale=[[0, "rgb(18,18,24)"], [1, "rgb(75,185,120)"]], showscale=False), row=r_i, col=c_i)
            fig.add_hline(y=z_inf_idx, line_dash="dash", line_color="cyan", row=r_i, col=c_i)
            fig.update_yaxes(scaleanchor=f"x{'' if (r_i==1 and c_i==1) else (r_i-1)*3+c_i}", scaleratio=1, row=r_i, col=c_i)

    fig.update_layout(title="Coronal X-Z Check: Did CLOSING_R_INF=5 Bloat/Fuse the Inferior Meatus in 00 Stage 3?<br><sup>Cyan line = Z=45mm (z_idx=90) closing cutoff</sup>", height=280 * n_rows)
    fig.show(config={"displayModeBar": True})

# %%
# +
# =========================================================================
# 6. STAGE 5: DOMAIN-SEPARATED FULL-COHORT GEODESIC OPT -> JOINT 3-DOMAIN SSM
#    - Right & Left Cavities: N=73 unfrozen, use_geodesic_distance=1 (1/3 RAM)
#    - Pharynx              : N=73 unfrozen, Euclidean + normals (~1 min)
#    - Automatically combines all 3 into phase2_unified_full_cohort.swproj
# =========================================================================
SINGLE_DOMAIN_CONFIG = {
    "right": {
        "n_particles": 1024,
        "use_geodesic_distance": 1,
        "normals_strength": 3.0,
        "optimization_iterations": 350,
        "relative_weighting": 1.5,          # Crisp correspondence without widening geodesic cache radius
        "starting_regularization": 200.0,
        "ending_regularization": 2.0,
    },
    "left": {
        "n_particles": 1024,
        "use_geodesic_distance": 1,
        "normals_strength": 3.0,
        "optimization_iterations": 350,
        "relative_weighting": 1.5,
        "starting_regularization": 200.0,
        "ending_regularization": 2.0,
    },
    "pharynx": {
        "n_particles": 512,
        "use_geodesic_distance": 0,         # Smooth convex tube (~1 min total)
        "normals_strength": 2.0,
        "optimization_iterations": 500,
        "relative_weighting": 1.0,
        "starting_regularization": 100.0,
        "ending_regularization": 1.0,
    },
}

# Set False for any domain that already finished to resume seamlessly after a pause
RUN_DOMAIN_OPT = {"right": True, "left": True, "pharynx": True}


def _run_sw_subprocess(proj_path, label_tag):
    cmd = ["shapeworks", "optimize", "--progress", "--name", os.path.basename(proj_path)]
    print(f"\n  [{label_tag}] Executing: {' '.join(cmd)} in {OPT_DIR}\n", flush=True)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        universal_newlines=True, bufsize=1, cwd=OPT_DIR
    )
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _find_opt_particle(dom_p_dir, sid, kind):
    for pat in (f"{sid}_*_target_{kind}.particles", f"{sid}_*_{kind}.particles", f"{sid}*{kind}.particles"):
        hits = sorted(glob.glob(os.path.join(dom_p_dir, pat)))
        if hits:
            return hits[0]
    return None


def audit_and_visualize_post_opt(particles_dir, top_k=8):
    """Checkpoint 5A: Prints outlier/spacing diagnostics & plots 3D Mean Cloud colored by positional SD."""
    fig_m = go.Figure()
    any_loaded = False

    for dom in domain_order:
        p_files = sorted(glob.glob(os.path.join(particles_dir, f"*_{dom}_target_world.particles")))
        if not p_files:
            p_files = sorted(glob.glob(os.path.join(particles_dir, f"*_{dom}_world.particles")))
        if not p_files:
            p_files = sorted(glob.glob(os.path.join(particles_dir, f"*_{dom}_local.particles")))
        if not p_files:
            continue
        any_loaded = True
        clouds = np.stack([np.loadtxt(f) for f in p_files], axis=0)
        names = [os.path.basename(f).split("_")[0] for f in p_files]
        mean_c = np.mean(clouds, axis=0)
        dists = np.linalg.norm(clouds - mean_c[None, :, :], axis=2)
        pt_std = np.sqrt(np.mean(dists**2, axis=0))
        max_dev, p99_dev = np.max(dists, axis=1), np.percentile(dists, 99, axis=1)

        print(f"\n=== CHECKPOINT 5A POST-OPT AUDIT ({dom.upper()}, N={len(names)}) ===")
        for i_s in np.argsort(max_dev)[::-1][:top_k]:
            print(f"  * {names[i_s]:6s} | Max Dev: {max_dev[i_s]:5.2f}mm (#{int(np.argmax(dists[i_s])):4d}) | P99: {p99_dev[i_s]:5.2f}mm")
        nn_d, _ = cKDTree(mean_c).query(mean_c, k=2)
        print(f"  -> Min Mean-Shape Spacing: {float(np.min(nn_d[:, 1])):.4f}mm | Tight (<1.0mm): {int(np.sum(nn_d[:, 1] < 1.0))}")

        fig_m.add_trace(go.Scatter3d(
            x=mean_c[:, 0], y=mean_c[:, 1], z=mean_c[:, 2], mode="markers",
            marker=dict(size=3.0, color=pt_std, colorscale="Turbo", cmin=0.0, cmax=5.0,
                        showscale=(dom == "right"), colorbar=dict(title="Pos. RMSD<br>[mm]") if dom == "right" else None),
            name=f"{dom.capitalize()} Mean Cloud ({len(mean_c)} pts)"
        ))

    if any_loaded:
        fig_m.update_layout(
            title="Checkpoint 5A: Converged 3-Domain Mean Shape Particle Cloud (Colored by Cross-Subject Spread [mm])",
            scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.55, y=-1.4, z=0.35))),
            height=660, margin=dict(l=10, r=10, t=65, b=10)
        )
        out_5a = os.path.join(MASTER_AUDIT_DIR, "stage5_chk5A_mean_cloud_spread.html")
        fig_m.write_html(out_5a, include_plotlyjs="cdn")
        if globals().get("SHOW_HEAVY_3D_INLINE", False):
            fig_m.show(config={"displayModeBar": True, "scrollZoom": True})
        print(f"\n  -> Saved Post-Opt Mean Cloud Audit: {out_5a}")


proj_stem = "phase2_geodesic_validation" if VALIDATION_SUBSET_ONLY else "phase2_unified_full_cohort"
phase2_project_file = os.path.join(OPT_DIR, f"{proj_stem}.swproj")
out_p_dir = os.path.join(OPT_DIR, f"{proj_stem}_particles")
os.makedirs(out_p_dir, exist_ok=True)

if RUN_STAGE_5_OPTIMIZE:
    print("\n==========================================================================")
    print(" STAGE 5: DOMAIN-SEPARATED FULL-COHORT GEODESIC OPT -> JOINT ASSEMBLY     ")
    print("==========================================================================")

    for dom in domain_order:
        cfg = SINGLE_DOMAIN_CONFIG[dom]
        dom_stem = f"{proj_stem}_{dom}"
        dom_proj_file = os.path.join(OPT_DIR, f"{dom_stem}.swproj")
        dom_p_dir = os.path.join(OPT_DIR, f"{dom_stem}_particles")

        if RUN_DOMAIN_OPT.get(dom, True):
            proj_d = sw.Project()
            subs_d = []
            for p in target_patients:
                sub = sw.Subject()
                sub.set_number_of_domains(1)
                sub.set_display_name(p)
                o_f = os.path.relpath(os.path.join(OPT_DIR, f"{p}_{dom}_repaired.nrrd"), OPT_DIR).replace("\\", "/")
                v_f = os.path.relpath(os.path.join(OPT_DIR, f"{p}_{dom}_target.vtk"), OPT_DIR).replace("\\", "/")
                p_f = os.path.relpath(os.path.join(OPT_DIR, f"{p}_{dom}_init.particles"), OPT_DIR).replace("\\", "/")
                sub.set_original_filenames([o_f])
                sub.set_groomed_filenames([v_f])
                sub.set_landmarks_filenames([p_f])
                sub.set_local_particle_filenames([p_f])
                sub.set_world_particle_filenames([p_f])
                subs_d.append(sub)
            proj_d.set_subjects(subs_d)

            params_d = sw.Parameters()
            for k, v in {
                "use_normals": [1],
                "normals_strength": [cfg["normals_strength"]],
                "use_geodesic_distance": 0,
                "use_landmarks": 1,
                "multiscale": 0,
                "iterations_per_split": 0,
                "optimization_iterations": cfg["optimization_iterations"],
                "starting_regularization": cfg["starting_regularization"],
                "ending_regularization": cfg["ending_regularization"],
                "relative_weighting": cfg["relative_weighting"],
                "initial_relative_weighting": 0.1,
                "use_fixed_subjects": 0,
                "procrustes_interval": 0,
                "procrustes_scaling": 0,
                "verbosity": 3,
            }.items():
                params_d.set(k, sw.Variant(v))
            params_d.set("number_of_particles", sw.Variant([cfg["n_particles"]]))
            proj_d.set_parameters("optimize", params_d)
            proj_d.save(dom_proj_file)

            _run_sw_subprocess(dom_proj_file, f"DOMAIN {dom.upper()} (N={len(subs_d)}, Geo={cfg['use_geodesic_distance']})")

        # Copy converged local & world particles into unified directory with normalized filenames
        if os.path.isdir(dom_p_dir):
            copied = 0
            for p in target_patients:
                src_l = _find_opt_particle(dom_p_dir, p, "local")
                src_w = _find_opt_particle(dom_p_dir, p, "world") or src_l
                if src_l and os.path.exists(src_l):
                    shutil.copy2(src_l, os.path.join(out_p_dir, f"{p}_{dom}_target_local.particles"))
                    shutil.copy2(src_w, os.path.join(out_p_dir, f"{p}_{dom}_target_world.particles"))
                    copied += 1
            print(f"  -> Merged {copied}/{len(target_patients)} subject particle pairs for '{dom}' into {out_p_dir}")

    # Assemble unified 3-domain .swproj for ShapeWorks Studio Analyze & Stage 6 Joint PCA
    proj_joint = sw.Project()
    subs_joint = []
    for p in target_patients:
        loc_abs = [os.path.join(out_p_dir, f"{p}_{d}_target_local.particles") for d in domain_order]
        wld_abs = [os.path.join(out_p_dir, f"{p}_{d}_target_world.particles") for d in domain_order]
        if not all(os.path.exists(fp) for fp in loc_abs):
            continue
        sub = sw.Subject()
        sub.set_number_of_domains(3)
        sub.set_display_name(p)
        of = [os.path.relpath(os.path.join(OPT_DIR, f"{p}_{d}_repaired.nrrd"), OPT_DIR).replace("\\", "/") for d in domain_order]
        vf = [os.path.relpath(os.path.join(OPT_DIR, f"{p}_{d}_target.vtk"), OPT_DIR).replace("\\", "/") for d in domain_order]
        loc_f = [os.path.relpath(fp, OPT_DIR).replace("\\", "/") for fp in loc_abs]
        wld_f = [os.path.relpath(fp, OPT_DIR).replace("\\", "/") for fp in wld_abs]
        sub.set_original_filenames(of)
        sub.set_groomed_filenames(vf)
        sub.set_local_particle_filenames(loc_f)
        sub.set_world_particle_filenames(wld_f)
        subs_joint.append(sub)
    proj_joint.set_subjects(subs_joint)

    params_j = sw.Parameters()
    params_j.set("number_of_particles", sw.Variant([1024, 1024, 512]))
    params_j.set("procrustes_interval", sw.Variant(0))
    params_j.set("procrustes_scaling", sw.Variant(0))
    params_j.set("use_normals", sw.Variant([1, 1, 1]))
    params_j.set("use_geodesic_distance", sw.Variant(1))
    proj_joint.set_parameters("optimize", params_j)
    proj_joint.save(phase2_project_file)
    print(f"\n[PIPELINE COMPLETE] Unified 3-Domain Project ({len(subs_joint)} subjects) ready:\n  -> {phase2_project_file}")

if VIS_STAGE_5 and os.path.isdir(out_p_dir):
    audit_and_visualize_post_opt(out_p_dir, top_k=8)

# %%
# +
# =========================================================================
# 7. STAGE 6: GENUS-0 STANDARD MODEL, PARTICLE AUDIT & FILTERED .SWPROJ
# =========================================================================
from scipy.interpolate import RBFInterpolator

PREFERRED_REFS                 = {"right": "P112", "left": "P057", "pharynx": "P030"}
TPS_SMOOTHING_BY_DOM           = {"right": 25.0, "left": 25.0, "pharynx": 15.0}
REF_SDF_SIGMA_VOX              = 0.45   # Preserves 1-voxel olfactory slits (prevents Gaussian pinch-off)
REF_SINC_ITERS                 = 35     # Zero-shrinkage surface smoothing (removes 0.5mm voxel steps)
REF_REMESH_PCT                 = 0.60   # Dense equilateral triangles (adaptivity=0.0)
MAX_HANDLE_SPREAD_DEG          = 45.0   # Flag >45° mean normal spread particles
MAX_PAIR_INV_RATE_PCT          = 20.0   # Flag close antiparallel pairs inverted in >=20% of subjects
USE_FILTERED_PARTICLES_FOR_PCA = True   # True = 1-to-1 match (2,530 pts) across PCA, TPS & filtered .swproj
EXPORT_FILTERED_SWPROJ         = True   # Writes phase2_filtered_2530.swproj for ShapeWorks Studio
MESH_OPACITY                   = 0.32   # Semi-transparent flat-shaded mesh for internal & particle inspection
USE_UNIFORM_LIGHTGRAY          = False  # True = neutral Checkpoint-4C gray; False = soft flat domain pastels
N_EXPORT_MODES                 = 5
EXPORT_SD_LEVELS               = (-2.0, -1.0, 1.0, 2.0)

proj_stem_s6 = "phase2_geodesic_validation" if VALIDATION_SUBSET_ONLY else "phase2_unified_full_cohort"
P_DIR_S6     = os.path.join(OPT_DIR, f"{proj_stem_s6}_particles")
FINAL_DIR    = os.path.join(OPT_DIR, "completed_standard_model_final")
MODES_DIR    = os.path.join(FINAL_DIR, "pca_mode_meshes")
os.makedirs(FINAL_DIR, exist_ok=True)
os.makedirs(MODES_DIR, exist_ok=True)

expected_pts_s6 = {"right": 1024, "left": 1024, "pharynx": 512}


def _s6_find_pfile(subj, dom):
    for pat in (
        f"{subj}_{dom}_target_world.particles", f"{subj}_{dom}_world.particles",
        f"{subj}_{dom}_target_local.particles", f"{subj}_{dom}_local.particles"
    ):
        fp = os.path.join(P_DIR_S6, pat)
        if os.path.exists(fp):
            return fp
    return None


def _s6_mesh_arrays_and_normals(vtk_path):
    m = sw.Mesh(vtk_path)
    v = np.array(m.points(), dtype=np.float64)
    f = np.array(m.faces(), dtype=np.int64)
    del m
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if float(np.sum(v[f[:, 0]] * fn)) / 6.0 < 0.0:
        fn = -fn
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn); np.add.at(vn, f[:, 1], fn); np.add.at(vn, f[:, 2], fn)
    vn_u = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return v, f, vn_u, fn_u


def _s6_count_sharp_folds(faces, fn_u):
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    es = np.sort(edges, axis=1)
    f_ids = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((es[:, 1], es[:, 0]))
    e_ord, f_ord = es[order], f_ids[order]
    same = np.all(e_ord[:-1] == e_ord[1:], axis=1)
    dots = np.clip(np.sum(fn_u[f_ord[:-1][same]] * fn_u[f_ord[1:][same]], axis=1), -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    return int(np.sum(ang > 120.0)), int(np.sum(ang > 150.0))


def _s6_build_genus0_isotropic_ref(nrrd_path, out_vtk):
    """
    Builds a Genus-0, equilateral-triangle (adaptivity=0.0) reference surface using
    sub-voxel SDF extraction (sigma=0.45) + 35-iter zero-shrinkage Windowed Sinc smoothing.
    """
    s_img = sitk.ReadImage(nrrd_path)
    arr = (sitk.GetArrayFromImage(s_img) > 0)
    lbl, nc = label(arr, return_num=True, connectivity=3)
    if nc > 1:
        sz = np.bincount(lbl.ravel()); sz[0] = 0
        arr = (lbl == int(np.argmax(sz)))
    arr = ndimage.binary_fill_holes(arr)

    zs, ys, xs = np.where(arr)
    z0, z1 = int(zs.min()), int(zs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    pad_w = 8
    arr_pad = np.pad(arr[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1], pad_width=pad_w, mode="constant", constant_values=False)

    sp_xyz = s_img.GetSpacing()
    sp_zyx = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))
    h_half = np.float32(0.5 * float(np.mean(sp_zyx)))

    d_in = ndimage.distance_transform_edt(arr_pad, sampling=sp_zyx).astype(np.float32) - h_half
    d_out = ndimage.distance_transform_edt(~arr_pad, sampling=sp_zyx).astype(np.float32) - h_half
    sdf = ndimage.gaussian_filter(np.where(arr_pad, d_in, -d_out), sigma=float(REF_SDF_SIGMA_VOX))

    org = np.array(s_img.GetOrigin(), dtype=np.float64)
    dr = np.array(s_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    new_org = org + dr @ (np.array([x0 - pad_w, y0 - pad_w, z0 - pad_w], dtype=np.float64) * np.array(sp_xyz, dtype=np.float64))

    sdf_im = sitk.GetImageFromArray(sdf)
    sdf_im.SetSpacing(sp_xyz); sdf_im.SetDirection(s_img.GetDirection()); sdf_im.SetOrigin(tuple(new_org))

    tmp_sdf = out_vtk + ".tmp_sdf.nrrd"
    sitk.WriteImage(sdf_im, tmp_sdf)
    try:
        mesh = sw.Image(tmp_sdf).toMesh(0.0)
        mesh.smoothSinc(iterations=int(REF_SINC_ITERS), passband=0.1)
        mesh.remeshPercent(percentage=float(REF_REMESH_PCT), adaptivity=0.0)
        mesh.write(out_vtk)
        del mesh
    finally:
        if os.path.exists(tmp_sdf):
            os.remove(tmp_sdf)
    return out_vtk


def _s6_write_vtk_and_stl(dom_vf_dict, out_vtk, out_stl=None):
    all_v, all_f, off = [], [], 0
    for d in [k for k in domain_order if k in dom_vf_dict]:
        v, f = dom_vf_dict[d]
        all_v.append(v); all_f.append(f + off); off += len(v)
    V, F = np.vstack(all_v), np.vstack(all_f)
    with open(out_vtk, "w", encoding="utf-8") as fp:
        fp.write("# vtk DataFile Version 3.0\nFinalized 3-Domain Nasal Airway SSM\nASCII\nDATASET POLYDATA\n")
        fp.write(f"POINTS {len(V)} float\n"); np.savetxt(fp, V, fmt="%.6f")
        fp.write(f"POLYGONS {len(F)} {len(F) * 4}\n")
        np.savetxt(fp, np.column_stack([np.full(len(F), 3, dtype=np.int64), F]), fmt="%d")
    if out_stl is not None:
        sw.Mesh(out_vtk).write(out_stl)


def _s6_tps_warp(base_verts, ref_ctrl, tar_ctrl, smoothing):
    rbf = RBFInterpolator(ref_ctrl, tar_ctrl - ref_ctrl, kernel="thin_plate_spline", smoothing=float(smoothing))
    return base_verts + rbf(base_verts)


# 1. Load converged 3-domain particle clouds
if not os.path.isdir(P_DIR_S6):
    raise FileNotFoundError(f"Particle directory not found: {P_DIR_S6}")

r_files = sorted(glob.glob(os.path.join(P_DIR_S6, "P*_right*world.particles"))) or sorted(glob.glob(os.path.join(P_DIR_S6, "P*_right*local.particles")))
cand_subjs = [s for s in sorted({os.path.basename(f).split("_")[0] for f in r_files}) if s not in ACTIVE_EXCLUDE]

valid_subjs, dom_clouds, dom_norms, subj_clouds = [], {d: [] for d in domain_order}, {d: [] for d in domain_order}, {d: {} for d in domain_order}
for s in cand_subjs:
    p_paths = {d: _s6_find_pfile(s, d) for d in domain_order}
    v_paths = {d: os.path.join(OPT_DIR, f"{s}_{d}_target.vtk") for d in domain_order}
    if not all(p_paths[d] and os.path.exists(v_paths[d]) for d in domain_order):
        continue
    pts_s = {d: np.loadtxt(p_paths[d]) for d in domain_order}
    if not all(pts_s[d].shape == (expected_pts_s6[d], 3) for d in domain_order):
        continue
    valid_subjs.append(s)
    for d in domain_order:
        v, _, vn, _ = _s6_mesh_arrays_and_normals(v_paths[d])
        _, nn = cKDTree(v).query(pts_s[d], k=1)
        dom_clouds[d].append(pts_s[d]); dom_norms[d].append(vn[nn]); subj_clouds[d][s] = pts_s[d]

N = len(valid_subjs)
print("=========================================================================")
print(f" STAGE 6: GENUS-0 STANDARD MODEL, PARTICLE AUDIT & PCA (N={N})          ")
print("=========================================================================")

# 2. Identify unstable particles, build Genus-0 reference meshes & TPS warps
ref_base, keep_masks, mean_vf, ref_used = {}, {}, {}, {}
mean_clouds, spread_deg_map, bad_spread_map, bad_inv_map, inv_rate_map = {}, {}, {}, {}, {}
filtered_audit_rows = []

for d in domain_order:
    C = np.stack(dom_clouds[d], axis=0)
    Nm = np.stack(dom_norms[d], axis=0)
    mc = np.mean(C, axis=0)
    mn = np.sum(Nm, axis=0); mn_u = mn / np.maximum(np.linalg.norm(mn, axis=1, keepdims=True), 1e-12)
    mean_clouds[d] = mc

    rms = np.sqrt(np.mean(np.sum((C - mc[None, :, :]) ** 2, axis=2), axis=1))
    pref = PREFERRED_REFS.get(d)
    ref_id = pref if (pref in subj_clouds[d]) else valid_subjs[int(np.argmin(rms))]
    ref_used[d] = ref_id

    ang = np.degrees(np.arccos(np.clip(np.sum(Nm * mn_u[None, :, :], axis=2), -1.0, 1.0)))
    mean_spread = np.mean(ang, axis=0)
    spread_deg_map[d] = mean_spread

    bad_spread = (mean_spread > MAX_HANDLE_SPREAD_DEG) if d in ("right", "left") else np.zeros(len(mc), dtype=bool)
    bad_inv = np.zeros(len(mc), dtype=bool)
    max_inv = np.zeros(len(mc), dtype=np.float64)

    if d in ("right", "left"):
        for i, j in sorted(cKDTree(mc).query_pairs(r=2.5)):
            if float(np.dot(mn_u[i], mn_u[j])) <= -0.50:
                inv_pct = float(np.mean(np.sum((C[:, j, :] - C[:, i, :]) * (mc[j] - mc[i])[None, :], axis=1) < 0.0)) * 100.0
                max_inv[i] = max(max_inv[i], inv_pct)
                max_inv[j] = max(max_inv[j], inv_pct)
                if inv_pct >= MAX_PAIR_INV_RATE_PCT:
                    bad_inv[i] = True; bad_inv[j] = True

    bad_spread_map[d] = bad_spread
    bad_inv_map[d] = bad_inv
    inv_rate_map[d] = max_inv
    keep = ~(bad_spread | bad_inv)
    keep_masks[d] = keep

    for pi in np.where(~keep)[0]:
        reasons = []
        if bad_spread[pi]: reasons.append(f"Spread>{MAX_HANDLE_SPREAD_DEG:.0f}°")
        if bad_inv[pi]:    reasons.append(f"InvPair>={MAX_PAIR_INV_RATE_PCT:.0f}%")
        filtered_audit_rows.append({
            "Domain": d, "Particle_ID": int(pi),
            "Reason": " + ".join(reasons),
            "MeanSpread_deg": round(float(mean_spread[pi]), 2),
            "MaxInvRate_pct": round(float(max_inv[pi]), 1),
            "Mean_X": round(float(mc[pi, 0]), 2),
            "Mean_Y": round(float(mc[pi, 1]), 2),
            "Mean_Z": round(float(mc[pi, 2]), 2),
        })

    iso_vtk = os.path.join(FINAL_DIR, f"_iso_ref_{ref_id}_{d}.vtk")
    _s6_build_genus0_isotropic_ref(os.path.join(OPT_DIR, f"{ref_id}_{d}_repaired.nrrd"), iso_vtk)
    ref_genus, _, _, _ = quick_vtk_topology_metrics(iso_vtk)

    rv, rf, _, _ = _s6_mesh_arrays_and_normals(iso_vtk)
    sm_val = TPS_SMOOTHING_BY_DOM[d]
    ref_base[d] = (rv, rf, subj_clouds[d][ref_id][keep], sm_val)

    wv = _s6_tps_warp(rv, subj_clouds[d][ref_id][keep], mc[keep], sm_val)
    mean_vf[d] = (wv, rf)
    out_d = os.path.join(FINAL_DIR, f"mean_{d}_{ref_id}.vtk")
    _s6_write_vtk_and_stl({d: (wv, rf)}, out_d)
    np.savetxt(os.path.join(FINAL_DIR, f"mean_{d}_particles_all.particles"), mc, fmt="%.6f")
    np.savetxt(os.path.join(FINAL_DIR, f"mean_{d}_particles_filtered.particles"), mc[keep], fmt="%.6f")

    mean_genus, _, _, _ = quick_vtk_topology_metrics(out_d)
    _, _, wvn, wfn = _s6_mesh_arrays_and_normals(out_d)
    d_fit, nn_all = cKDTree(wv).query(mc[keep], k=1)
    n_flips = int(np.sum(np.sum(wvn[nn_all] * mn_u[keep], axis=1) < 0.0))
    f120, f150 = _s6_count_sharp_folds(rf, wfn)
    print(f"  [{d.upper():7s} | Ref={ref_id} | TPS s={sm_val:4.1f}] Retained: {int(np.sum(keep)):4d}/{len(mc)} "
          f"(Pruned={int(np.sum(~keep)):2d}: Spread={int(np.sum(bad_spread))}, Inv={int(np.sum(bad_inv))}) "
          f"| Genus: {ref_genus:.1f}->{mean_genus:.1f} | MedFit={np.median(d_fit):.3f}mm "
          f"| Flips(<0°): {n_flips:2d} | Folds(>120°/>150°): {f120:2d}/{f150:2d}")

df_filt_audit = pd.DataFrame(filtered_audit_rows)
filt_csv = os.path.join(FINAL_DIR, "filtered_particles_audit.csv")
df_filt_audit.to_csv(filt_csv, index=False)
total_kept = sum(int(np.sum(keep_masks[d])) for d in domain_order)
total_all  = sum(len(keep_masks[d]) for d in domain_order)
print(f"\n  -> Pruned {total_all - total_kept}/{total_all} unstable particles ({100.0*(total_all-total_kept)/total_all:.2f}%). Audit CSV: {filt_csv}")

mean_vtk_all = os.path.join(FINAL_DIR, "STANDARD_MODEL_MEAN_3DOMAIN.vtk")
mean_stl_all = os.path.join(FINAL_DIR, "STANDARD_MODEL_MEAN_3DOMAIN.stl")
_s6_write_vtk_and_stl(mean_vf, mean_vtk_all, mean_stl_all)
print(f"  [SUCCESS] Finalized 3-Domain CFD Standard Model:\n    -> {mean_vtk_all}\n    -> {mean_stl_all}")

# 3. Export Filtered .swproj for ShapeWorks Studio
if EXPORT_FILTERED_SWPROJ:
    filt_stem = f"phase2_filtered_{total_kept}"
    filt_pdir = os.path.join(OPT_DIR, f"{filt_stem}_particles")
    os.makedirs(filt_pdir, exist_ok=True)

    proj_f = sw.Project()
    subs_f = []
    for idx_s, s in enumerate(valid_subjs):
        sub = sw.Subject()
        sub.set_number_of_domains(3)
        sub.set_display_name(s)
        of, vf, lf, wf = [], [], [], []
        for d in domain_order:
            pts_kept = dom_clouds[d][idx_s][keep_masks[d]]
            loc_abs = os.path.join(filt_pdir, f"{s}_{d}_target_local.particles")
            wld_abs = os.path.join(filt_pdir, f"{s}_{d}_target_world.particles")
            np.savetxt(loc_abs, pts_kept, fmt="%.6f")
            np.savetxt(wld_abs, pts_kept, fmt="%.6f")
            of.append(os.path.relpath(os.path.join(OPT_DIR, f"{s}_{d}_repaired.nrrd"), OPT_DIR).replace("\\", "/"))
            vf.append(os.path.relpath(os.path.join(OPT_DIR, f"{s}_{d}_target.vtk"), OPT_DIR).replace("\\", "/"))
            lf.append(os.path.relpath(loc_abs, OPT_DIR).replace("\\", "/"))
            wf.append(os.path.relpath(wld_abs, OPT_DIR).replace("\\", "/"))
        sub.set_original_filenames(of); sub.set_groomed_filenames(vf)
        sub.set_local_particle_filenames(lf); sub.set_world_particle_filenames(wf)
        subs_f.append(sub)

    proj_f.set_subjects(subs_f)
    params_f = sw.Parameters()
    params_f.set("number_of_particles", sw.Variant([int(np.sum(keep_masks[d])) for d in domain_order]))
    params_f.set("procrustes_interval", sw.Variant(0))
    params_f.set("procrustes_scaling", sw.Variant(0))
    proj_f.set_parameters("optimize", params_f)
    swproj_out = os.path.join(OPT_DIR, f"{filt_stem}.swproj")
    proj_f.save(swproj_out)
    print(f"  -> Exported Filtered Studio Project ({total_kept} pts): {swproj_out}")

# 4. Joint 3-Domain PCA Decomposition & Genus-0 Mode Morphs
pca_blocks, pca_slices, col_off = [], {}, 0
for d in domain_order:
    C_d = np.stack(dom_clouds[d], axis=0)
    if USE_FILTERED_PARTICLES_FOR_PCA:
        C_d = C_d[:, keep_masks[d], :]
    flat_d = C_d.reshape(N, -1)
    pca_blocks.append(flat_d)
    pca_slices[d] = (col_off, col_off + flat_d.shape[1])
    col_off += flat_d.shape[1]

Z_mat = np.hstack(pca_blocks)
M_pca = Z_mat.shape[1] // 3
z_mean = np.mean(Z_mat, axis=0)
X_cent = Z_mat - z_mean[None, :]
_, S, Vt = np.linalg.svd(X_cent, full_matrices=False)
eigvals = (S ** 2) / max(1, N - 1)
stds = np.sqrt(eigvals)
var_pct = 100.0 * eigvals / max(float(np.sum(eigvals)), 1e-12)
cum_pct = np.cumsum(var_pct)

n_keep = min(15, len(eigvals))
df_var = pd.DataFrame({
    "Mode": [f"Mode_{m+1}" for m in range(n_keep)],
    "Eigenvalue_mm2": np.round(eigvals[:n_keep], 3),
    "StdDev_mm": np.round(stds[:n_keep], 3),
    "Variance_Pct": np.round(var_pct[:n_keep], 2),
    "Cumulative_Pct": np.round(cum_pct[:n_keep], 2),
})
df_var.to_csv(os.path.join(FINAL_DIR, "pca_variance_explained.csv"), index=False)

raw_scores = X_cent @ Vt[:n_keep].T
z_scores = raw_scores / np.maximum(stds[:n_keep][None, :], 1e-8)
sc_dict = {"Subject": valid_subjs}
for m in range(n_keep):
    sc_dict[f"PC{m+1}_Z"] = np.round(z_scores[:, m], 4)
    sc_dict[f"PC{m+1}_mm"] = np.round(raw_scores[:, m], 3)
pd.DataFrame(sc_dict).to_csv(os.path.join(FINAL_DIR, "full_cohort_pca_scores.csv"), index=False)

pca_tag = f"Pruned {M_pca} pts" if USE_FILTERED_PARTICLES_FOR_PCA else f"Full {M_pca} pts"
print(f"\n=== JOINT 3-DOMAIN PCA VARIANCE EXPLAINED ({pca_tag}, TOP 8 MODES) ===")
print(df_var.head(8).to_string(index=False))

mode_genera = []
for m in range(min(N_EXPORT_MODES, len(stds))):
    for sd in EXPORT_SD_LEVELS:
        z_syn = z_mean + (sd * stds[m]) * Vt[m]
        syn_vf = {}
        for d in domain_order:
            c0, c1 = pca_slices[d]
            pts_d = z_syn[c0:c1].reshape(-1, 3)
            tar_ctrl = pts_d if USE_FILTERED_PARTICLES_FOR_PCA else pts_d[keep_masks[d]]
            syn_vf[d] = (_s6_tps_warp(ref_base[d][0], ref_base[d][2], tar_ctrl, ref_base[d][3]), ref_base[d][1])
        sd_tag = f"{sd:+.0f}SD".replace("+", "plus").replace("-", "minus")
        m_vtk = os.path.join(MODES_DIR, f"Mode{m+1}_{sd_tag}_3domain.vtk")
        _s6_write_vtk_and_stl(syn_vf, m_vtk, os.path.join(MODES_DIR, f"Mode{m+1}_{sd_tag}_3domain.stl"))
        mg, _, _, _ = quick_vtk_topology_metrics(m_vtk)
        mode_genera.append(mg)

print(f"  -> Exported {len(mode_genera)} PCA mode meshes (Genus=0.0 in {sum(g == 0.0 for g in mode_genera)}/{len(mode_genera)} meshes) to: {MODES_DIR}")

# 5. Interactive Unified Opaque 3D View (All 3 Domains + Particle Audit)
MESH_OPACITY = 1.0

dom_colors = {"right": "#E6B800", "left": "#A31638", "pharynx": "#1E64B4"}
matte_lighting = dict(ambient=0.65, diffuse=0.45, specular=0.12, roughness=0.75, fresnel=0.05)

ret_pts, ret_txt = [], []
sp_pts,  sp_txt  = [], []
inv_pts, inv_txt = [], []

for d in domain_order:
    mc, sp, ir = mean_clouds[d], spread_deg_map[d], inv_rate_map[d]
    keep, b_sp, b_in = keep_masks[d], bad_spread_map[d], bad_inv_map[d]

    for pi in np.where(keep)[0]:
        ret_pts.append(mc[pi])
        ret_txt.append(f"{d.upper()} #{pi} | RETAINED | Spread={sp[pi]:.1f}°")
    for pi in np.where(b_sp & (~b_in))[0]:
        sp_pts.append(mc[pi])
        sp_txt.append(f"{d.upper()} #{pi} | FILTERED: Spread>{MAX_HANDLE_SPREAD_DEG:.0f}° ({sp[pi]:.1f}°)")
    for pi in np.where(b_in)[0]:
        tag_r = f"InvPair={ir[pi]:.1f}% + Spread={sp[pi]:.1f}°" if b_sp[pi] else f"InvPair={ir[pi]:.1f}% (Spread={sp[pi]:.1f}°)"
        inv_pts.append(mc[pi])
        inv_txt.append(f"{d.upper()} #{pi} | FILTERED: {tag_r}")

ret_pts = np.array(ret_pts) if ret_pts else np.empty((0, 3))
sp_pts  = np.array(sp_pts)  if sp_pts  else np.empty((0, 3))
inv_pts = np.array(inv_pts) if inv_pts else np.empty((0, 3))

fig = go.Figure()

# Opaque 3-domain Standard Model meshes in a single shared scene
for d in domain_order:
    wv, rf = mean_vf[d]
    fig.add_trace(go.Mesh3d(
        x=wv[:, 0], y=wv[:, 1], z=wv[:, 2], i=rf[:, 0], j=rf[:, 1], k=rf[:, 2],
        color=dom_colors[d], opacity=MESH_OPACITY,
        flatshading=False, lighting=matte_lighting,
        name=f"{d.capitalize()} Mean Mesh ({ref_used[d]})",
        hoverinfo="skip"
    ))

# Retained optimization particles (high-contrast light dot with dark rim for all 3 colors)
if len(ret_pts):
    fig.add_trace(go.Scatter3d(
        x=ret_pts[:, 0], y=ret_pts[:, 1], z=ret_pts[:, 2],
        mode="markers", text=ret_txt, hoverinfo="text",
        marker=dict(size=2.6, color="#F4F4F4", line=dict(width=0.6, color="#111111")),
        name=f"Retained Particles ({len(ret_pts)})"
    ))

# Filtered: High Normal Spread (>45°)
if len(sp_pts):
    fig.add_trace(go.Scatter3d(
        x=sp_pts[:, 0], y=sp_pts[:, 1], z=sp_pts[:, 2],
        mode="markers", text=sp_txt, hoverinfo="text",
        marker=dict(size=6.5, symbol="diamond", color="#FF00FF", line=dict(width=1.4, color="#000000")),
        name=f"Filtered: Spread >{MAX_HANDLE_SPREAD_DEG:.0f}° ({len(sp_pts)})"
    ))

# Filtered: Antiparallel Wall Inversion (>=20%)
if len(inv_pts):
    fig.add_trace(go.Scatter3d(
        x=inv_pts[:, 0], y=inv_pts[:, 1], z=inv_pts[:, 2],
        mode="markers", text=inv_txt, hoverinfo="text",
        marker=dict(size=7.0, symbol="square", color="#00E5FF", line=dict(width=1.5, color="#000000")),
        name=f"Filtered: Wall Inv ≥{MAX_PAIR_INV_RATE_PCT:.0f}% ({len(inv_pts)})"
    ))

fig.update_layout(
    title=(
        f"Finalized Genus-0 3-Domain Standard Model & Particle Audit "
        f"(N={N} | R:{ref_used['right']}, L:{ref_used['left']}, P:{ref_used['pharynx']} | "
        f"{total_kept} Retained / {total_all - total_kept} Filtered)"
    ),
    scene=dict(
        aspectmode="data",
        camera=dict(eye=dict(x=1.65, y=-0.95, z=0.25))
    ),
    legend=dict(itemsizing="constant"),
    height=750, margin=dict(l=10, r=10, t=70, b=10)
)
out_html = os.path.join(FINAL_DIR, "finalized_standard_model_opaque_unified_3d.html")
fig.write_html(out_html, include_plotlyjs="cdn")
fig.show(config={"displayModeBar": True, "scrollZoom": True})
print(f"  -> Saved unified opaque 3D view: {out_html}")

# %%
# +
# =========================================================================
# 20-SECOND STRICT GENUS-0 RECONSTRUCTION SCAFFOLD FINDER (NO RE-OPT)
# =========================================================================
TOP_CANDS_CHECK = 10   # Evaluates up to 10 closest-to-mean Genus-0 candidates per domain
G0_BENCH_DIR    = os.path.join(OPT_DIR, "_genus0_scaffold_bench")
os.makedirs(G0_BENCH_DIR, exist_ok=True)


def _exact_b1_iso(nrrd_path):
    arr = (sitk.GetArrayFromImage(sitk.ReadImage(nrrd_path)) > 0)
    lbl, nc = label(arr, return_num=True, connectivity=3)
    if nc > 1:
        sz = np.bincount(lbl.ravel()); sz[0] = 0
        arr = (lbl == int(np.argmax(sz)))
    arr = ndimage.binary_fill_holes(arr)
    chi = int(euler_number(arr, connectivity=3))
    return int(1 - chi)   # b0=1, b2=0 => b1 = 1 - chi_26


print("=== DIAGNOSTIC: VOXEL HANDLE COUNT (b1) OF CURRENT REFS ===")
for dom, sid in (("right", "P059"), ("left", "P019"), ("pharynx", "P030")):
    fp = os.path.join(OPT_DIR, f"{sid}_{dom}_repaired.nrrd")
    if os.path.exists(fp):
        print(f"  {sid} {dom.upper():7s} repaired.nrrd -> voxel handles b1 = {_exact_b1_iso(fp)}")

best_g0_refs = {}

for dom in ("right", "left"):
    C = np.stack(dom_clouds[dom], axis=0)
    Nm = np.stack(dom_norms[dom], axis=0)
    mc = np.mean(C, axis=0)
    mn = np.sum(Nm, axis=0); mn_u = mn / np.maximum(np.linalg.norm(mn, axis=1, keepdims=True), 1e-12)
    keep = keep_masks[dom]
    sm_val = TPS_SMOOTHING_BY_DOM[dom]

    rms = np.sqrt(np.mean(np.sum((C - mc[None, :, :]) ** 2, axis=2), axis=1))
    order_rms = np.argsort(rms)

    # Pre-screen all 73 subjects by fast voxel b1 (and target VTK genus)
    screened = []
    for idx_s in order_rms:
        sid = valid_subjs[int(idx_s)]
        b1 = _exact_b1_iso(os.path.join(OPT_DIR, f"{sid}_{dom}_repaired.nrrd"))
        tg, _, _, _ = quick_vtk_topology_metrics(os.path.join(OPT_DIR, f"{sid}_{dom}_target.vtk"))
        screened.append((sid, int(idx_s), float(rms[idx_s]), b1, tg))

    # Prefer strict b1 == 0 subjects; if fewer than TOP_CANDS_CHECK exist, include tg == 0.0
    g0_pool = [x for x in screened if x[3] == 0]
    if len(g0_pool) < TOP_CANDS_CHECK:
        extra = [x for x in screened if x[3] > 0 and x[4] == 0.0]
        g0_pool.extend(extra)
    g0_pool = g0_pool[:TOP_CANDS_CHECK]

    print(f"\n=== [{dom.upper()}] GENUS-0 CANDIDATE RANKING (b1==0 pool: {sum(x[3]==0 for x in screened)}/{len(screened)} subjects) ===")
    rows = []
    for sid, idx_s, rms_v, b1, tg in g0_pool:
        iso_v = os.path.join(G0_BENCH_DIR, f"_iso60_g0_{sid}_{dom}.vtk")
        if not os.path.exists(iso_v):
            _s6_build_genus0_isotropic_ref(os.path.join(OPT_DIR, f"{sid}_{dom}_repaired.nrrd"), iso_v)
        rg, _, _, _ = quick_vtk_topology_metrics(iso_v)
        rv, rf, _, _ = _s6_mesh_arrays_and_normals(iso_v)
        wv = _s6_tps_warp(rv, subj_clouds[dom][sid][keep], mc[keep], sm_val)

        fn = np.cross(wv[rf[:, 1]] - wv[rf[:, 0]], wv[rf[:, 2]] - wv[rf[:, 0]])
        if float(np.sum(wv[rf[:, 0]] * fn)) / 6.0 < 0.0:
            fn = -fn
        fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        vn = np.zeros_like(wv)
        np.add.at(vn, rf[:, 0], fn); np.add.at(vn, rf[:, 1], fn); np.add.at(vn, rf[:, 2], fn)
        vn_u = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

        d_fit, nn_all = cKDTree(wv).query(mc, k=1)
        flips = int(np.sum(np.sum(vn_u[nn_all] * mn_u, axis=1) < 0.0))
        f120, f150 = _s6_count_sharp_folds(rf, fn_u)
        rows.append({
            "Ref": sid, "Vox_b1": b1, "Ref_Genus": rg, "RMS_mm": round(rms_v, 2),
            "MedFit_mm": round(float(np.median(d_fit)), 3),
            "Flips_lt0": flips, "Folds_120": f120, "Folds_150": f150
        })

    df_g0 = pd.DataFrame(rows).sort_values(["Ref_Genus", "Folds_150", "Folds_120", "Flips_lt0", "RMS_mm"]).reset_index(drop=True)
    print(df_g0.to_string(index=False))
    if not df_g0.empty:
        best_g0_refs[dom] = df_g0.iloc[0]["Ref"]

print(f"\n  -> Recommended Strictly Genus-0 PREFERRED_REFS: {best_g0_refs}")

# %%
# +
# =========================================================================
# 15-SECOND WARP POLISH SWEEP ON WINNING SCAFFOLDS (P059 RIGHT / P019 LEFT)
# =========================================================================
WIN_REFS = {"right": "P059", "left": "P019"}
SWEEP_CONFIGS = [
    ("3D-Biharm (linear, s=0.5)",   "rbf", "linear",            0.5),
    ("3D-Biharm (linear, s=1.5)",   "rbf", "linear",            1.5),
    ("3D-Biharm (linear, s=3.0)",   "rbf", "linear",            3.0),
    ("TPS r2lnr (s=5.0)",           "rbf", "thin_plate_spline", 5.0),
    ("TPS r2lnr (s=25.0)",          "rbf", "thin_plate_spline", 25.0),
    ("TPS r2lnr (s=80.0)",          "rbf", "thin_plate_spline", 80.0),
    ("sw.MeshWarper (iso 0.60)",    "sw",  None,                0.0),
]

best_polished = {}

for dom in ("right", "left"):
    ref_id = WIN_REFS[dom]
    p_files = sorted(glob.glob(os.path.join(P_DIR_R, f"P*_{dom}*world.particles"))) or sorted(glob.glob(os.path.join(P_DIR_R, f"P*_{dom}*local.particles")))
    subjs = [s for s in sorted({os.path.basename(f).split("_")[0] for f in p_files}) if s not in ACTIVE_EXCLUDE]

    clouds, norms, smap = [], [], {}
    for s in subjs:
        pf, vf = _find_p(s, dom), os.path.join(OPT_DIR, f"{s}_{dom}_target.vtk")
        if not (pf and os.path.exists(vf)):
            continue
        pts = np.loadtxt(pf)
        if pts.shape != (1024, 3):
            continue
        v, _, vn, _ = _mesh_vf_norms(vf)
        _, nn = cKDTree(v).query(pts, k=1)
        clouds.append(pts); norms.append(vn[nn]); smap[s] = pts

    C, Nm = np.stack(clouds, axis=0), np.stack(norms, axis=0)
    mc = np.mean(C, axis=0)
    mn = np.sum(Nm, axis=0); mn_u = mn / np.maximum(np.linalg.norm(mn, axis=1, keepdims=True), 1e-12)

    anti_pairs = [(i, j) for i, j in sorted(cKDTree(mc).query_pairs(r=2.5)) if float(np.dot(mn_u[i], mn_u[j])) <= -0.50]
    ang = np.degrees(np.arccos(np.clip(np.sum(Nm * mn_u[None, :, :], axis=2), -1.0, 1.0)))
    keep = (np.mean(ang, axis=0) <= MAX_HANDLE_SPREAD_DEG)
    for i, j in anti_pairs:
        if float(np.mean(np.sum((C[:, j, :] - C[:, i, :]) * (mc[j] - mc[i])[None, :], axis=1) < 0.0)) * 100.0 >= MAX_PAIR_INV_RATE_PCT:
            keep[i] = False; keep[j] = False

    iso_vtk = _iso_mesh(ref_id, dom)
    rv, rf, rvn, rfn = _mesh_vf_norms(iso_vtk)
    base_f120, base_f150 = _count_folds(rf, rfn)
    ref_ctrl, tar_ctrl = smap[ref_id][keep], mc[keep]

    rows = [{"Method": f"UNWARPED BASELINE ({ref_id})", "MedFit_mm": "-", "P95Fit_mm": "-", "Flips_lt0": "-", "Folds_120": base_f120, "Folds_150": base_f150}]
    vis_cands = {}

    for label_m, mode, kern, sm in SWEEP_CONFIGS:
        if mode == "rbf":
            rbf = RBFInterpolator(ref_ctrl, tar_ctrl - ref_ctrl, kernel=kern, smoothing=sm)
            wv = rv + rbf(rv)
            wf = rf
        else:
            wp = sw.MeshWarper()
            wp.generateWarp(sw.Mesh(iso_vtk), np.ascontiguousarray(ref_ctrl, dtype=np.float64))
            wm = wp.buildMesh(np.ascontiguousarray(tar_ctrl, dtype=np.float64))
            wv, wf = np.array(wm.points(), dtype=np.float64), np.array(wm.faces(), dtype=np.int64)

        fn = np.cross(wv[wf[:, 1]] - wv[wf[:, 0]], wv[wf[:, 2]] - wv[wf[:, 0]])
        if float(np.sum(wv[wf[:, 0]] * fn)) / 6.0 < 0.0:
            fn = -fn
        fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        vn = np.zeros_like(wv)
        np.add.at(vn, wf[:, 0], fn); np.add.at(vn, wf[:, 1], fn); np.add.at(vn, wf[:, 2], fn)
        vn_u = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

        d_fit, nn_m = cKDTree(wv).query(mc, k=1)
        flips = int(np.sum(np.sum(vn_u[nn_m] * mn_u, axis=1) < 0.0))
        f120, f150 = _count_folds(wf, fn_u)
        rows.append({
            "Method": label_m,
            "MedFit_mm": round(float(np.median(d_fit)), 3),
            "P95Fit_mm": round(float(np.percentile(d_fit, 95)), 3),
            "Flips_lt0": flips, "Folds_120": f120, "Folds_150": f150
        })
        vis_cands[label_m] = (wv, wf, f150)

    df_s = pd.DataFrame(rows)
    print(f"\n=== [{dom.upper()}] WARP POLISH SWEEP ({ref_id}, iso 0.60, {len(rf)} faces) ===")
    print(df_s.to_string(index=False))

    # Pick lowest Folds_150 among methods keeping MedFit <= 0.35 mm
    valid_m = [r for r in rows[1:] if r["MedFit_mm"] <= 0.35] or rows[1:]
    win_row = min(valid_m, key=lambda r: (r["Folds_150"], r["Folds_120"], r["Flips_lt0"]))
    best_polished[dom] = (ref_id, win_row["Method"], *vis_cands[win_row["Method"]])

fig = make_subplots(
    rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
    subplot_titles=[
        f"Left ({best_polished['left'][0]}): {best_polished['left'][1]} | >150°={best_polished['left'][4]}",
        f"Right ({best_polished['right'][0]}): {best_polished['right'][1]} | >150°={best_polished['right'][4]}"
    ],
    horizontal_spacing=0.02
)
for col_i, (dom, col_hex) in enumerate((("left", "#A31638"), ("right", "#E6B800")), start=1):
    _, _, wv, wf, _ = best_polished[dom]
    fig.add_trace(go.Mesh3d(
        x=wv[:, 0], y=wv[:, 1], z=wv[:, 2], i=wf[:, 0], j=wf[:, 1], k=wf[:, 2],
        color=col_hex, opacity=1.0, flatshading=False,
        lighting=dict(ambient=0.45, diffuse=0.75, specular=0.25, roughness=0.5),
        showlegend=False
    ), row=1, col=col_i)
fig.update_layout(
    title="Best Polished Isotropic Scaffolds (Mean Fit <= 0.35 mm, Minimal Dihedral Folds)",
    scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.85, y=-0.25, z=0.20))),
    scene2=dict(aspectmode="data", camera=dict(eye=dict(x=-1.85, y=-0.25, z=0.20))),
    height=640, margin=dict(l=10, r=10, t=65, b=10)
)
fig.show(config={"displayModeBar": True, "scrollZoom": True})


# %%
# +
# =========================================================================
# STEP 1 (READ-ONLY): PATIENT-INTRINSIC INFERIOR vs. MIDDLE MEATUS LABELER
# =========================================================================

def phys_to_voxel_coords(pts_xyz, sitk_img):
    """Vectorized physical (X,Y,Z) [mm] -> continuous voxel index (x,y,z)."""
    org = np.array(sitk_img.GetOrigin(), dtype=np.float64)
    sp = np.array(sitk_img.GetSpacing(), dtype=np.float64)
    dr = np.array(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    return ((np.asarray(pts_xyz, dtype=np.float64) - org) @ dr) / sp


def detect_inferior_turbinate_divider(arr_bin, arr_pha, domain):
    """
    Finds the patient-intrinsic horizontal bone-gap divider Z_IT(y) separating
    the lateral Inferior Meatus (below) from the Middle Meatus (above).
    """
    arr = (arr_bin > 0).astype(np.uint8)
    Z, Y, X = arr.shape
    X_sep, med_min = fit_septal_reference_surface(arr, domain)
    d_cut = detect_septal_offset_cut_depth(arr, X_sep, med_min, 3, 8)
    ant_min = detect_ant_is_min_y(arr, arr_pha)

    xg = np.arange(X, dtype=np.float32)[None, None, :]
    d_grid = (xg - X_sep[:, :, None]) if med_min else (X_sep[:, :, None] - xg)
    lat_3d = (arr > 0) & (d_grid > float(d_cut))
    lat_yz = np.any(lat_3d, axis=2)
    full_yz = np.any(arr > 0, axis=2)

    cz, cy = np.where(full_yz)
    z0, z1 = int(np.min(cz)), int(np.max(cz))
    y0, y1 = int(np.min(cy)), int(np.max(cy))
    z_span, y_span = max(1, z1 - z0), max(1, y1 - y0)

    # 1) Enclosed lateral bone-gap voids (the inferior turbinate core)
    holes = ndimage.binary_fill_holes(lat_yz) & (~lat_yz)
    z_lo = z0 + int(0.10 * z_span)
    z_hi = z0 + int(0.55 * z_span)
    y_norm_arr = (np.arange(Y) - y0) / float(y_span)
    if not ant_min:
        y_norm_arr = 1.0 - y_norm_arr

    z_raw = np.full(Y, np.nan, dtype=np.float64)
    for yr in range(y0, y1 + 1):
        if not (0.18 <= y_norm_arr[yr] <= 0.88):
            continue
        col_h = holes[z_lo:z_hi, yr]
        if np.any(col_h):
            lbl_c, nc = label(col_h, return_num=True)
            best_c = int(np.argmax([int(np.sum(lbl_c == c)) for c in range(1, nc + 1)])) + 1
            z_raw[yr] = z_lo + float(np.mean(np.where(lbl_c == best_c)[0]))
        else:
            # Fallback for open anterior/posterior ends: lateral air-depth trough between IM & MM peaks
            prof = ndimage.gaussian_filter1d(np.sum(lat_3d[z0:z1 + 1, yr, :], axis=1).astype(np.float64), sigma=1.5)
            im_lo, im_hi = int(0.05 * z_span), int(0.32 * z_span)
            mm_lo, mm_hi = int(0.32 * z_span), int(0.68 * z_span)
            if im_hi > im_lo and mm_hi > mm_lo and np.max(prof[im_lo:im_hi]) >= 1.5 and np.max(prof[mm_lo:mm_hi]) >= 1.5:
                p_im = im_lo + int(np.argmax(prof[im_lo:im_hi]))
                p_mm = mm_lo + int(np.argmax(prof[mm_lo:mm_hi]))
                if p_mm > p_im + 2:
                    z_raw[yr] = z0 + p_im + int(np.argmin(prof[p_im:p_mm + 1]))

    valid_y = np.where(~np.isnan(z_raw))[0]
    if len(valid_y) >= 5:
        z_med = ndimage.median_filter(z_raw[valid_y], size=min(7, len(valid_y) | 1))
        z_it_y = np.interp(np.arange(Y, dtype=np.float64), valid_y, z_med)
        z_it_y = ndimage.gaussian_filter1d(z_it_y, sigma=3.0, mode="nearest")
    else:
        z_it_y = np.full(Y, z0 + 0.32 * z_span, dtype=np.float64)

    return {
        "X_sep": X_sep, "med_min": med_min, "d_cut": d_cut, "ant_min": ant_min,
        "z0": z0, "z_span": z_span, "y0": y0, "y_span": y_span,
        "z_it_y": z_it_y, "lat_yz": lat_yz, "full_yz": full_yz
    }


def label_points_by_meatus(pts_xyz, sitk_img, info, margin_vox=0.0):
    """
    Labels 3D physical coordinates as:
      -1 = Inferior Meatus | +1 = Middle Meatus | 0 = Common Meatus / Vestibule / Roof
    Use margin_vox=1.0 on the Phase-0 template so lip-border particles stay neutral (0),
    and margin_vox=0.0 on patient vertices for complete partition coverage.
    """
    Z, Y = info["full_yz"].shape
    idx_xyz = phys_to_voxel_coords(pts_xyz, sitk_img)
    xi = idx_xyz[:, 0]; yi = idx_xyz[:, 1]; zi = idx_xyz[:, 2]
    zi_c = np.clip(np.round(zi).astype(int), 0, Z - 1)
    yi_c = np.clip(np.round(yi).astype(int), 0, Y - 1)

    x_sep_pt = info["X_sep"][zi_c, yi_c]
    d_lat = (xi - x_sep_pt) if info["med_min"] else (x_sep_pt - xi)
    y_n = (yi - info["y0"]) / float(info["y_span"])
    if not info["ant_min"]:
        y_n = 1.0 - y_n
    z_n = (zi - info["z0"]) / float(info["z_span"])
    z_div = info["z_it_y"][yi_c]

    d_thresh = max(2.0, float(info["d_cut"]) - 0.5 + margin_vox)
    in_scroll = (d_lat > d_thresh) & (y_n >= 0.18) & (y_n <= 0.88) & (z_n <= 0.78)
    lbl = np.zeros(len(pts_xyz), dtype=np.int8)
    lbl[in_scroll & (zi < (z_div - margin_vox))] = -1
    lbl[in_scroll & (zi >= (z_div + margin_vox))] = +1
    return lbl


# --- BUILD ANATOMY CACHE FOR CONSENSUS + ALL 73 SUBJECTS & AUDIT CURRENT JUMPERS ---
proj_stem = "phase2_geodesic_validation" if globals().get("VALIDATION_SUBSET_ONLY", False) else "phase2_unified_full_cohort"
opt_p_dir = os.path.join(OPT_DIR, f"{proj_stem}_particles")

meatus_anatomy_cache = {"consensus": {}, "subjects": {}}
preview_cases = ["CONSENSUS", "P020", "P059", "P019", "P109", "P068", "P037", "P107"]

for dom in ("right", "left"):
    c_nrrd = os.path.join(OPT_DIR, f"consensus_repaired_{dom}.nrrd")
    c_pha  = os.path.join(OPT_DIR, "consensus_repaired_pharynx.nrrd")
    c_pts  = os.path.join(TEMPLATE_DIR, f"consensus_scaffold_{dom}_local.particles")
    c_im = sitk.ReadImage(c_nrrd)
    c_pha_arr = sitk.GetArrayFromImage(sitk.ReadImage(c_pha)) if os.path.exists(c_pha) else None
    c_info = detect_inferior_turbinate_divider(sitk.GetArrayFromImage(c_im), c_pha_arr, dom)
    ref_pts = np.loadtxt(c_pts)
    ref_lbl = label_points_by_meatus(ref_pts, c_im, c_info, margin_vox=1.0)
    meatus_anatomy_cache["consensus"][dom] = {"info": c_info, "ref_lbl": ref_lbl}

    init_j_list, opt_j_list = [], []
    for sid in target_patients:
        rp = os.path.join(OPT_DIR, f"{sid}_{dom}_repaired.nrrd")
        pp = os.path.join(INPUT_DIR, f"{sid}_pharynx.nrrd")
        if not os.path.exists(rp):
            continue
        im = sitk.ReadImage(rp)
        pha_a = sitk.GetArrayFromImage(sitk.ReadImage(pp)) if os.path.exists(pp) else None
        s_info = detect_inferior_turbinate_divider(sitk.GetArrayFromImage(im), pha_a, dom)
        meatus_anatomy_cache["subjects"][(sid, dom)] = s_info

        ini_p = os.path.join(OPT_DIR, f"{sid}_{dom}_init.particles")
        opt_p = os.path.join(opt_p_dir, f"{sid}_{dom}_target_world.particles")
        if os.path.exists(ini_p) and os.path.exists(opt_p):
            l_ini = label_points_by_meatus(np.loadtxt(ini_p), im, s_info, margin_vox=0.0)
            l_opt = label_points_by_meatus(np.loadtxt(opt_p), im, s_info, margin_vox=0.0)
            j_ini = int(np.sum(((ref_lbl == -1) & (l_ini == +1)) | ((ref_lbl == +1) & (l_ini == -1))))
            j_opt = int(np.sum(((ref_lbl == -1) & (l_opt == +1)) | ((ref_lbl == +1) & (l_opt == -1))))
            init_j_list.append((j_ini, j_opt, sid))
            opt_j_list.append(j_opt)

    n_im, n_mm, n_cm = int(np.sum(ref_lbl == -1)), int(np.sum(ref_lbl == +1)), int(np.sum(ref_lbl == 0))
    print(f"\n=== [{dom.upper()}] ANATOMICAL MEATUS COMPARTMENT AUDIT (N={len(init_j_list)}) ===")
    print(f"  Phase-0 Template Partition : IM={n_im} pts | MM={n_mm} pts | Common/Roof/Vest={n_cm} pts")
    print(f"  Exact IM<->MM Jumpers/Subj : Stage-4 INIT Med={np.median([x[0] for x in init_j_list]):.0f} (Max={max([x[0] for x in init_j_list])})  -->  Stage-5 OPT Med={np.median(opt_j_list):.0f} (Max={max(opt_j_list)})")
    print(f"  Total IM<->MM Jumpers      : Stage-4 INIT={sum(x[0] for x in init_j_list)}  -->  Stage-5 OPT={sum(opt_j_list)}")
    top_j = sorted(init_j_list, key=lambda x: x[1], reverse=True)[:6]
    print("  Worst Current Stage-5 Jumpers:", ", ".join([f"{s}(Init={ji}->Opt={jo})" for ji, jo, s in top_j]))

# --- 2D VERIFICATION SHEET (BLUE=IM, ORANGE=MM, GREEN=COMMON, WHITE=Z_IT DIVIDER) ---
show_sids = [s for s in preview_cases if s == "CONSENSUS" or (s, "left") in meatus_anatomy_cache["subjects"]][:8]
fig = make_subplots(
    rows=2, cols=len(show_sids),
    subplot_titles=[f"{s} ({d[0].upper()})" for d in ("right", "left") for s in show_sids],
    horizontal_spacing=0.015, vertical_spacing=0.06
)
for r_i, dom in enumerate(("right", "left"), start=1):
    for c_i, sid in enumerate(show_sids, start=1):
        inf = meatus_anatomy_cache["consensus"][dom]["info"] if sid == "CONSENSUS" else meatus_anatomy_cache["subjects"][(sid, dom)]
        H, W = inf["full_yz"].shape
        zg = np.arange(H)[:, None]
        z_div = inf["z_it_y"][None, :]
        y_n = (np.arange(W) - inf["y0"]) / float(inf["y_span"])
        if not inf["ant_min"]:
            y_n = 1.0 - y_n
        in_ap = (y_n >= 0.18) & (y_n <= 0.88)
        in_z  = (zg - inf["z0"]) / float(inf["z_span"]) <= 0.78

        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[inf["full_yz"]] = [55, 165, 90]                                       # Green = Common / Roof / Vestibule
        rgb[inf["lat_yz"] & in_ap[None, :] & in_z & (zg < z_div)]  = [40, 145, 255]  # Blue  = Inferior Meatus
        rgb[inf["lat_yz"] & in_ap[None, :] & in_z & (zg >= z_div)] = [255, 145, 30]  # Orange = Middle Meatus
        fig.add_trace(go.Image(z=rgb[::-1, :]), row=r_i, col=c_i)

        ys_ap = np.where(in_ap)[0]
        fig.add_trace(go.Scatter(
            x=ys_ap, y=H - 1 - inf["z_it_y"][ys_ap],
            mode="lines", line=dict(color="white", width=1.8), showlegend=False
        ), row=r_i, col=c_i)

fig.update_xaxes(showticklabels=False); fig.update_yaxes(showticklabels=False); fig.update_annotations(font_size=10)
fig.update_layout(
    title="Automatic Meatus Segmentation Audit: Blue=Inferior Meatus | Orange=Middle Meatus | White=Turbinate Bone Divider",
    height=500, showlegend=False, margin=dict(l=15, r=15, t=65, b=15)
)
out_m = os.path.join(MASTER_AUDIT_DIR, "stage4_meatus_compartment_verification.html")
fig.write_html(out_m, include_plotlyjs="cdn")
fig.show(config={"displayModeBar": True})
print(f"\n  -> Saved Meatus Compartment Verification Sheet: {out_m}")

# %%
# +
# =========================================================================
# 5-SECOND READ-ONLY AUDIT: POSTERIOR FLOOR / PRE-CHOANAL BITE SCANNER
# =========================================================================
FLOOR_BITE_Y_START_FRAC = 0.35   # Starts posterior to the anterior nostril/vestibule arch
FLOOR_BITE_Z_CEIL_FRAC  = 0.45   # Restricts search to the inferior meatus / hard-palate zone
MIN_FLOOR_BITE_AREA_MM2 = 4.0
MIN_FLOOR_BITE_DEPTH_MM = 2.0
MIN_FLOOR_SH_PROM_MM    = 1.8    # Both anterior floor AND posterior choana shoulders must drop below bay apex
MAX_FLOOR_CHORD_SLOPE   = 0.55   # Hard palate is nearly flat (rejects steep vertical walls)

selem_2d = np.ones((3, 3), dtype=bool)
floor_hits = []
floor_previews = []

for p in target_patients:
    pha_p = os.path.join(INPUT_DIR, f"{p}_pharynx.nrrd")
    arr_pha = (sitk.GetArrayFromImage(sitk.ReadImage(pha_p)) > 0).astype(np.uint8) if os.path.exists(pha_p) else None

    for dom in ("right", "left"):
        rep_p = os.path.join(OPT_DIR, f"{p}_{dom}_repaired.nrrd")
        if not os.path.exists(rep_p):
            continue
        im = sitk.ReadImage(rep_p)
        sp = im.GetSpacing()
        sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
        px_area, yz_px = sy * sz, 0.5 * (sy + sz)
        arr = (sitk.GetArrayFromImage(im) > 0).astype(np.uint8)
        Z, Y, X = arr.shape
        if np.max(arr) == 0:
            continue

        rf = ndimage.binary_fill_holes(np.any(arr > 0, axis=2))
        lf, nf = label(rf, return_num=True, connectivity=2)
        pf = (lf == (int(np.argmax([int(np.sum(lf == i)) for i in range(1, nf + 1)])) + 1)) if nf > 1 else rf

        cz, cy = np.where(pf)
        z_min, z_max, y_min, y_max = int(np.min(cz)), int(np.max(cz)), int(np.min(cy)), int(np.max(cy))
        z_span, y_span = max(1, z_max - z_min), max(1, y_max - y_min)
        z_ceil = z_min + int(FLOOR_BITE_Z_CEIL_FRAC * z_span)
        ant_min = detect_ant_is_min_y(arr, arr_pha)

        if ant_min:
            y_lo, y_hi = y_min + int(FLOOR_BITE_Y_START_FRAC * y_span), y_max
        else:
            y_lo, y_hi = y_min, y_max - int(FLOOR_BITE_Y_START_FRAC * y_span)

        ys_v = np.array([yr for yr in range(y_lo, y_hi + 1) if np.any(pf[:, yr])], dtype=np.int32)
        if len(ys_v) < 10:
            continue

        # Inferior boundary z_floor(y): first True voxel scanning upward from z=0
        z_fl_full = np.full(Y, np.nan, dtype=np.float64)
        z_fl_v = np.argmax(pf[:, ys_v], axis=0).astype(np.float64)
        z_fl_full[ys_v] = z_fl_v

        # 1D Lower Convex Hull via inverted upper_convex_hull_1d
        hy, neg_hz = upper_convex_hull_1d(ys_v, -z_fl_v)
        hz = -neg_hz
        z_hull_all = np.interp(np.arange(Y, dtype=np.float64), hy, hz)

        z_idx = np.arange(Z, dtype=np.float64)[:, None]
        y_in = (np.arange(Y) >= int(ys_v[0])) & (np.arange(Y) <= int(ys_v[-1]))
        low_hull = (z_idx >= np.ceil(z_hull_all[None, :])) & (z_idx <= float(z_ceil)) & y_in[None, :]
        bays = low_hull & (~pf)
        if not np.any(bays):
            continue

        chord = low_hull & ndimage.binary_dilation(~low_hull, structure=selem_2d, iterations=1)
        chord[max(0, z_ceil - 1):min(Z, z_ceil + 2), :] = False
        chord[:, max(0, int(ys_v[0]) - 1):min(Y, int(ys_v[0]) + 2)] = False
        chord[:, max(0, int(ys_v[-1]) - 1):min(Y, int(ys_v[-1]) + 2)] = False

        lb, nb = label(bays, return_num=True, connectivity=2)
        acc_mask = np.zeros((Z, Y), dtype=bool)
        for bid in range(1, nb + 1):
            bm = (lb == bid)
            area = float(np.sum(bm)) * px_area
            if area < MIN_FLOOR_BITE_AREA_MM2:
                continue
            bz, by = np.where(bm)
            mpx = bm & chord
            if int(np.sum(mpx)) < 3:
                continue
            mz, my = np.where(mpx)
            if float(np.mean(mz)) >= float(np.mean(bz)) - 0.3:  # Must open downward
                continue
            d_mm = float(np.max(ndimage.distance_transform_edt(~mpx)[bm])) * yz_px
            oy = np.argsort(my)
            slope = (abs(float(mz[oy[-1]] - mz[oy[0]])) * sz) / max(abs(float(my[oy[-1]] - my[oy[0]])) * sy, 1e-4)

            y0_b, y1_b = int(np.min(by)), int(np.max(by))
            z_apex = float(np.max(bz))
            l_sh = z_fl_full[max(0, y0_b - 4):min(Y, y0_b + 2)]; l_sh = l_sh[~np.isnan(l_sh)]
            r_sh = z_fl_full[max(0, y1_b - 1):min(Y, y1_b + 5)]; r_sh = r_sh[~np.isnan(r_sh)]
            if len(l_sh) == 0 or len(r_sh) == 0:
                continue
            prom_l = (z_apex - float(np.min(l_sh))) * sz
            prom_r = (z_apex - float(np.min(r_sh))) * sz
            min_prom = min(prom_l, prom_r)

            if d_mm >= MIN_FLOOR_BITE_DEPTH_MM and min_prom >= MIN_FLOOR_SH_PROM_MM and slope <= MAX_FLOOR_CHORD_SLOPE:
                acc_mask |= bm
                y_pos_norm = (float(np.mean(by)) - y_min) / y_span
                if not ant_min:
                    y_pos_norm = 1.0 - y_pos_norm
                floor_hits.append({
                    "Subject": p, "Domain": dom, "Area_mm2": round(area, 1),
                    "Depth_mm": round(d_mm, 2), "ShL_mm": round(prom_l, 1),
                    "ShR_mm": round(prom_r, 1), "Slope": round(slope, 2),
                    "Y_Norm_Post": round(y_pos_norm, 2)
                })
        if np.any(acc_mask):
            floor_previews.append((float(np.sum(acc_mask)) * px_area, p, dom, pf, acc_mask, hy, hz))

print(f"=== POSTERIOR FLOOR-BITE COHORT SCAN (N={len(target_patients)*2} cavities) ===")
print(f"  -> Detected cavities: {len(floor_previews)}")
if floor_hits:
    print(pd.DataFrame(floor_hits).sort_values("Area_mm2", ascending=False).to_string(index=False))

floor_previews.sort(key=lambda x: x[0], reverse=True)
show_list = floor_previews[:12]
if show_list:
    cols = min(4, len(show_list))
    rows = int(np.ceil(len(show_list) / cols))
    fig_fl = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[f"{p} {d.upper()} (+{a:.1f} mm²)" for a, p, d, _, _, _, _ in show_list],
        horizontal_spacing=0.03, vertical_spacing=0.08
    )
    for i_p, (a, p, d, pf, am, hy, hz) in enumerate(show_list):
        r_i, c_i = (i_p // cols) + 1, (i_p % cols) + 1
        H, W = pf.shape
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        rgb[pf] = [55, 175, 90]
        rgb[am] = [0, 225, 255]  # Cyan = proposed Pass 4C posterior floor-bite fill
        fig_fl.add_trace(go.Image(z=rgb[::-1, :]), row=r_i, col=c_i)
        fig_fl.add_trace(go.Scatter(
            x=hy, y=H - 1 - hz, mode="lines", line=dict(color="yellow", width=1.5), showlegend=False
        ), row=r_i, col=c_i)
    fig_fl.update_xaxes(showticklabels=False); fig_fl.update_yaxes(showticklabels=False)
    fig_fl.update_layout(
        title="Proposed Pass 4C Posterior Floor-Bite Detections (Cyan = Fill, Yellow = Hard-Palate Hull)",
        height=max(360, rows * 250), showlegend=False, margin=dict(l=15, r=15, t=65, b=15)
    )
    fig_fl.show(config={"displayModeBar": True})
