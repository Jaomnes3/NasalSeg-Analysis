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
import pyvista as pv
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
RUN_STAGE_2_REPAIR   = True   # Choana backstop, perf weld, roof/valve bites, anti-donut, internal bubbles, NCAI CSVs
RUN_STAGE_3_PHASE0   = True   # Post-repair 35% consensus -> regional closing -> Genus-0 SDF mesh -> Phase-0 particles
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
ENABLE_FLOOR_BITE_REPAIR    = False  # Disabled: preserves natural inferior palate arch (e.g., P064)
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
# %%
# +
# =========================================================================
# 3A. STAGE 2 COMPUTE: V7 SHEET-FIRST FLUSH REPAIR, NARROW-GAP SIEVE RESCUE,
#     ACTIVE-SHEET NON-FUSION, UNDERSIDE FLOOR & DUAL-MASK THIN-WALL GUARD
# =========================================================================
SEAL_PRESETS = {
    "light":  {"overlap_iters": 2, "collar_width_px": 2.5, "weld_lat_reach_vox": 5.0, "max_bridge_vox": 2, "patch_half_thick": 1, "seam_close_radius": 2, "seam_zone_dilate": 1, "second_pass": False},
    "medium": {"overlap_iters": 3, "collar_width_px": 3.0, "weld_lat_reach_vox": 5.5, "max_bridge_vox": 2, "patch_half_thick": 1, "seam_close_radius": 2, "seam_zone_dilate": 1, "second_pass": False},
    "strong": {"overlap_iters": 3, "collar_width_px": 3.5, "weld_lat_reach_vox": 6.0, "max_bridge_vox": 3, "patch_half_thick": 1, "seam_close_radius": 2, "seam_zone_dilate": 2, "second_pass": True},
}
SEAL_CFG = dict(SEAL_PRESETS[SEAL_INTENSITY])

# --- CELL 3A THRESHOLD CONSTANTS ---
SHEET_PEEL_MAX_VOX   = 6   # 3.0 mm contiguous first-layer medial / floor sheet thickness
PINHOLE_3D_RADIUS    = 2   # 1.0 mm radius spherical closing for foreshortened <=2.5 mm pinholes
DORSAL_CRACK_MAX_PX  = 9   # Bridges narrow vertical dorsal fjord cracks <=4.0 mm wide (P052) at z_norm >= 0.70

SUPERIOR_CUT_MIN_VOX, SUPERIOR_CUT_MAX_VOX, ARCH_RELAX_VOX = 2, 4, 2.5
MIN_ROOF_AREA_MM2, MIN_ROOF_DEPTH_MM, MIN_ROOF_SHOULDER_PROM_MM = 4.5, 2.5, 1.8
MIN_ROOF_FLANK_ROWS, MIN_ROOF_CENTROID_Z_NORM = 3, 0.58
MAX_ROOF_CHORD_SLOPE, MIN_MOUTH_OPEN_FULL_FRAC, MIN_BITE_OPEN_FULL_FRAC, FLOOR_CUTOFF_Z_FRAC = 1.15, 0.55, 0.45, 0.42
CROWN_ROOF_MAX_SLOPE = 0.75
CROWN_ROOF_MIN_Z_NORM = 0.72
CROWN_ROOF_MIN_SH_PROM_MM = 0.25
CROWN_ROOF_MIN_DEPTH_MM = 2.0

# Anterodorsal corner collapse gate (catches P012-style sloping anterodorsal notches while blocking posterior choana)
ANT_CORNER_MAX_YNORM      = 0.50
ANT_CORNER_MIN_AREA_MM2   = 20.0
ANT_CORNER_MIN_DEPTH_MM   = 3.2
ANT_CORNER_MIN_ZNORM      = 0.68
ANT_CORNER_MIN_HI_PROM_MM = 8.0
ANT_CORNER_MIN_LO_PROM_MM = -1.5
ANT_CORNER_MAX_SLOPE      = 1.25

VALVE_Z_LO_FRAC, VALVE_Z_HI_FRAC, VALVE_Y_MAX_FRAC = 0.04, 0.70, 0.45
MIN_VALVE_AREA_MM2, MIN_VALVE_DEPTH_MM, MIN_VALVE_LOW_PROM_MM, MIN_VALVE_HIGH_PROM_MM = 4.0, 2.2, 2.0, 1.4
MAX_VALVE_CHORD_TILT = 1.15
SLOPED_VALVE_MIN_DEPTH_MM = 3.2
SLOPED_VALVE_MIN_LOW_PROM_MM = 5.0
SLOPED_VALVE_MAX_TILT = 0.85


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
    """Retained for downstream Stage 4 & audit compatibility."""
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
    """Retained for downstream Stage 4, Diagnostic Audit & Meatus Labeler compatibility."""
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


def extract_medial_sheet_and_detached(arr_bin, domain, w_sheet=SHEET_PEEL_MAX_VOX):
    """
    Recessed-ray-immune first-layer medial sheet peel + detached lateral turbinate mask:
      - Uses data-driven medial orientation & 21x21 local percentile envelope so septal
        perforations never pull x_env laterally into the middle meatus.
      - Marches contiguously from the medial boundary up to w_sheet vox, stopping at the
        first 0-voxel (turbinate core) and isolating every voxel past that bone gap in lat_det.
    """
    Z, Y, X = arr_bin.shape
    fg = (arr_bin > 0)
    sheet = np.zeros_like(fg, dtype=bool)
    lat_det = np.zeros_like(fg, dtype=bool)
    if not np.any(fg):
        return sheet, lat_det, np.full((Z, Y), X * 0.5, dtype=np.float32), (domain == "left")

    z_occ, _, x_occ = np.where(fg)
    z_p75, z_p25 = np.percentile(z_occ, 75), np.percentile(z_occ, 25)
    x_top = np.median(x_occ[z_occ >= z_p75])
    x_mid = np.median(x_occ[(z_occ >= z_p25) & (z_occ < z_p75)])
    med_min = bool(x_top < x_mid) if abs(x_top - x_mid) > 1.0 else (domain == "left")
    lat_dir = 1 if med_min else -1

    zy_occ = np.any(fg, axis=2)
    z_idx, y_idx = np.where(zy_occ)
    x_med_vals = np.argmax(fg[z_idx, y_idx, :], axis=1).astype(np.float32) if med_min else (X - 1 - np.argmax(fg[z_idx, y_idx, ::-1], axis=1)).astype(np.float32)

    x_raw_map = np.zeros((Z, Y), dtype=np.float32)
    x_raw_map[z_idx, y_idx] = x_med_vals
    _, nn_all = ndimage.distance_transform_edt(~zy_occ, return_indices=True)
    x_filled = x_raw_map[nn_all[0], nn_all[1]]

    pct = 35 if med_min else 65
    x_local_med = ndimage.percentile_filter(x_filled, percentile=pct, size=21)
    recess = (x_raw_map - x_local_med) if med_min else (x_local_med - x_raw_map)
    valid_med = zy_occ & (recess < 3.0)
    if int(np.sum(valid_med)) < 40:
        valid_med = zy_occ
    _, nn_v = ndimage.distance_transform_edt(~valid_med, return_indices=True)
    x_env = ndimage.gaussian_filter(x_raw_map[nn_v[0], nn_v[1]], sigma=2.5)

    for zi, yi in zip(z_idx, y_idx):
        xe = int(round(float(x_env[zi, yi])))
        start_x = None
        for off in (0, -1, 1, -2, 2, -3, 3):
            xc = xe + off * lat_dir
            if 0 <= xc < X and fg[zi, yi, xc]:
                while 0 <= (xc - lat_dir) < X and fg[zi, yi, xc - lat_dir]:
                    xc -= lat_dir
                start_x = xc
                break
        if start_x is None:
            lat_det[zi, yi, fg[zi, yi, :]] = True
            continue
        xc, step = start_x, 0
        while 0 <= xc < X and fg[zi, yi, xc]:
            if step < int(w_sheet):
                sheet[zi, yi, xc] = True
            xc += lat_dir; step += 1
        while 0 <= xc < X:
            if fg[zi, yi, xc]:
                lat_det[zi, yi, xc] = True
            xc += lat_dir

    return sheet, lat_det, x_env, med_min


def extract_floor_sheet_and_detached(arr_bin, w_floor=SHEET_PEEL_MAX_VOX):
    """
    Surface-following upward (+Z) first-layer peel for the nasal floor & underside of the
    inferior meatus + detached superior scroll mask (sup_det).
    """
    Z, Y, X = arr_bin.shape
    fg = (arr_bin > 0)
    sheet_flr = np.zeros_like(fg, dtype=bool)
    sup_det = np.zeros_like(fg, dtype=bool)
    if not np.any(fg):
        return sheet_flr, sup_det, np.zeros((Y, X), dtype=np.float32)

    yx_occ = np.any(fg, axis=0)
    y_idx, x_idx = np.where(yx_occ)
    z_min_vals = np.argmax(fg[:, y_idx, x_idx], axis=0).astype(np.float32)

    z_raw_map = np.zeros((Y, X), dtype=np.float32)
    z_raw_map[y_idx, x_idx] = z_min_vals
    _, nn_all = ndimage.distance_transform_edt(~yx_occ, return_indices=True)
    z_filled = z_raw_map[nn_all[0], nn_all[1]]

    z_local_lo = ndimage.percentile_filter(z_filled, percentile=35, size=21)
    valid_flr = yx_occ & ((z_raw_map - z_local_lo) < 3.0)
    if int(np.sum(valid_flr)) < 40:
        valid_flr = yx_occ
    _, nn_v = ndimage.distance_transform_edt(~valid_flr, return_indices=True)
    z_env = ndimage.gaussian_filter(z_raw_map[nn_v[0], nn_v[1]], sigma=2.5)

    for yi, xi in zip(y_idx, x_idx):
        ze = int(round(float(z_env[yi, xi])))
        start_z = None
        for off in (0, -1, 1, -2, 2, -3, 3):
            zc = ze + off
            if 0 <= zc < Z and fg[zc, yi, xi]:
                while zc > 0 and fg[zc - 1, yi, xi]:
                    zc -= 1
                start_z = zc
                break
        if start_z is None:
            sup_det[fg[:, yi, xi], yi, xi] = True
            continue
        zc, step = start_z, 0
        while zc < Z and fg[zc, yi, xi]:
            if step < int(w_floor):
                sheet_flr[zc, yi, xi] = True
            zc += 1; step += 1
        while zc < Z:
            if fg[zc, yi, xi]:
                sup_det[zc, yi, xi] = True
            zc += 1

    return sheet_flr, sup_det, z_env


def _contour_patch_passes_thread_test(arr_raw_unpeeled, hm_2d, r_hat_2d, h_hat_2d, axis_mode="x", pad=7):
    """
    Universal 3D Two-Sided Thread-Escape Test on UNPEELED raw geometry:
      1. Missing-Wall Core Check: interpolated surface r_hat(u, w) inside hm_2d must cross
         missing wall (arr_raw == 0), not an intact bowed lumen.
      2. Two-Sided 0-Voxel Thread Escape: inside a tight boundary-sealed local 3D crop,
         a 6-connected 0-voxel thread from the hole core must reach BOTH Side_- and Side_+.
    """
    us, ws = np.where(hm_2d)
    if len(us) == 0:
        return False
    Z, Y, X = arr_raw_unpeeled.shape
    fg = (arr_raw_unpeeled > 0)

    r_vals = r_hat_2d[us, ws]
    r_lo, r_hi = int(np.floor(np.min(r_vals))) - 3, int(np.ceil(np.max(r_vals))) + 3
    if axis_mode == "x":
        z0, z1 = max(0, int(us.min()) - pad), min(Z, int(us.max()) + pad + 1)
        y0, y1 = max(0, int(ws.min()) - pad), min(Y, int(ws.max()) + pad + 1)
        x0, x1 = max(0, r_lo - pad), min(X, r_hi + pad + 1)
    else:
        z0, z1 = max(0, r_lo - pad), min(Z, r_hi + pad + 1)
        y0, y1 = max(0, int(us.min()) - pad), min(Y, int(us.max()) + pad + 1)
        x0, x1 = max(0, int(ws.min()) - pad), min(X, int(ws.max()) + pad + 1)

    crop_fg = fg[z0:z1, y0:y1, x0:x1].copy()
    if crop_fg.size == 0:
        return False

    crop_fg[0, :, :] = True; crop_fg[-1, :, :] = True
    crop_fg[:, 0, :] = True; crop_fg[:, -1, :] = True
    crop_fg[:, :, 0] = True; crop_fg[:, :, -1] = True

    cZ, cY, cX = crop_fg.shape
    core_mask = np.zeros_like(crop_fg, dtype=bool)
    side_neg  = np.zeros_like(crop_fg, dtype=bool)
    side_pos  = np.zeros_like(crop_fg, dtype=bool)
    core_total, core_empty = 0, 0

    for u_v, w_v in zip(us, ws):
        rc = float(r_hat_2d[u_v, w_v])
        hh = max(1.0, float(h_hat_2d[u_v, w_v]))
        if axis_mode == "x":
            zi, yi = u_v - z0, w_v - y0
            if not (1 <= zi < cZ - 1 and 1 <= yi < cY - 1):
                continue
            xi_c = int(np.clip(round(rc) - x0, 1, cX - 2))
            core_total += 1
            if not crop_fg[zi, yi, xi_c]:
                core_empty += 1
                core_mask[zi, yi, xi_c] = True
            x_neg_hi = int(np.floor(rc - hh - 1.0)) - x0
            x_pos_lo = int(np.ceil(rc + hh + 1.0)) - x0
            if x_neg_hi >= 1:
                side_neg[zi, yi, max(1, x_neg_hi - 4):min(cX - 1, x_neg_hi + 1)] = True
            if x_pos_lo <= cX - 2:
                side_pos[zi, yi, max(1, x_pos_lo):min(cX - 1, x_pos_lo + 5)] = True
        else:
            yi, xi = u_v - y0, w_v - x0
            if not (1 <= yi < cY - 1 and 1 <= xi < cX - 1):
                continue
            zi_c = int(np.clip(round(rc) - z0, 1, cZ - 2))
            core_total += 1
            if not crop_fg[zi_c, yi, xi]:
                core_empty += 1
                core_mask[zi_c, yi, xi] = True
            z_neg_hi = int(np.floor(rc - hh - 1.0)) - z0
            z_pos_lo = int(np.ceil(rc + hh + 1.0)) - z0
            if z_neg_hi >= 1:
                side_neg[max(1, z_neg_hi - 4):min(cZ - 1, z_neg_hi + 1), yi, xi] = True
            if z_pos_lo <= cZ - 2:
                side_pos[max(1, z_pos_lo):min(cZ - 1, z_pos_lo + 5), yi, xi] = True

    if core_total == 0 or (core_empty / float(core_total)) < 0.50 or not np.any(core_mask):
        return False

    zero_lbl, _ = label(~crop_fg, return_num=True, connectivity=1)
    core_ids = set(np.unique(zero_lbl[core_mask])) - {0}
    if not core_ids:
        return False
    neg_ids = set(np.unique(zero_lbl[side_neg & (~crop_fg)])) - {0}
    pos_ids = set(np.unique(zero_lbl[side_pos & (~crop_fg)])) - {0}
    return len(core_ids & neg_ids) > 0 and len(core_ids & pos_ids) > 0


def _stage_flush_medial_slab(cand_pat, arr_out, zi, yi, x_face, thick,
                             med_min, arr_oth, arr_pha, lat_det_pad1, bridge_x_target=None, max_bridge=2):
    """Stages a solid `thick`-voxel (1.5 mm) flush medial slab.
    If lat_det_pad1 blocks lateral extrusion (+lat_dir), completes remaining thickness medially
    (-lat_dir) so narrow-gap sieve perforations stay solid without touching lat_det."""
    X = arr_out.shape[2]
    lat_dir = 1 if med_min else -1
    xf = int(np.clip(round(float(x_face)), 0, X - 1))

    def _hits_ext(xc):
        return (arr_oth is not None and arr_oth[zi, yi, xc] > 0) or (arr_pha is not None and arr_pha[zi, yi, xc] > 0)

    for shift in range(0, 3):
        c0 = xf + shift * lat_dir
        if 0 <= c0 < X and not _hits_ext(c0):
            xf = c0; break

    if lat_det_pad1 is not None and lat_det_pad1[zi, yi, xf]:
        for shift in (1, 2):
            c0 = xf - shift * lat_dir
            if 0 <= c0 < X and not _hits_ext(c0) and not lat_det_pad1[zi, yi, c0]:
                xf = c0; break

    wrote, placed = False, 0
    for k in range(int(thick)):
        xc = xf + k * lat_dir
        if not (0 <= xc < X) or _hits_ext(xc):
            break
        if lat_det_pad1 is not None and lat_det_pad1[zi, yi, xc]:
            break
        if arr_out[zi, yi, xc] == 0:
            cand_pat[zi, yi, xc] = 1
            wrote = True
        placed += 1

    for m in range(1, int(thick) - placed + 1):
        xc = xf - m * lat_dir
        if not (0 <= xc < X) or _hits_ext(xc):
            break
        if lat_det_pad1 is not None and lat_det_pad1[zi, yi, xc]:
            break
        if arr_out[zi, yi, xc] == 0:
            cand_pat[zi, yi, xc] = 1
            wrote = True
        placed += 1

    if bridge_x_target is not None:
        xb = int(bridge_x_target)
        if 0 < abs(xb - xf) <= max_bridge:
            step_d = 1 if xb > xf else -1
            for xc in range(xf, xb + step_d, step_d):
                if not (0 <= xc < X) or _hits_ext(xc):
                    break
                if lat_det_pad1 is not None and lat_det_pad1[zi, yi, xc]:
                    break
                if arr_out[zi, yi, xc] == 0:
                    cand_pat[zi, yi, xc] = 1
                    wrote = True
    return wrote


def _eval_cand_patch_topology(arr_out, cand_pat, detached_other, pad=8):
    """
    Evaluates a staged candidate patch in a local 3D crop:
      Returns (no_fusion, dB1, dB2) where:
        - no_fusion=False if cand_pat touches detached_other (lat_det or sup_det).
        - dB1 = min(b1_raw - b1_pre, b1_wld - b1_pre) (<=0 prevents new handles / thimbles).
        - dB2 = max(b2_raw - b2_pre, b2_wld - b2_pre) (<=0 prevents trapping concavity pockets).
    """
    zs, ys, xs = np.where(cand_pat > 0)
    if len(zs) == 0:
        return False, 0, 0
    Z, Y, X = arr_out.shape
    z0, z1 = max(0, int(zs.min()) - pad), min(Z, int(zs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(Y, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(X, int(xs.max()) + pad + 1)

    c_pat = (cand_pat[z0:z1, y0:y1, x0:x1] > 0)
    s3 = np.ones((3, 3, 3), dtype=bool)
    if detached_other is not None:
        if np.any(ndimage.binary_dilation(c_pat, structure=s3, iterations=1) & detached_other[z0:z1, y0:y1, x0:x1]):
            return False, 0, 0

    c_pre = (arr_out[z0:z1, y0:y1, x0:x1] > 0)
    c_aft = c_pre | c_pat
    seam_z = ndimage.binary_dilation(c_pat, structure=s3, iterations=1)
    c_wld = c_aft | (ndimage.binary_closing(c_aft, structure=s3) & (~c_aft) & seam_z)
    if detached_other is not None:
        c_wld &= ~detached_other[z0:z1, y0:y1, x0:x1]
    c_wld |= c_pre

    _, b1_pre, b2_pre, _ = compute_betti_3d_exact(c_pre)
    _, b1_raw, b2_raw, _ = compute_betti_3d_exact(c_aft)
    _, b1_wld, b2_wld, _ = compute_betti_3d_exact(c_wld)
    dB1 = min(b1_raw - b1_pre, b1_wld - b1_pre)
    dB2 = max(b2_raw - b2_pre, b2_wld - b2_pre)
    return True, int(dB1), int(dB2)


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


def repair_superior_roof_bites(arr_out, grafted, med_aux, x_env, med_min, sheet_med_active,
                               lat_det, lat_det_pad1, arr_oth, arr_pha, spacing, ov_i=3, m_br=2):
    """
    Runs BEFORE Pass 1 strictly on non-detached medial roof sheet so open dorsal fjords
    (P052, P116), posterior-crown collapses (P075 L), and anterodorsal notches (P012 L)
    are capped flush on the medial wall with zero lateral turbinate bloat.
    """
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    px_area, yz_px = sy * sz, 0.5 * (sy + sz)
    Z, Y, X = arr_out.shape
    rm3, rm2 = np.zeros_like(arr_out, dtype=np.uint8), np.zeros((Z, Y), dtype=bool)
    meta = {"n_bites": 0, "area_mm2": 0.0, "max_depth_mm": 0.0, "max_mouth_mm": 0.0, "sup_cut_vox": SHEET_PEEL_MAX_VOX}
    z_all = np.where(arr_out > 0)[0]
    if len(z_all) == 0:
        return rm3, rm2, meta
    z_min, z_max = int(np.min(z_all)), int(np.max(z_all))
    z_span = max(1, z_max - z_min)
    z_floor = z_min + int(FLOOR_CUTOFF_Z_FRAC * z_span)
    ant_min = detect_ant_is_min_y(arr_out, arr_pha)
    selem = np.ones((3, 3), dtype=bool)

    sup_sheet = sheet_med_active | (ndimage.binary_dilation(sheet_med_active, iterations=1) & (arr_out > 0) & (~lat_det))
    rep_full = ndimage.binary_fill_holes(np.any(arr_out > 0, axis=2))
    pm_raw = np.any(sup_sheet, axis=2)
    if int(np.sum(pm_raw)) < 80:
        return rm3, rm2, meta
    lm, nm = label(pm_raw, return_num=True, connectivity=2)
    pm = (lm == (int(np.argmax([int(np.sum(lm == i)) for i in range(1, nm + 1)])) + 1)) if nm > 1 else pm_raw
    ys_v = np.where(np.any(pm, axis=0))[0]
    if len(ys_v) < 10:
        return rm3, rm2, meta
    y_min_p, y_max_p = int(ys_v[0]), int(ys_v[-1])
    y_span_p = max(1, y_max_p - y_min_p)

    z_rf = np.full(Y, -1.0); z_rv = (Z - 1) - np.argmax(pm[::-1, ys_v], axis=0); z_rf[ys_v] = z_rv
    hy, hz = upper_convex_hull_1d(ys_v, z_rv)
    zh = np.interp(np.arange(Y, dtype=np.float64), hy, hz)
    uh = (np.arange(Z, dtype=np.float64)[:, None] <= np.floor(zh[None, :])) & (np.arange(Z, dtype=np.float64)[:, None] >= float(z_floor)) & ((np.arange(Y) >= ys_v[0]) & (np.arange(Y) <= ys_v[-1]))[None, :]
    bays = uh & (~ndimage.binary_fill_holes(pm))
    if not np.any(bays):
        return rm3, rm2, meta
    chord = uh & ndimage.binary_dilation(~uh, structure=selem, iterations=1)
    chord[max(0, z_floor - 1):min(Z, z_floor + 2), :] = False

    lb, nb = label(bays, return_num=True, connectivity=2)
    comb_cands, acc_bays = [], []
    n_acc, max_d, max_m = 0, 0.0, 0.0

    for bid in range(1, nb + 1):
        bm = (lb == bid)
        area_mm2 = float(np.sum(bm)) * px_area
        if area_mm2 < 0.25:
            continue
        bz, by = np.where(bm); mpx = bm & chord
        if int(np.sum(mpx)) < 1:
            continue
        mz, my = np.where(mpx)
        d_mm = float(np.max(ndimage.distance_transform_edt(~mpx)[bm])) * yz_px
        oy = np.argsort(my)
        slope = (abs(float(mz[oy[-1]] - mz[oy[0]])) * sz) / max(abs(float(my[oy[-1]] - my[oy[0]])) * sy, 1e-4)
        y0_b, y1_b = int(np.min(by)), int(np.max(by))
        lsl, rsl = z_rf[max(0, y0_b - 5):min(Y, y0_b + 2)], z_rf[max(0, y1_b - 1):min(Y, y1_b + 6)]
        prom_l = ((float(np.max(lsl)) if len(lsl) else -1.0) - float(np.min(bz))) * sz
        prom_r = ((float(np.max(rsl)) if len(rsl) else -1.0) - float(np.min(bz))) * sz
        prom = min(prom_l, prom_r)
        flanked = sum(1 for zr in np.unique(bz) if (int(np.min(by[bz == zr])) > 0 and np.any(pm[zr, :int(np.min(by[bz == zr]))])) and (int(np.max(by[bz == zr])) + 1 < Y and np.any(pm[zr, int(np.max(by[bz == zr])) + 1:])))
        cz_n = (float(np.mean(bz)) - z_min) / z_span
        cy_n = (float(np.mean(by)) - y_min_p) / y_span_p
        if not ant_min:
            cy_n = 1.0 - cy_n

        if float(np.mean(~rep_full[mpx])) < MIN_MOUTH_OPEN_FULL_FRAC or float(np.mean(~rep_full[bm])) < MIN_BITE_OPEN_FULL_FRAC:
            continue

        std_pass = (area_mm2 >= MIN_ROOF_AREA_MM2 and d_mm >= MIN_ROOF_DEPTH_MM and cz_n >= MIN_ROOF_CENTROID_Z_NORM and
                    prom >= MIN_ROOF_SHOULDER_PROM_MM and slope <= MAX_ROOF_CHORD_SLOPE and flanked >= MIN_ROOF_FLANK_ROWS)
        crown_pass = (area_mm2 >= MIN_ROOF_AREA_MM2 and d_mm >= CROWN_ROOF_MIN_DEPTH_MM and cz_n >= CROWN_ROOF_MIN_Z_NORM and
                      prom >= CROWN_ROOF_MIN_SH_PROM_MM and slope <= CROWN_ROOF_MAX_SLOPE and
                      (flanked >= 2 or (area_mm2 >= 25.0 and d_mm >= 3.0 and flanked >= 1)))
        ant_corner_pass = (cy_n <= ANT_CORNER_MAX_YNORM and area_mm2 >= ANT_CORNER_MIN_AREA_MM2 and
                           d_mm >= ANT_CORNER_MIN_DEPTH_MM and cz_n >= ANT_CORNER_MIN_ZNORM and
                           max(prom_l, prom_r) >= ANT_CORNER_MIN_HI_PROM_MM and
                           min(prom_l, prom_r) >= ANT_CORNER_MIN_LO_PROM_MM and slope <= ANT_CORNER_MAX_SLOPE)

        if std_pass or crown_pass or ant_corner_pass:
            acc_bays.append((bm, d_mm, mz, my))
        elif (cz_n >= 0.70 and 0.15 <= cy_n <= 0.85 and d_mm >= 1.2 and slope <= 0.85):
            comb_cands.append({"bm": bm, "area": area_mm2, "d": d_mm, "y0": y0_b, "y1": y1_b, "pl": prom_l, "pr": prom_r, "mz": mz, "my": my})

    comb_cands.sort(key=lambda c: c["y0"])
    i_c = 0
    while i_c < len(comb_cands):
        grp = [comb_cands[i_c]]
        j_c = i_c + 1
        while j_c < len(comb_cands) and (comb_cands[j_c]["y0"] - grp[-1]["y1"]) <= 10:
            grp.append(comb_cands[j_c]); j_c += 1
        tot_a = sum(g["area"] for g in grp)
        max_dg = max(g["d"] for g in grp)
        out_pl, out_pr = grp[0]["pl"], grp[-1]["pr"]
        if len(grp) >= 2 and tot_a >= 3.5 and max_dg >= 1.5 and min(out_pl, out_pr) >= 1.0:
            for g in grp:
                acc_bays.append((g["bm"], g["d"], g["mz"], g["my"]))
        i_c = j_c

    for bm, d_mm, mz, my in acc_bays:
        rim = ndimage.binary_dilation(bm, structure=selem, iterations=3) & (~bm) & pm
        apron = ndimage.binary_dilation(bm, structure=selem, iterations=ov_i) & (~bm) & pm
        if int(np.sum(rim)) < 5:
            continue
        xf_r, vr = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
        nat_face = np.full((Z, Y), -1, dtype=np.int32)
        for zi, yi in zip(*np.where(rim | apron)):
            xs = np.where(sup_sheet[zi, yi, :])[0]
            if len(xs) == 0:
                continue
            bx = int(xs.min()) if med_min else int(xs.max())
            nat_face[zi, yi] = bx
            if rim[zi, yi]:
                xf_r[zi, yi], vr[zi, yi] = float(bx), True
        if int(np.sum(vr)) < 4:
            continue
        _, nni = ndimage.distance_transform_edt(~vr, return_indices=True)
        ix_face = ndimage.gaussian_filter(xf_r[nni[0], nni[1]], sigma=1.6)
        cand_pat = np.zeros_like(arr_out, dtype=np.uint8)
        for zi, yi in zip(*np.where(bm | apron)):
            br_t = int(nat_face[zi, yi]) if (apron[zi, yi] and nat_face[zi, yi] >= 0) else None
            _stage_flush_medial_slab(cand_pat, arr_out, zi, yi, ix_face[zi, yi],
                                     3 if bm[zi, yi] else 2, med_min, arr_oth, arr_pha, lat_det_pad1, br_t, max_bridge=m_br)
        if np.any(cand_pat > 0):
            arr_out[cand_pat > 0] = 1; grafted[cand_pat > 0] = 1
            med_aux[cand_pat > 0] = 1; rm3[cand_pat > 0] = 1
            rm2 |= bm; n_acc += 1; max_d = max(max_d, d_mm)
            max_m = max(max_m, float(np.hypot((np.max(mz) - np.min(mz)) * sz, (np.max(my) - np.min(my)) * sy)))

    meta.update(n_bites=n_acc, area_mm2=round(float(np.sum(rm2)) * px_area, 2), max_depth_mm=round(max_d, 2), max_mouth_mm=round(max_m, 2))
    return rm3, rm2, meta


def repair_yz_septal_flush(arr_out, grafted, med_aux, arr_raw, sheet_med_active, lat_det, lat_det_pad1, x_env, med_min,
                           arr_oth, arr_pha, is_sheet_pass, ov_i=3, m_br=2, bridge_dorsal_cracks=False):
    """
    Non-thimble YZ perforation interpolator:
      - Pass 1B (is_sheet_pass=True) runs FIRST strictly on sheet_med_active (flat septal plate,
        zero middle-meatus thimble). Accepts holes passing:
          1) Two-Sided Thread Test (with dB1 <= 0), OR
          2) Strict local handle drop (dB1 < 0 and dB2 <= 0), OR
          3) Narrow-gap sieve check (n_hm <= 25, dB1 <= 0, dB2 <= 0, empty_face >= 0.85,
             empty_lat2 <= 0.15) — seals P052 #10/#11 sieve craters while rejecting P035 concavities.
      - Pass 1A (is_sheet_pass=False) runs SECOND on remaining full-volume dorsal holes with
        anti-thimble rim depth guard and local Δβ₁ <= 0 verification.
    """
    Z, Y, X = arr_out.shape
    lat_dir = 1 if med_min else -1
    selem = np.ones((3, 3), dtype=bool)
    src_vol = sheet_med_active if is_sheet_pass else (arr_out > 0)
    proj = np.any(src_vol, axis=2)
    if not np.any(proj):
        return 0

    proj_detect = proj.copy()
    if bridge_dorsal_cracks:
        zs_p = np.where(proj)[0]
        if len(zs_p) > 0:
            z_lo_p, z_hi_p = int(zs_p.min()), int(zs_p.max())
            z_dors = z_lo_p + int(0.70 * max(1, z_hi_p - z_lo_p))
            proj_detect[z_dors:, :] |= ndimage.binary_closing(proj[z_dors:, :], structure=np.ones((1, DORSAL_CRACK_MAX_PX), dtype=bool))

    holes_base = ndimage.binary_fill_holes(proj_detect) & (~proj)
    if not np.any(holes_base):
        return 0

    lh, nh = label(holes_base, return_num=True, connectivity=2)
    n_acc = 0
    for hid in range(1, nh + 1):
        hm = (lh == hid); n_hm = int(np.sum(hm))
        if n_hm < 1 or n_hm > 15000:
            continue
        hz, hy = np.where(hm)
        inner_rim = ndimage.binary_dilation(hm, structure=selem, iterations=2) & (~hm) & proj
        outer_rim = ndimage.binary_dilation(hm, structure=selem, iterations=5) & (~ndimage.binary_dilation(hm, structure=selem, iterations=1)) & proj
        if int(np.sum(inner_rim)) < 4:
            continue
        rz, ry = np.where(inner_rim)
        if n_hm >= 4 and not (np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy))):
            continue
        if (not bridge_dorsal_cracks) and n_hm >= 4 and not (np.any(rz < np.mean(hz)) and np.any(rz > np.mean(hz))):
            continue

        apron = ndimage.binary_dilation(hm, structure=selem, iterations=ov_i) & (~hm) & proj
        xf_in, v_in   = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
        xf_out, v_out = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
        native_face   = np.full((Z, Y), -1, dtype=np.int32)
        n_rim_lat_fallback = 0

        for zi, yi in zip(*np.where(inner_rim | outer_rim | apron)):
            xs = np.where(sheet_med_active[zi, yi, :])[0]
            if len(xs) > 0:
                bx = int(xs.min()) if med_min else int(xs.max())
            elif not is_sheet_pass:
                xs_f = np.where(arr_out[zi, yi, :] > 0)[0]
                if len(xs_f) == 0:
                    continue
                bx = int(xs_f.min()) if med_min else int(xs_f.max())
                if inner_rim[zi, yi] and lat_det[zi, yi, bx]:
                    n_rim_lat_fallback += 1
            else:
                continue
            native_face[zi, yi] = bx
            if inner_rim[zi, yi]: xf_in[zi, yi], v_in[zi, yi] = float(bx), True
            if outer_rim[zi, yi]: xf_out[zi, yi], v_out[zi, yi] = float(bx), True

        n_vin = int(np.sum(v_in))
        if n_vin < (3 if is_sheet_pass else 4):
            continue
        if (not is_sheet_pass) and (n_rim_lat_fallback > 0.20 * n_vin or float(np.std(xf_in[v_in])) > 3.5):
            continue

        _, nni_in = ndimage.distance_transform_edt(~v_in, return_indices=True)
        ix_w = ndimage.gaussian_filter(xf_in[nni_in[0], nni_in[1]], sigma=1.1)
        if int(np.sum(v_out)) >= 6:
            _, nni_out = ndimage.distance_transform_edt(~v_out, return_indices=True)
            ix_c = ndimage.gaussian_filter(xf_out[nni_out[0], nni_out[1]], sigma=1.8)
        else:
            ix_c = ndimage.gaussian_filter(xf_in[nni_in[0], nni_in[1]], sigma=1.6)

        cw = np.clip(1.0 - (ndimage.distance_transform_edt(hm) / 3.0), 0.0, 1.0)
        ix_face = (1.0 - cw) * ix_c + cw * (0.55 * ix_c + 0.45 * ix_w)

        thr_ok = True
        if is_sheet_pass:
            ix_mid = ix_face + 1.0 * float(lat_dir)
            thr_ok = _contour_patch_passes_thread_test(arr_raw, hm, ix_mid, np.ones_like(ix_mid), axis_mode="x", pad=7)

        cand_pat = np.zeros_like(arr_out, dtype=np.uint8)
        for zi, yi in zip(*np.where(hm | apron)):
            br_t = int(native_face[zi, yi]) if (apron[zi, yi] and native_face[zi, yi] >= 0) else None
            _stage_flush_medial_slab(cand_pat, arr_out, zi, yi, ix_face[zi, yi],
                                     3 if hm[zi, yi] else 2, med_min, arr_oth, arr_pha, lat_det_pad1, br_t, max_bridge=m_br)

        if not np.any(cand_pat > 0):
            continue
        no_fuse, dB1, dB2 = _eval_cand_patch_topology(arr_out, cand_pat, lat_det, pad=8)
        if not no_fuse:
            continue
        if is_sheet_pass:
            xs_0 = np.clip(np.round(ix_face[hz, hy]).astype(int), 0, X - 1)
            xs_2 = np.clip(np.round(ix_face[hz, hy] + 2.0 * float(lat_dir)).astype(int), 0, X - 1)
            empty_face = float(np.mean(arr_raw[hz, hy, xs_0] == 0))
            empty_lat2 = float(np.mean(arr_raw[hz, hy, xs_2] == 0))
            narrow_sieve_ok = (n_hm <= 65 and dB1 <= 0 and dB2 <= 0 and empty_face >= 0.80 and empty_lat2 <= 0.20)
            accept = (thr_ok and dB1 <= 0) or ((not thr_ok) and dB1 < 0 and dB2 <= 0) or narrow_sieve_ok
        else:
            accept = (dB1 <= 0)

        if accept:
            arr_out[cand_pat > 0] = 1; grafted[cand_pat > 0] = 1; med_aux[cand_pat > 0] = 1
            n_acc += 1
    return n_acc


def repair_xy_floor_flush(arr_out, grafted, flr_aux, arr_raw, sheet_flr, sup_det, sup_det_pad1, arr_oth, arr_pha, ov_i=3):
    """Sheet-first underside inferior-meatus / floor repair (fixes P020/P058 undersides, leaves P064 clean)."""
    Z, Y, X = arr_out.shape
    selem = np.ones((3, 3), dtype=bool)
    n_acc = 0
    for is_sheet in (True, False):
        sheet_flr_act = sheet_flr | (flr_aux > 0)
        src_v = sheet_flr_act if is_sheet else (arr_out > 0)
        proj = np.any(src_v, axis=0)
        h_xy, _ = count_2d_enclosed_holes(proj, False, 1, 2500)
        if not np.any(h_xy):
            continue
        lf, nf = label(h_xy, return_num=True, connectivity=2)
        for fid in range(1, nf + 1):
            fm = (lf == fid); n_fm = int(np.sum(fm))
            inner_rim = ndimage.binary_dilation(fm, structure=selem, iterations=2) & (~fm) & proj
            outer_rim = ndimage.binary_dilation(fm, structure=selem, iterations=4) & (~ndimage.binary_dilation(fm, structure=selem, iterations=1)) & proj
            if int(np.sum(inner_rim)) < 5:
                continue
            ry, rx = np.where(inner_rim); hy, hx = np.where(fm)
            if n_fm >= 4 and not (np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy)) and np.any(rx < np.mean(hx)) and np.any(rx > np.mean(hx))):
                continue

            apron = ndimage.binary_dilation(fm, structure=selem, iterations=ov_i) & (~fm) & proj
            zf_in, v_in   = np.zeros((Y, X), dtype=np.float32), np.zeros((Y, X), dtype=bool)
            zf_out, v_out = np.zeros((Y, X), dtype=np.float32), np.zeros((Y, X), dtype=bool)
            for yi, xi in zip(*np.where(inner_rim | outer_rim)):
                zs = np.where(sheet_flr_act[:, yi, xi])[0]
                if len(zs) == 0:
                    continue
                zf = float(zs.min())
                if inner_rim[yi, xi]: zf_in[yi, xi], v_in[yi, xi] = zf, True
                if outer_rim[yi, xi]: zf_out[yi, xi], v_out[yi, xi] = zf, True

            if int(np.sum(v_in)) < 4:
                continue
            _, nni_in = ndimage.distance_transform_edt(~v_in, return_indices=True)
            iz_w = ndimage.gaussian_filter(zf_in[nni_in[0], nni_in[1]], sigma=1.1)
            if int(np.sum(v_out)) >= 6:
                _, nni_out = ndimage.distance_transform_edt(~v_out, return_indices=True)
                iz_c = ndimage.gaussian_filter(zf_out[nni_out[0], nni_out[1]], sigma=1.8)
            else:
                iz_c = iz_w
            cw = np.clip(1.0 - (ndimage.distance_transform_edt(fm) / 3.0), 0.0, 1.0)
            iz_face = (1.0 - cw) * iz_c + cw * (0.55 * iz_c + 0.45 * iz_w)

            thr_ok = True
            if is_sheet:
                thr_ok = _contour_patch_passes_thread_test(arr_raw, fm, iz_face + 1.0, np.ones_like(iz_face), axis_mode="z", pad=7)

            cand_pat = np.zeros_like(arr_out, dtype=np.uint8)
            for yi, xi in zip(*np.where(fm | apron)):
                zf = int(np.clip(round(float(iz_face[yi, xi])), 0, Z - 1))
                for k in range(3 if fm[yi, xi] else 2):
                    zci = zf + k
                    if not (0 <= zci < Z):
                        break
                    if (arr_oth is not None and arr_oth[zci, yi, xi] > 0) or (arr_pha is not None and arr_pha[zci, yi, xi] > 0):
                        break
                    if sup_det_pad1[zci, yi, xi]:
                        break
                    if arr_out[zci, yi, xi] == 0:
                        cand_pat[zci, yi, xi] = 1

            if not np.any(cand_pat > 0):
                continue
            no_fuse, dB1, dB2 = _eval_cand_patch_topology(arr_out, cand_pat, sup_det, pad=8)
            if not no_fuse:
                continue
            accept = ((thr_ok and dB1 <= 0) or ((not thr_ok) and dB1 < 0 and dB2 <= 0)) if is_sheet else (dB1 <= 0)
            if accept:
                arr_out[cand_pat > 0] = 1; grafted[cand_pat > 0] = 1; flr_aux[cand_pat > 0] = 1
                n_acc += 1
    return n_acc


def _oblique_sheet_candidates(sheet_med_active, arr_out, med_min, lat_det_pad1,
                              arr_oth, arr_pha, plane="xy", slope_den=2, sign_mode=+1):
    """
    Lossless discrete oblique flashlight STRICTLY on sheet_med_active (zero cross-gap averaging):
      - slope_den=2 -> ±26.6° (closes the 15°–30° angular blind spot)
      - slope_den=1 -> ±45.0° (steep wall flares)
    """
    Z, Y, X = arr_out.shape
    lat_dir = 1 if med_min else -1
    selem_2d = np.ones((3, 3), dtype=bool)
    cand_all = np.zeros_like(arr_out, dtype=np.uint8)
    zv, yv, xv = np.where(sheet_med_active)
    if len(zv) == 0:
        return cand_all

    safe_z = ndimage.binary_dilation(sheet_med_active, iterations=2)

    if plane == "xy":
        if slope_den == 2:
            u_size = ((2 * (Y - 1) + (X - 1)) // 2) + 2
            ub = (2 * yv + xv) // 2 if sign_mode > 0 else (2 * yv - xv + (X - 1)) // 2
        else:
            u_size = ((Y + X - 1) // 2) + 1
            ub = (yv + xv) // 2 if sign_mode > 0 else (yv - xv + (X - 1)) // 2

        proj = np.zeros((Z, u_size), dtype=bool); proj[zv, ub] = True
        holes, _ = count_2d_enclosed_holes(proj, False, 1, 2500)
        if not np.any(holes):
            return cand_all

        init_v = X if med_min else -1
        fx = np.full((Z, u_size), init_v, dtype=np.int32)
        if med_min: np.minimum.at(fx, (zv, ub), xv)
        else:       np.maximum.at(fx, (zv, ub), xv)
        has_x = (fx < X) if med_min else (fx >= 0)

        lbl_d, n_d = label(holes, return_num=True, connectivity=2)
        for did in range(1, n_d + 1):
            hm = (lbl_d == did); hz, hu = np.where(hm)
            rim = ndimage.binary_dilation(hm, structure=selem_2d, iterations=2) & (~hm) & proj & has_x
            if int(np.sum(rim)) < 4:
                continue
            rz, ru = np.where(rim)
            if int(np.sum(hm)) >= 4 and not (np.any(rz < np.mean(hz)) and np.any(rz > np.mean(hz)) and np.any(ru < np.mean(hu)) and np.any(ru > np.mean(hu))):
                continue
            if float(np.std(fx[rim])) > 5.5:
                continue
            _, nni = ndimage.distance_transform_edt(~rim, return_indices=True)
            ix = ndimage.gaussian_filter(fx[nni[0], nni[1]].astype(np.float32), sigma=1.2)
            apron = ndimage.binary_dilation(hm, structure=selem_2d, iterations=2) & (~hm) & proj
            for zi, ui in zip(*np.where(hm | apron)):
                xf = int(round(float(ix[zi, ui])))
                for k in range(3 if hm[zi, ui] else 2):
                    xc = xf + k * lat_dir
                    if not (0 <= xc < X):
                        continue
                    if slope_den == 2:
                        yc_list = [ui - (xc >> 1)] if sign_mode > 0 else [ui - ((X - 1 - xc) // 2)]
                    else:
                        yc_list = [(2 * ui - xc) if sign_mode > 0 else (2 * ui - (X - 1) + xc),
                                   (2 * ui + 1 - xc) if sign_mode > 0 else (2 * ui + 1 - (X - 1) + xc)]
                    for yc in yc_list:
                        if 0 <= yc < Y and safe_z[zi, yc, xc]:
                            if lat_det_pad1[zi, yc, xc]:
                                continue
                            if (arr_oth is not None and arr_oth[zi, yc, xc] > 0) or (arr_pha is not None and arr_pha[zi, yc, xc] > 0):
                                continue
                            if arr_out[zi, yc, xc] == 0:
                                cand_all[zi, yc, xc] = 1
        return cand_all

    # plane == "xz"
    if slope_den == 2:
        u_size = ((2 * (Z - 1) + (X - 1)) // 2) + 2
        ub = (2 * zv + xv) // 2 if sign_mode > 0 else (2 * zv - xv + (X - 1)) // 2
    else:
        u_size = ((Z + X - 1) // 2) + 1
        ub = (zv + xv) // 2 if sign_mode > 0 else (zv - xv + (X - 1)) // 2

    proj = np.zeros((u_size, Y), dtype=bool); proj[ub, yv] = True
    holes, _ = count_2d_enclosed_holes(proj, False, 1, 2500)
    if not np.any(holes):
        return cand_all
    init_v = X if med_min else -1
    fx = np.full((u_size, Y), init_v, dtype=np.int32)
    if med_min: np.minimum.at(fx, (ub, yv), xv)
    else:       np.maximum.at(fx, (ub, yv), xv)
    has_x = (fx < X) if med_min else (fx >= 0)

    lbl_d, n_d = label(holes, return_num=True, connectivity=2)
    for did in range(1, n_d + 1):
        hm = (lbl_d == did); hu, hy = np.where(hm)
        rim = ndimage.binary_dilation(hm, structure=selem_2d, iterations=2) & (~hm) & proj & has_x
        if int(np.sum(rim)) < 4:
            continue
        ru, ry = np.where(rim)
        if int(np.sum(hm)) >= 4 and not (np.any(ru < np.mean(hu)) and np.any(ru > np.mean(hu)) and np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy))):
            continue
        if float(np.std(fx[rim])) > 5.5:
            continue
        _, nni = ndimage.distance_transform_edt(~rim, return_indices=True)
        ix = ndimage.gaussian_filter(fx[nni[0], nni[1]].astype(np.float32), sigma=1.2)
        apron = ndimage.binary_dilation(hm, structure=selem_2d, iterations=2) & (~hm) & proj
        for ui, yi in zip(*np.where(hm | apron)):
            xf = int(round(float(ix[ui, yi])))
            for k in range(3 if hm[ui, yi] else 2):
                xc = xf + k * lat_dir
                if not (0 <= xc < X):
                    continue
                if slope_den == 2:
                    zc_list = [ui - (xc >> 1)] if sign_mode > 0 else [ui - ((X - 1 - xc) // 2)]
                else:
                    zc_list = [(2 * ui - xc) if sign_mode > 0 else (2 * ui - (X - 1) + xc),
                               (2 * ui + 1 - xc) if sign_mode > 0 else (2 * ui + 1 - (X - 1) + xc)]
                for zc in zc_list:
                    if 0 <= zc < Z and safe_z[zc, yi, xc]:
                        if lat_det_pad1[zc, yi, xc]:
                            continue
                        if (arr_oth is not None and arr_oth[zc, yi, xc] > 0) or (arr_pha is not None and arr_pha[zc, yi, xc] > 0):
                            continue
                        if arr_out[zc, yi, xc] == 0:
                            cand_all[zc, yi, xc] = 1
    return cand_all


def _apply_nonfusing_components_fast(arr_out, grafted, aux_mask, cand_mask,
                                     sheet_med_active, lat_det, sheet_flr_active, sup_det,
                                     arr_oth, arr_pha, b1_mode="noninc", max_comp_vox=400):
    """O(1)-sliced component non-fusion & Betti gate via ndimage.find_objects."""
    cm = (cand_mask > 0) & (arr_out == 0)
    if arr_oth is not None and arr_oth.shape == arr_out.shape:
        cm &= (arr_oth == 0)
    if arr_pha is not None and arr_pha.shape == arr_out.shape:
        cm &= (arr_pha == 0)
    if not np.any(cm):
        return 0, 0

    Z, Y, X = arr_out.shape
    s3 = np.ones((3, 3, 3), dtype=bool)
    lbl, nc = label(cm, return_num=True, connectivity=3)
    objs = ndimage.find_objects(lbl)
    n_acc, n_blk = 0, 0
    for cid, slc in enumerate(objs, start=1):
        if slc is None:
            continue
        comp_t = (lbl[slc] == cid)
        nv = int(np.sum(comp_t))
        if nv == 0 or (max_comp_vox is not None and nv > max_comp_vox):
            continue
        pad = 4 if nv <= 25 else 7
        z0, z1 = max(0, slc[0].start - pad), min(Z, slc[0].stop + pad)
        y0, y1 = max(0, slc[1].start - pad), min(Y, slc[1].stop + pad)
        x0, x1 = max(0, slc[2].start - pad), min(X, slc[2].stop + pad)

        c_sub = (lbl[z0:z1, y0:y1, x0:x1] == cid)
        d_sub = ndimage.binary_dilation(c_sub, structure=s3, iterations=1)
        fuses_lat = np.any(d_sub & sheet_med_active[z0:z1, y0:y1, x0:x1]) and np.any(d_sub & lat_det[z0:z1, y0:y1, x0:x1])
        fuses_sup = np.any(d_sub & sheet_flr_active[z0:z1, y0:y1, x0:x1]) and np.any(d_sub & sup_det[z0:z1, y0:y1, x0:x1])
        if fuses_lat or fuses_sup:
            n_blk += 1
            continue

        if b1_mode in ("drop", "noninc"):
            c_pre = (arr_out[z0:z1, y0:y1, x0:x1] > 0)
            c_aft = c_pre | c_sub
            _, b1_pre, b2_pre, _ = compute_betti_3d_exact(c_pre)
            _, b1_aft, b2_aft, _ = compute_betti_3d_exact(c_aft)
            if b1_mode == "drop" and not (b1_aft < b1_pre and b2_aft <= b2_pre):
                continue
            if b1_mode == "noninc" and not (b1_aft <= b1_pre and b2_aft <= b2_pre):
                continue

        arr_out[slc][comp_t] = 1; grafted[slc][comp_t] = 1
        if aux_mask is not None:
            aux_mask[slc][comp_t] = 1
        n_acc += 1
    return n_acc, n_blk


def reinforce_thin_1vox_walls(arr_out, grafted, med_aux, sheet_med_active, med_min, lat_det_pad1, arr_oth, arr_pha):
    """Non-leaky thin-wall reinforcement to 3 voxels (1.5 mm) on the medial side first."""
    Z, Y, X = arr_out.shape
    lat_dir = 1 if med_min else -1

    thk_x   = np.sum(arr_out > 0, axis=2)
    thk_med = np.sum(sheet_med_active, axis=2)
    sil_2d  = ndimage.binary_fill_holes(thk_x >= 1)
    if not np.any(sil_2d):
        return 0

    selem = np.ones((3, 3), dtype=bool)
    interior_2d = ndimage.binary_erosion(sil_2d, structure=selem, iterations=1)
    near_graft  = ndimage.binary_dilation(np.any((grafted > 0) | (med_aux > 0), axis=2), structure=selem, iterations=4)

    enc_1     = (ndimage.binary_fill_holes(thk_x >= 2) & (thk_x == 1)) if np.any(thk_x >= 2) else np.zeros((Z, Y), dtype=bool)
    thin_full = enc_1 | (interior_2d & (thk_x == 1)) | (interior_2d & (thk_x == 2) & near_graft)
    thin_med  = interior_2d & (thk_med >= 1) & (thk_med <= 2) & near_graft
    thin_any  = thin_full | thin_med
    if not np.any(thin_any):
        return 0

    added = 0
    for zi, yi in zip(*np.where(thin_any)):
        use_med = bool(thin_med[zi, yi] and not thin_full[zi, yi])
        xs = np.where(sheet_med_active[zi, yi, :])[0] if use_med else np.where(arr_out[zi, yi, :] > 0)[0]
        if len(xs) == 0 or len(xs) >= 3:
            continue
        x_med = int(xs.min()) if med_min else int(xs.max())
        x_lat = int(xs.max()) if med_min else int(xs.min())
        target_add = 3 - len(xs)
        cur_added = 0
        for x_try, chk_lat in ((x_med - lat_dir, False), (x_med - 2 * lat_dir, False), (x_lat + lat_dir, True)):
            if cur_added >= target_add:
                break
            if not (0 <= x_try < X) or arr_out[zi, yi, x_try] > 0:
                continue
            if (arr_oth is not None and arr_oth[zi, yi, x_try] > 0) or (arr_pha is not None and arr_pha[zi, yi, x_try] > 0):
                continue
            if chk_lat and lat_det_pad1 is not None and lat_det_pad1[zi, yi, x_try]:
                continue
            arr_out[zi, yi, x_try] = 1
            grafted[zi, yi, x_try] = 1
            med_aux[zi, yi, x_try] = 1
            added += 1
            cur_added += 1
    return added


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
        for zi, yi in zip(*np.where(vm | (ndimage.binary_dilation(vm, structure=selem, iterations=2) & (~vm) & vr))):
            xc, xh = int(np.clip(round(float(ixc[zi, yi])), 0, X - 1)), int(np.clip(round(float(ixh[zi, yi])), 1, 3))
            if _write_slab_avoiding_neighbors(arr_out, grafted_mask, vm3, zi, yi, xc - xh, xc + xh + 1, med_is_min, arr_other_cav, arr_pharynx, 4):
                wrote = True
        if wrote:
            vm2 |= vm; n_acc += 1; max_d = max(max_d, d_mm)
    meta.update(n_bites=n_acc, area_mm2=round(float(np.sum(vm2)) * px_area, 2), max_depth_mm=round(max_d, 2))
    return vm3, vm2, meta


def enforce_no_holes_in_patches(arr_out, grafted_mask, med_aux, x_env, med_min, sheet_med_active,
                                lat_det, lat_det_pad1, arr_other_cav, arr_pharynx):
    """Plugs tiny donut pinholes inside grafted patches without ever fusing to lat_det."""
    if not np.any(grafted_mask > 0):
        return 0
    Z, Y, X = arr_out.shape
    selem = np.ones((3, 3), dtype=bool)
    n_plug = 0
    for proj in (np.any(arr_out > 0, axis=2), np.any(sheet_med_active, axis=2)):
        g_yz = np.any(grafted_mask > 0, axis=2)
        h2d, nh = count_2d_enclosed_holes(proj, False, 1, 1200)
        if nh == 0:
            continue
        lh, nc = label(h2d, return_num=True, connectivity=2)
        for cid in range(1, nc + 1):
            hm = (lh == cid)
            bdr = ndimage.binary_dilation(hm, structure=selem, iterations=1) & (~hm) & proj
            if int(np.sum(bdr)) == 0 or float(np.mean(g_yz[bdr])) < 0.20:
                continue
            rx, vr = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
            for zi, yi in zip(*np.where(bdr)):
                xv = np.where(sheet_med_active[zi, yi, :])[0]
                if len(xv):
                    rx[zi, yi], vr[zi, yi] = float(xv.min() if med_min else xv.max()), True
            if int(np.sum(vr)) < 3:
                continue
            _, nn_r = ndimage.distance_transform_edt(~vr, return_indices=True)
            ix_face = ndimage.gaussian_filter(rx[nn_r[0], nn_r[1]], sigma=1.0)
            cand_pat = np.zeros_like(arr_out, dtype=np.uint8)
            for zi, yi in zip(*np.where(hm | bdr)):
                _stage_flush_medial_slab(cand_pat, arr_out, zi, yi, ix_face[zi, yi], 2, med_min, arr_other_cav, arr_pharynx, lat_det_pad1, None, 2)
            if np.any(cand_pat > 0):
                no_fuse, dB1, _ = _eval_cand_patch_topology(arr_out, cand_pat, lat_det, pad=6)
                if no_fuse and dB1 <= 0:
                    arr_out[cand_pat > 0] = 1; grafted_mask[cand_pat > 0] = 1; med_aux[cand_pat > 0] = 1
                    n_plug += 1
    return n_plug


def repair_perforations_and_bites(arr_raw, arr_pharynx, arr_other_cav, spacing, subject_id, domain, seal_cfg=None):
    if seal_cfg is None:
        seal_cfg = SEAL_CFG
    arr_out = np.copy(arr_raw)
    grafted = np.zeros_like(arr_raw, dtype=np.uint8)
    med_aux = np.zeros_like(arr_raw, dtype=np.uint8)
    flr_aux = np.zeros_like(arr_raw, dtype=np.uint8)
    cho_m, roof_m3, valv_m3, bub_m3 = [np.zeros_like(arr_raw, dtype=np.uint8) for _ in range(4)]
    roof_m2, valv_m2 = np.zeros(arr_raw.shape[:2], dtype=bool), np.zeros(arr_raw.shape[:2], dtype=bool)
    n_yz = n_xy = n_diag = n_don = 0
    cho_app, cut_info = False, None
    r_meta = {"n_bites": 0, "area_mm2": 0.0, "max_depth_mm": 0.0, "max_mouth_mm": 0.0, "sup_cut_vox": SHEET_PEEL_MAX_VOX}
    v_meta = {"n_bites": 0, "area_mm2": 0.0, "max_depth_mm": 0.0}
    verbose = subject_id in VERBOSE_AUDIT_SUBJECTS
    if np.max(arr_raw) == 0:
        return (arr_out, grafted, cho_m, roof_m3, valv_m3, bub_m3, roof_m2, valv_m2, 0, 0, 0, 0, False, r_meta, v_meta, None)

    ov_i = int(seal_cfg["overlap_iters"])
    m_br = int(seal_cfg["max_bridge_vox"])

    if domain in ("left", "right"):
        # Pass 0: Flat Choanal Backstop
        if ENABLE_FLAT_CHOANA_SEAL:
            cho_m, cho_app = repair_flat_choana_backstop(arr_out, arr_raw, arr_pharynx, arr_other_cav, subject_id, domain, 3, verbose)
            grafted = np.maximum(grafted, cho_m)

        # Recessed-ray-immune first-layer sheets & detached turbinate barriers
        sheet_med, lat_det, x_env, med_min = extract_medial_sheet_and_detached(arr_out, domain, w_sheet=SHEET_PEEL_MAX_VOX)
        sheet_flr, sup_det, z_env          = extract_floor_sheet_and_detached(arr_out, w_floor=SHEET_PEEL_MAX_VOX)
        s3 = np.ones((3, 3, 3), dtype=bool)
        lat_det_pad1 = ndimage.binary_dilation(lat_det, structure=s3, iterations=1) & (arr_raw == 0)
        sup_det_pad1 = ndimage.binary_dilation(sup_det, structure=s3, iterations=1) & (arr_raw == 0)

        # Pass 4A FIRST: Flush medial-face dorsal fjord & roof cap (converts open dorsal fjords into closed contours)
        if ENABLE_ROOF_BITE_REPAIR:
            roof_m3, roof_m2, r_meta = repair_superior_roof_bites(
                arr_out, grafted, med_aux, x_env, med_min, sheet_med, lat_det, lat_det_pad1,
                arr_other_cav, arr_pharynx, spacing, ov_i=ov_i, m_br=m_br
            )
        sheet_med_active = sheet_med | (med_aux > 0)

        # Pass 1B FIRST (Isolated Medial Sheet -> flat septal plates + narrow-gap sieve rescue, zero thimble!)
        n_yz += repair_yz_septal_flush(
            arr_out, grafted, med_aux, arr_raw, sheet_med_active, lat_det, lat_det_pad1, x_env, med_min,
            arr_other_cav, arr_pharynx, is_sheet_pass=True, ov_i=ov_i, m_br=m_br, bridge_dorsal_cracks=False
        )
        sheet_med_active = sheet_med | (med_aux > 0)

        # Pass 1A SECOND (Full Volume + dorsal cracks -> seals remaining dorsal fjord windows)
        n_yz += repair_yz_septal_flush(
            arr_out, grafted, med_aux, arr_raw, sheet_med_active, lat_det, lat_det_pad1, x_env, med_min,
            arr_other_cav, arr_pharynx, is_sheet_pass=False, ov_i=ov_i, m_br=m_br, bridge_dorsal_cracks=True
        )
        sheet_med_active = sheet_med | (med_aux > 0)

        # Pass 2: Sheet-First Underside Inferior-Meatus / Floor Perforations (P020/P058 undersides, P064 clean)
        n_xy += repair_xy_floor_flush(
            arr_out, grafted, flr_aux, arr_raw, sheet_flr, sup_det, sup_det_pad1,
            arr_other_cav, arr_pharynx, ov_i=ov_i
        )
        sheet_flr_active = sheet_flr | (flr_aux > 0)

        # Pass 3A: Sheet-Only Oblique Flashlights (±26.6° & ±45° in XY & XZ) gated by active-sheet non-fusion + Δβ₁ < 0
        for plane in ("xy", "xz"):
            for slope_den in (2, 1):
                for sgn in (+1, -1):
                    cand_ob = _oblique_sheet_candidates(
                        sheet_med_active, arr_out, med_min, lat_det_pad1, arr_other_cav, arr_pharynx,
                        plane=plane, slope_den=slope_den, sign_mode=sgn
                    )
                    if np.any(cand_ob > 0):
                        na, _ = _apply_nonfusing_components_fast(
                            arr_out, grafted, med_aux, cand_ob, sheet_med_active, lat_det,
                            sheet_flr_active, sup_det, arr_other_cav, arr_pharynx, b1_mode="drop", max_comp_vox=500
                        )
                        n_diag += na
                        if na > 0:
                            sheet_med_active = sheet_med | (med_aux > 0)

        # Pass 3B: Non-fusing 3D Betti-1 Pinhole Sealer (r=2) checked against active sheets
        closed_p = ndimage.binary_closing(arr_out > 0, structure=make_spherical_selem(PINHOLE_3D_RADIUS)) & (arr_out == 0)
        na3, _ = _apply_nonfusing_components_fast(
            arr_out, grafted, med_aux, closed_p, sheet_med_active, lat_det,
            sheet_flr_active, sup_det, arr_other_cav, arr_pharynx, b1_mode="drop", max_comp_vox=300
        )
        n_yz += na3
        sheet_med_active = sheet_med | (med_aux > 0)

        # Pass 4B: Anterior Valve / Vestibule Bites
        if ENABLE_VALVE_BITE_REPAIR:
            valv_m3, valv_m2, v_meta = repair_anterior_valve_bites(
                arr_out, grafted, arr_pharynx, arr_other_cav, med_min, spacing, subject_id, domain, verbose
            )

        # Pass 4C: Non-Leaky Thin-Wall Reinforcement (before Pass 5A so seam weld smooths transitions)
        reinforce_thin_1vox_walls(arr_out, grafted, med_aux, sheet_med_active, med_min, lat_det_pad1, arr_other_cav, arr_pharynx)
        sheet_med_active = sheet_med | (med_aux > 0)

        # Pass 5A: Component-Gated Seam Weld (r=2 within 1-vox collar, active-sheet non-fusion + Δβ₁ <= 0)
        if np.any(grafted > 0):
            szz = ndimage.binary_dilation(grafted > 0, iterations=int(seal_cfg["seam_zone_dilate"]))
            seam_c = (ndimage.binary_closing(arr_out > 0, structure=make_spherical_selem(int(seal_cfg["seam_close_radius"]))) > 0) & (arr_out == 0) & szz
            _apply_nonfusing_components_fast(
                arr_out, grafted, med_aux, seam_c, sheet_med_active, lat_det,
                sheet_flr_active, sup_det, arr_other_cav, arr_pharynx, b1_mode="noninc", max_comp_vox=400
            )
            sheet_med_active = sheet_med | (med_aux > 0)

        # Inter-domain guardrails + Anti-Donut Plug
        for blk in (arr_pharynx, arr_other_cav):
            if blk is not None and blk.shape == arr_raw.shape:
                ov = (blk > 0) & (arr_raw == 0)
                arr_out[ov] = 0; grafted[ov] = 0; med_aux[ov] = 0; flr_aux[ov] = 0
                cho_m[ov] = 0; roof_m3[ov] = 0; valv_m3[ov] = 0

        n_don = enforce_no_holes_in_patches(
            arr_out, grafted, med_aux, x_env, med_min, sheet_med_active,
            lat_det, lat_det_pad1, arr_other_cav, arr_pharynx
        )
        sheet_med_active = sheet_med | (med_aux > 0)

        # Pass 6: Strictly Internal 3D Air Bubbles (b2 -> 0, zero exterior ribs)
        if ENABLE_INTERNAL_BUBBLE_FILL:
            bub = ndimage.binary_fill_holes(arr_out > 0) & (arr_out == 0)
            if arr_pharynx is not None and arr_pharynx.shape == arr_raw.shape:
                bub &= (arr_pharynx == 0)
            if arr_other_cav is not None and arr_other_cav.shape == arr_raw.shape:
                bub &= (arr_other_cav == 0)
            arr_out[bub] = 1; bub_m3[bub] = 1

        cut_info = {
            "d_cut": SHEET_PEEL_MAX_VOX,
            "medial_is_min_x": med_min,
            "X_septum_map": x_env,
            "medial_corridor_3d": sheet_med_active,
            "hinge_corridor_3d": sheet_med_active | sheet_flr_active,
        }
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
    print(" STAGE 2: V7 SHEET-FIRST REPAIR & NASAL-CYCLE FEATURE EXTRACTION          ")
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
# %%
# +
# =========================================================================
# 4A. STAGE 3 COMPUTE: POST-REPAIR CONSENSUS & PHASE-0 TEMPLATE GENERATION
#     (Thin-wall-safe bounded indicator mesher + Taubin smoothing + Phase-0)
# =========================================================================

def sdf_or_binary_mesh_convert(nrrd_path, out_vtk_path, remesh_pct=0.16, adaptivity=0.0,
                               remesh_adapt=None, use_sdf=True, sdf_sigma=0.60,
                               iso_level=0.50, taubin_iters=15, pad_vox=2, **kwargs):
    """
    Thin-wall-safe, zero-shrink surface reconstruction (replaces unbounded SDF Gaussian blur):
      1. Smooths the bounded [0, 1] binary indicator (sigma=0.45–0.60 vox when use_sdf=True)
         and extracts level=0.50 via step_size=1 Marching Cubes:
           - Even 1-vox (0.5 mm) sheets stay solid (>0.59 at sigma=0.60, >0.73 at sigma=0.45).
           - 1-vox turbinate bone gaps stay open (<0.41 at sigma=0.60, <0.27 at sigma=0.45).
           - Flat walls have 0.00 mm shift (exact symmetry around level=0.50).
      2. Keeps largest watertight component, triangulates/cleans, and applies volume-preserving
         Taubin smoothing (n_iter=15, pass_band=0.1) to remove stair-stepping without shrinking.
      3. Applies ShapeWorks hole-filling and isotropic CVT remeshing (remesh_pct, adaptivity).
    """
    img = sitk.ReadImage(nrrd_path)
    arr = (sitk.GetArrayFromImage(img) > 0).astype(np.float32)
    if not np.any(arr > 0):
        raise ValueError(f"Empty mask in {nrrd_path}")

    adapt_use = float(remesh_adapt if remesh_adapt is not None else adaptivity)
    sigma_use = float(sdf_sigma) if use_sdf else 0.0

    pad = max(2, int(pad_vox))
    arr_pad = np.pad(arr, pad_width=pad, mode="constant", constant_values=0.0)
    vol_smooth = (
        ndimage.gaussian_filter(arr_pad, sigma=sigma_use, mode="constant", cval=0.0)
        if sigma_use > 0.0 else arr_pad
    )

    verts_zyx, faces, _, _ = measure.marching_cubes(vol_smooth, level=float(iso_level), step_size=1)

    # Map padded (z, y, x) index coordinates back to physical world (x, y, z) mm
    ijk = np.column_stack((verts_zyx[:, 2], verts_zyx[:, 1], verts_zyx[:, 0])).astype(np.float64) - float(pad)
    org = np.array(img.GetOrigin(), dtype=np.float64)
    spc = np.array(img.GetSpacing(), dtype=np.float64)
    dr  = np.array(img.GetDirection(), dtype=np.float64).reshape(3, 3)
    verts_phys = org + (ijk * spc) @ dr.T

    # Swapping (z, y, x) -> (x, y, z) reverses winding (det = -1); flip back for outward normals
    if np.linalg.det(dr) > 0.0:
        faces = faces[:, [0, 2, 1]]

    pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces.astype(np.int64)])
    pv_mesh = pv.PolyData(verts_phys, pv_faces)
    try:
        pv_mesh = pv_mesh.extract_largest()
    except AttributeError:
        pv_mesh = pv_mesh.connectivity("largest")
    pv_mesh = pv_mesh.triangulate().clean()

    if int(taubin_iters) > 0:
        try:
            pv_mesh = pv_mesh.smooth_taubin(n_iter=int(taubin_iters), pass_band=0.1, normalize_coordinates=True)
        except AttributeError:
            pv_mesh = pv_mesh.smooth(n_iter=int(taubin_iters), relaxation_factor=0.05)

    pv_mesh.compute_normals(consistent_normals=True, auto_orient_normals=True, inplace=True)
    pv_mesh.save(out_vtk_path, binary=False)

    sw_mesh = sw.Mesh(out_vtk_path)
    sw_mesh.fillHoles()
    if remesh_pct is not None and float(remesh_pct) < 0.999:
        sw_mesh.remeshPercent(percentage=float(remesh_pct), adaptivity=adapt_use)
    sw_mesh.write(out_vtk_path)
    return sw_mesh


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
        sdf_or_binary_mesh_convert(
            out_nrrd, out_vtk,
            use_sdf=USE_SDF_MESH_FOR_PHASE0,
            sdf_sigma=TARGET_SDF_SMOOTH_SIGMA_VOX,
            remesh_pct=TARGET_REMESH_PCT,
            adaptivity=TARGET_REMESH_ADAPTIVITY,
        )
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
# %%
# 5-SECOND VERIFICATION: ACTUAL STAGE-4 VTK MESH FOR P052 RIGHT (ZERO OVERWRITES)
im_raw = sitk.ReadImage(os.path.join(INPUT_DIR, "P052_right.nrrd"))
raw_a  = (sitk.GetArrayFromImage(im_raw) > 0).astype(np.uint8)
pha_a  = (sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(INPUT_DIR, "P052_pharynx.nrrd"))) > 0).astype(np.uint8)
oth_a  = (sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(INPUT_DIR, "P052_left.nrrd"))) > 0).astype(np.uint8)

rep_new = repair_perforations_and_bites(raw_a, pha_a, oth_a, im_raw.GetSpacing(), "P052", "right", SEAL_CFG)[0]
tmp_nrrd = os.path.join(MASTER_AUDIT_DIR, "P052_right_repaired_test.nrrd")
tmp_vtk  = os.path.join(MASTER_AUDIT_DIR, "P052_right_target_test.vtk")
ri = sitk.GetImageFromArray(rep_new); ri.CopyInformation(im_raw); sitk.WriteImage(ri, tmp_nrrd)

sdf_or_binary_mesh_convert(tmp_nrrd, tmp_vtk, remesh_pct=TARGET_REMESH_PCT, adaptivity=TARGET_REMESH_ADAPTIVITY)

m = pv.read(tmp_vtk).triangulate()
be = m.extract_feature_edges(boundary_edges=True, non_manifold_edges=False, feature_edges=False, manifold_edges=False)
n_edges = m.extract_all_edges().n_cells
chi = m.n_points - n_edges + m.n_cells
genus = int(round((2 - chi) / 2)) if be.n_cells == 0 else -1
print(f"TEST STAGE-4 VTK (P052 Right) | Pts={m.n_points} | Faces={m.n_cells} | BoundaryEdges={be.n_cells} | Euler={chi} | Genus={genus}")

pts = m.points
tri = m.faces.reshape(-1, 4)[:, 1:4]
fig = go.Figure(go.Mesh3d(
    x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], i=tri[:, 0], j=tri[:, 1], k=tri[:, 2],
    color="#E6B800", opacity=1.0, flatshading=False,
    lighting=dict(ambient=0.55, diffuse=0.65, specular=0.20, roughness=0.55, fresnel=0.08)
))
fig.update_layout(
    title=f"Actual Stage-4 Target VTK Test: P052 Right (Genus={genus}, BoundaryEdges={be.n_cells})",
    height=560, margin=dict(l=10, r=10, t=45, b=10),
    scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.55, y=-0.15, z=0.08)))
)
out_html = os.path.join(MASTER_AUDIT_DIR, "P052_stage4_vtk_test.html")
fig.write_html(out_html, include_plotlyjs="cdn")
print(f"  -> Saved Stage-4 VTK Preview: {out_html}")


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
# %%
# =========================================================================
# READ-ONLY DIAGNOSTIC AUDIT: TRUE PERFORATIONS vs. CLIPPED CONCAVITIES
# (Modifies ZERO files on disk; evaluates every candidate patch across N=73)
# =========================================================================
import os
import time
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from skimage.measure import label
import plotly.graph_objects as go
from plotly.subplots import make_subplots

AUDIT_PAD_VOX = 14
SELEM_2D = np.ones((3, 3), dtype=bool)
SELEM_3D_WELD = np.ones((3, 3, 3), dtype=bool)


def _eval_patch_topology_delta(base_arr, patch_mask, arr_other, arr_pha, pad=AUDIT_PAD_VOX):
    """
    Fast local 3D Betti audit on a padded crop around one candidate patch:
      - Tests both raw patch and 1-voxel seam-welded patch (prevents rejecting
        true perforations whose rim has a 1-voxel diagonal leak before Pass 5).
      - Measures exact new internal void volume (Trapped_Bubble_vox) that Pass 6 would fill.
    """
    zs, ys, xs = np.where(patch_mask > 0)
    if len(zs) == 0:
        return 0, 0, 0, 0
    Z, Y, X = base_arr.shape
    z0, z1 = max(0, int(zs.min()) - pad), min(Z, int(zs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(Y, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(X, int(xs.max()) + pad + 1)

    c_pre = (base_arr[z0:z1, y0:y1, x0:x1] > 0)
    c_pat = (patch_mask[z0:z1, y0:y1, x0:x1] > 0)
    c_aft = c_pre | c_pat

    # 1-voxel seam-only weld strictly on patch border (matches Pass 5 without bloating intact walls)
    seam_z = ndimage.binary_dilation(c_pat, iterations=1)
    c_wld = c_aft | (ndimage.binary_closing(c_aft, structure=SELEM_3D_WELD) & (~c_aft) & seam_z)
    if arr_other is not None:
        c_wld &= ~(arr_other[z0:z1, y0:y1, x0:x1] > 0)
    if arr_pha is not None:
        c_wld &= ~(arr_pha[z0:z1, y0:y1, x0:x1] > 0)
    c_wld |= c_pre

    _, b1_pre, b2_pre, _ = compute_betti_3d_exact(c_pre)
    _, b1_raw, b2_raw, _ = compute_betti_3d_exact(c_aft)
    _, b1_wld, b2_wld, _ = compute_betti_3d_exact(c_wld)

    # New internal bubble voxels trapped by adding this patch (would be filled solid by Pass 6)
    bub_pre = ndimage.binary_fill_holes(c_pre) & (~c_pre)
    bub_wld = ndimage.binary_fill_holes(c_wld) & (~c_wld)
    new_bub_vox = int(np.sum(bub_wld & (~bub_pre)))

    dB1 = min(b1_raw - b1_pre, b1_wld - b1_pre)
    dB2 = max(b2_raw - b2_pre, b2_wld - b2_pre)
    return int(dB1), int(dB2), int(np.sum(c_pat)), new_bub_vox


def _classify_patch(dB1, dB2, new_bub_vox):
    if dB1 < 0 and dB2 <= 0 and new_bub_vox == 0:
        return "TRUE_PERF"
    if dB1 < 0 and (dB2 > 0 or new_bub_vox > 0):
        return "MIXED_PERF_PLUS_POCKET"
    if dB1 >= 0 and (dB2 > 0 or new_bub_vox > 0):
        return "FALSE_CONCAVITY_POCKET"
    return "FALSE_NON_TOPO_THICKEN"


def audit_stage2_candidates_readonly(subjs):
    t0 = time.time()
    ov_i = int(SEAL_CFG["overlap_iters"])
    cw_px = float(SEAL_CFG["collar_width_px"])
    wld_r = float(SEAL_CFG["weld_lat_reach_vox"])
    m_br = int(SEAL_CFG["max_bridge_vox"])
    h_thk = int(SEAL_CFG["patch_half_thick"])

    rows = []
    cav_vis_cache = {}  # (sid, dom) -> dict for 3D visual audit

    for sid in subjs:
        pha_p = os.path.join(INPUT_DIR, f"{sid}_pharynx.nrrd")
        arr_pha = (sitk.GetArrayFromImage(sitk.ReadImage(pha_p)) > 0).astype(np.uint8) if os.path.exists(pha_p) else None

        for dom in ("right", "left"):
            orig_p = os.path.join(INPUT_DIR, f"{sid}_{dom}.nrrd")
            oth_p = os.path.join(INPUT_DIR, f"{sid}_{'left' if dom == 'right' else 'right'}.nrrd")
            if not os.path.exists(orig_p):
                continue
            im = sitk.ReadImage(orig_p)
            sp = im.GetSpacing()
            vox_mm3 = float(sp[0] * sp[1] * sp[2])
            arr_raw = (sitk.GetArrayFromImage(im) > 0).astype(np.uint8)
            arr_oth = (sitk.GetArrayFromImage(sitk.ReadImage(oth_p)) > 0).astype(np.uint8) if os.path.exists(oth_p) else None
            if arr_pha is not None and arr_pha.shape != arr_raw.shape:
                arr_pha_use = None
            else:
                arr_pha_use = arr_pha
            if arr_oth is not None and arr_oth.shape != arr_raw.shape:
                arr_oth = None
            if np.max(arr_raw) == 0:
                continue

            # Start from exact Stage 2 state after Pass 0 (Choanal Backstop)
            arr_cur = np.copy(arr_raw)
            if ENABLE_FLAT_CHOANA_SEAL:
                repair_flat_choana_backstop(arr_cur, arr_raw, arr_pha_use, arr_oth, sid, dom, 3, False)

            X_sep, med_min = fit_septal_reference_surface(arr_cur, dom)
            d_cut = detect_septal_offset_cut_depth(arr_cur, X_sep, med_min, 3, 8)
            Z, Y, X = arr_cur.shape
            xg = np.arange(X, dtype=np.float32)[None, None, :]
            d_grid = (xg - X_sep[:, :, None]) if med_min else (X_sep[:, :, None] - xg)
            med_corr = (d_grid >= -3.0) & (d_grid <= float(d_cut))
            sep_band = (d_grid >= -2.5) & (d_grid <= 3.0)
            wld_band = (d_grid >= -3.5) & (d_grid <= wld_r)
            zo = np.where(arr_cur > 0)[0]
            z0_o, z1_o = int(np.min(zo)), int(np.max(zo))
            zf_end = max(z0_o + 4, z0_o + int((z1_o - z0_o) * 0.14))
            fl_band = np.zeros_like(arr_cur, dtype=bool); fl_band[z0_o:zf_end, :, :] = True
            h_corr = med_corr | fl_band

            # Just behind the cut plane: d in (d_cut, d_cut + 3.0] (detects continuous wall bow)
            just_behind_2d = np.any((arr_cur > 0) & (d_grid > float(d_cut)) & (d_grid <= float(d_cut) + 3.0), axis=2)

            true_union = np.zeros_like(arr_cur, dtype=np.uint8)
            false_union = np.zeros_like(arr_cur, dtype=np.uint8)
            false_vol_total = 0.0

            # --- PASS 1A (Full YZ) & PASS 1B (Medial-Peel-Only YZ) ---
            pf_yz = np.any(arr_cur > 0, axis=2); hf_yz, _ = count_2d_enclosed_holes(pf_yz, True, 4, 15000)
            pm_yz = np.any((arr_cur > 0) & med_corr, axis=2); hm_yz, _ = count_2d_enclosed_holes(pm_yz, True, 4, 12000)
            asb, awb = (arr_cur > 0) & sep_band, (arr_cur > 0) & wld_band

            for pass_lbl, hmap, refp in (("1A_FullYZ", hf_yz, pf_yz), ("1B_MedPeelYZ", hm_yz & (~hf_yz), pm_yz)):
                if not np.any(hmap):
                    continue
                lh, nh = label(hmap, return_num=True, connectivity=2)
                for hid in range(1, nh + 1):
                    hm = (lh == hid); hz, hy = np.where(hm)
                    rim = ndimage.binary_dilation(hm, structure=SELEM_2D, iterations=2) & (~hm) & refp
                    if int(np.sum(rim)) < 6:
                        continue
                    rz, ry = np.where(rim)
                    if not (np.any(rz < np.mean(hz)) and np.any(rz > np.mean(hz)) and np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy))):
                        continue
                    rdc, vc = np.zeros_like(refp, dtype=np.float32), np.zeros_like(refp, dtype=bool)
                    rdw, vw, nrx = np.zeros_like(refp, dtype=np.float32), np.zeros_like(refp, dtype=bool), np.full(refp.shape, np.nan, dtype=np.float32)
                    for zi, yi in zip(rz, ry):
                        xs_v = np.where(asb[zi, yi, :])[0]
                        if len(xs_v):
                            xe = xs_v[0] if med_min else xs_v[-1]
                            xm = float(np.median(xs_v[xs_v <= xe + 2] if med_min else xs_v[xs_v >= xe - 2]))
                            rdc[zi, yi], vc[zi, yi] = ((xm - float(X_sep[zi, yi])) if med_min else (float(X_sep[zi, yi]) - xm)), True
                        xw_v = np.where(awb[zi, yi, :])[0]
                        if len(xw_v):
                            xe = xw_v[0] if med_min else xw_v[-1]
                            xm = float(np.median(xw_v[xw_v <= xe + 2] if med_min else xw_v[xw_v >= xe - 2]))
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
                    ov_r = ndimage.binary_dilation(hm, structure=SELEM_2D, iterations=ov_i) & (~hm) & vw

                    cand_arr = np.copy(arr_cur)
                    cand_pat = np.zeros_like(arr_cur, dtype=np.uint8)
                    for zi, yi in zip(*np.where(hm | ov_r)):
                        xc = int(np.clip(round(float(ix[zi, yi])), 0, X - 1))
                        x0, x1 = max(0, xc - h_thk), min(X, xc + h_thk + 1)
                        if ov_r[zi, yi] and not np.isnan(nrx[zi, yi]) and abs(int(round(float(nrx[zi, yi]))) - xc) <= m_br:
                            xn = int(round(float(nrx[zi, yi])))
                            x0, x1 = max(0, min(x0, xn)), min(X, max(x1, xn + 1))
                        _write_slab_avoiding_neighbors(cand_arr, cand_pat, None, zi, yi, x0, x1, med_min, arr_oth, arr_pha_use, 4)

                    if np.max(cand_pat) == 0:
                        continue
                    dB1, dB2, n_vox, new_bub = _eval_patch_topology_delta(arr_cur, cand_pat, arr_oth, arr_pha_use)
                    verd = _classify_patch(dB1, dB2, new_bub)
                    lat_adj = float(np.mean(just_behind_2d[hm])) if pass_lbl == "1B_MedPeelYZ" else 0.0
                    p_mm3, b_mm3 = n_vox * vox_mm3, new_bub * vox_mm3
                    rows.append({
                        "Subject": sid, "Domain": dom, "Pass": pass_lbl, "d_cut": int(d_cut),
                        "Hole_2D_px": int(np.sum(hm)), "Patch_mm3": round(p_mm3, 1),
                        "Trapped_Bub_mm3": round(b_mm3, 1), "Total_Impact_mm3": round(p_mm3 + b_mm3, 1),
                        "dB1": dB1, "dB2": dB2, "Lat_Adj_Frac": round(lat_adj, 2), "Verdict": verd
                    })
                    if dB1 < 0:
                        true_union |= cand_pat
                    else:
                        false_union |= cand_pat
                        false_vol_total += (p_mm3 + b_mm3)
                    arr_cur = np.maximum(arr_cur, cand_pat)

            # --- PASS 3 (+/-45° Oblique Hinge Shear on h_corr = med_corr | fl_band) ---
            for sign_mode in (+1, -1):
                pass_lbl = f"3_Diag45({'+' if sign_mode > 0 else '-'})"
                u_size = ((Z + X - 1) // 2) + 1
                zv, yv, xv = np.where((arr_cur > 0) & h_corr)
                if len(zv) == 0:
                    continue
                ub = (zv + xv) // 2 if sign_mode > 0 else (zv - xv + (X - 1)) // 2
                proj = np.zeros((u_size, Y), dtype=bool); proj[ub, yv] = True
                holes_d, _ = count_2d_enclosed_holes(proj, True, 3, 4000)
                if not np.any(holes_d):
                    continue
                sx_a, cx_a = np.zeros((u_size, Y), dtype=np.float64), np.zeros((u_size, Y), dtype=np.int32)
                np.add.at(sx_a, (ub, yv), xv.astype(np.float64)); np.add.at(cx_a, (ub, yv), 1)
                mx = np.divide(sx_a, np.maximum(cx_a, 1))
                safe_z = ndimage.binary_dilation(h_corr, iterations=1)
                lbl_d, n_d = label(holes_d, return_num=True, connectivity=2)
                for did in range(1, n_d + 1):
                    hm = (lbl_d == did); hu, hy = np.where(hm)
                    rim = ndimage.binary_dilation(hm, structure=SELEM_2D, iterations=2) & (~hm) & proj
                    if int(np.sum(rim)) < 5:
                        continue
                    ru, ry = np.where(rim)
                    if not (np.any(ru < np.mean(hu)) and np.any(ru > np.mean(hu)) and np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy))):
                        continue
                    vr = rim & (cx_a > 0)
                    if int(np.sum(vr)) < 4 or float(np.std(mx[vr])) > 5.5:
                        continue
                    _, nni = ndimage.distance_transform_edt(~vr, return_indices=True)
                    ix = ndimage.gaussian_filter(mx[nni[0], nni[1]], sigma=1.2)
                    cand_pat = np.zeros_like(arr_cur, dtype=np.uint8)
                    for ui, yi in zip(*np.where(ndimage.binary_dilation(hm, structure=SELEM_2D, iterations=ov_i) & (hm | rim))):
                        xc = int(round(float(ix[ui, yi])))
                        for ue in (2 * ui, 2 * ui + 1):
                            for dx in (-1, 0, 1):
                                x_c = xc + dx
                                z_c = (ue - x_c) if sign_mode > 0 else (ue - (X - 1) + x_c)
                                if 0 <= z_c < Z and 0 <= x_c < X and safe_z[z_c, yi, x_c]:
                                    if (arr_oth is not None and arr_oth[z_c, yi, x_c] > 0) or (arr_pha_use is not None and arr_pha_use[z_c, yi, x_c] > 0):
                                        continue
                                    if arr_cur[z_c, yi, x_c] == 0:
                                        cand_pat[z_c, yi, x_c] = 1
                    if np.max(cand_pat) == 0:
                        continue
                    dB1, dB2, n_vox, new_bub = _eval_patch_topology_delta(arr_cur, cand_pat, arr_oth, arr_pha_use)
                    verd = _classify_patch(dB1, dB2, new_bub)
                    p_mm3, b_mm3 = n_vox * vox_mm3, new_bub * vox_mm3
                    rows.append({
                        "Subject": sid, "Domain": dom, "Pass": pass_lbl, "d_cut": int(d_cut),
                        "Hole_2D_px": int(np.sum(hm)), "Patch_mm3": round(p_mm3, 1),
                        "Trapped_Bub_mm3": round(b_mm3, 1), "Total_Impact_mm3": round(p_mm3 + b_mm3, 1),
                        "dB1": dB1, "dB2": dB2, "Lat_Adj_Frac": np.nan, "Verdict": verd
                    })
                    if dB1 < 0:
                        true_union |= cand_pat
                    else:
                        false_union |= cand_pat
                        false_vol_total += (p_mm3 + b_mm3)
                    arr_cur = np.maximum(arr_cur, cand_pat)

            if false_vol_total > 0 or sid == "P035":
                # Also isolate the exact Pass-6 trapped pockets caused by false_union
                with_false = (arr_raw > 0) | (true_union > 0) | (false_union > 0)
                with_true  = (arr_raw > 0) | (true_union > 0)
                bub_f = (ndimage.binary_fill_holes(with_false) & (~with_false)) & (~(ndimage.binary_fill_holes(with_true) & (~with_true)))
                cav_vis_cache[(sid, dom)] = {
                    "false_vol": false_vol_total, "img": im,
                    "raw": arr_raw, "true_p": true_union,
                    "false_p": false_union, "false_bub": bub_f.astype(np.uint8)
                }

    df_aud = pd.DataFrame(rows)
    print(f"\n=== READ-ONLY CONCAVITY & TOPOLOGY AUDIT COMPLETE ({time.time() - t0:.1f}s | N={len(subjs)} subjects) ===")
    if df_aud.empty:
        print("No candidate patches found.")
        return df_aud

    print("\n--- 1. COHORT SUMMARY BY PASS & TOPOLOGICAL VERDICT ---")
    grp = df_aud.groupby(["Pass", "Verdict"]).agg(
        N_Patches=("Patch_mm3", "count"),
        N_Cavities=("Subject", lambda s: len(set(zip(s, df_aud.loc[s.index, "Domain"])))),
        Sum_Patch_mm3=("Patch_mm3", "sum"),
        Sum_TrappedBub_mm3=("Trapped_Bub_mm3", "sum"),
        Sum_TotalImpact_mm3=("Total_Impact_mm3", "sum"),
        Med_LatAdj=("Lat_Adj_Frac", "median"),
    ).reset_index()
    print(grp.to_string(index=False))

    false_df = df_aud[df_aud["dB1"] >= 0].sort_values("Total_Impact_mm3", ascending=False)
    n_aff_cavs = len(false_df[["Subject", "Domain"]].drop_duplicates())
    print(f"\n--- 2. FALSE CONCAVITY IMPACT (dB1 >= 0) ---")
    print(f"  Affected cavities : {n_aff_cavs} / {len(subjs) * 2}")
    print(f"  Total false slab  : {false_df['Patch_mm3'].sum():.1f} mm³")
    print(f"  Total trapped bub : {false_df['Trapped_Bub_mm3'].sum():.1f} mm³ (amplified by Pass 6!)")
    print(f"  Combined false vol: {false_df['Total_Impact_mm3'].sum():.1f} mm³")

    print("\n--- 3. TOP 20 LARGEST SUSPECT CONCAVITY PATCHES (dB1 >= 0) ---")
    print(false_df.head(20).to_string(index=False))

    print("\n--- 4. MIXED PATCHES (dB1 < 0 AND Trapped_Bub > 0 — CHECK CAREFULLY) ---")
    mix_df = df_aud[df_aud["Verdict"] == "MIXED_PERF_PLUS_POCKET"].sort_values("Trapped_Bub_mm3", ascending=False)
    print(f"  Count: {len(mix_df)} patches")
    if not mix_df.empty:
        print(mix_df.head(12).to_string(index=False))

    # --- 5. INTERACTIVE 3D HTML AUDIT FOR P035 + TOP 5 LARGEST FALSE-CONCAVITY CAVITIES ---
    ranked_keys = sorted(cav_vis_cache.keys(), key=lambda k: cav_vis_cache[k]["false_vol"], reverse=True)
    show_keys = []
    if ("P035", "right") in cav_vis_cache:
        show_keys.append(("P035", "right"))
    for k in ranked_keys:
        if k not in show_keys and cav_vis_cache[k]["false_vol"] > 0:
            show_keys.append(k)
        if len(show_keys) >= 6:
            break

    if show_keys:
        cols = min(3, len(show_keys))
        rows_n = int(np.ceil(len(show_keys) / cols))
        fig = make_subplots(
            rows=rows_n, cols=cols,
            specs=[[{"type": "scene"} for _ in range(cols)] for _ in range(rows_n)],
            subplot_titles=[f"{s} {d.upper()} | False={cav_vis_cache[(s, d)]['false_vol']:.1f} mm³" for s, d in show_keys],
            horizontal_spacing=0.02, vertical_spacing=0.06
        )
        for idx_k, (s, d) in enumerate(show_keys):
            r_i, c_i = (idx_k // cols) + 1, (idx_k % cols) + 1
            vc = cav_vis_cache[(s, d)]
            sh_leg = (idx_k == 0)
            _add_binary_mesh_trace(fig, vc["raw"],       vc["img"], "#cbd5e1", 0.30, "Raw CT Airway",             row=r_i, col=c_i, step_size=2, showlegend=sh_leg)
            _add_binary_mesh_trace(fig, vc["true_p"],    vc["img"], "#10b981", 0.95, "KEEP: True Perf (dB1 < 0)", row=r_i, col=c_i, step_size=2, showlegend=sh_leg)
            _add_binary_mesh_trace(fig, vc["false_p"],   vc["img"], "#e11d48", 0.98, "REJECT: False Slab (dB1>=0)", row=r_i, col=c_i, step_size=2, showlegend=sh_leg)
            _add_binary_mesh_trace(fig, vc["false_bub"], vc["img"], "#a855f7", 0.90, "REJECT: Trapped Pass-6 Pocket", row=r_i, col=c_i, step_size=2, showlegend=sh_leg)

        cam = dict(eye=dict(x=-1.45, y=-0.4, z=0.15))
        lay_upd = {f"scene{'' if i == 1 else i}": dict(aspectmode="data", camera=cam) for i in range(1, len(show_keys) + 1)}
        fig.update_layout(
            title="Read-Only Concavity Audit: Green = True Perforation (dB1<0) | Red = False Concavity Slab (dB1>=0) | Purple = Trapped Pass-6 Pocket",
            height=460 * rows_n, margin=dict(l=10, r=10, t=70, b=10), **lay_upd
        )
        out_html = os.path.join(MASTER_AUDIT_DIR, "stage2_concavity_audit_top6.html")
        fig.write_html(out_html, include_plotlyjs="cdn")
        print(f"\n  -> Saved 3D Concavity Verification HTML: {out_html}")

    return df_aud


df_concavity_audit = audit_stage2_candidates_readonly(target_patients)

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
# %%
# 10-SECOND READ-ONLY CHECK ON P052 RIGHT (VOXELS + SIMULATED STAGE-4 SDF SURFACE)
im_raw = sitk.ReadImage(os.path.join(INPUT_DIR, "P052_right.nrrd"))
raw_a  = (sitk.GetArrayFromImage(im_raw) > 0).astype(np.uint8)
pha_a  = (sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(INPUT_DIR, "P052_pharynx.nrrd"))) > 0).astype(np.uint8)
oth_a  = (sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(INPUT_DIR, "P052_left.nrrd"))) > 0).astype(np.uint8)

rep_new = repair_perforations_and_bites(raw_a, pha_a, oth_a, im_raw.GetSpacing(), "P052", "right", SEAL_CFG)[0]

# 1) Re-run exact ROI check
Z, Y, X = rep_new.shape
org, spc = np.array(im_raw.GetOrigin()), np.array(im_raw.GetSpacing())
y_mask = ((org[1] + np.arange(Y) * spc[1]) >= -295.0) & ((org[1] + np.arange(Y) * spc[1]) <= -270.0)
zs_occ = np.where(rep_new > 0)[0]
z_mid  = int(zs_occ.min() + 0.50 * (zs_occ.max() - zs_occ.min()))
roi = np.zeros((Z, Y), dtype=bool); roi[z_mid:, y_mask] = True

thk_new = np.sum(rep_new > 0, axis=2)
h0_new  = int(np.sum(ndimage.binary_fill_holes(thk_new >= 1) & (thk_new == 0) & roi))
t1_new  = int(np.sum(ndimage.binary_fill_holes(thk_new >= 2) & (thk_new == 1) & roi))
t2_new  = int(np.sum(ndimage.binary_erosion(ndimage.binary_fill_holes(thk_new >= 1)) & (thk_new == 2) & roi))
_, b1_r, _, _ = compute_betti_3d_exact(raw_a)
_, b1_n, b2_n, _ = compute_betti_3d_exact(rep_new)
print(f"NEW P052 RIGHT | B1: {b1_r} -> {b1_n}, B2={b2_n} | ROI 0-vox={h0_new} px | 1-vox={t1_new} px | 2-vox={t2_new} px")

# 2) Simulate Stage-4 SDF smoothing (SignedMaurerDistanceMap + Gaussian sigma=0.75 mm -> isosurface 0)
sdf = ndimage.distance_transform_edt(rep_new > 0) - ndimage.distance_transform_edt(rep_new == 0)
sdf_smooth = ndimage.gaussian_filter(sdf.astype(np.float32), sigma=1.2)
sdf_bin = (sdf_smooth >= 0.0).astype(np.uint8)
_, b1_sdf, _, _ = compute_betti_3d_exact(sdf_bin)
thk_sdf = np.sum(sdf_bin > 0, axis=2)
h0_sdf  = int(np.sum(ndimage.binary_fill_holes(thk_sdf >= 1) & (thk_sdf == 0) & roi))
print(f"POST-SDF CHECK | B1={b1_sdf} | ROI 0-vox holes after SDF smoothing = {h0_sdf} px")

# 3) Visual check of post-SDF mesh (matches Stage 4 appearance)
fig = go.Figure()
_add_binary_mesh_trace(fig, sdf_bin, im_raw, "#E6B800", 1.0, "P052 Right Post-SDF", step_size=1, showlegend=True)
fig.update_layout(title="P052 Right: Post-SDF Surface Preview (Verify Sieve Sealed)", height=560,
                  scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.55, y=-0.15, z=0.08))))
out_p52 = os.path.join(MASTER_AUDIT_DIR, "P052_post_sdf_sieve_check.html")
fig.write_html(out_p52, include_plotlyjs="cdn")
print(f"  -> Saved Post-SDF preview: {out_p52}")

# %%
# %%
# 2-SECOND PROBE: ANGLE SWEEP (-20°..+20°) + PEELED SHEET (Pass 1B) GATE TRACE ON P052 RIGHT
im = sitk.ReadImage(os.path.join(INPUT_DIR, "P052_right.nrrd"))
arr_raw = (sitk.GetArrayFromImage(im) > 0).astype(np.uint8)
pha_p = os.path.join(INPUT_DIR, "P052_pharynx.nrrd")
oth_p = os.path.join(INPUT_DIR, "P052_left.nrrd")
arr_pha = (sitk.GetArrayFromImage(sitk.ReadImage(pha_p)) > 0).astype(np.uint8) if os.path.exists(pha_p) else None
arr_oth = (sitk.GetArrayFromImage(sitk.ReadImage(oth_p)) > 0).astype(np.uint8) if os.path.exists(oth_p) else None

# Reproduce V7 state through Pass 1A
arr_out = np.copy(arr_raw)
grafted = np.zeros_like(arr_raw, dtype=np.uint8)
med_aux = np.zeros_like(arr_raw, dtype=np.uint8)
if ENABLE_FLAT_CHOANA_SEAL:
    cho_m, _ = repair_flat_choana_backstop(arr_out, arr_raw, arr_pha, arr_oth, "P052", "right", 3, False)
    grafted = np.maximum(grafted, cho_m)

sheet_med, lat_det, x_env, med_min = _extract_medial_sheet_v7(arr_out, "right", w_sheet=6)
lat_det_pad1 = ndimage.binary_dilation(lat_det, structure=np.ones((3, 3, 3), dtype=bool), iterations=1) & (arr_raw == 0)
_repair_roof_flush_v7(arr_out, grafted, med_aux, x_env, med_min, sheet_med, lat_det, lat_det_pad1, arr_oth, arr_pha, im.GetSpacing(), ov_i=3)
sheet_med_active = sheet_med | (med_aux > 0)
_repair_yz_septal_flush_v7(arr_out, grafted, med_aux, arr_raw, sheet_med_active, lat_det, lat_det_pad1, x_env, med_min, arr_oth, arr_pha, True, 3, False)
sheet_med_active = sheet_med | (med_aux > 0)
_repair_yz_septal_flush_v7(arr_out, grafted, med_aux, arr_raw, sheet_med_active, lat_det, lat_det_pad1, x_env, med_min, arr_oth, arr_pha, False, 3, True)
sheet_med_active = sheet_med | (med_aux > 0)

# 1) Check RAW vs POST-1A at 0° AND across small XY tilt angles (-20° to +20°)
raw_p0 = np.any(arr_raw > 0, axis=2)
_, n_raw0 = label(ndimage.binary_fill_holes(raw_p0) & (~raw_p0), return_num=True, connectivity=2)
print(f"=== 1. UNPEELED FULL-VOLUME ENCLOSED HOLES ON P052 RIGHT (RAW 0°: {n_raw0}) ===")
Z, Y, X = arr_out.shape
zv, yv, xv = np.where(arr_out > 0)
xc_m = 0.5 * (X - 1)
for deg in (-20, -15, -10, -5, 0, 5, 10, 15, 20):
    t = np.tan(np.radians(deg))
    ys = np.round(yv + (xv - xc_m) * t).astype(np.int32)
    y_min_s = int(ys.min())
    proj_a = np.zeros((Z, int(ys.max()) - y_min_s + 1), dtype=bool)
    proj_a[zv, ys - y_min_s] = True
    h_a = ndimage.binary_fill_holes(proj_a) & (~proj_a)
    _, n_a = label(h_a, return_num=True, connectivity=2)
    print(f"  XY tilt {deg:+3d}° -> {n_a:2d} enclosed holes ({int(h_a.sum()):3d} total px)")

# 2) Check PEELED MEDIAL SHEET (sheet_med_active) at 0° — and see WHY Pass 1B rejected each hole!
proj_s = np.any(sheet_med_active, axis=2)
h_s = ndimage.binary_fill_holes(proj_s) & (~proj_s)
lh, nh = label(h_s, return_num=True, connectivity=2)
selem = np.ones((3, 3), dtype=bool)
lat_dir = 1 if med_min else -1
print(f"\n=== 2. PEELED MEDIAL SHEET (sheet_med_active) 0° HOLES AFTER V7: {nh} ===")
for hid in range(1, nh + 1):
    hm = (lh == hid); hz, hy = np.where(hm)
    if len(hz) < 2:
        continue
    inner_rim = ndimage.binary_dilation(hm, structure=selem, iterations=2) & (~hm) & proj_s
    rz, ry = np.where(inner_rim)
    span_ok = (np.any(ry < np.mean(hy)) and np.any(ry > np.mean(hy)) and np.any(rz < np.mean(hz)) and np.any(rz > np.mean(hz))) if len(hz) >= 4 else True
    xf_in, v_in = np.zeros((Z, Y), dtype=np.float32), np.zeros((Z, Y), dtype=bool)
    for zi, yi in zip(rz, ry):
        xs = np.where(sheet_med_active[zi, yi, :])[0]
        if len(xs):
            xf_in[zi, yi], v_in[zi, yi] = float(xs.min() if med_min else xs.max()), True
    if int(v_in.sum()) < 4:
        print(f"  SheetHole #{hid:2d} | px={len(hz):3d} | Z={hz.mean():.0f}, Y={hy.mean():.0f} | FAIL: rim<4")
        continue
    _, nni = ndimage.distance_transform_edt(~v_in, return_indices=True)
    ix_face = ndimage.gaussian_filter(xf_in[nni[0], nni[1]], sigma=1.5)
    ix_mid = ix_face + 1.0 * float(lat_dir)
    thr_ok = _contour_patch_passes_thread_test(arr_raw, hm, ix_mid, np.ones_like(ix_mid), axis_mode="x", pad=7)

    apron = ndimage.binary_dilation(hm, structure=selem, iterations=3) & (~hm) & proj_s
    cand_pat = np.zeros_like(arr_out, dtype=np.uint8)
    for zi, yi in zip(*np.where(hm | apron)):
        _stage_flush_medial_slab_v7(cand_pat, arr_out, zi, yi, ix_face[zi, yi], 3 if hm[zi, yi] else 2, med_min, arr_oth, arr_pha, lat_det_pad1, None, 2)
    s3 = np.ones((3, 3, 3), dtype=bool)
    hits_lat = bool(np.any(ndimage.binary_dilation(cand_pat > 0, structure=s3) & lat_det))
    clean_ok = _cand_patch_is_clean_v7(arr_out, cand_pat, sheet_med_active, lat_det, require_b1_drop=False, pad=8)
    print(f"  SheetHole #{hid:2d} | px={len(hz):3d} | Z={hz.mean():.0f}, Y={hy.mean():.0f} | "
          f"Span={str(span_ok):5s} | ThreadOK={str(thr_ok):5s} | Staged={int(cand_pat.sum()):3d} | "
          f"HitsLat={str(hits_lat):5s} | CleanOK={clean_ok}")

# %%
# %%
# 5-SECOND SPLIT-TEST: STAGE-2 VOXEL MISS vs. SDF THIN-WALL EROSION (FULL P052 RIGHT)
im_raw = sitk.ReadImage(os.path.join(INPUT_DIR, "P052_right.nrrd"))
raw_a  = (sitk.GetArrayFromImage(im_raw) > 0).astype(np.uint8)
pha_a  = (sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(INPUT_DIR, "P052_pharynx.nrrd"))) > 0).astype(np.uint8)
oth_a  = (sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(INPUT_DIR, "P052_left.nrrd"))) > 0).astype(np.uint8)

rep_new = repair_perforations_and_bites(raw_a, pha_a, oth_a, im_raw.GetSpacing(), "P052", "right", SEAL_CFG)[0]
sdf = ndimage.distance_transform_edt(rep_new > 0) - ndimage.distance_transform_edt(rep_new == 0)
sdf_bin = (ndimage.gaussian_filter(sdf.astype(np.float32), sigma=1.2) >= 0.0).astype(np.uint8)

Z, Y, X = rep_new.shape
org, spc = np.array(im_raw.GetOrigin()), np.array(im_raw.GetSpacing())

def _max_run_1d(b):
    if not np.any(b): return 0
    d = np.diff(np.concatenate(([0], b.astype(np.int8), [0])))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return int(np.max(e - s)) if len(s) else 0

def _count_cam_holes(vol_bin, eye=(1.55, -0.15, 0.08)):
    zv, yv, xv = np.where(vol_bin > 0)
    xc = 0.5 * (X - 1)
    dy_dx, dz_dx = eye[1] / eye[0], eye[2] / eye[0]
    zp = np.round(zv - (xv - xc) * dz_dx).astype(np.int32)
    yp = np.round(yv - (xv - xc) * dy_dx).astype(np.int32)
    z0, y0 = int(zp.min()), int(yp.min())
    proj = np.zeros((int(zp.max()) - z0 + 1, int(yp.max()) - y0 + 1), dtype=bool)
    proj[zp - z0, yp - y0] = True
    h = ndimage.binary_fill_holes(proj) & (~proj)
    _, nh = label(h, return_num=True, connectivity=2)
    return nh, int(h.sum())

# 1) Full-cavity 0° & exact-camera-angle hole counts (BEFORE vs AFTER SDF)
thk_rep = np.sum(rep_new > 0, axis=2)
thk_sdf = np.sum(sdf_bin > 0, axis=2)
h0_rep  = ndimage.binary_fill_holes(thk_rep >= 1) & (thk_rep == 0)
h0_sdf  = ndimage.binary_fill_holes(thk_sdf >= 1) & (thk_sdf == 0)
nc_rep, pc_rep = _count_cam_holes(rep_new)
nc_sdf, pc_sdf = _count_cam_holes(sdf_bin)

print(f"=== FULL P052 RIGHT (NO Y-CROP) ===")
print(f"  0-deg holes    : BEFORE SDF = {int(h0_rep.sum()):3d} px | AFTER SDF = {int(h0_sdf.sum()):3d} px")
print(f"  Cam-view holes : BEFORE SDF = {nc_rep:2d} holes ({pc_rep:3d} px) | AFTER SDF = {nc_sdf:2d} holes ({pc_sdf:3d} px)")

# 2) Break down every 0° hole present in sdf_bin: what was inside rep_new at those exact pixels?
lh, nh = label(h0_sdf, return_num=True, connectivity=2)
print(f"\n=== EVERY POST-SDF 0-DEG HOLE ({nh} total) — DIAGNOSIS IN rep_new ===")
for hid in range(1, nh + 1):
    hz, hy = np.where(lh == hid)
    z_mm = org[2] + hz.mean() * spc[2]
    y_mm = org[1] + hy.mean() * spc[1]
    t_vals = thk_rep[hz, hy]
    runs   = np.array([_max_run_1d(rep_new[zi, yi, :] > 0) for zi, yi in zip(hz, hy)])
    n_zero = int(np.sum(t_vals == 0))
    print(f"  Hole #{hid:2d} | px={len(hz):3d} | Z={z_mm:6.1f}mm, Y={y_mm:6.1f}mm | "
          f"Already0InRep={n_zero:3d}px | RepTotalThk=[{t_vals.min()}..{t_vals.max()}] | "
          f"RepMaxContigRun=[{runs.min()}..{runs.max()}]")

# 3) Side-by-side HTML: rep_new (raw Stage-2 voxels, step=1) vs sdf_bin (post-SDF, step=1)
fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                    subplot_titles=["BEFORE SDF: Stage 2 rep_new (step=1)", "AFTER SDF: Post-SDF sdf_bin (step=1)"])
_add_binary_mesh_trace(fig, rep_new, im_raw, "#E6B800", 1.0, "Before SDF (rep_new)", row=1, col=1, step_size=1, showlegend=True)
_add_binary_mesh_trace(fig, sdf_bin, im_raw, "#E6B800", 1.0, "After SDF (sdf_bin)",  row=1, col=2, step_size=1, showlegend=True)
cam = dict(eye=dict(x=1.55, y=-0.15, z=0.08))
fig.update_layout(height=540, margin=dict(l=10, r=10, t=50, b=10),
                  scene=dict(aspectmode="data", camera=cam), scene2=dict(aspectmode="data", camera=cam))
out_cmp = os.path.join(MASTER_AUDIT_DIR, "P052_before_vs_after_sdf.html")
fig.write_html(out_cmp, include_plotlyjs="cdn")
print(f"  -> Saved Before vs After SDF comparison: {out_cmp}")
