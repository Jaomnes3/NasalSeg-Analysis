# %% [markdown]
# # """
# # 03_dual_factor_cycle_simulator.py  (UNIFIED OPTION A vs. OPTION D EDITION)
# # Full-Cohort Dual-Factor Nasal Airway Simulator (All 73 Subjects + Standard Model)
#  ---------------------------------------------------------------------------------
#  Compares two spatial feature-extraction bases on the exact same 0.75 mm SDF grid:
#    - Option A: 3 Domain-Specific Anatomical Priors (Turbinate, Ant. Valve, Olf. Roof)
#    - Option D: K=4 Unsupervised Mirror-Pooled Landmark NMF Modes (Zero Anatomy Rules)
#
#  Outputs (in master_pipeline_v1/optimization_ready/dual_factor_simulator/):
#    - nmf_basis_characterization.csv               (Learned NMF spatial footprints)
#    - ablation_optionA_vs_optionD_scorecard.csv    (Paired Wilcoxon Tier-2 vs. A vs. D)
#    - cohort_optionA_vs_optionD_parameters.csv     (Per-subject fitted params & 4-pillar metrics)
#    - fig_optionA_vs_optionD_ablation.png          (4-Panel Publication Ablation Figure)
#    - interactive_dual_factor_cycle_simulator.html (Single 74-Model Opt A vs. Opt D 3D Viewer)
#    - full_res_cfd_exports/                        (0.5 mm watertight .vtk/.stl CFD exporter)
#  """
#
# %%
import os
import gc
import glob
import gzip
import json
import time
import base64
import inspect
import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
from scipy.stats import pearsonr, wilcoxon
from skimage import measure as sk_measure
from sklearn.decomposition import NMF
import shapeworks as sw

# %%
# +
# =========================================================================
# 1. CONFIGURATION
# =========================================================================
BASE_DIR   = os.getcwd()
RUN_DIR    = os.path.join(BASE_DIR, "master_pipeline_v1")
RAW_DIR    = os.path.join(RUN_DIR, "processed_domains")
OPT_DIR    = os.path.join(RUN_DIR, "optimization_ready")
P_DIR      = os.path.join(OPT_DIR, "phase2_filtered_2530_particles")
FINAL_DIR  = os.path.join(OPT_DIR, "completed_standard_model_final")
PAPER_DIR  = os.path.join(OPT_DIR, "paper_ssm_analysis")
DISP_CACHE = os.path.join(PAPER_DIR, "_display_cache")
NC_DIR     = os.path.join(OPT_DIR, "nasal_cycle_analysis")

SIM_DIR    = os.path.join(OPT_DIR, "dual_factor_simulator")
PREV_CACHE = os.path.join(SIM_DIR, "_subject_cache_v3")  # Reuses validated Option A fits if present
SUBJ_CACHE = os.path.join(SIM_DIR, "_subject_cache_v4")  # Unified Option A + Option D cache
CFD_DIR    = os.path.join(SIM_DIR, "full_res_cfd_exports")
for _d in (SIM_DIR, SUBJ_CACHE, CFD_DIR):
    os.makedirs(_d, exist_ok=True)

DOMAIN_ORDER         = ["right", "left", "pharynx"]
CAV_DOMS             = ["right", "left"]
PREFERRED_REFS       = {"right": "P112", "left": "P057", "pharynx": "P030"}
TPS_SMOOTHING_BY_DOM = {"right": 25.0, "left": 25.0, "pharynx": 15.0}

N_PCA_MODES          = 30      # 30-mode structural reconstruction (>90% variance)
CHOANA_EXCL_YNORM    = 0.94    # Exclude Pass-0 flat choanal backstop cap
LUMEN_SEARCH_MM      = 2.5
N_HYD_SLICES         = 25

# Decoupled grid resolutions: 0.75 mm for hydraulic fitting, 1.20 mm gzip for browser
FIT_SDF_SP_MM        = 0.75
FIT_WT_SP_MM         = 1.50

# Display-only browser visual fidelity toggles (zero effect on 0.75 mm fits, scorecards, or 0.50 mm CFD exports)
ENABLE_HYBRID_TPS_NEUTRAL = True     # Embeds exact 30-mode TPS cavities for 0.00 mm neutral & Ghost overlay (~+1.5 MB)
ENABLE_HIGHRES_WEB_SDF    = True     # True: 0.85 mm SDF / ±3.5 mm clamp (~25 MB HTML, crisp live scrubbing)
                                     # False: 1.20 mm SDF / ±6.0 mm clamp (~13 MB HTML, lightest file)
BROWSER_SDF_SP_MM         = 0.85 if ENABLE_HIGHRES_WEB_SDF else 1.20
BROWSER_WT_SP_MM          = 1.70 if ENABLE_HIGHRES_WEB_SDF else 2.40
BROWSER_SDF_CLAMP_MM      = 3.5  if ENABLE_HIGHRES_WEB_SDF else 6.0
RAW_MC_STEP_SIZE          = 3

# Option D (Unsupervised Landmark NMF) configuration
NMF_K                = 4       # Number of data-driven spatial modes learned across 146 cavities

# Balanced Morphology + Log-Damped Physics Objective Weights (shared by Option A & Option D)
SEED_LAM_FP          = 0.25
HUBER_HYD_SCALE      = 0.25    # Smooth log-damping scale for extreme single-slice hydraulic spikes
W_DR                 = 0.90    # Cycle log-resistance amplification guard
W_DS                 = 1.00    # Cycle bilateral airflow-split shift guard
W_DV                 = 2.40    # Cycle volume-loss fraction fidelity
W_F1_RESP            = 1.55    # Option A Stage-A respiratory spatial F1
W_F1_ROOF            = 1.05    # Option A Stage-B roof spatial F1
W_F1_NMF             = 1.60    # Option D global occlusion F1
W_F1_MODE            = 0.95    # Per-mode sqrt(V_occ)-weighted F1 (prevents dominant modes swamping minor notches)
W_OVER               = 2.20    # Strict guard against open-airway over-erosion (>1.5 mm from occlusion halo)
W_L2                 = 0.004   # Gentle minimal-erosion tie-breaker

REUSE_V3_OPTION_A    = False   # Fit both Option A & Option D under the identical upgraded automated objective
FORCE_REBUILD_CACHE  = False   # Leave False when using REFIT_PARAMS_ONLY below
REFIT_PARAMS_ONLY    = True    # True: preserves 0.85 mm web SDFs, Exact Neutral TPS & raw meshes; only refits fit_a & fit_d

CFD_EXPORT_SP_MM     = 0.50
EXPORT_DEMO_CFD_STLS = False   # Set True to export demo 0.5 mm CFD STLs on run

EXCLUDE_SET = {
    "P002", "P005", "P009", "P015", "P016", "P021", "P025", "P026", "P028",
    "P031", "P033", "P039", "P040", "P042", "P043", "P046", "P047", "P048",
    "P049", "P053", "P056", "P060", "P061", "P067", "P073", "P074", "P076",
    "P077", "P078", "P079", "P080", "P081", "P083", "P087", "P089", "P090",
    "P093", "P096", "P100", "P101", "P103", "P105", "P108", "P110", "P111",
    "P114", "P117", "P118", "P121", "P122", "P124", "P126", "P127", "P129",
    "P130", "P013"
}


# %%
# +
# =========================================================================
# 2. GEOMETRY, SCANLINE VOXELIZER, HYDRAULICS & GZIP ENCODING HELPERS
# =========================================================================
def find_pfile(subj, dom):
    for pat in (
        f"{subj}_{dom}_target_world.particles", f"{subj}_{dom}_world.particles",
        f"{subj}_{dom}_target_local.particles", f"{subj}_{dom}_local.particles"
    ):
        fp = os.path.join(P_DIR, pat)
        if os.path.exists(fp):
            return fp
    return None


def find_raw_nrrd(subj, dom):
    dom_num = {"right": "3", "left": "4", "pharynx": "5"}[dom]
    for c in (
        os.path.join(RAW_DIR, f"{subj}_{dom}.nrrd"),
        os.path.join(RAW_DIR, f"{subj}_{dom}_aligned.nrrd"),
        os.path.join(RAW_DIR, f"{subj}_{dom}_registered.nrrd"),
        os.path.join(RAW_DIR, f"{subj}_label{dom_num}.nrrd"),
    ):
        if os.path.exists(c):
            return c
    hits = sorted(glob.glob(os.path.join(RAW_DIR, f"{subj}*{dom}*.nrrd")))
    return hits[0] if hits else None


def load_vtk_vf(vtk_path):
    m = sw.Mesh(vtk_path)
    v = np.array(m.points(), dtype=np.float64)
    f = np.array(m.faces(), dtype=np.int64)
    del m
    return v, f


def phys_to_zyx_indices(pts_xyz, sitk_img):
    org = np.array(sitk_img.GetOrigin(), dtype=np.float64)
    sp  = np.array(sitk_img.GetSpacing(), dtype=np.float64)
    dr  = np.array(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    idx = np.round(((pts_xyz - org[None, :]) @ dr) / sp[None, :]).astype(np.int64)
    shp = sitk.GetArrayViewFromImage(sitk_img).shape
    return (
        np.clip(idx[:, 2], 0, shp[0] - 1),
        np.clip(idx[:, 1], 0, shp[1] - 1),
        np.clip(idx[:, 0], 0, shp[2] - 1),
    )


def zyx_to_phys_lps(zyx_coords, sitk_img):
    ijk = np.column_stack((zyx_coords[:, 2], zyx_coords[:, 1], zyx_coords[:, 0])).astype(np.float64)
    org = np.array(sitk_img.GetOrigin(), dtype=np.float64)
    spc = np.array(sitk_img.GetSpacing(), dtype=np.float64)
    dr  = np.array(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    return org[None, :] + (ijk * spc[None, :]) @ dr.T


def voxelize_closed_mesh_exact(v, f, org_xyz, sp_mm, shape_zyx):
    """Exact vectorized Z-slice scanline parity voxelizer for any watertight mesh (V, F)."""
    nz, ny, nx = shape_zyx
    mask = np.zeros(shape_zyx, dtype=bool)
    vz = v[:, 2]
    f_zmin, f_zmax = np.min(vz[f], axis=1), np.max(vz[f], axis=1)
    ys = org_xyz[1] + np.arange(ny, dtype=np.float64) * sp_mm + 1.73e-5
    xs = org_xyz[0] + np.arange(nx, dtype=np.float64) * sp_mm

    for iz in range(nz):
        z0 = org_xyz[2] + iz * sp_mm + 1.37e-5
        hit = np.where((f_zmin < z0) & (f_zmax > z0))[0]
        if len(hit) == 0:
            continue
        tris = f[hit]
        p0, p1, p2 = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
        d0, d1, d2 = p0[:, 2] - z0, p1[:, 2] - z0, p2[:, 2] - z0
        s0, s1, s2 = (d0 >= 0.0), (d1 >= 0.0), (d2 >= 0.0)
        m0 = (s0 != s1) & (s0 != s2)
        m1 = (~m0) & (s1 != s0) & (s1 != s2)
        pa = np.where(m0[:, None], p0, np.where(m1[:, None], p1, p2))
        pb = np.where(m0[:, None], p1, np.where(m1[:, None], p0, p0))
        pc = np.where(m0[:, None], p2, np.where(m1[:, None], p2, p1))
        da = np.where(m0, d0, np.where(m1, d1, d2))
        db = np.where(m0, d1, np.where(m1, d0, d0))
        dc = np.where(m0, d2, np.where(m1, d2, d1))
        xy1 = pa[:, :2] + ((-da) / (db - da))[:, None] * (pb[:, :2] - pa[:, :2])
        xy2 = pa[:, :2] + ((-da) / (dc - da))[:, None] * (pc[:, :2] - pa[:, :2])
        x1, y1, x2, y2 = xy1[:, 0], xy1[:, 1], xy2[:, 0], xy2[:, 1]
        y_lo, y_hi = np.minimum(y1, y2), np.maximum(y1, y2)
        r0 = max(0, int(np.floor((float(np.min(y_lo)) - org_xyz[1]) / sp_mm)))
        r1 = min(ny, int(np.ceil((float(np.max(y_hi)) - org_xyz[1]) / sp_mm)) + 1)
        for iy in range(r0, r1):
            y0 = ys[iy]
            cy = (y_lo < y0) & (y_hi > y0)
            if not np.any(cy):
                continue
            xc = x1[cy] + (y0 - y1[cy]) * (x2[cy] - x1[cy]) / (y2[cy] - y1[cy])
            mask[iz, iy, :] = (np.sum(xc[:, None] > xs[None, :], axis=0) & 1) == 1
    return mask


def mesh_to_signed_distance_field(v, f, sp_mm, pad_mm=4.2):
    """Converts a closed mesh into a padded Euclidean SDF (+ inside air, - outside tissue)."""
    vmin, vmax = np.min(v, axis=0) - pad_mm, np.max(v, axis=0) + pad_mm
    org_xyz = np.floor(vmin / sp_mm) * sp_mm
    n_xyz = np.ceil((vmax - org_xyz) / sp_mm).astype(int) + 1
    shape_zyx = (int(n_xyz[2]), int(n_xyz[1]), int(n_xyz[0]))

    mask = voxelize_closed_mesh_exact(v, f, org_xyz, sp_mm, shape_zyx)
    h = 0.5 * sp_mm
    d_in  = ndimage.distance_transform_edt(mask, sampling=sp_mm).astype(np.float32) - h
    d_out = ndimage.distance_transform_edt(~mask, sampling=sp_mm).astype(np.float32) - h
    sdf = np.where(mask, d_in, -d_out).astype(np.float32)
    sdf[0, :, :] = -3.0; sdf[-1, :, :] = -3.0
    sdf[:, 0, :] = -3.0; sdf[:, -1, :] = -3.0
    sdf[:, :, 0] = -3.0; sdf[:, :, -1] = -3.0
    return sdf, mask, org_xyz, shape_zyx


def resample_field_trilinear(src_arr, src_org, src_sp, dst_org, dst_sp, dst_shape_zyx, cval=-3.0):
    nz, ny, nx = dst_shape_zyx
    zz, yy, xx = np.meshgrid(
        (dst_org[2] + np.arange(nz) * dst_sp - src_org[2]) / src_sp,
        (dst_org[1] + np.arange(ny) * dst_sp - src_org[1]) / src_sp,
        (dst_org[0] + np.arange(nx) * dst_sp - src_org[0]) / src_sp,
        indexing="ij"
    )
    return ndimage.map_coordinates(src_arr, [zz, yy, xx], order=1, mode="constant", cval=float(cval)).astype(np.float32)


def resample_nrrd_to_grid(nrrd_path, org_xyz, sp_mm, shape_zyx):
    im = sitk.ReadImage(nrrd_path)
    ref = sitk.Image(int(shape_zyx[2]), int(shape_zyx[1]), int(shape_zyx[0]), sitk.sitkUInt8)
    ref.SetOrigin((float(org_xyz[0]), float(org_xyz[1]), float(org_xyz[2])))
    ref.SetSpacing((float(sp_mm), float(sp_mm), float(sp_mm)))
    ref.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return sitk.GetArrayFromImage(sitk.Resample(im, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0


def smooth_sdf_6nbr(f_arr):
    """1-pass 6-neighbor SDF smoother (merges 1-voxel micro-pinholes; matches browser JS)."""
    out = f_arr.copy()
    out[1:-1, 1:-1, 1:-1] = (
        0.50 * f_arr[1:-1, 1:-1, 1:-1] +
        (0.50 / 6.0) * (
            f_arr[:-2, 1:-1, 1:-1] + f_arr[2:, 1:-1, 1:-1] +
            f_arr[1:-1, :-2, 1:-1] + f_arr[1:-1, 2:, 1:-1] +
            f_arr[1:-1, 1:-1, :-2] + f_arr[1:-1, 1:-1, 2:]
        )
    )
    out[0, :, :] = -3.0; out[-1, :, :] = -3.0
    out[:, 0, :] = -3.0; out[:, -1, :] = -3.0
    out[:, :, 0] = -3.0; out[:, :, -1] = -3.0
    return out


def coronal_hyd_vec(mask_zyx, sp_mm, y_indices):
    """Vectorized 25-station coronal Dh [mm] & laminar Poiseuille resistance proxy."""
    if len(y_indices) == 0:
        return np.zeros(1, dtype=np.float64), 1.0
    sub = mask_zyx[:, y_indices, :]  # (Z, S, X)
    a = np.sum(sub, axis=(0, 2)).astype(np.float64) * (sp_mm * sp_mm)
    ex = (np.sum(sub[:, :, 1:] != sub[:, :, :-1], axis=(0, 2))
          + np.sum(sub[:, :, 0], axis=0) + np.sum(sub[:, :, -1], axis=0))
    ez = (np.sum(sub[1:, :, :] != sub[:-1, :, :], axis=(0, 2))
          + np.sum(sub[0, :, :], axis=1) + np.sum(sub[-1, :, :], axis=1))
    p = np.maximum(0.7854 * (ex + ez).astype(np.float64) * sp_mm, 1e-6)
    dh = np.where(a > 0.0, 4.0 * a / p, 0.0)
    dy = float(np.mean(np.diff(y_indices))) * sp_mm if len(y_indices) > 1 else sp_mm
    return dh, float(np.sum(dy / np.maximum(a * (dh ** 2), 1.0)))


def dice_score(a, b): return float(2.0 * np.sum(a & b) / max(int(np.sum(a)) + int(np.sum(b)), 1))
def split_rl(rr, rl): gr, gl = 1.0 / max(rr, 1e-9), 1.0 / max(rl, 1e-9); return (gr - gl) / max(gr + gl, 1e-9)
def asym_rl(vr, vl):  return (vr - vl) / max(vr + vl, 1e-6)


def gz_b64(arr, dtype):
    raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")


def gz_q16(arr):
    a = np.asarray(arr, dtype=np.float64)
    scale = max(float(np.max(np.abs(a))) / 32760.0, 1e-6)
    q = np.clip(np.round(a / scale), -32767, 32767).astype("<i2")
    return {"s": round(scale, 8), "b": gz_b64(q, "<i2")}


def pack_mesh_gz(v, f):
    c_off = np.mean(v, axis=0)
    use_u16 = (len(v) < 65535)
    return {
        "nv": int(len(v)), "c": [round(float(x), 3) for x in c_off],
        "v": gz_q16(v - c_off),
        "f": gz_b64(f, "<u2" if use_u16 else "<u4"),
        "f16": use_u16,
    }


def write_vtk_and_stl(dom_vf_dict, out_vtk, out_stl=None):
    all_v, all_f, off = [], [], 0
    for d in [k for k in DOMAIN_ORDER if k in dom_vf_dict]:
        v, f = dom_vf_dict[d]
        if len(v) == 0 or len(f) == 0:
            continue
        all_v.append(v); all_f.append(f + off); off += len(v)
    V, F = np.vstack(all_v), np.vstack(all_f)
    with open(out_vtk, "w", encoding="utf-8") as fp:
        fp.write("# vtk DataFile Version 3.0\nDual-Factor Nasal Airway (SSM + SDF Cycle)\nASCII\nDATASET POLYDATA\n")
        fp.write(f"POINTS {len(V)} float\n"); np.savetxt(fp, V, fmt="%.6f")
        fp.write(f"POLYGONS {len(F)} {len(F) * 4}\n")
        np.savetxt(fp, np.column_stack([np.full(len(F), 3, dtype=np.int64), F]), fmt="%d")
    if out_stl is not None:
        sw.Mesh(out_vtk).write(out_stl)


# %%
# +
# =========================================================================
# 3. 30-MODE SSM + OPTION A (ANAT PRIORS) & OPTION D (UNSUPERVISED NMF)
# =========================================================================
r_files = sorted(glob.glob(os.path.join(P_DIR, "P*_right*world.particles"))) or \
          sorted(glob.glob(os.path.join(P_DIR, "P*_right*local.particles")))
cand_subjs = [s for s in sorted({os.path.basename(f).split("_")[0] for f in r_files}) if s not in EXCLUDE_SET]

valid_subjs, dom_clouds, ref_counts = [], {d: [] for d in DOMAIN_ORDER}, None
for s in cand_subjs:
    paths = {d: find_pfile(s, d) for d in DOMAIN_ORDER}
    if not all(paths.values()):
        continue
    pts = {d: np.loadtxt(paths[d]) for d in DOMAIN_ORDER}
    if ref_counts is None:
        ref_counts = {d: pts[d].shape[0] for d in DOMAIN_ORDER}
    if not all(pts[d].ndim == 2 and pts[d].shape == (ref_counts[d], 3) for d in DOMAIN_ORDER):
        continue
    valid_subjs.append(s)
    for d in DOMAIN_ORDER:
        dom_clouds[d].append(pts[d])

N = len(valid_subjs)
subj_to_idx = {s: i for i, s in enumerate(valid_subjs)}
dom_clouds = {d: np.stack(dom_clouds[d], axis=0) for d in DOMAIN_ORDER}

blocks, dom_slices, col_off = [], {}, 0
for d in DOMAIN_ORDER:
    flat = dom_clouds[d].reshape(N, -1)
    blocks.append(flat); dom_slices[d] = (col_off, col_off + flat.shape[1]); col_off += flat.shape[1]

Z_mat = np.hstack(blocks)
z_mean = np.mean(Z_mat, axis=0)
X_cent = Z_mat - z_mean[None, :]
_, S_svd, Vt = np.linalg.svd(X_cent, full_matrices=False)
rank = int(np.sum(S_svd > 1e-10))
S_svd, Vt = S_svd[:rank], Vt[:rank]
stds = np.sqrt((S_svd ** 2) / max(1, N - 1))
scores_mm = X_cent @ Vt.T
K_recon = min(N_PCA_MODES, rank)

print("=========================================================================")
print(f" 03 UNIFIED SIMULATOR: OPTION A (ANAT 3) vs. OPTION D (NMF K={NMF_K})   ")
print(f" Cohort N={N} | Fit Grid={FIT_SDF_SP_MM} mm | Web Grid={BROWSER_SDF_SP_MM} mm")
print("=========================================================================")

ref_scaffolds = {}
for d in DOMAIN_ORDER:
    ref_id = PREFERRED_REFS[d]
    rv, rf = load_vtk_vf(os.path.join(FINAL_DIR, f"_iso_ref_{ref_id}_{d}.vtk"))
    ref_scaffolds[d] = (rv, rf, dom_clouds[d][subj_to_idx[ref_id]], TPS_SMOOTHING_BY_DOM[d])


def warp_z_to_meshes(z_vec):
    out = {}
    for d in DOMAIN_ORDER:
        c0, c1 = dom_slices[d]
        tar_ctrl = z_vec[c0:c1].reshape(-1, 3)
        rv, rf, ref_ctrl, sm = ref_scaffolds[d]
        rbf = RBFInterpolator(ref_ctrl, tar_ctrl - ref_ctrl, kernel="thin_plate_spline", smoothing=float(sm))
        out[d] = (rv + rbf(rv), rf)
    return out


# Extract (or load cached) per-subject homologous landmark occlusion & narrowing matrices
sig_cache_npz = os.path.join(SIM_DIR, "landmark_per_subject_signals.npz")
if os.path.exists(sig_cache_npz):
    sd_npz = np.load(sig_cache_npz)
    lm_occ_mat = {"right": sd_npz["occ_right"], "left": sd_npz["occ_left"]}
    lm_dh_mat  = {"right": sd_npz["dh_right"],  "left": sd_npz["dh_left"]}
    print(f"  -> Loaded cached per-subject landmark matrices (N={N}).")
else:
    print("  -> Sampling per-subject homologous landmark occlusion & narrowing (cached once)...")
    lm_occ_mat = {d: np.zeros((N, ref_counts[d]), dtype=np.float32) for d in CAV_DOMS}
    lm_dh_mat  = {d: np.zeros((N, ref_counts[d]), dtype=np.float32) for d in CAV_DOMS}
    for i_s, s in enumerate(valid_subjs):
        for d in CAV_DOMS:
            raw_im = sitk.ReadImage(find_raw_nrrd(s, d))
            rep_im = sitk.ReadImage(os.path.join(OPT_DIR, f"{s}_{d}_repaired.nrrd"))
            raw_a = sitk.GetArrayFromImage(raw_im) > 0
            rep_a = sitk.GetArrayFromImage(rep_im) > 0
            if raw_a.shape != rep_a.shape:
                raw_a = sitk.GetArrayFromImage(sitk.Resample(raw_im, rep_im, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
            sp_xyz = rep_im.GetSpacing()
            sp_zyx = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))
            _, ys, _ = np.where(rep_a)
            y_lo, y_hi = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
            occ = rep_a & (~raw_a)
            occ[:, int(round(y_lo + CHOANA_EXCL_YNORM * max(y_hi - y_lo, 1))):, :] = False
            occ_d = ndimage.binary_dilation(occ, iterations=2)
            rad = max(1, int(round(LUMEN_SEARCH_MM / float(np.mean(sp_zyx)))))
            w_raw = ndimage.maximum_filter(2.0 * ndimage.distance_transform_edt(raw_a, sampling=sp_zyx).astype(np.float32), size=2 * rad + 1)
            w_rep = ndimage.maximum_filter(2.0 * ndimage.distance_transform_edt(rep_a, sampling=sp_zyx).astype(np.float32), size=2 * rad + 1)
            iz, iy, ix = phys_to_zyx_indices(dom_clouds[d][i_s], rep_im)
            lm_occ_mat[d][i_s] = occ_d[iz, iy, ix].astype(np.float32)
            lm_dh_mat[d][i_s]  = np.maximum(0.0, w_rep[iz, iy, ix] - w_raw[iz, iy, ix]).astype(np.float32)
        if (i_s + 1) % 20 == 0 or (i_s + 1) == N:
            gc.collect()
            print(f"     [{i_s+1:2d}/{N}] Sampled {s}")
    np.savez_compressed(
        sig_cache_npz,
        occ_right=lm_occ_mat["right"], occ_left=lm_occ_mat["left"],
        dh_right=lm_dh_mat["right"],   dh_left=lm_dh_mat["left"],
    )

lm_occ_freq = {d: np.mean(lm_occ_mat[d], axis=0).astype(np.float32) for d in CAV_DOMS}
lm_dh_mean  = {d: np.mean(lm_dh_mat[d],  axis=0).astype(np.float32) for d in CAV_DOMS}


# --- OPTION A: 3 SHARPENED ANATOMICAL PRIORS (Turbinate, Valve, Olfactory Roof) ---
def build_optionA_landmark_weights(lm_pts, occ_freq, dh_mean, dom):
    y0, y1 = float(np.percentile(lm_pts[:, 1], 1)), float(np.percentile(lm_pts[:, 1], 99))
    z0, z1 = float(np.percentile(lm_pts[:, 2], 1)), float(np.percentile(lm_pts[:, 2], 99))
    yn = (lm_pts[:, 1] - y0) / max(y1 - y0, 1e-6)
    zn = (lm_pts[:, 2] - z0) / max(z1 - z0, 1e-6)

    x_med = float(np.percentile(lm_pts[:, 0], 95)) if dom == "right" else float(np.percentile(lm_pts[:, 0], 5))
    lat_dist = np.maximum(0.0, (x_med - lm_pts[:, 0]) if dom == "right" else (lm_pts[:, 0] - x_med))
    med_gain = 0.32 + 0.68 * np.exp(-0.5 * (lat_dist / 5.5) ** 2)

    e_dh  = dh_mean  / max(float(np.percentile(dh_mean, 95)), 1e-6)
    e_occ = occ_freq / max(float(np.percentile(occ_freq, 95)), 1e-6)
    emp = np.clip((e_dh + 0.70 * e_occ) / max(float(np.percentile(e_dh + 0.70 * e_occ, 96)), 1e-6), 0.0, 1.0)

    w_turb = ((0.80 * (emp ** 1.25) + 0.20 * med_gain) * (0.40 + 0.60 * med_gain)
              * np.clip((yn - 0.12) / 0.10, 0.0, 1.0) * np.clip((0.90 - yn) / 0.10, 0.0, 1.0)
              * np.clip((0.76 - zn) / 0.14, 0.0, 1.0) * np.clip((zn - 0.04) / 0.08, 0.0, 1.0))
    w_turb = np.clip(w_turb / max(float(np.percentile(w_turb, 98)), 1e-6), 0.0, 1.0)

    w_valve = ((0.80 * (emp ** 1.15) + 0.20)
               * np.clip((yn - 0.02) / 0.05, 0.0, 1.0) * np.clip((0.32 - yn) / 0.10, 0.0, 1.0)
               * np.clip((zn - 0.10) / 0.10, 0.0, 1.0) * np.clip((0.82 - zn) / 0.12, 0.0, 1.0))
    w_valve = np.clip(w_valve / max(float(np.percentile(w_valve, 98)), 1e-6), 0.0, 1.0)

    w_roof = ((0.80 * (emp ** 1.15) + 0.20)
              * np.clip((yn - 0.20) / 0.08, 0.0, 1.0) * np.clip((0.88 - yn) / 0.08, 0.0, 1.0)
              * np.clip((zn - 0.66) / 0.12, 0.0, 1.0))
    w_roof = np.clip(w_roof / max(float(np.percentile(w_roof, 98)), 1e-6), 0.0, 1.0)
    return w_turb.astype(np.float32), w_valve.astype(np.float32), w_roof.astype(np.float32)


optA_lm_weights = {}
for d in CAV_DOMS:
    c0, c1 = dom_slices[d]
    optA_lm_weights[d] = build_optionA_landmark_weights(
        z_mean[c0:c1].reshape(-1, 3), lm_occ_freq[d], lm_dh_mean[d], d
    )

# --- OPTION D: UNSUPERVISED MIRROR-POOLED LANDMARK NMF (146 CAVITIES, ZERO ANATOMY RULES) ---
sig_r = np.clip(lm_dh_mat["right"] / 2.0, 0.0, 2.0) + 0.85 * lm_occ_mat["right"]
sig_l = np.clip(lm_dh_mat["left"]  / 2.0, 0.0, 2.0) + 0.85 * lm_occ_mat["left"]

mc_r = z_mean[dom_slices["right"][0]:dom_slices["right"][1]].reshape(-1, 3)
mc_l = z_mean[dom_slices["left"][0]:dom_slices["left"][1]].reshape(-1, 3)
x_mid = 0.5 * (float(np.percentile(mc_r[:, 0], 95)) + float(np.percentile(mc_l[:, 0], 5)))
mc_l_mirr = mc_l.copy()
mc_l_mirr[:, 0] = 2.0 * x_mid - mc_l[:, 0]
mc_l_mirr += (np.mean(mc_r, axis=0) - np.mean(mc_l_mirr, axis=0))[None, :]

# Smooth bilateral landmark transfer (Left -> Right for pooling; Right -> Left for basis transfer)
d_l2r, i_l2r = cKDTree(mc_l_mirr).query(mc_r, k=4)
w_l2r = np.exp(-0.5 * (d_l2r / 3.0) ** 2); w_l2r /= np.maximum(np.sum(w_l2r, axis=1, keepdims=True), 1e-12)
sig_l_on_r = np.einsum("ij,nij->ni", w_l2r, sig_l[:, i_l2r])

X_pool = np.maximum(0.0, np.vstack([sig_r, sig_l_on_r])).astype(np.float64)
nmf_kw = dict(n_components=NMF_K, init="nndsvda", max_iter=3000, tol=1e-4, random_state=42)
if "alpha_H" in inspect.signature(NMF.__init__).parameters:
    # Non-zero alpha_W prevents unbounded (cW, H/c) scale drift while keeping H sparser than W
    nmf_kw.update(alpha_W=0.02, alpha_H=0.05, l1_ratio=0.35)
nmf_model = NMF(**nmf_kw)
W_pool = nmf_model.fit_transform(X_pool)
H_raw  = nmf_model.components_
print(f"  -> NMF converged in {nmf_model.n_iter_} / {nmf_kw['max_iter']} iters "
      f"(Frobenius err = {nmf_model.reconstruction_err_:.3f})")

y0_r, y1_r = float(np.percentile(mc_r[:, 1], 1)), float(np.percentile(mc_r[:, 1], 99))
z0_r, z1_r = float(np.percentile(mc_r[:, 2], 1)), float(np.percentile(mc_r[:, 2], 99))
yn_r = np.clip((mc_r[:, 1] - y0_r) / max(y1_r - y0_r, 1e-6), 0.0, 1.0)
zn_r = np.clip((mc_r[:, 2] - z0_r) / max(z1_r - z0_r, 1e-6), 0.0, 1.0)

order = np.argsort([float(np.sum(H_raw[k] * yn_r) / max(np.sum(H_raw[k]), 1e-9)) for k in range(NMF_K)])
H_raw, W_pool = H_raw[order], W_pool[:, order]
W_nmf_r, W_nmf_l = W_pool[:N], W_pool[N:]

d_r2l, i_r2l = cKDTree(mc_r).query(mc_l_mirr, k=4)
w_r2l = np.exp(-0.5 * (d_r2l / 3.0) ** 2); w_r2l /= np.maximum(np.sum(w_r2l, axis=1, keepdims=True), 1e-12)

H_right_norm = np.zeros_like(H_raw, dtype=np.float32)
H_left_norm  = np.zeros((NMF_K, len(mc_l)), dtype=np.float32)
energies = np.array([float(np.sum(W_pool[:, k] ** 2) * np.sum(H_raw[k] ** 2)) for k in range(NMF_K)])
e_tot = max(float(np.sum(energies)), 1e-9)

nmf_meta_rows = []
for k in range(NMF_K):
    hk = H_raw[k]
    hr_n = np.clip(hk / max(float(np.percentile(hk, 98)), 1e-6), 0.0, 1.0).astype(np.float32)
    hl_n = np.clip(np.sum(w_r2l * hr_n[i_r2l], axis=1), 0.0, 1.0).astype(np.float32)
    H_right_norm[k], H_left_norm[k] = hr_n, hl_n
    my = float(np.sum(hr_n * yn_r) / max(np.sum(hr_n), 1e-9))
    mz = float(np.sum(hr_n * zn_r) / max(np.sum(hr_n), 1e-9))
    ap = "Ant" if my < 0.35 else ("Mid" if my < 0.65 else "Post")
    si = "Inf" if mz < 0.38 else ("Mid" if mz < 0.68 else "Sup/Roof")
    nmf_meta_rows.append({
        "Mode": f"NMF_{k+1}", "Short_Label": f"NMF-{k+1} ({ap}-{si})",
        "Mean_Y_Norm": round(my, 3), "Mean_Z_Norm": round(mz, 3),
        "Active_Area_Pct": round(100.0 * float(np.mean(hr_n >= 0.25)), 1),
        "Energy_Share_Pct": round(100.0 * float(energies[k]) / e_tot, 1),
    })

df_nmf_meta = pd.DataFrame(nmf_meta_rows)
df_nmf_meta.to_csv(os.path.join(SIM_DIR, "nmf_basis_characterization.csv"), index=False)
print("\n=== OPTION D: UNSUPERVISED LEARNED NMF SPATIAL BASIS (146 CAVITIES, ZERO ANATOMY RULES) ===")
print(df_nmf_meta.to_string(index=False))

optD_lm_weights = {
    "right": tuple(H_right_norm[k] for k in range(NMF_K)),
    "left":  tuple(H_left_norm[k]  for k in range(NMF_K)),
}


def project_landmark_weights_to_3d_grid(lm_pts, w_tuple, org_xyz, sp_mm, shape_zyx, k_nn=6, sigma_mm=4.0):
    nz, ny, nx = shape_zyx
    zz, yy, xx = np.meshgrid(
        org_xyz[2] + np.arange(nz) * sp_mm,
        org_xyz[1] + np.arange(ny) * sp_mm,
        org_xyz[0] + np.arange(nx) * sp_mm,
        indexing="ij"
    )
    dists, idx = cKDTree(lm_pts).query(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), k=k_nn)
    g_w = np.exp(-0.5 * (dists / sigma_mm) ** 2)
    g_sum = np.maximum(np.sum(g_w, axis=1), 1e-12)
    return [
        np.clip((np.sum(g_w * wf[idx], axis=1) / g_sum).reshape(shape_zyx), 0.0, 1.0).astype(np.float32)
        for wf in w_tuple
    ]


# %%
# %%
# =========================================================================
# 4. AUTOMATED MORPHOLOGY + PHYSICS-GUARDED 0.75 MM FITTERS (OPT A & OPT D)
# =========================================================================
S_GRID_1D = np.linspace(0.0, 3.0, 61)


def _damped_hyd_err(err, scale=HUBER_HYD_SCALE):
    """Linear near zero (strict CFD guard), logarithmically damped for extreme single-slice outliers."""
    return float(scale * np.log1p(abs(float(err)) / scale))


def prepare_shared_side_pkg(sdf_f, raw_g, rep_g, sp_mm):
    """Shared 0.75 mm hydraulic, strict evaluation, and boundary-tolerant optimization targets."""
    vox_mm3 = float(sp_mm ** 3)
    air0 = (sdf_f > 0.0)
    _, ys_r, _ = np.where(rep_g)
    y_lo, y_hi = (int(np.percentile(ys_r, 1)), int(np.percentile(ys_r, 99))) if len(ys_r) else (0, rep_g.shape[1] - 1)
    y_cho = int(round(y_lo + CHOANA_EXCL_YNORM * max(y_hi - y_lo, 1)))
    y_st  = np.unique(np.round(np.linspace(y_lo + 0.08 * (y_hi - y_lo), y_lo + 0.92 * (y_hi - y_lo), N_HYD_SLICES)).astype(int))

    occ_exact = rep_g & (~raw_g)
    occ_exact[:, y_cho:, :] = False
    occ_target  = (occ_exact | (ndimage.binary_dilation(occ_exact, iterations=1) & (~raw_g))) & air0
    open_raw    = air0 & raw_g
    # 1.5 mm (2-voxel) structural-offset dead-zone around true occlusions (matches ~1 mm 30-mode SSM RMS)
    occ_halo    = ndimage.binary_dilation(occ_exact, iterations=2)
    strict_open = open_raw & (~occ_halo)

    dh_raw, r_raw = coronal_hyd_vec(raw_g, sp_mm, y_st)
    _,      r_rep = coronal_hyd_vec(rep_g, sp_mm, y_st)
    dh_t2,  r_t2  = coronal_hyd_vec(air0,  sp_mm, y_st)

    v_raw = float(np.sum(raw_g)) * vox_mm3 / 1000.0
    v_rep = float(np.sum(rep_g)) * vox_mm3 / 1000.0
    v_t2  = float(np.sum(air0))  * vox_mm3 / 1000.0
    return {
        "sdf": sdf_f, "air0": air0, "raw": raw_g, "occ_exact": occ_exact,
        "occ_target": occ_target, "open_raw": open_raw, "strict_open": strict_open,
        "idx_occ": np.flatnonzero(occ_target),
        "idx_open": np.flatnonzero(open_raw),
        "idx_strict_open": np.flatnonzero(strict_open),
        "n_occ": int(np.sum(occ_target)),
        "n_open": max(int(np.sum(open_raw)), 1),
        "n_strict_open": max(int(np.sum(strict_open)), 1),
        "occ_mm3": float(np.sum(occ_exact)) * vox_mm3, "vox_mm3": vox_mm3, "sp_mm": sp_mm, "y_st": y_st,
        "dh_raw": dh_raw, "r_raw": r_raw, "r_rep": r_rep, "dh_t2": dh_t2, "r_t2": r_t2,
        "vol_raw_cm3": v_raw, "vol_rep_cm3": v_rep, "vol_t2_cm3": v_t2,
        "dR_true": max(0.0, float(np.log(max(r_raw, 1e-9) / max(r_rep, 1e-9)))),
        "dV_true": max(0.0, (v_rep - v_raw) / max(v_rep, 1e-6)),
        "dice_t2": dice_score(air0, raw_g),
    }


def eval_side_basis_sdf(sd, w_list, amp_vec):
    """Evaluates smoothed 0.75 mm SDF; returns strict (tp, fp) matching summarize_4pillar_metrics."""
    if sum(amp_vec) <= 0.04:
        return sd["air0"], sd["dh_t2"], sd["r_t2"], sd["vol_t2_cm3"], 0, 0
    eff = sd["sdf"].copy()
    for wk, ak in zip(w_list, amp_vec):
        if ak > 1e-4:
            eff -= float(ak) * wk
    air = smooth_sdf_6nbr(eff) > 0.0
    dh, r_val = coronal_hyd_vec(air, sd["sp_mm"], sd["y_st"])
    vol_cm3 = float(np.sum(air)) * sd["vox_mm3"] / 1000.0
    air_f = air.ravel()
    tp = int(np.count_nonzero(~air_f[sd["idx_occ"]]))
    fp = int(np.count_nonzero(~air_f[sd["idx_open"]]))
    return air, dh, r_val, vol_cm3, tp, fp


def summarize_4pillar_metrics(sr, sl, mr, ml):
    """Unchanged strict 4-pillar validation metrics against actual Raw CT."""
    ar_m, dhr, rr_t3, vr_t3, tpr, fpr = mr
    al_m, dhl, rl_t3, vl_t3, tpl, fpl = ml
    n_occ, n_op = sr["n_occ"] + sl["n_occ"], sr["n_open"] + sl["n_open"]
    occ_rec  = float((tpr + tpl) / n_occ) if n_occ > 0 else 1.0
    over_all = float((fpr + fpl) / max(n_op, 1))
    sp_raw   = split_rl(sr["r_raw"], sl["r_raw"])
    as_raw   = asym_rl(sr["vol_raw_cm3"], sl["vol_raw_cm3"])
    return occ_rec, over_all, {
        "LogR_Err_T2":  round(0.5 * (abs(np.log(max(sr["r_t2"], 1e-9) / max(sr["r_raw"], 1e-9))) + abs(np.log(max(sl["r_t2"], 1e-9) / max(sl["r_raw"], 1e-9)))), 4),
        "LogR_Err_T3":  round(0.5 * (abs(np.log(max(rr_t3, 1e-9)      / max(sr["r_raw"], 1e-9))) + abs(np.log(max(rl_t3, 1e-9)      / max(sl["r_raw"], 1e-9)))), 4),
        "Dh_MAE_T2":    round(0.5 * (float(np.mean(np.abs(sr["dh_t2"] - sr["dh_raw"]))) + float(np.mean(np.abs(sl["dh_t2"] - sl["dh_raw"])))), 3),
        "Dh_MAE_T3":    round(0.5 * (float(np.mean(np.abs(dhr - sr["dh_raw"])))         + float(np.mean(np.abs(dhl - sl["dh_raw"])))), 3),
        "Split_Err_T2": round(abs(split_rl(sr["r_t2"], sl["r_t2"]) - sp_raw), 4),
        "Split_Err_T3": round(abs(split_rl(rr_t3, rl_t3)           - sp_raw), 4),
        "Vol_Err_T2":   round(0.5 * (abs(sr["vol_t2_cm3"] - sr["vol_raw_cm3"]) + abs(sl["vol_t2_cm3"] - sl["vol_raw_cm3"])), 3),
        "Vol_Err_T3":   round(0.5 * (abs(vr_t3 - sr["vol_raw_cm3"])            + abs(vl_t3 - sl["vol_raw_cm3"])), 3),
        "Asym_Err_T2":  round(abs(asym_rl(sr["vol_t2_cm3"], sl["vol_t2_cm3"]) - as_raw), 4),
        "Asym_Err_T3":  round(abs(asym_rl(vr_t3, vl_t3)                       - as_raw), 4),
        "Dice_T2":      round(0.5 * (sr["dice_t2"] + sl["dice_t2"]), 4),
        "Dice_T3":      round(0.5 * (dice_score(ar_m, sr["raw"]) + dice_score(al_m, sl["raw"])), 4),
    }


def _build_mode_f1_index(sr, sl, w_r_list, w_l_list, min_occ_mm3=20.0):
    """Pre-indexes per-mode occlusion & strict-open voxels for fast sqrt(V_occ)-weighted mode F1."""
    active_modes = []
    for k in range(len(w_r_list)):
        sup_r = (w_r_list[k] >= 0.25)
        sup_l = (w_l_list[k] >= 0.25)
        ior = np.flatnonzero(sr["occ_target"] & sup_r)
        iol = np.flatnonzero(sl["occ_target"] & sup_l)
        n_k = len(ior) + len(iol)
        if n_k * sr["vox_mm3"] >= min_occ_mm3:
            active_modes.append((
                ior, np.flatnonzero(sr["strict_open"] & sup_r),
                iol, np.flatnonzero(sl["strict_open"] & sup_l),
                n_k, float(np.sqrt(n_k)),
            ))
    wt_sum = sum(m[5] for m in active_modes)
    return active_modes, wt_sum


def _eval_mode_f1(ar_f, al_f, active_modes, wt_sum):
    if wt_sum <= 1e-9:
        return 0.0
    acc = 0.0
    for ior, ipr, iol, ipl, n_k, w_k in active_modes:
        tp_k = int(np.count_nonzero(~ar_f[ior])) + int(np.count_nonzero(~al_f[iol]))
        fp_k = int(np.count_nonzero(~ar_f[ipr])) + int(np.count_nonzero(~al_f[ipl]))
        acc += w_k * (2.0 * tp_k / max(n_k + tp_k + fp_k, 1))
    return float(acc / wt_sum)


def fit_optionA_two_stage(sr, sl, wA_r, wA_l, psi_02):
    """Option A Two-Stage Fitter using the exact same boundary-tolerant & log-damped objective."""
    dS_true = split_rl(sr["r_raw"], sl["r_raw"]) - split_rl(sr["r_rep"], sl["r_rep"])

    def _part(sd, w_t):
        wt, wv, wr = w_t
        is_rf = (wr > wt) & (wr > wv) & (wr > 0.20)
        v_rs = float(np.sum(sd["occ_exact"] & (~is_rf))) * sd["vox_mm3"] / 1000.0
        z_m = {"turb": (wt >= wv) & (~is_rf) & (wt > 0.15), "valve": (wv > wt) & (~is_rf) & (wv > 0.15), "roof": is_rf}
        w_m = {"turb": wt, "valve": wv, "roof": wr}
        us = {}
        for zn in ("turb", "valve", "roof"):
            oz, op, wf = sd["occ_target"] & z_m[zn], sd["strict_open"] & z_m[zn], w_m[zn]
            tpc = np.searchsorted(np.sort(sd["sdf"][oz] / np.maximum(wf[oz], 1e-4)), S_GRID_1D, side="right") if np.any(oz) else np.zeros(len(S_GRID_1D))
            fpc = np.searchsorted(np.sort(sd["sdf"][op] / np.maximum(wf[op], 1e-4)), S_GRID_1D, side="right") if np.any(op) else np.zeros(len(S_GRID_1D))
            us[zn] = (tpc - SEED_LAM_FP * fpc) * sd["vox_mm3"] - 4.0 * (S_GRID_1D ** 2)
        return {
            "ior": np.flatnonzero(sd["occ_target"] & (~is_rf)), "ipr": np.flatnonzero(sd["strict_open"] & (~is_rf)),
            "iof": np.flatnonzero(sd["occ_target"] & is_rf),    "ipf": np.flatnonzero(sd["strict_open"] & is_rf),
            "n_occ_resp": int(np.sum(sd["occ_target"] & (~is_rf))), "n_occ_roof": int(np.sum(sd["occ_target"] & is_rf)),
            "n_open_resp": max(int(np.sum(sd["strict_open"] & (~is_rf))), 1),
            "dV_resp_true": min(0.45, v_rs / max(sd["vol_rep_cm3"], 1e-6)), "u_seed": us,
        }

    pr_p, pl_p = _part(sr, wA_r), _part(sl, wA_l)
    act_modes_all, wt_sum_all = _build_mode_f1_index(sr, sl, wA_r, wA_l)
    act_modes_rs,  wt_sum_rs  = _build_mode_f1_index(sr, sl, wA_r[:2], wA_l[:2])

    def _loss_a(pr, pl, stage="full"):
        mr = eval_side_basis_sdf(sr, wA_r, pr)
        ml = eval_side_basis_sdf(sl, wA_l, pl)
        ar, _, rr, vr, _, _ = mr; al, _, rl, vl, _, _ = ml
        ar_f, al_f = ar.ravel(), al.ravel()
        tpr_rs = int(np.count_nonzero(~ar_f[pr_p["ior"]])); fpr_rs = int(np.count_nonzero(~ar_f[pr_p["ipr"]]))
        tpl_rs = int(np.count_nonzero(~al_f[pl_p["ior"]])); fpl_rs = int(np.count_nonzero(~al_f[pl_p["ipr"]]))
        tpr_rf = int(np.count_nonzero(~ar_f[pr_p["iof"]])); fpr_rf = int(np.count_nonzero(~ar_f[pr_p["ipf"]]))
        tpl_rf = int(np.count_nonzero(~al_f[pl_p["iof"]])); fpl_rf = int(np.count_nonzero(~al_f[pl_p["ipf"]]))
        fp_st  = int(np.count_nonzero(~ar_f[sr["idx_strict_open"]])) + int(np.count_nonzero(~al_f[sl["idx_strict_open"]]))

        dR_r = max(0.0, float(np.log(max(rr, 1e-9) / max(sr["r_t2"], 1e-9))))
        dR_l = max(0.0, float(np.log(max(rl, 1e-9) / max(sl["r_t2"], 1e-9))))
        dV_r = max(0.0, (sr["vol_t2_cm3"] - vr) / max(sr["vol_t2_cm3"], 1e-6))
        dV_l = max(0.0, (sl["vol_t2_cm3"] - vl) / max(sl["vol_t2_cm3"], 1e-6))
        dS_s = split_rl(rr, rl) - split_rl(sr["r_t2"], sl["r_t2"])
        n_rs, n_rf = pr_p["n_occ_resp"] + pl_p["n_occ_resp"], pr_p["n_occ_roof"] + pl_p["n_occ_roof"]
        f1_rs = float(2.0 * (tpr_rs + tpl_rs) / max(n_rs + tpr_rs + tpl_rs + fpr_rs + fpl_rs, 1)) if n_rs > 0 else 0.0
        f1_rf = float(2.0 * (tpr_rf + tpl_rf) / max(n_rf + tpr_rf + tpl_rf + fpr_rf + fpl_rf, 1)) if n_rf > 0 else 0.0
        over_rs  = float((fpr_rs + fpl_rs) / max(pr_p["n_open_resp"] + pl_p["n_open_resp"], 1))
        over_all = float(fp_st / max(sr["n_strict_open"] + sl["n_strict_open"], 1))
        hyd_pen = (W_DR * 0.5 * (_damped_hyd_err(dR_r - sr["dR_true"]) + _damped_hyd_err(dR_l - sl["dR_true"]))
                   + W_DS * _damped_hyd_err(dS_s - dS_true))
        if stage == "resp":
            f1_m = _eval_mode_f1(ar_f, al_f, act_modes_rs, wt_sum_rs)
            loss = (hyd_pen + W_DV * 0.5 * (abs(dV_r - pr_p["dV_resp_true"]) + abs(dV_l - pl_p["dV_resp_true"]))
                    - W_F1_RESP * f1_rs - W_F1_MODE * f1_m + W_OVER * over_rs
                    + W_L2 * float(pr[0]**2 + pr[1]**2 + pl[0]**2 + pl[1]**2))
        else:
            f1_m = _eval_mode_f1(ar_f, al_f, act_modes_all, wt_sum_all)
            loss = (hyd_pen + W_DV * 0.5 * (abs(dV_r - sr["dV_true"]) + abs(dV_l - sl["dV_true"]))
                    - W_F1_RESP * f1_rs - W_F1_ROOF * f1_rf - W_F1_MODE * f1_m + W_OVER * over_all
                    + W_L2 * float(sum(x*x for x in pr) + sum(x*x for x in pl)))
        return loss, mr, ml

    loss_0 = _loss_a((0, 0, 0), (0, 0, 0), "full")[0]
    th_grid, a_c = np.arange(0, 185, 15, dtype=np.float64), np.linspace(0.0, 2.8, 57)
    best_th_g, best_a_g, best_ug = 90.0, [0.0, 0.0, 0.0], -1e12
    for th in th_grid:
        fr, fl = 0.5 * (1.0 + np.cos(np.radians(th))), 0.5 * (1.0 - np.cos(np.radians(th)))
        aa, uu = [], 0.0
        for zn in ("turb", "valve", "roof"):
            tc = np.interp(a_c * fr, S_GRID_1D, pr_p["u_seed"][zn]) + np.interp(a_c * fl, S_GRID_1D, pl_p["u_seed"][zn])
            ib = int(np.argmax(tc)); aa.append(float(a_c[ib]))
            if zn != "roof": uu += float(tc[ib])
        if uu > best_ug: best_ug, best_th_g, best_a_g = uu, float(th), aa

    th_psi = float(round(np.degrees(np.arccos(np.clip(psi_02, -1.0, 1.0))) / 5.0) * 5.0)
    fr_p, fl_p = 0.5 * (1.0 + np.cos(np.radians(th_psi))), 0.5 * (1.0 - np.cos(np.radians(th_psi)))
    a_psi = [float(a_c[int(np.argmax(np.interp(a_c * fr_p, S_GRID_1D, pr_p["u_seed"][zn]) + np.interp(a_c * fl_p, S_GRID_1D, pl_p["u_seed"][zn])))]) for zn in ("turb", "valve", "roof")]

    def _ev_rs(th, at, av):
        fr, fl = 0.5 * (1.0 + np.cos(np.radians(th))), 0.5 * (1.0 - np.cos(np.radians(th)))
        return _loss_a((at * fr, av * fr, 0.0), (at * fl, av * fl, 0.0), "resp")

    seeds = [(90.0, 0.0, 0.0), (0.0, 1.0, 0.3), (90.0, 0.9, 0.3), (180.0, 1.0, 0.3)]
    for sc in (0.40, 0.75, 1.15):
        seeds.append((th_psi,    min(2.8, a_psi[0] * sc),    min(2.8, a_psi[1] * sc)))
        seeds.append((best_th_g, min(2.8, best_a_g[0] * sc), min(2.8, best_a_g[1] * sc)))

    best_th, best_at, best_av, best_r = 90.0, 0.0, 0.0, _ev_rs(90.0, 0.0, 0.0)
    for ts, ats, avs in seeds[1:]:
        rc = _ev_rs(ts, ats, avs)
        if rc[0] < best_r[0] - 1e-6: best_th, best_at, best_av, best_r = ts, ats, avs, rc

    # Coarse 1D line-search per mode (breaks wall-thickness dead-zones) + local refinement
    for probe_v in (0.0, 0.40, 0.85, 1.35, 1.95, 2.55):
        rc = _ev_rs(best_th, probe_v, best_av)
        if rc[0] < best_r[0] - 1e-6: best_at, best_r = probe_v, rc
    for probe_v in (0.0, 0.35, 0.75, 1.25, 1.85):
        rc = _ev_rs(best_th, best_at, probe_v)
        if rc[0] < best_r[0] - 1e-6: best_av, best_r = probe_v, rc

    for step_seq in ((0.35, 0.15), (0.10, 0.05)):
        for stp in step_seq:
            for ax in (0, 1):
                for _ in range(8):
                    imp = False
                    for sgn in (-1.0, 1.0):
                        atc = float(np.clip(best_at + (sgn * stp if ax == 0 else 0.0), 0.0, 3.0))
                        avc = float(np.clip(best_av + (sgn * stp if ax == 1 else 0.0), 0.0, 3.0))
                        rc = _ev_rs(best_th, atc, avc)
                        if rc[0] < best_r[0] - 1e-6: best_at, best_av, best_r, imp = atc, avc, rc, True; break
                    if not imp: break
        if (best_at + best_av) >= 0.08:
            for thc in th_grid:
                rc = _ev_rs(float(thc), best_at, best_av)
                if rc[0] < best_r[0] - 1e-6: best_th, best_r = float(thc), rc
            for dth in (-10.0, -5.0, 5.0, 10.0):
                thc = float(np.clip(best_th + dth, 0.0, 180.0))
                rc = _ev_rs(thc, best_at, best_av)
                if rc[0] < best_r[0] - 1e-6: best_th, best_r = thc, rc

    def _ev_fl(th, at, av, ar):
        fr, fl = 0.5 * (1.0 + np.cos(np.radians(th))), 0.5 * (1.0 - np.cos(np.radians(th)))
        return _loss_a((at * fr, av * fr, ar * fr), (at * fl, av * fl, ar * fl), "full")

    best_ar, best_f = 0.0, _ev_fl(best_th, best_at, best_av, 0.0)
    roof_g = np.linspace(0.0, 2.6, 14)
    if (best_at + best_av) < 0.08:
        for thc in sorted({0.0, 45.0, 90.0, 135.0, 180.0, th_psi}):
            for arc in roof_g:
                rc = _ev_fl(thc, 0.0, 0.0, float(arc))
                if rc[0] < best_f[0] - 1e-6: best_th, best_ar, best_f = thc, float(arc), rc
    else:
        for arc in roof_g:
            rc = _ev_fl(best_th, best_at, best_av, float(arc))
            if rc[0] < best_f[0] - 1e-6: best_ar, best_f = float(arc), rc

    for stp in (0.15, 0.05):
        for ax in (0, 1, 2):
            for _ in range(4):
                imp = False
                for sgn in (-1.0, 1.0):
                    vv = [best_at, best_av, best_ar]; vv[ax] = float(np.clip(vv[ax] + sgn * stp, 0.0, 3.0))
                    rc = _ev_fl(best_th, *vv)
                    if rc[0] < best_f[0] - 1e-6: best_at, best_av, best_ar, best_f, imp = vv[0], vv[1], vv[2], rc, True; break
                if not imp: break

    if (best_at + best_av + best_ar) < 0.05:
        best_th, best_at, best_av, best_ar = 90.0, 0.0, 0.0, 0.0
        best_f = _ev_fl(90.0, 0.0, 0.0, 0.0)

    fr_f, fl_f = 0.5 * (1.0 + np.cos(np.radians(best_th))), 0.5 * (1.0 - np.cos(np.radians(best_th)))
    ind_r, ind_l, ind_f = [best_at * fr_f, best_av * fr_f, best_ar * fr_f], [best_at * fl_f, best_av * fl_f, best_ar * fl_f], best_f
    for stp in (0.25, 0.10):
        for si in (0, 1):
            for ax in (0, 1, 2):
                for sgn in (-1.0, 1.0):
                    prc, plc = list(ind_r), list(ind_l)
                    if si == 0: prc[ax] = float(np.clip(prc[ax] + sgn * stp, 0.0, 3.0))
                    else:       plc[ax] = float(np.clip(plc[ax] + sgn * stp, 0.0, 3.0))
                    rc = _loss_a(prc, plc, "full")
                    if rc[0] < ind_f[0] - 1e-6: ind_r, ind_l, ind_f = prc, plc, rc

    occ_rec, over_all, mdict = summarize_4pillar_metrics(sr, sl, best_f[1], best_f[2])
    ind_rec = float((ind_f[1][4] + ind_f[2][4]) / max(sr["n_occ"] + sl["n_occ"], 1)) if (sr["n_occ"] + sl["n_occ"]) > 0 else 1.0
    gain_r, gain_i = max(0.0, loss_0 - best_f[0]), max(0.0, loss_0 - ind_f[0])
    recip_eff = float(np.clip(gain_r / max(gain_i, 1e-6), 0.0, 1.0)) if gain_i > 0.015 else 1.0
    return {
        "recip": {
            "theta": int(round(best_th)), "turb": round(best_at, 2), "valve": round(best_av, 2), "roof": round(best_ar, 2),
            "occ_recall": round(occ_rec, 3), "over_erode": round(over_all, 3), "recip_eff": round(recip_eff, 3),
            "vol_r_sim": round(best_f[1][3], 2), "vol_r_raw": round(sr["vol_raw_cm3"], 2),
            "vol_l_sim": round(best_f[2][3], 2), "vol_l_raw": round(sl["vol_raw_cm3"], 2),
        },
        "indep": {
            "right": {"turb": round(ind_r[0], 2), "valve": round(ind_r[1], 2), "roof": round(ind_r[2], 2)},
            "left":  {"turb": round(ind_l[0], 2), "valve": round(ind_l[1], 2), "roof": round(ind_l[2], 2)},
        },
        "indep_recall": round(ind_rec, 3), "occ_mm3_r": round(sr["occ_mm3"], 1), "occ_mm3_l": round(sl["occ_mm3"], 1),
        "metrics": mdict,
    }


def fit_optionD_nmf(sr, sl, wD_r, wD_l, w_enc_r, w_enc_l, psi_02):
    """
    Organ-Agnostic Automated Fitter for Option D (K unsupervised NMF modes):
      - Boundary-tolerant strict_open guard (1.5 mm structural-SSM dead-zone)
      - Mode-stratified sqrt(V_occ)-weighted F1 (captures both dominant windows & minor roof notches)
      - Log-damped hydraulic safety + coarse 1D line-search per mode to cross SDF wall thickness
    """
    K = len(wD_r)
    dS_true = split_rl(sr["r_raw"], sl["r_raw"]) - split_rl(sr["r_rep"], sl["r_rep"])
    act_modes, wt_sum = _build_mode_f1_index(sr, sl, wD_r, wD_l)

    def _loss_d(pr, pl):
        mr = eval_side_basis_sdf(sr, wD_r, pr)
        ml = eval_side_basis_sdf(sl, wD_l, pl)
        ar, _, rr, vr, tpr, _ = mr
        al, _, rl, vl, tpl, _ = ml
        ar_f, al_f = ar.ravel(), al.ravel()
        fp_st = int(np.count_nonzero(~ar_f[sr["idx_strict_open"]])) + int(np.count_nonzero(~al_f[sl["idx_strict_open"]]))

        dR_r = max(0.0, float(np.log(max(rr, 1e-9) / max(sr["r_t2"], 1e-9))))
        dR_l = max(0.0, float(np.log(max(rl, 1e-9) / max(sl["r_t2"], 1e-9))))
        dV_r = max(0.0, (sr["vol_t2_cm3"] - vr) / max(sr["vol_t2_cm3"], 1e-6))
        dV_l = max(0.0, (sl["vol_t2_cm3"] - vl) / max(sl["vol_t2_cm3"], 1e-6))
        dS_s = split_rl(rr, rl) - split_rl(sr["r_t2"], sl["r_t2"])

        n_occ   = sr["n_occ"] + sl["n_occ"]
        f1_glob = float(2.0 * (tpr + tpl) / max(n_occ + tpr + tpl + fp_st, 1)) if n_occ > 0 else 0.0
        f1_mode = _eval_mode_f1(ar_f, al_f, act_modes, wt_sum)
        ov_st   = float(fp_st / max(sr["n_strict_open"] + sl["n_strict_open"], 1))

        val = (
            W_DR * 0.5 * (_damped_hyd_err(dR_r - sr["dR_true"]) + _damped_hyd_err(dR_l - sl["dR_true"]))
            + W_DS * _damped_hyd_err(dS_s - dS_true)
            + W_DV * 0.5 * (abs(dV_r - sr["dV_true"]) + abs(dV_l - sl["dV_true"]))
            - W_F1_NMF * f1_glob
            - W_F1_MODE * f1_mode
            + W_OVER * ov_st
            + W_L2 * float(sum(x * x for x in pr) + sum(x * x for x in pl))
        )
        return val, mr, ml

    def _ev_rec(th, amps):
        fr, fl = 0.5 * (1.0 + np.cos(np.radians(th))), 0.5 * (1.0 - np.cos(np.radians(th)))
        return _loss_d([a * fr for a in amps], [a * fl for a in amps])

    zeros_k = [0.0] * K
    best_th, best_amps = 90.0, list(zeros_k)
    best_res = _ev_rec(90.0, zeros_k)
    loss_0 = best_res[0]

    # Data-driven NMF encoding seeds (no anatomy heuristics)
    sr_sum, sl_sum = float(np.sum(w_enc_r)), float(np.sum(w_enc_l))
    psi_nmf = (sr_sum - sl_sum) / max(sr_sum + sl_sum + 0.15, 1e-6)
    th_nmf  = float(round(np.degrees(np.arccos(np.clip(psi_nmf, -1.0, 1.0))) / 5.0) * 5.0)
    th_psi  = float(round(np.degrees(np.arccos(np.clip(psi_02,  -1.0, 1.0))) / 5.0) * 5.0)
    w_pk = np.maximum(w_enc_r, w_enc_l)
    w_u  = w_pk / max(float(np.max(w_pk)), 1e-6) if float(np.max(w_pk)) > 1e-6 else np.ones(K) / K

    seeds = [(0.0, [0.75] * K), (90.0, [0.60] * K), (180.0, [0.75] * K)]
    for sc in (0.50, 1.00, 1.60, 2.20):
        vec_s = [float(np.clip(sc * u, 0.0, 3.0)) for u in w_u]
        seeds.append((th_nmf, vec_s))
        if abs(th_psi - th_nmf) >= 10.0:
            seeds.append((th_psi, vec_s))

    for ts, avs in seeds:
        rc = _ev_rec(ts, avs)
        if rc[0] < best_res[0] - 1e-6:
            best_th, best_amps, best_res = ts, list(avs), rc

    # Round 1: Coarse 1D line-search per mode (jumps across SDF wall-thickness dead-zones) -> full phase sweep
    th_grid = np.arange(0, 185, 15, dtype=np.float64)
    line_probes = (0.0, 0.35, 0.75, 1.25, 1.85, 2.45)
    for _pass in range(2):
        for k in range(K):
            for pv in line_probes:
                ac = list(best_amps); ac[k] = pv
                rc = _ev_rec(best_th, ac)
                if rc[0] < best_res[0] - 1e-6:
                    best_amps, best_res = ac, rc
        if sum(best_amps) >= 0.08:
            for thc in th_grid:
                rc = _ev_rec(float(thc), best_amps)
                if rc[0] < best_res[0] - 1e-6:
                    best_th, best_res = float(thc), rc

    # Round 2: Multi-scale coordinate refinement + fine 5-deg phase polish
    for step_seq in ((0.35, 0.15), (0.10, 0.05)):
        for stp in step_seq:
            for k in range(K):
                for _ in range(8):
                    imp = False
                    for sgn in (-1.0, 1.0):
                        ac = list(best_amps); ac[k] = float(np.clip(ac[k] + sgn * stp, 0.0, 3.0))
                        rc = _ev_rec(best_th, ac)
                        if rc[0] < best_res[0] - 1e-6:
                            best_amps, best_res, imp = ac, rc, True; break
                    if not imp:
                        break
        if sum(best_amps) >= 0.08:
            for dth in (-15.0, -10.0, -5.0, 5.0, 10.0, 15.0):
                thc = float(np.clip(best_th + dth, 0.0, 180.0))
                rc = _ev_rec(thc, best_amps)
                if rc[0] < best_res[0] - 1e-6:
                    best_th, best_res = thc, rc

    if sum(best_amps) < 0.05:
        best_th, best_amps = 90.0, list(zeros_k)
        best_res = _ev_rec(90.0, zeros_k)

    # Unconstrained Independent R/L benchmark (2K parameters)
    fr_f, fl_f = 0.5 * (1.0 + np.cos(np.radians(best_th))), 0.5 * (1.0 - np.cos(np.radians(best_th)))
    ind_r, ind_l, ind_res = [a * fr_f for a in best_amps], [a * fl_f for a in best_amps], best_res
    for stp in (0.30, 0.10):
        for si in (0, 1):
            for k in range(K):
                for sgn in (-1.0, 1.0):
                    prc, plc = list(ind_r), list(ind_l)
                    if si == 0: prc[k] = float(np.clip(prc[k] + sgn * stp, 0.0, 3.0))
                    else:       plc[k] = float(np.clip(plc[k] + sgn * stp, 0.0, 3.0))
                    rc = _loss_d(prc, plc)
                    if rc[0] < ind_res[0] - 1e-6:
                        ind_r, ind_l, ind_res = prc, plc, rc

    occ_rec, over_all, mdict = summarize_4pillar_metrics(sr, sl, best_res[1], best_res[2])
    ind_rec = float((ind_res[1][4] + ind_res[2][4]) / max(sr["n_occ"] + sl["n_occ"], 1)) if (sr["n_occ"] + sl["n_occ"]) > 0 else 1.0
    gain_r, gain_i = max(0.0, loss_0 - best_res[0]), max(0.0, loss_0 - ind_res[0])
    recip_eff = float(np.clip(gain_r / max(gain_i, 1e-6), 0.0, 1.0)) if gain_i > 0.015 else 1.0
    return {
        "recip": {
            "theta": int(round(best_th)), "amps": [round(float(a), 2) for a in best_amps],
            "occ_recall": round(occ_rec, 3), "over_erode": round(over_all, 3), "recip_eff": round(recip_eff, 3),
            "vol_r_sim": round(best_res[1][3], 2), "vol_r_raw": round(sr["vol_raw_cm3"], 2),
            "vol_l_sim": round(best_res[2][3], 2), "vol_l_raw": round(sl["vol_raw_cm3"], 2),
        },
        "indep": {"right": [round(float(a), 2) for a in ind_r], "left": [round(float(a), 2) for a in ind_l]},
        "indep_recall": round(ind_rec, 3), "occ_mm3_r": round(sr["occ_mm3"], 1), "occ_mm3_l": round(sl["occ_mm3"], 1),
        "metrics": mdict,
    }


# %%
# =========================================================================
# 5. STREAMING 74-MODEL OPTION A vs. OPTION D ABLATION & 4-PANEL FIGURE
# =========================================================================
# Pre-decimate Genus-0 reference scaffolds ONCE (identical topology across all 74 models)
_disp_scaffolds = {}
for _d, _max_pts, _pct in (("right", 3400, 0.28), ("left", 3400, 0.28), ("pharynx", 1400, 0.22)):
    _ref_id = PREFERRED_REFS[_d]
    _m_ref = sw.Mesh(os.path.join(FINAL_DIR, f"_iso_ref_{_ref_id}_{_d}.vtk"))
    if _m_ref.numPoints() > _max_pts:
        _m_ref.remeshPercent(percentage=_pct, adaptivity=0.0)
    _rv_d = np.array(_m_ref.points(), dtype=np.float64)
    _rf_d = np.array(_m_ref.faces(), dtype=np.int64)
    del _m_ref
    _c0, _c1 = dom_slices[_d]
    _disp_scaffolds[_d] = (
        _rv_d, _rf_d, dom_clouds[_d][subj_to_idx[_ref_id]],
        float(TPS_SMOOTHING_BY_DOM[_d]), _c0, _c1
    )

# Shared triangle connectivity for Hybrid TPS cavities (packed ONCE globally in HTML)
_tps_cav_faces_pack = {}
for _d in CAV_DOMS:
    _rv_d, _rf_d = _disp_scaffolds[_d][0], _disp_scaffolds[_d][1]
    _u16 = (len(_rv_d) < 65535)
    _tps_cav_faces_pack[_d] = {
        "nv": int(len(_rv_d)),
        "f": gz_b64(_rf_d, "<u2" if _u16 else "<u4"),
        "f16": _u16,
    }
_tps_cav_nv_sig = [int(len(_disp_scaffolds["right"][0])), int(len(_disp_scaffolds["left"][0]))]


def _warp_disp_domain_30mode(z_vec, dom):
    rv, rf, ref_ctrl, sm, c0, c1 = _disp_scaffolds[dom]
    tar_ctrl = z_vec[c0:c1].reshape(-1, 3)
    rbf = RBFInterpolator(ref_ctrl, tar_ctrl - ref_ctrl, kernel="thin_plate_spline", smoothing=sm)
    return rv + rbf(rv), rf


def pack_morphed_pharynx_30mode(z_vec):
    v_p, f_p = _warp_disp_domain_30mode(z_vec, "pharynx")
    return pack_mesh_gz(v_p, f_p)


def pack_morphed_cav_verts_30mode(z_vec):
    """Packs only quantized int16 vertices for Right/Left TPS cavities (faces stored once globally)."""
    out = {}
    for d in CAV_DOMS:
        v_d, _ = _warp_disp_domain_30mode(z_vec, d)
        c_off = np.mean(v_d, axis=0)
        out[d] = {"nv": int(len(v_d)), "c": [round(float(x), 3) for x in c_off], "v": gz_q16(v_d - c_off)}
    return out


def pack_raw_ct_pharynx(subj_id):
    raw_im = sitk.ReadImage(find_raw_nrrd(subj_id, "pharynx"))
    rv_z, rf_mc, _, _ = sk_measure.marching_cubes(
        (sitk.GetArrayFromImage(raw_im) > 0).astype(np.uint8),
        level=0.5, step_size=RAW_MC_STEP_SIZE
    )
    return pack_mesh_gz(zyx_to_phys_lps(rv_z, raw_im), rf_mc)


def build_browser_cavity_pack(v_d, f_d, lm_d, dom):
    """Directly computes crisp browser SDF at BROWSER_SDF_SP_MM + Option A & D weight grids."""
    sdf_b, _, org_b, shp_b = mesh_to_signed_distance_field(v_d, f_d, BROWSER_SDF_SP_MM, pad_mm=4.2)
    n_wb   = np.ceil(np.array([shp_b[2], shp_b[1], shp_b[0]]) * (BROWSER_SDF_SP_MM / BROWSER_WT_SP_MM)).astype(int) + 1
    shp_wb = (int(n_wb[2]), int(n_wb[1]), int(n_wb[0]))
    all_wb = project_landmark_weights_to_3d_grid(lm_d, optA_lm_weights[dom] + optD_lm_weights[dom], org_b, BROWSER_WT_SP_MM, shp_wb)
    sdf_q  = np.clip(np.round((sdf_b / BROWSER_SDF_CLAMP_MM) * 127.0), -127, 127).astype(np.int8)
    return {
        "org": [round(float(x), 3) for x in org_b], "sp": BROWSER_SDF_SP_MM,
        "shp": [int(shp_b[2]), int(shp_b[1]), int(shp_b[0])], "clamp": BROWSER_SDF_CLAMP_MM,
        "sdf": gz_b64(sdf_q, np.int8), "w_sp": BROWSER_WT_SP_MM,
        "w_shp": [int(shp_wb[2]), int(shp_wb[1]), int(shp_wb[0])],
        "wt": gz_b64(np.round(all_wb[0] * 255.0), np.uint8),
        "wv": gz_b64(np.round(all_wb[1] * 255.0), np.uint8),
        "wr": gz_b64(np.round(all_wb[2] * 255.0), np.uint8),
        "wn": [gz_b64(np.round(wk * 255.0), np.uint8) for wk in all_wb[3:]],
    }


nc_csv = os.path.join(NC_DIR, "nasal_cycle_subject_states.csv")
df_nc_ref = pd.read_csv(nc_csv).set_index("Subject") if os.path.exists(nc_csv) else None

std_vf = warp_z_to_meshes(z_mean)
build_queue = [("STANDARD_MODEL", "Standard Model (0 SD Mean Airway)", z_mean)]
for sid in valid_subjs:
    i_s = subj_to_idx[sid]
    z_30 = z_mean + scores_mm[i_s, :K_recon] @ Vt[:K_recon]
    st_lbl = str(df_nc_ref.loc[sid, "NC_State"]) if (df_nc_ref is not None and sid in df_nc_ref.index) else "Cohort"
    build_queue.append((sid, f"{sid} ({st_lbl})", z_30))

ablation_rows = []
t0_all = time.time()
print(f"\n--- PROCESSING ALL {len(build_queue)} MODELS (CACHE: {SUBJ_CACHE} | "
      f"WebSDF={BROWSER_SDF_SP_MM}mm ±{BROWSER_SDF_CLAMP_MM}mm | HybridTPS={ENABLE_HYBRID_TPS_NEUTRAL}) ---")

for idx_m, (mid, disp_lbl, z_vec) in enumerate(build_queue, start=1):
    is_real = (mid != "STANDARD_MODEL")
    v4_path = os.path.join(SUBJ_CACHE, f"{mid}.json")
    v3_path = os.path.join(PREV_CACHE, f"{mid}.json")

    if os.path.exists(v4_path) and not FORCE_REBUILD_CACHE:
        with open(v4_path, "r", encoding="utf-8") as fp:
            entry = json.load(fp)

        # Display-only auto-upgrades (zero re-fitting of 0.75 mm Option A / Option D parameters!)
        need_phx = not entry.get("pharynx_split_v2", False)
        need_tps = ENABLE_HYBRID_TPS_NEUTRAL and (entry.get("tps_cav_nv") != _tps_cav_nv_sig)
        cur_c0   = entry["cavities"]["right"]
        need_sdf = (abs(float(cur_c0["sp"]) - BROWSER_SDF_SP_MM) > 1e-3 or
                    abs(float(cur_c0["clamp"]) - BROWSER_SDF_CLAMP_MM) > 1e-3)

        need_phx   = not entry.get("pharynx_split_v2", False)
        need_tps   = ENABLE_HYBRID_TPS_NEUTRAL and (entry.get("tps_cav_nv") != _tps_cav_nv_sig)
        cur_c0     = entry["cavities"]["right"]
        need_sdf   = (abs(float(cur_c0["sp"]) - BROWSER_SDF_SP_MM) > 1e-3 or
                      abs(float(cur_c0["clamp"]) - BROWSER_SDF_CLAMP_MM) > 1e-3)
        need_refit = REFIT_PARAMS_ONLY and is_real

        if need_phx or need_tps or need_sdf or need_refit:
            if need_phx:
                entry["pharynx"] = pack_morphed_pharynx_30mode(z_vec)
                if is_real and entry.get("raw_meshes") is not None:
                    entry["raw_meshes"]["pharynx"] = pack_raw_ct_pharynx(mid)
                entry["pharynx_split_v2"] = True
            if need_tps:
                entry["tps_cav"]    = pack_morphed_cav_verts_30mode(z_vec)
                entry["tps_cav_nv"] = _tps_cav_nv_sig
            if need_sdf or need_refit:
                vf_m = std_vf if not is_real else warp_z_to_meshes(z_vec)
                if need_sdf:
                    for d in CAV_DOMS:
                        c0, c1 = dom_slices[d]
                        entry["cavities"][d] = build_browser_cavity_pack(vf_m[d][0], vf_m[d][1], z_vec[c0:c1].reshape(-1, 3), d)
                if need_refit:
                    shared_pkgs, wA_fit_map, wD_fit_map = {}, {}, {}
                    for d in CAV_DOMS:
                        v_d, f_d = vf_m[d]
                        c0, c1 = dom_slices[d]
                        lm_d = z_vec[c0:c1].reshape(-1, 3)
                        sdf_fit, _, org_fit, shp_fit = mesh_to_signed_distance_field(v_d, f_d, FIT_SDF_SP_MM, pad_mm=4.2)
                        n_wf   = np.ceil(np.array([shp_fit[2], shp_fit[1], shp_fit[0]]) * (FIT_SDF_SP_MM / FIT_WT_SP_MM)).astype(int) + 1
                        shp_wf = (int(n_wf[2]), int(n_wf[1]), int(n_wf[0]))
                        all_wf = project_landmark_weights_to_3d_grid(lm_d, optA_lm_weights[d] + optD_lm_weights[d], org_fit, FIT_WT_SP_MM, shp_wf)
                        wA_fit_map[d] = [resample_field_trilinear(wk, org_fit, FIT_WT_SP_MM, org_fit, FIT_SDF_SP_MM, shp_fit, cval=0.0) for wk in all_wf[:3]]
                        wD_fit_map[d] = [resample_field_trilinear(wk, org_fit, FIT_WT_SP_MM, org_fit, FIT_SDF_SP_MM, shp_fit, cval=0.0) for wk in all_wf[3:]]
                        raw_g = resample_nrrd_to_grid(find_raw_nrrd(mid, d), org_fit, FIT_SDF_SP_MM, shp_fit)
                        rep_g = resample_nrrd_to_grid(os.path.join(OPT_DIR, f"{mid}_{d}_repaired.nrrd"), org_fit, FIT_SDF_SP_MM, shp_fit)
                        shared_pkgs[d] = prepare_shared_side_pkg(sdf_fit, raw_g, rep_g, FIT_SDF_SP_MM)
                    i_s = subj_to_idx[mid]
                    entry["fit_a"] = fit_optionA_two_stage(shared_pkgs["right"], shared_pkgs["left"], wA_fit_map["right"], wA_fit_map["left"], entry["psi"])
                    entry["fit_d"] = fit_optionD_nmf(shared_pkgs["right"], shared_pkgs["left"], wD_fit_map["right"], wD_fit_map["left"], W_nmf_r[i_s], W_nmf_l[i_s], entry["psi"])
                    del shared_pkgs, wA_fit_map, wD_fit_map
                if is_real:
                    del vf_m
            with open(v4_path, "w", encoding="utf-8") as fp:
                json.dump(entry, fp)
    else:
        v3_ent = None
        if REUSE_V3_OPTION_A and os.path.exists(v3_path):
            with open(v3_path, "r", encoding="utf-8") as fp_v3:
                v3_ent = json.load(fp_v3)

        vf_m = std_vf if not is_real else warp_z_to_meshes(z_vec)
        nc_state, i_nc_val, psi_val = "Neutral_Baseline", 0.0, 0.0
        if is_real and df_nc_ref is not None and mid in df_nc_ref.index:
            nc_state = str(df_nc_ref.loc[mid, "NC_State"])
            i_nc_val = round(float(df_nc_ref.loc[mid, "I_NC_Intensity"]), 3)
            psi_val  = round(float(df_nc_ref.loc[mid, "Psi_NC_Laterality"]), 3)

        entry = {
            "id": mid, "label": disp_lbl, "is_real": is_real,
            "nc_state": nc_state, "i_nc": i_nc_val, "psi": psi_val,
            "pharynx": pack_morphed_pharynx_30mode(z_vec), "pharynx_split_v2": True,
            "tps_cav": pack_morphed_cav_verts_30mode(z_vec) if ENABLE_HYBRID_TPS_NEUTRAL else None,
            "tps_cav_nv": _tps_cav_nv_sig if ENABLE_HYBRID_TPS_NEUTRAL else None,
            "cavities": {}, "raw_meshes": None, "fit_a": None, "fit_d": None,
        }

        shared_pkgs, wA_fit_map, wD_fit_map, raw_meshes_pack = {}, {}, {}, {}

        for d in CAV_DOMS:
            v_d, f_d = vf_m[d]
            c0, c1 = dom_slices[d]
            lm_d = z_vec[c0:c1].reshape(-1, 3)

            # Browser display pack (reuse v3 only if grid spacing & clamp match current toggle)
            reuse_v3_cav = (
                v3_ent is not None and d in v3_ent.get("cavities", {})
                and abs(float(v3_ent["cavities"][d]["sp"]) - BROWSER_SDF_SP_MM) < 1e-3
                and abs(float(v3_ent["cavities"][d]["clamp"]) - BROWSER_SDF_CLAMP_MM) < 1e-3
            )
            if reuse_v3_cav:
                cav_rec = dict(v3_ent["cavities"][d])
                org_b   = np.array(cav_rec["org"], dtype=np.float64)
                shp_wb  = (int(cav_rec["w_shp"][2]), int(cav_rec["w_shp"][1]), int(cav_rec["w_shp"][0]))
                wn_wb   = project_landmark_weights_to_3d_grid(lm_d, optD_lm_weights[d], org_b, float(cav_rec["w_sp"]), shp_wb)
                cav_rec["wn"] = [gz_b64(np.round(wk * 255.0), np.uint8) for wk in wn_wb]
                entry["cavities"][d] = cav_rec
            else:
                entry["cavities"][d] = build_browser_cavity_pack(v_d, f_d, lm_d, d)

            # High-res 0.75 mm scientific fitting targets (always identical regardless of browser toggles)
            if is_real:
                raw_p = find_raw_nrrd(mid, d)
                rep_p = os.path.join(OPT_DIR, f"{mid}_{d}_repaired.nrrd")
                if v3_ent is None or not v3_ent.get("raw_meshes"):
                    raw_im = sitk.ReadImage(raw_p)
                    rv_z, rf_mc, _, _ = sk_measure.marching_cubes((sitk.GetArrayFromImage(raw_im) > 0).astype(np.uint8), level=0.5, step_size=RAW_MC_STEP_SIZE)
                    raw_meshes_pack[d] = pack_mesh_gz(zyx_to_phys_lps(rv_z, raw_im), rf_mc)

                sdf_fit, _, org_fit, shp_fit = mesh_to_signed_distance_field(v_d, f_d, FIT_SDF_SP_MM, pad_mm=4.2)
                n_wf   = np.ceil(np.array([shp_fit[2], shp_fit[1], shp_fit[0]]) * (FIT_SDF_SP_MM / FIT_WT_SP_MM)).astype(int) + 1
                shp_wf = (int(n_wf[2]), int(n_wf[1]), int(n_wf[0]))
                if v3_ent is not None and v3_ent.get("fit"):
                    wn_c = project_landmark_weights_to_3d_grid(lm_d, optD_lm_weights[d], org_fit, FIT_WT_SP_MM, shp_wf)
                    wD_fit_map[d] = [resample_field_trilinear(wk, org_fit, FIT_WT_SP_MM, org_fit, FIT_SDF_SP_MM, shp_fit, cval=0.0) for wk in wn_c]
                else:
                    all_wf = project_landmark_weights_to_3d_grid(lm_d, optA_lm_weights[d] + optD_lm_weights[d], org_fit, FIT_WT_SP_MM, shp_wf)
                    wA_fit_map[d] = [resample_field_trilinear(wk, org_fit, FIT_WT_SP_MM, org_fit, FIT_SDF_SP_MM, shp_fit, cval=0.0) for wk in all_wf[:3]]
                    wD_fit_map[d] = [resample_field_trilinear(wk, org_fit, FIT_WT_SP_MM, org_fit, FIT_SDF_SP_MM, shp_fit, cval=0.0) for wk in all_wf[3:]]

                raw_g = resample_nrrd_to_grid(raw_p, org_fit, FIT_SDF_SP_MM, shp_fit)
                rep_g = resample_nrrd_to_grid(rep_p, org_fit, FIT_SDF_SP_MM, shp_fit)
                shared_pkgs[d] = prepare_shared_side_pkg(sdf_fit, raw_g, rep_g, FIT_SDF_SP_MM)

        if is_real:
            rm_src = dict(v3_ent["raw_meshes"]) if (v3_ent is not None and v3_ent.get("raw_meshes")) else raw_meshes_pack
            rm_src["pharynx"] = pack_raw_ct_pharynx(mid)
            entry["raw_meshes"] = rm_src

            if v3_ent is not None and v3_ent.get("fit"):
                entry["fit_a"] = v3_ent["fit"]
            else:
                entry["fit_a"] = fit_optionA_two_stage(shared_pkgs["right"], shared_pkgs["left"], wA_fit_map["right"], wA_fit_map["left"], psi_val)
            i_s = subj_to_idx[mid]
            entry["fit_d"] = fit_optionD_nmf(shared_pkgs["right"], shared_pkgs["left"], wD_fit_map["right"], wD_fit_map["left"], W_nmf_r[i_s], W_nmf_l[i_s], psi_val)
        else:
            entry["fit_a"] = {
                "recip": {"theta": 0, "turb": 1.40, "valve": 0.70, "roof": 0.55, "occ_recall": 1.0, "over_erode": 0.0, "recip_eff": 1.0,
                          "vol_r_sim": 0.0, "vol_r_raw": 0.0, "vol_l_sim": 0.0, "vol_l_raw": 0.0},
                "indep": {"right": {"turb": 1.40, "valve": 0.70, "roof": 0.55}, "left": {"turb": 0.0, "valve": 0.0, "roof": 0.0}},
                "indep_recall": 1.0, "occ_mm3_r": 0.0, "occ_mm3_l": 0.0, "metrics": {},
            }
            entry["fit_d"] = {
                "recip": {"theta": 0, "amps": [1.0] * NMF_K, "occ_recall": 1.0, "over_erode": 0.0, "recip_eff": 1.0,
                          "vol_r_sim": 0.0, "vol_r_raw": 0.0, "vol_l_sim": 0.0, "vol_l_raw": 0.0},
                "indep": {"right": [1.0] * NMF_K, "left": [0.0] * NMF_K},
                "indep_recall": 1.0, "occ_mm3_r": 0.0, "occ_mm3_l": 0.0, "metrics": {},
            }

        with open(v4_path, "w", encoding="utf-8") as fp:
            json.dump(entry, fp)
        del shared_pkgs, wA_fit_map, wD_fit_map, raw_meshes_pack, v3_ent
        if is_real:
            del vf_m

    if is_real:
        fa, fd = entry["fit_a"], entry["fit_d"]
        ra, rd, ma, md = fa["recip"], fd["recip"], fa["metrics"], fd["metrics"]
        ablation_rows.append({
            "Subject": mid, "NC_State": entry["nc_state"], "I_NC": entry["i_nc"], "Psi_NC": entry["psi"],
            "Occ_R_mm3": fa["occ_mm3_r"], "Occ_L_mm3": fa["occ_mm3_l"],
            "A_Theta": ra["theta"], "A_Cos": round(float(np.cos(np.radians(ra["theta"]))), 3),
            "A_Turb": ra["turb"], "A_Valve": ra["valve"], "A_Roof": ra["roof"],
            "A_Recall": ra["occ_recall"], "A_Indep_Rec": fa["indep_recall"], "A_Over": ra["over_erode"], "A_RecipEff": ra["recip_eff"],
            "T2_LogR": ma["LogR_Err_T2"], "A_LogR": ma["LogR_Err_T3"], "D_LogR": md["LogR_Err_T3"],
            "T2_Dh": ma["Dh_MAE_T2"],     "A_Dh": ma["Dh_MAE_T3"],     "D_Dh": md["Dh_MAE_T3"],
            "T2_Split": ma["Split_Err_T2"], "A_Split": ma["Split_Err_T3"], "D_Split": md["Split_Err_T3"],
            "T2_Asym": ma["Asym_Err_T2"], "A_Asym": ma["Asym_Err_T3"], "D_Asym": md["Asym_Err_T3"],
            "T2_Vol": ma["Vol_Err_T2"],   "A_Vol": ma["Vol_Err_T3"],   "D_Vol": md["Vol_Err_T3"],
            "T2_Dice": ma["Dice_T2"],     "A_Dice": ma["Dice_T3"],     "D_Dice": md["Dice_T3"],
            "D_Theta": rd["theta"], "D_Cos": round(float(np.cos(np.radians(rd["theta"]))), 3),
            "D_Amps": "/".join(f"{x:.1f}" for x in rd["amps"]),
            "D_Recall": rd["occ_recall"], "D_Indep_Rec": fd["indep_recall"], "D_Over": rd["over_erode"], "D_RecipEff": rd["recip_eff"],
        })

    del entry
    if idx_m % 5 == 0 or idx_m == len(build_queue):
        gc.collect()
        print(f"  [{idx_m:2d}/{len(build_queue)}] Ready through {mid} ({time.time() - t0_all:.1f}s elapsed)")

# --- HEAD-TO-HEAD ABLATION SCORECARD ---
df_ab = pd.DataFrame(ablation_rows)
act   = df_ab[(df_ab["Occ_R_mm3"] + df_ab["Occ_L_mm3"]) >= 80.0]
unil  = df_ab[df_ab["NC_State"].isin(["Right_Congested", "Left_Congested"])]
r_ph_A = float(pearsonr(unil["A_Cos"], unil["Psi_NC"])[0]) if len(unil) > 5 else 0.0
r_ph_D = float(pearsonr(unil["D_Cos"], unil["Psi_NC"])[0]) if len(unil) > 5 else 0.0
hemi_A = 100.0 * float(np.mean(((unil["NC_State"] == "Right_Congested") & (unil["A_Theta"] < 90)) | ((unil["NC_State"] == "Left_Congested") & (unil["A_Theta"] > 90))))
hemi_D = 100.0 * float(np.mean(((unil["NC_State"] == "Right_Congested") & (unil["D_Theta"] < 90)) | ((unil["NC_State"] == "Left_Congested") & (unil["D_Theta"] > 90))))


def _fmt_p(v1, v2):
    if not np.any(np.abs(v1 - v2) > 1e-9):
        return "1.000"
    p = float(wilcoxon(v1, v2)[1])
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


sc_rows = []
for lbl, c2, cA, cD in [
    ("Log Hydraulic Resistance Error", "T2_LogR",  "A_LogR",  "D_LogR"),
    ("Coronal D_h Profile MAE [mm]",   "T2_Dh",    "A_Dh",    "D_Dh"),
    ("Bilateral Airflow Split Error",  "T2_Split", "A_Split", "D_Split"),
    ("Bilateral Volume Asym Error",    "T2_Asym",  "A_Asym",  "D_Asym"),
    ("Mean Cavity Volume Error [cm³]", "T2_Vol",   "A_Vol",   "D_Vol"),
    ("Global 3D Airway Dice",          "T2_Dice",  "A_Dice",  "D_Dice"),
]:
    m2, mA, mD = float(act[c2].mean()), float(act[cA].mean()), float(act[cD].mean())
    sc_rows.append({
        f"Metric (Active n={len(act)})": lbl, "Tier2_SSM30": round(m2, 4),
        "OptA_Anat3": round(mA, 4), "A_vs_T2": f"{100*(mA-m2)/max(m2,1e-9):+.1f}%",
        f"OptD_NMF{NMF_K}": round(mD, 4), "D_vs_T2": f"{100*(mD-m2)/max(m2,1e-9):+.1f}%",
        "p(D_vs_T2)": _fmt_p(act[c2].values, act[cD].values),
        "p(D_vs_A)":  _fmt_p(act[cA].values, act[cD].values),
    })

df_sc = pd.DataFrame(sc_rows)
print("\n=== HEAD-TO-HEAD ABLATION: TIER 2 (SSM30) vs. OPTION A (ANAT) vs. OPTION D (NMF) ===")
print(df_sc.to_string(index=False))
print(f"\n  [Option A | 3 Anat] Recall={100*act['A_Recall'].mean():.1f}% (Indep {100*act['A_Indep_Rec'].mean():.1f}%) | Over={100*act['A_Over'].mean():.1f}% | Phase r={r_ph_A:+.3f} (Side={hemi_A:.1f}%) | RecipEff={100*act['A_RecipEff'].median():.1f}%")
print(f"  [Option D | {NMF_K} NMF ] Recall={100*act['D_Recall'].mean():.1f}% (Indep {100*act['D_Indep_Rec'].mean():.1f}%) | Over={100*act['D_Over'].mean():.1f}% | Phase r={r_ph_D:+.3f} (Side={hemi_D:.1f}%) | RecipEff={100*act['D_RecipEff'].median():.1f}%")

df_sc.to_csv(os.path.join(SIM_DIR, "ablation_optionA_vs_optionD_scorecard.csv"), index=False)
df_ab.to_csv(os.path.join(SIM_DIR, "cohort_optionA_vs_optionD_parameters.csv"), index=False)

# --- PUBLICATION 4-PANEL ABLATION FIGURE ---
plt.rcParams.update({"font.size": 8.8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.3), dpi=300)

axes[0].scatter(unil["Psi_NC"], unil["A_Theta"], s=32, color="#64748b", alpha=0.55, label=f"Opt A (r={r_ph_A:+.2f})")
axes[0].scatter(unil["Psi_NC"], unil["D_Theta"], s=40, color="#1d4ed8", alpha=0.88, marker="^", edgecolor="white", lw=0.4, label=f"Opt D (r={r_ph_D:+.2f})")
axes[0].axhline(90, color="#334155", ls="--", lw=0.8, alpha=0.6); axes[0].axvline(0, color="#334155", ls="--", lw=0.8, alpha=0.6)
axes[0].set_yticks([0, 45, 90, 135, 180])
axes[0].set_xlabel("02 Laterality ($\\Psi_{\\mathrm{NC}}$)"); axes[0].set_ylabel("Fitted Phase $\\theta_{\\mathrm{fit}}$ [deg]")
axes[0].set_title(f"(a) Phase Lock: A ({hemi_A:.0f}%) vs D ({hemi_D:.0f}%)"); axes[0].grid(alpha=0.25); axes[0].legend(frameon=False, fontsize=7.5)

mx_r = max(float(act[["T2_LogR", "A_LogR", "D_LogR"]].values.max()) * 1.05, 0.25)
axes[1].scatter(act["T2_LogR"], act["A_LogR"], s=26, color="#94a3b8", alpha=0.55, label="Opt A")
axes[1].scatter(act["T2_LogR"], act["D_LogR"], c=act["I_NC"], cmap="inferno", s=40, edgecolor="black", lw=0.35, label="Opt D")
axes[1].plot([0, mx_r], [0, mx_r], "k--", lw=1.0, alpha=0.7)
axes[1].set_xlim(0, mx_r); axes[1].set_ylim(0, mx_r); axes[1].set_aspect("equal")
axes[1].set_xlabel("Tier 2: SSM30 |ln(R/R_raw)|"); axes[1].set_ylabel("Tier 3: +Cycle |ln(R/R_raw)|")
d_red = 100.0 * (act["D_LogR"].mean() - act["T2_LogR"].mean()) / max(act["T2_LogR"].mean(), 1e-6)
axes[1].set_title(f"(b) Hydraulic Resistance (D: {d_red:+.1f}%)"); axes[1].grid(alpha=0.25); axes[1].legend(frameon=False, fontsize=7.5)

axes[2].scatter(100 * act["A_Recall"], 100 * act["D_Recall"], c=act["I_NC"], cmap="inferno", s=40, edgecolor="black", lw=0.35)
axes[2].plot([0, 100], [0, 100], "k--", lw=1.0, alpha=0.7)
for sid_tag in ("P038", "P099", "P035", "P034"):
    rr = act[act["Subject"] == sid_tag]
    if not rr.empty:
        axes[2].annotate(sid_tag, (100 * rr["A_Recall"].iloc[0], 100 * rr["D_Recall"].iloc[0]), textcoords="offset points", xytext=(4, 3), fontsize=7.5, fontweight="bold")
axes[2].set_xlim(0, 100); axes[2].set_ylim(0, 100); axes[2].set_aspect("equal")
axes[2].set_xlabel("Option A Recall (%)"); axes[2].set_ylabel(f"Option D (NMF-{NMF_K}) Recall (%)")
axes[2].set_title(f"(c) Occlusion Recall (A={100*act['A_Recall'].mean():.1f}% vs D={100*act['D_Recall'].mean():.1f}%)"); axes[2].grid(alpha=0.25)

nmf_cols = ["#a855f7", "#06b6d4", "#f97316", "#ef4444", "#16a34a", "#2563eb"]
axes[3].scatter(yn_r, zn_r, s=6, color="#e2e8f0", alpha=0.7)
for k in range(NMF_K):
    mk = H_right_norm[k] >= 0.40
    axes[3].scatter(yn_r[mk], zn_r[mk], s=14, color=nmf_cols[k % len(nmf_cols)], alpha=0.78, label=df_nmf_meta.loc[k, "Short_Label"])
axes[3].set_xlabel("Normalized AP $\\tilde{y}$ (0=Nostril → 1=Choana)"); axes[3].set_ylabel("Normalized SI $\\tilde{z}$")
axes[3].set_title("(d) Discovered NMF Footprints (w ≥ 0.4)"); axes[3].grid(alpha=0.25); axes[3].legend(frameon=False, fontsize=7.2, loc="lower right")

fig.tight_layout()
ab_fig_p = os.path.join(SIM_DIR, "fig_optionA_vs_optionD_ablation.png")
fig.savefig(ab_fig_p, dpi=300, bbox_inches="tight")
plt.show()
print(f"\n  -> Saved 4-Panel Ablation Figure: {ab_fig_p}")

# %%
# +
# =========================================================================
# 6. FULL-RESOLUTION (0.5 MM) WATERTIGHT CFD STL EXPORTER (OPTION A OR D)
# =========================================================================
def export_dual_factor_cfd_stl(tag_name, method="nmf", pc_weights_sd=None, subject_id=None,
                               theta_deg=None, recip_amps=None,
                               right_params=None, left_params=None,
                               sp_mm=CFD_EXPORT_SP_MM):
    """
    Exports a full-resolution (0.5 mm) watertight 3-domain .vtk & .stl with real SDF
    perforations using either method="anat" (Option A, 3 params) or method="nmf" (Option D, K params).
    """
    n_p = 3 if method == "anat" else NMF_K
    if theta_deg is not None and recip_amps is not None:
        fr = 0.5 * (1.0 + np.cos(np.radians(float(theta_deg))))
        fl = 0.5 * (1.0 - np.cos(np.radians(float(theta_deg))))
        right_params = tuple(float(a) * fr for a in recip_amps)
        left_params  = tuple(float(a) * fl for a in recip_amps)
    right_params = right_params or tuple([0.0] * n_p)
    left_params  = left_params  or tuple([0.0] * n_p)

    if subject_id is not None and subject_id in subj_to_idx:
        z_vec = z_mean + scores_mm[subj_to_idx[subject_id], :K_recon] @ Vt[:K_recon]
    else:
        b = np.zeros(rank, dtype=np.float64)
        for k_nm, w_sd in (pc_weights_sd or {}).items():
            mi = int(k_nm.upper().replace("PC", "").replace("MODE_", "")) - 1
            if 0 <= mi < rank:
                b[mi] = float(w_sd)
        z_vec = z_mean + (b * stds) @ Vt

    vf_base = warp_z_to_meshes(z_vec)
    out_vf = {"pharynx": vf_base["pharynx"]}
    params_map = {"right": right_params, "left": left_params}
    basis_src  = optA_lm_weights if method == "anat" else optD_lm_weights

    for d in CAV_DOMS:
        amps = params_map[d]
        if sum(amps) <= 1e-4:
            out_vf[d] = vf_base[d]
            continue
        v_d, f_d = vf_base[d]
        c0, c1 = dom_slices[d]
        lm_d = z_vec[c0:c1].reshape(-1, 3)

        sdf_f, _, org_f, shp_f = mesh_to_signed_distance_field(v_d, f_d, sp_mm, pad_mm=4.0)
        n_c   = np.ceil(np.array([shp_f[2], shp_f[1], shp_f[0]]) * (sp_mm / 2.0)).astype(int) + 1
        shp_c = (int(n_c[2]), int(n_c[1]), int(n_c[0]))
        w_cs  = project_landmark_weights_to_3d_grid(lm_d, basis_src[d], org_f, 2.0, shp_c)

        eff = sdf_f.copy()
        for wk_c, ak in zip(w_cs, amps):
            if ak > 1e-4:
                eff -= float(ak) * resample_field_trilinear(wk_c, org_f, 2.0, org_f, sp_mm, shp_f, cval=0.0)

        sdf_cyc = ndimage.gaussian_filter(eff, sigma=0.45)
        sdf_cyc[0, :, :] = -3.0; sdf_cyc[-1, :, :] = -3.0
        sdf_cyc[:, 0, :] = -3.0; sdf_cyc[:, -1, :] = -3.0
        sdf_cyc[:, :, 0] = -3.0; sdf_cyc[:, :, -1] = -3.0

        lbl, nc = sk_measure.label(sdf_cyc > 0.0, return_num=True, connectivity=1)
        if nc > 1:
            sz = np.bincount(lbl.ravel()); sz[0] = 0
            sdf_cyc = np.where(lbl == int(np.argmax(sz)), sdf_cyc, np.minimum(sdf_cyc, -0.25))

        v_z, f_m, _, _ = sk_measure.marching_cubes(sdf_cyc, level=0.0)
        v_phys = np.column_stack([org_f[0] + v_z[:, 2] * sp_mm, org_f[1] + v_z[:, 1] * sp_mm, org_f[2] + v_z[:, 0] * sp_mm])
        tmp_vtk = os.path.join(CFD_DIR, f"_tmp_{tag_name}_{d}.vtk")
        write_vtk_and_stl({d: (v_phys, f_m)}, tmp_vtk)
        m_sw = sw.Mesh(tmp_vtk)
        m_sw.smoothSinc(iterations=20, passband=0.1)
        m_sw.remeshPercent(percentage=0.55, adaptivity=0.0)
        out_vf[d] = (np.array(m_sw.points(), dtype=np.float64), np.array(m_sw.faces(), dtype=np.int64))
        del m_sw
        if os.path.exists(tmp_vtk):
            os.remove(tmp_vtk)

    out_vtk = os.path.join(CFD_DIR, f"{tag_name}_3domain.vtk")
    out_stl = os.path.join(CFD_DIR, f"{tag_name}_3domain.stl")
    write_vtk_and_stl(out_vf, out_vtk, out_stl)
    print(f"  -> Exported Full-Res (0.5 mm) SDF CFD Mesh ({method.upper()}): {out_stl}")
    return out_stl


if EXPORT_DEMO_CFD_STLS:
    export_dual_factor_cfd_stl("StdModel_NMF_Phase000", method="nmf", theta_deg=0, recip_amps=(1.0,) * NMF_K)

# +

# %%
# =========================================================================
# 7. COMPILE SINGLE 74-MODEL OPTION A vs. OPTION D 3D TROUBLESHOOTER HTML
# =========================================================================
sim_models_payload = []
for mid, _, _ in build_queue:
    with open(os.path.join(SUBJ_CACHE, f"{mid}.json"), "r", encoding="utf-8") as fp:
        ent = json.load(fp)
    if not ENABLE_HYBRID_TPS_NEUTRAL:
        ent.pop("tps_cav", None)
    sim_models_payload.append(ent)

all_v_std = np.vstack([std_vf[d][0] for d in DOMAIN_ORDER])
v_min = np.floor((np.min(all_v_std, axis=0) - 18.0) / 10.0) * 10.0
v_max = np.ceil((np.max(all_v_std, axis=0) + 18.0) / 10.0) * 10.0
spans = v_max - v_min
max_span = float(np.max(spans))

sim_payload = {
    "K": K_recon, "N": N, "NMF_K": NMF_K, "nmf_meta": nmf_meta_rows,
    "web_sdf_mm": BROWSER_SDF_SP_MM,
    "tps_faces": _tps_cav_faces_pack if ENABLE_HYBRID_TPS_NEUTRAL else None,
    "bounds": {
        "x": [round(float(v_min[0]), 1), round(float(v_max[0]), 1)],
        "y": [round(float(v_min[1]), 1), round(float(v_max[1]), 1)],
        "z": [round(float(v_min[2]), 1), round(float(v_max[2]), 1)],
    },
    "aspect": {
        "x": round(float(spans[0] / max_span), 5),
        "y": round(float(spans[1] / max_span), 5),
        "z": round(float(spans[2] / max_span), 5),
    },
    "models": sim_models_payload,
}

SIM_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Dual-Factor 3D Troubleshooter: Option A (Anat) vs Option D (NMF)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: #f4f6f9; color: #1e293b; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 425px; min-width: 375px; background: #fff; border-right: 1px solid #cbd5e1; display: flex; flex-direction: column; height: 100vh; }
  #header { padding: 11px 14px; background: #0f172a; color: #f8fafc; }
  #header h1 { margin: 0; font-size: 14.5px; }
  #header p { margin: 3px 0 0; font-size: 11px; color: #94a3b8; }
  .m-bar { display: flex; border-bottom: 1px solid #cbd5e1; background: #f1f5f9; padding: 6px 10px; gap: 6px; }
  .m-btn { flex: 1; padding: 7px 6px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; font-size: 11.5px; font-weight: 700; color: #475569; }
  .m-btn.active-a { background: #0f766e; color: #fff; border-color: #0f766e; }
  .m-btn.active-d { background: #1d4ed8; color: #fff; border-color: #1d4ed8; }
  #scroll { flex: 1; overflow-y: auto; padding: 10px 13px; }
  .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 7px; padding: 9px 10px; margin-bottom: 9px; }
  .card h3 { margin: 0 0 6px; font-size: 12px; color: #0f172a; display: flex; justify-content: space-between; align-items: center; }
  select { width: 100%; padding: 5px 6px; font-size: 11.5px; border: 1px solid #cbd5e1; border-radius: 5px; background: #fff; }
  .sl-row { margin-bottom: 7px; }
  .sl-top { display: flex; justify-content: space-between; align-items: center; font-size: 11.5px; margin-bottom: 2px; gap: 6px; }
  .sl-name { font-weight: 600; flex: 1; }
  .sl-val { font-family: monospace; font-weight: 700; color: #1d4ed8; }
  .sl-sub { font-size: 10px; color: #64748b; }
  .solo-btn { padding: 1px 6px; font-size: 10px; font-weight: 700; border: 1px solid #94a3b8; border-radius: 4px; background: #fff; cursor: pointer; }
  .solo-btn:hover { background: #1d4ed8; color: #fff; border-color: #1d4ed8; }
  input[type=range] { width: 100%; accent-color: #1d4ed8; cursor: pointer; }
  .btn-row { display: flex; gap: 5px; margin-top: 6px; flex-wrap: wrap; }
  .btn { flex: 1; padding: 5px 7px; font-size: 11px; font-weight: 600; border: 1px solid #cbd5e1; border-radius: 5px; background: #fff; cursor: pointer; white-space: nowrap; }
  .btn:hover { background: #e2e8f0; }
  .btn-primary { background: #1d4ed8; color: #fff; border-color: #1d4ed8; }
  .btn-play { background: #059669; color: #fff; border-color: #059669; }
  .btn-play.playing { background: #dc2626; border-color: #dc2626; }
  .radio-row { display: flex; gap: 10px; font-size: 11.5px; margin-bottom: 7px; }
  .radio-row label { display: flex; align-items: center; gap: 4px; cursor: pointer; font-weight: 600; }
  #nav-pos { font-family: monospace; font-size: 11px; font-weight: 700; color: #475569; align-self: center; padding: 0 4px; }
  .cmp-tbl { width: 100%; border-collapse: collapse; font-size: 10.8px; margin-top: 6px; }
  .cmp-tbl th, .cmp-tbl td { padding: 3px 5px; border-bottom: 1px solid #e2e8f0; text-align: right; font-family: monospace; }
  .cmp-tbl th:first-child, .cmp-tbl td:first-child { text-align: left; font-family: inherit; font-weight: 600; }
  .cmp-tbl th { background: #f1f5f9; }
  .win { color: #15803d; font-weight: 700; }
  #main { flex: 1; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  #topbar { padding: 8px 14px; background: #fff; border-bottom: 1px solid #cbd5e1; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; }
  #viewports { flex: 1; display: flex; min-height: 0; }
  .vp-wrap { flex: 1; position: relative; min-width: 0; height: 100%; }
  #vp-raw-wrap { display: none; border-left: 2px solid #cbd5e1; }
  .vp-title { position: absolute; top: 8px; left: 12px; z-index: 10; background: rgba(255,255,255,0.92); padding: 4px 10px; border-radius: 5px; font-size: 12px; font-weight: 700; border: 1px solid #cbd5e1; pointer-events: none; }
  #metrics-bar { background: #fff; border-top: 1px solid #cbd5e1; padding: 8px 14px; display: flex; flex-wrap: wrap; gap: 11px; align-items: center; font-size: 11.5px; }
  .pill { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 4px 9px; }
  .pill b { font-family: monospace; }
  .perf-alert { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
  .phase-bar { height: 9px; border-radius: 4px; background: linear-gradient(90deg, #d97706 0%, #94a3b8 25%, #be123c 50%, #94a3b8 75%, #d97706 100%); margin-top: 5px; position: relative; }
  #phase-pin { position: absolute; top: -3px; width: 4px; height: 15px; background: #0f172a; border-radius: 2px; transform: translateX(-50%); z-index: 3; }
  #phase-fit-pin { position: absolute; top: -5px; width: 8px; height: 19px; background: #16a34a; border: 1.5px solid #fff; border-radius: 3px; transform: translateX(-50%); z-index: 2; display: none; }
  #toast { position: fixed; bottom: 16px; right: 16px; background: #0f172a; color: #fff; padding: 8px 14px; border-radius: 6px; font-size: 12px; display: none; z-index: 99; }
</style>
</head>
<body>
<div id="sidebar">
  <div id="header">
    <h1>Dual-Factor 3D Troubleshooter: Option A vs. D</h1>
    <p id="hdr-sub">Loading 74 Models...</p>
  </div>
  <div class="m-bar">
    <button id="btn-m-a" class="m-btn" onclick="switchMethod('anat')">Option A: Anat (3)</button>
    <button id="btn-m-d" class="m-btn active-d" onclick="switchMethod('nmf')">Option D: NMF (4)</button>
  </div>
  <div id="scroll">
    <div class="card">
      <h3>1. All 73 Subjects + Standard Model</h3>
      <div style="display:flex; gap:6px; align-items:center; margin-bottom:5px; font-size:11px;">
        <span style="font-weight:600; white-space:nowrap;">Sort:</span>
        <select id="sort-sel" onchange="rebuildQueue(true)">
          <option value="intensity">Cycle Intensity (I_NC ↓)</option>
          <option value="id">Subject ID (Std, P001 → P128)</option>
          <option value="nmf_rec">NMF vs. Anat Recall Gain (D − A ↓)</option>
          <option value="nmf_logr">NMF vs. Anat LogR Gain (A − D ↓)</option>
          <option value="phase">Fitted Phase θ (Active Method)</option>
          <option value="recall">Occlusion Recall (Active Method ↓)</option>
        </select>
      </div>
      <select id="mod-sel" onchange="loadModel()"></select>
      <div class="btn-row">
        <button class="btn" onclick="stepModel(-1)">◀ Prev</button>
        <span id="nav-pos">1 / 74</span>
        <button class="btn" onclick="stepModel(1)">Next ▶</button>
      </div>
      <div class="btn-row" id="real-btns" style="display:none;">
        <button class="btn btn-primary" onclick="snapRecip()">Snap Recip. (θ_fit)</button>
        <button class="btn" onclick="snapIndep()">Indep. R/L</button>
        <button class="btn" onclick="flip180()">+180° Phase</button>
      </div>
      <div id="val-sum"></div>
    </div>

    <div class="card">
      <h3>2. Phase &amp; Cycle Pattern</h3>
      <div class="radio-row">
        <label><input type="radio" name="dmode" value="recip" checked onchange="onDMode()" /> Reciprocal</label>
        <label><input type="radio" name="dmode" value="bilat" onchange="onDMode()" /> Bilateral</label>
        <label><input type="radio" name="dmode" value="indep" onchange="onDMode()" /> Indep. R/L</label>
      </div>
      <div id="ph-box">
        <div class="sl-row">
          <div class="sl-top"><span class="sl-name">Projected Phase (θ)</span><span class="sl-val" id="val-ph">0°</span></div>
          <input type="range" id="sl-ph" min="0" max="360" step="5" value="0" oninput="renderLive()" />
          <div class="phase-bar"><div id="phase-fit-pin"></div><div id="phase-pin" style="left:0%;"></div></div>
          <div class="sl-sub" style="display:flex; justify-content:space-between; margin-top:3px;"><span>0° R-Peak</span><span>90°</span><span>180° L-Peak</span><span>270°</span><span>360°</span></div>
          <div class="sl-sub" id="fit-leg" style="color:#15803d; font-weight:600; margin-top:2px; display:none;"></div>
        </div>
        <div class="btn-row">
          <button class="btn btn-play" id="btn-play" onclick="togglePlay()">▶ Play Cycle</button>
          <button class="btn" onclick="setNeutral()">Reset Neutral</button>
        </div>
      </div>
    </div>

    <div class="card" id="card-c">
      <h3><span id="c-title">3. Basis Amplitudes</span><span class="sl-sub">[S] = Solo mode</span></h3>
      <div id="c-sliders"></div>
    </div>
    <div class="card" id="card-i" style="display:none;">
      <h3>3. Independent R / L [mm]</h3>
      <div id="i-sliders"></div>
    </div>
    <div class="btn-row">
      <button class="btn btn-primary" onclick="copyCfdCmd()">Copy Full-Res (0.5mm) CFD Export Command</button>
    </div>
  </div>
</div>

<div id="main">
  <div id="topbar">
    <label><b>Color:</b>
      <select id="col-mode" style="width:auto; padding:3px 7px;" onchange="renderLive()">
        <option value="domain">Domain Colors</option>
        <option value="erosion">SDF Erosion Heatmap [mm]</option>
      </select>
    </label>
    <label id="lbl-tps" style="display:none; font-weight:600; color:#0f766e;" title="Use exact Genus-0 TPS mesh at 0.00 mm (matches Script 01) and for Ghost overlay">
      <input type="checkbox" id="chk-tps" checked onchange="renderLive()" /> Exact Neutral TPS
    </label>
    <label><input type="checkbox" id="chk-ghost" checked onchange="renderLive()" /> Ghost</label>
    <label><input type="checkbox" id="chk-sm" checked onchange="renderLive()" /> Smooth SDF</label>
    <label><input type="checkbox" id="chk-r" checked onchange="onVis()" /> Right</label>
    <label><input type="checkbox" id="chk-l" checked onchange="onVis()" /> Left</label>
    <label><input type="checkbox" id="chk-p" checked onchange="onVis()" /> Pharynx</label>
    <label id="lbl-cmp" style="display:none; font-weight:700; color:#1d4ed8;">
      <input type="checkbox" id="chk-cmp" checked onchange="onCmp()" /> Side-by-Side Raw CT
    </label>
  </div>
  <div id="viewports">
    <div class="vp-wrap"><div class="vp-title" id="sim-title">Loading...</div><div id="plot-sim" style="width:100%; height:100%;"></div></div>
    <div class="vp-wrap" id="vp-raw-wrap"><div class="vp-title" id="raw-title">Raw CT</div><div id="plot-raw" style="width:100%; height:100%;"></div></div>
  </div>
  <div id="metrics-bar">
    <div class="pill">Right: <b id="m-vr">--</b> (<span id="m-dvr">0%</span>)</div>
    <div class="pill">Left: <b id="m-vl">--</b> (<span id="m-dvl">0%</span>)</div>
    <div class="pill">L/R Asym: <b id="m-as">--</b></div>
    <div class="pill" id="p-perf">Handles β₁ (R/L): <b id="m-gen">0 / 0</b></div>
    <div class="pill" style="margin-left:auto;">Active: <b id="m-meth">Option D</b></div>
  </div>
</div>
<div id="toast"></div>

<script>
const DATA = __PAYLOAD_JSON__;
const DOM_COLS = { right: "#E6B800", left: "#A31638", pharynx: "#1E64B4" };
const E12 = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
const C8  = [[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1],[1,0,1],[0,1,1],[1,1,1]];
const A_LBL = [
  { name: "Turbinate / Common Meatus", sub: "Anatomical erectile prior" },
  { name: "Anterior Nasal Valve",      sub: "Anterior valve clipping prior" },
  { name: "Olfactory Roof Pinch-Off",  sub: "Superior roof pinch prior" }
];
const D_LBL = DATA.nmf_meta.map(m => ({ name: m.Short_Label, sub: `y=${m.Mean_Y_Norm}, z=${m.Mean_Z_Norm} | Energy=${m.Energy_Share_Pct}%` }));
document.getElementById("btn-m-d").textContent = `Option D: NMF (${DATA.NMF_K})`;
document.getElementById("hdr-sub").textContent =
  `N=${DATA.N} + Standard | Web SDF: ${DATA.web_sdf_mm} mm | Hybrid TPS: ${DATA.tps_faces ? "ON" : "OFF"}`;
if (DATA.tps_faces) document.getElementById("lbl-tps").style.display = "inline-flex";

async function gunzip(b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
async function decMesh(o) {
  const [vb, fb] = await Promise.all([gunzip(o.v.b), gunzip(o.f)]);
  const q = new Int16Array(vb), sc = o.v.s, c = o.c, nv = o.nv;
  const x = new Float32Array(nv), y = new Float32Array(nv), z = new Float32Array(nv);
  for (let i = 0; i < nv; i++) { x[i] = c[0]+sc*q[3*i]; y[i] = c[1]+sc*q[3*i+1]; z[i] = c[2]+sc*q[3*i+2]; }
  const rf = o.f16 ? new Uint16Array(fb) : new Uint32Array(fb), nf = rf.length / 3;
  const fi = new Int32Array(nf), fj = new Int32Array(nf), fk = new Int32Array(nf);
  for (let t = 0; t < nf; t++) { fi[t] = rf[3*t]; fj[t] = rf[3*t+1]; fk[t] = rf[3*t+2]; }
  return { x, y, z, fi, fj, fk };
}
let tpsFaces = null;
async function ensureTpsFaces() {
  if (tpsFaces || !DATA.tps_faces) return;
  const out = {};
  for (const d of ["right", "left"]) {
    const fo = DATA.tps_faces[d], fb = await gunzip(fo.f);
    const rf = fo.f16 ? new Uint16Array(fb) : new Uint32Array(fb), nf = rf.length / 3;
    const fi = new Int32Array(nf), fj = new Int32Array(nf), fk = new Int32Array(nf);
    for (let t = 0; t < nf; t++) { fi[t] = rf[3*t]; fj[t] = rf[3*t+1]; fk[t] = rf[3*t+2]; }
    out[d] = { fi, fj, fk };
  }
  tpsFaces = out;
}
async function decTpsVerts(vo, fObj) {
  const vb = await gunzip(vo.v.b);
  const q = new Int16Array(vb), sc = vo.v.s, c = vo.c, nv = vo.nv;
  const x = new Float32Array(nv), y = new Float32Array(nv), z = new Float32Array(nv);
  for (let i = 0; i < nv; i++) { x[i] = c[0]+sc*q[3*i]; y[i] = c[1]+sc*q[3*i+1]; z[i] = c[2]+sc*q[3*i+2]; }
  const { fi, fj, fk } = fObj;
  let v6 = 0.0;
  for (let t = 0; t < fi.length; t++) {
    const a = fi[t], b = fj[t], cc = fk[t];
    v6 += x[a]*(y[b]*z[cc] - z[b]*y[cc]) + y[a]*(z[b]*x[cc] - x[b]*z[cc]) + z[a]*(x[b]*y[cc] - y[b]*x[cc]);
  }
  return { x, y, z, i: fi, j: fj, k: fk, volCm3: Math.abs(v6) / 6000.0, genus: 0 };
}
function upsampleU8(u8, ws, wsp, fs, fsp) {
  const [wnx, wny, wnz] = ws, [nx, ny, nz] = fs, out = new Float32Array(nx*ny*nz), r = fsp/wsp, inv = 1/255;
  for (let z = 0; z < nz; z++) {
    const fz = Math.min(wnz-1.0001, z*r), z0 = fz|0, dz = fz-z0, z1 = Math.min(wnz-1, z0+1);
    for (let y = 0; y < ny; y++) {
      const fy = Math.min(wny-1.0001, y*r), y0 = fy|0, dy = fy-y0, y1 = Math.min(wny-1, y0+1), rb = (z*ny+y)*nx;
      for (let x = 0; x < nx; x++) {
        const fx = Math.min(wnx-1.0001, x*r), x0 = fx|0, dx = fx-x0, x1 = Math.min(wnx-1, x0+1);
        const a00 = u8[(z0*wny+y0)*wnx+x0], a10 = u8[(z0*wny+y0)*wnx+x1], b00 = u8[(z0*wny+y1)*wnx+x0], b10 = u8[(z0*wny+y1)*wnx+x1];
        const a01 = u8[(z1*wny+y0)*wnx+x0], a11 = u8[(z1*wny+y0)*wnx+x1], b01 = u8[(z1*wny+y1)*wnx+x0], b11 = u8[(z1*wny+y1)*wnx+x1];
        const c0 = (a00+dx*(a10-a00)) + dy*((b00+dx*(b10-b00))-(a00+dx*(a10-a00)));
        const c1 = (a01+dx*(a11-a01)) + dy*((b01+dx*(b11-b01))-(a01+dx*(a11-a01)));
        out[rb+x] = (c0 + dz*(c1-c0)) * inv;
      }
    }
  }
  return out;
}
function smooth6(src, shp) {
  const [nx, ny, nz] = shp, out = new Float32Array(src), sZ = nx*ny, c6 = 0.5/6;
  for (let z = 1; z < nz-1; z++) for (let y = 1; y < ny-1; y++) {
    const o = z*sZ + y*nx;
    for (let x = 1; x < nx-1; x++) {
      const i = o + x;
      out[i] = 0.5*src[i] + c6*(src[i-1]+src[i+1]+src[i-nx]+src[i+nx]+src[i-sZ]+src[i+sZ]);
    }
  }
  return out;
}
function surfNet(F, D, org, sp, shp) {
  const [nx, ny, nz] = shp, nTot = nx*ny*nz, cid = new Int32Array(nTot).fill(-1), sZ = nx*ny;
  const vx = [], vy = [], vz = [], vd = [], cv = new Float32Array(8);
  for (let z = 0; z < nz-1; z++) for (let y = 0; y < ny-1; y++) {
    const o = z*sZ + y*nx;
    for (let x = 0; x < nx-1; x++) {
      const i0 = o+x;
      cv[0]=F[i0]; cv[1]=F[i0+1]; cv[2]=F[i0+nx]; cv[3]=F[i0+nx+1];
      cv[4]=F[i0+sZ]; cv[5]=F[i0+sZ+1]; cv[6]=F[i0+sZ+nx]; cv[7]=F[i0+sZ+nx+1];
      let pc = 0; for (let k = 0; k < 8; k++) if (cv[k] > 0) pc++;
      if (pc === 0 || pc === 8) continue;
      let sx=0, sy=0, sz=0, ec=0;
      for (let e = 0; e < 12; e++) {
        const a=E12[e][0], b=E12[e][1], va=cv[a], vb=cv[b];
        if ((va > 0) !== (vb > 0)) {
          const t = va/(va-vb);
          sx += C8[a][0]+t*(C8[b][0]-C8[a][0]); sy += C8[a][1]+t*(C8[b][1]-C8[a][1]); sz += C8[a][2]+t*(C8[b][2]-C8[a][2]); ec++;
        }
      }
      cid[i0] = vx.length; vx.push(org[0]+sp*(x+sx/ec)); vy.push(org[1]+sp*(y+sy/ec)); vz.push(org[2]+sp*(z+sz/ec)); vd.push(D ? D[i0] : 0);
    }
  }
  const nv = vx.length;
  if (!nv) return { x:[], y:[], z:[], i:[], j:[], k:[], d:[], volCm3:0, genus:0 };
  const fi=[], fj=[], fk=[];
  const pq = (a,b,c,d,fl) => { if (a<0||b<0||c<0||d<0) return; if (!fl){fi.push(a,a);fj.push(b,c);fk.push(c,d);} else {fi.push(a,a);fj.push(d,c);fk.push(c,b);} };
  for (let z = 1; z < nz-1; z++) for (let y = 1; y < ny-1; y++) {
    const o = z*sZ + y*nx;
    for (let x = 1; x < nx-1; x++) {
      const i0 = o+x, p0 = F[i0] > 0;
      if ((F[i0+1] > 0) !== p0)  pq(cid[i0-nx-sZ], cid[i0-sZ], cid[i0], cid[i0-nx], !p0);
      if ((F[i0+nx] > 0) !== p0) pq(cid[i0-1-sZ], cid[i0-1], cid[i0], cid[i0-sZ], !p0);
      if ((F[i0+sZ] > 0) !== p0) pq(cid[i0-1-nx], cid[i0-nx], cid[i0], cid[i0-1], !p0);
    }
  }
  const par = Int32Array.from({length:nv}, (_,i)=>i);
  const find = a => { while (par[a]!==a) { par[a]=par[par[a]]; a=par[a]; } return a; };
  const uni = (a,b) => { const ra=find(a), rb=find(b); if (ra!==rb) par[rb]=ra; };
  const sxA = new Float32Array(nv), syA = new Float32Array(nv), szA = new Float32Array(nv), deg = new Uint16Array(nv);
  for (let t = 0; t < fi.length; t++) {
    const a=fi[t], b=fj[t], c=fk[t]; uni(a,b); uni(b,c);
    sxA[a]+=vx[b]+vx[c]; syA[a]+=vy[b]+vy[c]; szA[a]+=vz[b]+vz[c]; deg[a]+=2;
    sxA[b]+=vx[a]+vx[c]; syA[b]+=vy[a]+vy[c]; szA[b]+=vz[a]+vz[c]; deg[b]+=2;
    sxA[c]+=vx[a]+vx[b]; syA[c]+=vy[a]+vy[b]; szA[c]+=vz[a]+vz[b]; deg[c]+=2;
  }
  const cSz = new Map(); for (let i = 0; i < nv; i++) { const r = find(i); cSz.set(r, (cSz.get(r)||0)+1); }
  const keep = new Set(); for (const [r,s] of cSz) if (s >= 28) keep.add(r);
  const fx = new Float32Array(nv), fy = new Float32Array(nv), fz = new Float32Array(nv);
  for (let i = 0; i < nv; i++) {
    if (deg[i]) { fx[i]=0.55*vx[i]+0.45*sxA[i]/deg[i]; fy[i]=0.55*vy[i]+0.45*syA[i]/deg[i]; fz[i]=0.55*vz[i]+0.45*szA[i]/deg[i]; }
    else { fx[i]=vx[i]; fy[i]=vy[i]; fz[i]=vz[i]; }
  }
  const ki=[], kj=[], kk=[], eSet = new Set(), uV = new Uint8Array(nv);
  for (let t = 0; t < fi.length; t++) {
    const a=fi[t], b=fj[t], c=fk[t]; if (!keep.has(find(a))) continue;
    ki.push(a); kj.push(b); kk.push(c); uV[a]=uV[b]=uV[c]=1;
    eSet.add(a<b ? a*1000000+b : b*1000000+a);
    eSet.add(b<c ? b*1000000+c : c*1000000+b);
    eSet.add(c<a ? c*1000000+a : a*1000000+c);
  }
  let vU = 0, nP = 0; for (let i=0;i<nv;i++) vU+=uV[i]; for (let i=0;i<nTot;i++) if (F[i]>0) nP++;
  return { x:fx, y:fy, z:fz, i:ki, j:kj, k:kk, d:new Float32Array(vd), volCm3:(nP*sp*sp*sp)/1000, genus:Math.max(0, Math.round(keep.size - 0.5*(vU - eSet.size + ki.length))) };
}

let meth = "nmf", actM = null, dCav = {}, gMesh = {}, dTps = {}, dPhx = null, dRaw = null;
let queue = [], timer = null, syncing = false, sInit = false, rInit = false, tok = 0;
const getLbls = () => meth === "anat" ? A_LBL : D_LBL;
const getFit  = m  => meth === "anat" ? m.fit_a : m.fit_d;

function buildSliders() {
  const L = getLbls(), cb = document.getElementById("c-sliders"), ib = document.getElementById("i-sliders");
  document.getElementById("c-title").textContent = meth === "anat" ? "3. Option A: Anat Priors (3)" : `3. Option D: Learned NMF (${L.length})`;
  document.getElementById("m-meth").textContent  = meth === "anat" ? "Option A (Anat)" : `Option D (NMF-${L.length})`;
  cb.innerHTML = L.map((lb, k) => `<div class="sl-row"><div class="sl-top"><span class="sl-name">${lb.name}</span>
    <button class="solo-btn" onclick="solo(${k})">S</button><span class="sl-val" id="vc-${k}">0.00 mm</span></div>
    <input type="range" id="sc-${k}" min="0" max="3" step="0.05" value="0" oninput="renderLive()" /><div class="sl-sub">${lb.sub}</div></div>`).join("");
  ib.innerHTML = `<div style="font-size:11px;font-weight:700;color:#b45309;margin-bottom:4px;">RIGHT</div>` +
    L.map((lb, k) => `<div class="sl-row"><div class="sl-top"><span class="sl-name">R ${lb.name}</span><span class="sl-val" id="vr-${k}">0.00</span></div>
      <input type="range" id="sr-${k}" min="0" max="3" step="0.05" value="0" oninput="renderLive()" /></div>`).join("") +
    `<div style="font-size:11px;font-weight:700;color:#9f1239;margin:8px 0 4px;">LEFT</div>` +
    L.map((lb, k) => `<div class="sl-row"><div class="sl-top"><span class="sl-name">L ${lb.name}</span><span class="sl-val" id="vl-${k}">0.00</span></div>
      <input type="range" id="sl-${k}" min="0" max="3" step="0.05" value="0" oninput="renderLive()" /></div>`).join("");
}
function solo(k) {
  stopPlay();
  getLbls().forEach((_, i) => document.getElementById(`sc-${i}`).value = (i === k) ? 1.4 : 0);
  document.getElementById("col-mode").value = "erosion";
  renderLive();
}
function switchMethod(m) {
  if (meth === m) return;
  stopPlay(); meth = m;
  document.getElementById("btn-m-a").className = "m-btn" + (m === "anat" ? " active-a" : "");
  document.getElementById("btn-m-d").className = "m-btn" + (m === "nmf"  ? " active-d" : "");
  buildSliders(); rebuildQueue(true, false);
  if (actM) { updateSummary(); actM.is_real ? snapRecip() : setStdDef(); }
}
function setStdDef() {
  document.querySelector('input[name="dmode"][value="recip"]').checked = true;
  document.getElementById("sl-ph").value = 0;
  (meth === "anat" ? [1.4, 0.7, 0.55] : Array(DATA.NMF_K).fill(1.0)).forEach((v, k) => document.getElementById(`sc-${k}`).value = v);
  onDMode();
}
function rebuildQueue(keep, reload = true) {
  const sel = document.getElementById("mod-sel"), prev = keep && sel.value !== "" ? +sel.value : 0, sb = document.getElementById("sort-sel").value;
  const idx = Array.from({length: DATA.models.length - 1}, (_, i) => i + 1);
  idx.sort((ia, ib) => {
    const a = DATA.models[ia], b = DATA.models[ib];
    if (sb === "intensity") return b.i_nc - a.i_nc;
    if (sb === "nmf_rec")   return (b.fit_d.recip.occ_recall - b.fit_a.recip.occ_recall) - (a.fit_d.recip.occ_recall - a.fit_a.recip.occ_recall);
    if (sb === "nmf_logr")  return (b.fit_a.metrics.LogR_Err_T3 - b.fit_d.metrics.LogR_Err_T3) - (a.fit_a.metrics.LogR_Err_T3 - a.fit_d.metrics.LogR_Err_T3);
    if (sb === "phase")     return getFit(a).recip.theta - getFit(b).recip.theta;
    if (sb === "recall")    return getFit(b).recip.occ_recall - getFit(a).recip.occ_recall;
    return a.id.localeCompare(b.id);
  });
  queue = [0, ...idx];
  sel.innerHTML = queue.map((mi, pos) => {
    const m = DATA.models[mi];
    if (!m.is_real) return `<option value="0">★ Standard Model (0 SD)</option>`;
    return `<option value="${mi}">${pos}. ${m.id} (${m.nc_state.slice(0,5)}) | Rec A:${(100*m.fit_a.recip.occ_recall).toFixed(0)}% D:${(100*m.fit_d.recip.occ_recall).toFixed(0)}% | θ:${getFit(m).recip.theta}°</option>`;
  }).join("");
  sel.value = prev;
  document.getElementById("nav-pos").textContent = `${queue.indexOf(prev) + 1} / ${queue.length}`;
  if (reload) loadModel();
}
function stepModel(d) {
  const sel = document.getElementById("mod-sel");
  sel.value = queue[(queue.indexOf(+sel.value) + d + queue.length) % queue.length];
  loadModel();
}
function updateSummary() {
  const pin = document.getElementById("phase-fit-pin"), leg = document.getElementById("fit-leg");
  if (!actM || !actM.is_real) {
    pin.style.display = leg.style.display = "none";
    document.getElementById("val-sum").innerHTML = `<div style="margin-top:6px;font-size:11px;color:#475569;">Standard Model. Switch Option A / D above or click <b>[S]</b> to inspect individual basis footprints.</div>`;
    return;
  }
  const fa = actM.fit_a, fd = actM.fit_d, ra = fa.recip, rd = fd.recip, ma = fa.metrics, md = fd.metrics;
  const th = getFit(actM).recip.theta;
  pin.style.left = `${(th / 360) * 100}%`; pin.style.display = leg.style.display = "block";
  leg.textContent = `■ Green pin = ${actM.id} (${meth === "anat" ? "Opt A" : "Opt D"} θ_fit=${th}°)`;
  const w = (a, b, hi) => (hi ? a > b + 0.004 : a < b - 0.003) ? "win" : "";
  document.getElementById("val-sum").innerHTML = `<table class="cmp-tbl"><thead><tr><th>${actM.id}</th><th>SSM30</th><th>Opt A</th><th>Opt D</th></tr></thead><tbody>
    <tr><td>Phase θ_fit</td><td>—</td><td>${ra.theta}°</td><td>${rd.theta}°</td></tr>
    <tr><td>Occ. Recall</td><td>0.0%</td><td class="${w(ra.occ_recall,rd.occ_recall,1)}">${(100*ra.occ_recall).toFixed(1)}%</td><td class="${w(rd.occ_recall,ra.occ_recall,1)}">${(100*rd.occ_recall).toFixed(1)}%</td></tr>
    <tr><td>Over-Erode</td><td>0.0%</td><td>${(100*ra.over_erode).toFixed(1)}%</td><td>${(100*rd.over_erode).toFixed(1)}%</td></tr>
    <tr><td>LogR Error</td><td>${ma.LogR_Err_T2.toFixed(3)}</td><td class="${w(ma.LogR_Err_T3,md.LogR_Err_T3,0)}">${ma.LogR_Err_T3.toFixed(3)}</td><td class="${w(md.LogR_Err_T3,ma.LogR_Err_T3,0)}">${md.LogR_Err_T3.toFixed(3)}</td></tr>
    <tr><td>Split Error</td><td>${ma.Split_Err_T2.toFixed(3)}</td><td class="${w(ma.Split_Err_T3,md.Split_Err_T3,0)}">${ma.Split_Err_T3.toFixed(3)}</td><td class="${w(md.Split_Err_T3,ma.Split_Err_T3,0)}">${md.Split_Err_T3.toFixed(3)}</td></tr>
  </tbody></table>`;
}
async function loadModel() {
  stopPlay(); const myTok = ++tok, mi = +document.getElementById("mod-sel").value, m = DATA.models[mi];
  document.getElementById("nav-pos").textContent = `${queue.indexOf(mi) + 1} / ${queue.length}`;
  document.getElementById("sim-title").textContent = `Decompressing ${m.id}...`;
  await ensureTpsFaces();
  const [phx, cavs, raws, tpsPair] = await Promise.all([
    decMesh(m.pharynx),
    Promise.all(["right", "left"].map(async d => {
      const c = m.cavities[d];
      const bs = await Promise.all([gunzip(c.sdf), gunzip(c.wt), gunzip(c.wv), gunzip(c.wr), ...c.wn.map(gunzip)]);
      const i8 = new Int8Array(bs[0]), phi0 = new Float32Array(i8.length), sc = c.clamp / 127;
      for (let i = 0; i < i8.length; i++) phi0[i] = i8[i] * sc;
      return [d, {
        org: c.org, sp: c.sp, shp: c.shp, phi0,
        wA: [1,2,3].map(k => upsampleU8(new Uint8Array(bs[k]), c.w_shp, c.w_sp, c.shp, c.sp)),
        wD: bs.slice(4).map(b => upsampleU8(new Uint8Array(b), c.w_shp, c.w_sp, c.shp, c.sp)),
        fBuf: new Float32Array(phi0.length), dBuf: new Float32Array(phi0.length), baseVol: 0
      }];
    })),
    (m.is_real && m.raw_meshes)
      ? Promise.all([
          decMesh(m.raw_meshes.right),
          decMesh(m.raw_meshes.left),
          m.raw_meshes.pharynx ? decMesh(m.raw_meshes.pharynx) : Promise.resolve(null)
        ])
      : Promise.resolve(null),
    (tpsFaces && m.tps_cav)
      ? Promise.all([decTpsVerts(m.tps_cav.right, tpsFaces.right), decTpsVerts(m.tps_cav.left, tpsFaces.left)])
      : Promise.resolve(null)
  ]);
  if (myTok !== tok) return;
  actM = m; dPhx = phx; dCav = {}; gMesh = {};
  for (const [d, cd] of cavs) { dCav[d] = cd; gMesh[d] = surfNet(cd.phi0, null, cd.org, cd.sp, cd.shp); cd.baseVol = gMesh[d].volCm3; }
  dTps = tpsPair ? { right: tpsPair[0], left: tpsPair[1] } : {};
  dRaw = raws ? { right: raws[0], left: raws[1], pharynx: raws[2] } : null;
  document.getElementById("real-btns").style.display = m.is_real ? "flex" : "none";
  document.getElementById("lbl-cmp").style.display   = m.is_real ? "inline-flex" : "none";
  updateSummary();
  if (m.is_real && dRaw) { snapRecip(); onCmp(); }
  else { document.getElementById("vp-raw-wrap").style.display = "none"; setStdDef(); }
  setTimeout(() => { Plotly.Plots.resize("plot-sim"); if (m.is_real) Plotly.Plots.resize("plot-raw"); }, 50);
}
function onDMode() {
  const dm = document.querySelector('input[name="dmode"]:checked').value;
  document.getElementById("ph-box").style.display = dm === "recip" ? "block" : "none";
  document.getElementById("card-c").style.display = dm !== "indep" ? "block" : "none";
  document.getElementById("card-i").style.display = dm === "indep" ? "block" : "none";
  if (dm !== "recip") stopPlay();
  renderLive();
}
function snapRecip() {
  stopPlay(); const r = getFit(actM).recip;
  document.querySelector('input[name="dmode"][value="recip"]').checked = true;
  document.getElementById("sl-ph").value = r.theta;
  (meth === "anat" ? [r.turb, r.valve, r.roof] : r.amps).forEach((v, k) => document.getElementById(`sc-${k}`).value = v);
  onDMode();
}
function snapIndep() {
  stopPlay(); const inf = getFit(actM).indep;
  document.querySelector('input[name="dmode"][value="indep"]').checked = true;
  (meth === "anat" ? [inf.right.turb, inf.right.valve, inf.right.roof] : inf.right).forEach((v, k) => document.getElementById(`sr-${k}`).value = v);
  (meth === "anat" ? [inf.left.turb,  inf.left.valve,  inf.left.roof]  : inf.left).forEach((v, k) => document.getElementById(`sl-${k}`).value = v);
  onDMode();
}
function flip180() {
  stopPlay();
  if (document.querySelector('input[name="dmode"]:checked').value === "indep") {
    getLbls().forEach((_, k) => { const r = document.getElementById(`sr-${k}`), l = document.getElementById(`sl-${k}`), t = r.value; r.value = l.value; l.value = t; });
  } else {
    document.getElementById("sl-ph").value = (+document.getElementById("sl-ph").value + 180) % 360;
  }
  renderLive();
}
function setNeutral() {
  stopPlay();
  getLbls().forEach((_, k) => { document.getElementById(`sc-${k}`).value = document.getElementById(`sr-${k}`).value = document.getElementById(`sl-${k}`).value = 0; });
  renderLive();
}
function togglePlay() {
  if (timer) { stopPlay(); return; }
  const b = document.getElementById("btn-play"); b.textContent = "❚❚ Pause"; b.classList.add("playing");
  timer = setInterval(() => { document.getElementById("sl-ph").value = (+document.getElementById("sl-ph").value + 15) % 360; renderLive(); }, 160);
}
function stopPlay() {
  if (timer) { clearInterval(timer); timer = null; }
  const b = document.getElementById("btn-play"); b.textContent = "▶ Play Cycle"; b.classList.remove("playing");
}
function getParams() {
  const K = getLbls().length, dm = document.querySelector('input[name="dmode"]:checked').value;
  if (dm === "indep") {
    const r = [], l = [];
    for (let k = 0; k < K; k++) {
      const vr = +document.getElementById(`sr-${k}`).value, vl = +document.getElementById(`sl-${k}`).value;
      document.getElementById(`vr-${k}`).textContent = vr.toFixed(2); document.getElementById(`vl-${k}`).textContent = vl.toFixed(2);
      r.push(vr); l.push(vl);
    }
    return { right: r, left: l };
  }
  const b = [];
  for (let k = 0; k < K; k++) { const v = +document.getElementById(`sc-${k}`).value; document.getElementById(`vc-${k}`).textContent = `${v.toFixed(2)} mm`; b.push(v); }
  if (dm === "bilat") return { right: b, left: b };
  const deg = +document.getElementById("sl-ph").value, rad = deg * Math.PI / 180, fR = 0.5*(1+Math.cos(rad)), fL = 0.5*(1-Math.cos(rad));
  document.getElementById("val-ph").textContent = `${deg}°`;
  document.getElementById("phase-pin").style.left = `${(deg / 360) * 100}%`;
  return { right: b.map(v => v*fR), left: b.map(v => v*fL) };
}
const getLay = () => ({
  margin: { l:0, r:0, t:0, b:0 }, uirevision: "cam-v4",
  scene: {
    aspectmode: "manual", aspectratio: DATA.aspect,
    xaxis: { title: "X (R→L) [mm]", range: DATA.bounds.x, dtick: 20 },
    yaxis: { title: "Y (Ant→Post) [mm]", range: DATA.bounds.y, dtick: 20 },
    zaxis: { title: "Z (Inf→Sup) [mm]", range: DATA.bounds.z, dtick: 20 },
    camera: { eye: { x: 1.65, y: -0.95, z: 0.25 } }
  }
});
function renderLive() {
  if (!actM || !dCav.right) return;
  const P = getParams(), cm = document.getElementById("col-mode").value;
  const gh = document.getElementById("chk-ghost").checked, sm = document.getElementById("chk-sm").checked;
  const useTps = !!(DATA.tps_faces && dTps.right && document.getElementById("chk-tps").checked);
  const sd = { right: document.getElementById("chk-r").checked, left: document.getElementById("chk-l").checked, pharynx: document.getElementById("chk-p").checked };
  const trs = [], lt = { ambient: 0.65, diffuse: 0.45, specular: 0.12, roughness: 0.75 }, st = {};
  let bar = false;
  for (const d of ["right", "left"]) {
    const cd = dCav[d], A = P[d], sumA = A.reduce((s,v)=>s+v, 0);
    if (useTps && sumA <= 0.04) {
      const tm = dTps[d];
      st[d] = { volCm3: tm.volCm3, genus: 0, isTps: true };
      if (sd[d]) {
        trs.push({ type: "mesh3d", name: d, x:tm.x, y:tm.y, z:tm.z, i:tm.i, j:tm.j, k:tm.k, color: cm === "domain" ? DOM_COLS[d] : "#e2e8f0", flatshading: false, lighting: lt, hoverinfo: "skip" });
      }
      continue;
    }
    const W = meth === "anat" ? cd.wA : cd.wD, n = cd.phi0.length, F = cd.fBuf, D = cd.dBuf, p0 = cd.phi0, K = A.length;
    for (let i = 0; i < n; i++) { let e = 0; for (let k = 0; k < K; k++) e += A[k]*W[k][i]; D[i]=e; F[i]=p0[i]-e; }
    const m = surfNet((sm && sumA > 0.04) ? smooth6(F, cd.shp) : F, D, cd.org, cd.sp, cd.shp);
    st[d] = m;
    if (!sd[d]) continue;
    if (m.x.length) {
      const tr = { type: "mesh3d", name: d, x:m.x, y:m.y, z:m.z, i:m.i, j:m.j, k:m.k, flatshading: false, lighting: lt, hoverinfo: "skip" };
      if (cm === "domain") tr.color = DOM_COLS[d];
      else { tr.intensity = m.d; tr.cmin = 0; tr.cmax = 2.0; tr.colorscale = [[0,"#e2e8f0"],[0.35,"#fbbf24"],[0.7,"#f97316"],[1,"#b91c1c"]]; tr.showscale = !bar; if (!bar) { tr.colorbar = { title:"Erosion<br>[mm]", len:0.65, thickness:14 }; bar = true; } }
      trs.push(tr);
    }
    if (gh && sumA > 0.04) {
      const g = useTps ? dTps[d] : gMesh[d];
      trs.push({ type:"mesh3d", x:g.x, y:g.y, z:g.z, i:g.i, j:g.j, k:g.k, color:"#64748b", opacity:0.14, flatshading:true, hoverinfo:"skip", showlegend:false });
    }
  }
  if (sd.pharynx && dPhx) trs.push({ type:"mesh3d", x:dPhx.x, y:dPhx.y, z:dPhx.z, i:dPhx.fi, j:dPhx.fj, k:dPhx.fk, color: cm === "domain" ? DOM_COLS.pharynx : "#cbd5e1", flatshading:false, lighting:lt, hoverinfo:"skip", showlegend:false });
  const div = document.getElementById("plot-sim");
  Plotly.react(div, trs, getLay(), { displayModeBar: true, responsive: true });
  if (!sInit) { sInit = true; div.on("plotly_relayout", ev => syncCam("plot-sim", "plot-raw", ev)); }
  const vr = st.right.volCm3, vl = st.left.volCm3;
  const dvr = st.right.isTps ? 0.0 : 100*(vr-dCav.right.baseVol)/Math.max(dCav.right.baseVol, 1e-6);
  const dvl = st.left.isTps  ? 0.0 : 100*(vl-dCav.left.baseVol)/Math.max(dCav.left.baseVol, 1e-6);
  document.getElementById("m-vr").textContent = `${vr.toFixed(2)} cm³`;
  document.getElementById("m-dvr").textContent = `${dvr.toFixed(1)}%`;
  document.getElementById("m-vl").textContent = `${vl.toFixed(2)} cm³`;
  document.getElementById("m-dvl").textContent = `${dvl.toFixed(1)}%`;
  document.getElementById("m-as").textContent = `${((vr-vl)/Math.max(vr+vl,1e-6)).toFixed(3)}`;
  document.getElementById("m-gen").textContent = `${st.right.genus} / ${st.left.genus}`;
  document.getElementById("p-perf").classList.toggle("perf-alert", st.right.genus + st.left.genus > 0);
  const modeTag = (st.right.isTps && st.left.isTps) ? "Exact Neutral TPS" : (meth === "anat" ? "Opt A (Anat)" : "Opt D (NMF)");
  document.getElementById("sim-title").textContent = `${actM.id} | ${modeTag} | β₁: R=${st.right.genus}, L=${st.left.genus}`;
}
function renderRaw() {
  if (!actM || !dRaw) return;
  const sd = { right: document.getElementById("chk-r").checked, left: document.getElementById("chk-l").checked, pharynx: document.getElementById("chk-p").checked };
  const trs = [], lt = { ambient: 0.65, diffuse: 0.45, specular: 0.12, roughness: 0.75 };
  for (const d of ["right", "left"]) if (sd[d]) { const m = dRaw[d]; trs.push({ type:"mesh3d", x:m.x, y:m.y, z:m.z, i:m.fi, j:m.fj, k:m.fk, color:DOM_COLS[d], flatshading:false, lighting:lt, hoverinfo:"skip" }); }
  const rPhx = (dRaw && dRaw.pharynx) ? dRaw.pharynx : dPhx;
  if (sd.pharynx && rPhx) trs.push({ type:"mesh3d", x:rPhx.x, y:rPhx.y, z:rPhx.z, i:rPhx.fi, j:rPhx.fj, k:rPhx.fk, color:DOM_COLS.pharynx, flatshading:false, lighting:lt, hoverinfo:"skip" });
  document.getElementById("raw-title").textContent = `Actual Raw CT: ${actM.id}`;
  const div = document.getElementById("plot-raw");
  Plotly.react(div, trs, getLay(), { displayModeBar: true, responsive: true });
  if (!rInit) { rInit = true; div.on("plotly_relayout", ev => syncCam("plot-raw", "plot-sim", ev)); }
}
function onCmp() {
  const show = actM && actM.is_real && document.getElementById("chk-cmp").checked;
  document.getElementById("vp-raw-wrap").style.display = show ? "block" : "none";
  if (show) renderRaw();
  setTimeout(() => { Plotly.Plots.resize("plot-sim"); if (show) Plotly.Plots.resize("plot-raw"); }, 50);
}
function onVis() { renderLive(); if (actM && actM.is_real && document.getElementById("chk-cmp").checked) renderRaw(); }
function syncCam(src, dst, ev) {
  if (syncing || !ev || !ev["scene.camera"] || document.getElementById("vp-raw-wrap").style.display === "none") return;
  syncing = true; Plotly.relayout(dst, { "scene.camera": ev["scene.camera"] }).finally(() => { syncing = false; });
}
function copyCfdCmd() {
  const dm = document.querySelector('input[name="dmode"]:checked').value;
  const subjArg = actM.is_real ? `subject_id="${actM.id}", ` : "";
  const K = getLbls().length;
  let cmd = "";
  if (dm === "recip") {
    const th = +document.getElementById("sl-ph").value;
    const amps = Array.from({length: K}, (_, k) => (+document.getElementById(`sc-${k}`).value).toFixed(2)).join(", ");
    cmd = `export_dual_factor_cfd_stl("Custom_${actM.id}_${meth}_P${th}", method="${meth}", ${subjArg}theta_deg=${th}, recip_amps=(${amps}))`;
  } else {
    const p = getParams();
    cmd = `export_dual_factor_cfd_stl("Custom_${actM.id}_${meth}", method="${meth}", ${subjArg}right_params=(${p.right.map(x=>x.toFixed(2)).join(", ")}), left_params=(${p.left.map(x=>x.toFixed(2)).join(", ")}))`;
  }
  navigator.clipboard.writeText(cmd).catch(() => {});
  const t = document.getElementById("toast"); t.textContent = `Copied: ${cmd}`; t.style.display = "block";
  setTimeout(() => { t.style.display = "none"; }, 4200);
}
buildSliders(); rebuildQueue(false, true);
</script>
</body>
</html>
"""

sim_html_path = os.path.join(SIM_DIR, "interactive_dual_factor_cycle_simulator.html")
with open(sim_html_path, "w", encoding="utf-8") as fp:
    fp.write(SIM_HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(sim_payload)))

mb_sz = os.path.getsize(sim_html_path) / (1024.0 * 1024.0)
print(f"\n  [SUCCESS] Single 74-Model Option A vs. Option D Troubleshooter built ({mb_sz:.2f} MB):")
print(f"    -> Web SDF: {BROWSER_SDF_SP_MM} mm (±{BROWSER_SDF_CLAMP_MM} mm) | Hybrid Neutral TPS: {ENABLE_HYBRID_TPS_NEUTRAL}")
print(f"    -> {sim_html_path}")

# +
# %%
# =========================================================================
# 8. APPLES-TO-APPLES DOF CHECK: OPTION A (4 DOF) vs. NMF K=3 (4 DOF) vs. K=4 (5 DOF)
#    (Leaves _subject_cache_v4/ and the 74-model HTML untouched)
# =========================================================================
NMF3_CACHE_JSON = os.path.join(SIM_DIR, "_nmf3_ablation_cache.json")
FORCE_REBUILD_NMF3 = True

print("\n=========================================================================")
print(" 03 SECTION 8: APPLES-TO-APPLES DOF CHECK (OPT A 4-DOF vs NMF K=3 4-DOF) ")
print("=========================================================================")

# 1. Fit strictly bounded K=3 NMF on the identical 146-cavity mirror-pooled matrix X_pool
nmf3_kw = dict(n_components=3, init="nndsvda", max_iter=3000, tol=1e-4, random_state=42)
if "alpha_H" in inspect.signature(NMF.__init__).parameters:
    nmf3_kw.update(alpha_W=0.02, alpha_H=0.05, l1_ratio=0.35)
nmf3_model = NMF(**nmf3_kw)
W3_pool = nmf3_model.fit_transform(X_pool)
H3_raw  = nmf3_model.components_
print(f"  -> NMF (K=3) converged in {nmf3_model.n_iter_} / {nmf3_kw['max_iter']} iters "
      f"(Frobenius err = {nmf3_model.reconstruction_err_:.3f})")

ord3 = np.argsort([float(np.sum(H3_raw[k] * yn_r) / max(np.sum(H3_raw[k]), 1e-9)) for k in range(3)])
H3_raw, W3_pool = H3_raw[ord3], W3_pool[:, ord3]
W3_r, W3_l = W3_pool[:N], W3_pool[N:]

H3_right_norm = np.zeros_like(H3_raw, dtype=np.float32)
H3_left_norm  = np.zeros((3, len(mc_l)), dtype=np.float32)
en3 = np.array([float(np.sum(W3_pool[:, k] ** 2) * np.sum(H3_raw[k] ** 2)) for k in range(3)])
en3_tot = max(float(np.sum(en3)), 1e-9)

nmf3_meta = []
for k in range(3):
    hk = H3_raw[k]
    hr_n = np.clip(hk / max(float(np.percentile(hk, 98)), 1e-6), 0.0, 1.0).astype(np.float32)
    hl_n = np.clip(np.sum(w_r2l * hr_n[i_r2l], axis=1), 0.0, 1.0).astype(np.float32)
    H3_right_norm[k], H3_left_norm[k] = hr_n, hl_n
    my = float(np.sum(hr_n * yn_r) / max(np.sum(hr_n), 1e-9))
    mz = float(np.sum(hr_n * zn_r) / max(np.sum(hr_n), 1e-9))
    ap = "Ant" if my < 0.35 else ("Mid" if my < 0.65 else "Post")
    si = "Inf" if mz < 0.38 else ("Mid" if mz < 0.68 else "Sup/Roof")
    nmf3_meta.append({
        "Mode": f"NMF3_{k+1}", "Short_Label": f"NMF3-{k+1} ({ap}-{si})",
        "Mean_Y_Norm": round(my, 3), "Mean_Z_Norm": round(mz, 3),
        "Active_Area_Pct": round(100.0 * float(np.mean(hr_n >= 0.25)), 1),
        "Energy_Share_Pct": round(100.0 * float(en3[k]) / en3_tot, 1),
    })

df_nmf3_meta = pd.DataFrame(nmf3_meta)
df_nmf3_meta.to_csv(os.path.join(SIM_DIR, "nmf3_basis_characterization.csv"), index=False)
print("\n=== LEARNED NMF (K=3) SPATIAL BASIS (EXACT 4-DOF MATCH TO OPTION A) ===")
print(df_nmf3_meta.to_string(index=False))

optD3_lm_weights = {
    "right": tuple(H3_right_norm[k] for k in range(3)),
    "left":  tuple(H3_left_norm[k]  for k in range(3)),
}

# 2. Load Option A & Option D (K=4) reference table
df_ref = df_ab.copy() if "df_ab" in globals() else pd.read_csv(os.path.join(SIM_DIR, "cohort_optionA_vs_optionD_parameters.csv"))
psi_lookup = dict(zip(df_ref["Subject"], df_ref["Psi_NC"]))

# 3. Fit K=3 NMF across all 73 subjects on the exact same 0.75 mm SDF grid (cached)
if os.path.exists(NMF3_CACHE_JSON) and not FORCE_REBUILD_NMF3:
    with open(NMF3_CACHE_JSON, "r", encoding="utf-8") as fp:
        nmf3_fits = json.load(fp)
    print(f"\n  -> Loaded cached NMF (K=3) fits for {len(nmf3_fits)} subjects.")
else:
    nmf3_fits = {}
    t0_k3 = time.time()
    print(f"\n--- FITTING NMF (K=3, 4 DOF) ON 0.75 MM GRID ACROSS N={N} SUBJECTS ---")
    for idx_s, sid in enumerate(valid_subjs, start=1):
        i_s = subj_to_idx[sid]
        z_30 = z_mean + scores_mm[i_s, :K_recon] @ Vt[:K_recon]
        vf_m = warp_z_to_meshes(z_30)
        shared_pkgs, w3_fit_map = {}, {}

        for d in CAV_DOMS:
            v_d, f_d = vf_m[d]
            c0, c1 = dom_slices[d]
            lm_d = z_30[c0:c1].reshape(-1, 3)

            sdf_fit, _, org_fit, shp_fit = mesh_to_signed_distance_field(v_d, f_d, FIT_SDF_SP_MM, pad_mm=4.2)
            n_wf   = np.ceil(np.array([shp_fit[2], shp_fit[1], shp_fit[0]]) * (FIT_SDF_SP_MM / FIT_WT_SP_MM)).astype(int) + 1
            shp_wf = (int(n_wf[2]), int(n_wf[1]), int(n_wf[0]))
            w3_c   = project_landmark_weights_to_3d_grid(lm_d, optD3_lm_weights[d], org_fit, FIT_WT_SP_MM, shp_wf)
            w3_fit_map[d] = [resample_field_trilinear(wk, org_fit, FIT_WT_SP_MM, org_fit, FIT_SDF_SP_MM, shp_fit, cval=0.0) for wk in w3_c]

            raw_g = resample_nrrd_to_grid(find_raw_nrrd(sid, d), org_fit, FIT_SDF_SP_MM, shp_fit)
            rep_g = resample_nrrd_to_grid(os.path.join(OPT_DIR, f"{sid}_{d}_repaired.nrrd"), org_fit, FIT_SDF_SP_MM, shp_fit)
            shared_pkgs[d] = prepare_shared_side_pkg(sdf_fit, raw_g, rep_g, FIT_SDF_SP_MM)

        nmf3_fits[sid] = fit_optionD_nmf(
            shared_pkgs["right"], shared_pkgs["left"],
            w3_fit_map["right"], w3_fit_map["left"],
            W3_r[i_s], W3_l[i_s], float(psi_lookup.get(sid, 0.0))
        )
        del vf_m, shared_pkgs, w3_fit_map
        if idx_s % 10 == 0 or idx_s == N:
            gc.collect()
            print(f"  [{idx_s:2d}/{N}] Fitted NMF (K=3) through {sid} ({time.time() - t0_k3:.1f}s)")

    with open(NMF3_CACHE_JSON, "w", encoding="utf-8") as fp:
        json.dump(nmf3_fits, fp)

# 4. Merge K=3 columns into master comparison DataFrame & compute paired Wilcoxon p-values
k3_rows = []
for sid in df_ref["Subject"]:
    f3 = nmf3_fits[sid]
    r3, m3 = f3["recip"], f3["metrics"]
    k3_rows.append({
        "Subject": sid,
        "D3_Theta": r3["theta"], "D3_Cos": round(float(np.cos(np.radians(r3["theta"]))), 3),
        "D3_Recall": r3["occ_recall"], "D3_Indep_Rec": f3["indep_recall"],
        "D3_Over": r3["over_erode"], "D3_RecipEff": r3["recip_eff"],
        "D3_LogR": m3["LogR_Err_T3"], "D3_Dh": m3["Dh_MAE_T3"], "D3_Split": m3["Split_Err_T3"],
        "D3_Asym": m3["Asym_Err_T3"], "D3_Vol": m3["Vol_Err_T3"], "D3_Dice": m3["Dice_T3"],
    })

df_all = df_ref.merge(pd.DataFrame(k3_rows), on="Subject", how="inner")
act_all  = df_all[(df_all["Occ_R_mm3"] + df_all["Occ_L_mm3"]) >= 80.0]
unil_all = df_all[df_all["NC_State"].isin(["Right_Congested", "Left_Congested"])]

r_A  = float(pearsonr(unil_all["A_Cos"],  unil_all["Psi_NC"])[0])
r_D3 = float(pearsonr(unil_all["D3_Cos"], unil_all["Psi_NC"])[0])
r_D4 = float(pearsonr(unil_all["D_Cos"],  unil_all["Psi_NC"])[0])
h_A  = 100.0 * float(np.mean(((unil_all["NC_State"] == "Right_Congested") & (unil_all["A_Theta"]  < 90)) | ((unil_all["NC_State"] == "Left_Congested") & (unil_all["A_Theta"]  > 90))))
h_D3 = 100.0 * float(np.mean(((unil_all["NC_State"] == "Right_Congested") & (unil_all["D3_Theta"] < 90)) | ((unil_all["NC_State"] == "Left_Congested") & (unil_all["D3_Theta"] > 90))))
h_D4 = 100.0 * float(np.mean(((unil_all["NC_State"] == "Right_Congested") & (unil_all["D_Theta"]  < 90)) | ((unil_all["NC_State"] == "Left_Congested") & (unil_all["D_Theta"]  > 90))))

dof_rows = []
for lbl, c2, cA, cD3, cD4, is_pct in [
    ("Log Hydraulic Resistance Err",  "T2_LogR",  "A_LogR",   "D3_LogR",   "D_LogR",   False),
    ("Coronal D_h Profile MAE [mm]",  "T2_Dh",    "A_Dh",     "D3_Dh",     "D_Dh",     False),
    ("Bilateral Airflow Split Err",   "T2_Split", "A_Split",  "D3_Split",  "D_Split",  False),
    ("Bilateral Volume Asym Err",     "T2_Asym",  "A_Asym",   "D3_Asym",   "D_Asym",   False),
    ("Mean Cavity Volume Err [cm³]",  "T2_Vol",   "A_Vol",    "D3_Vol",    "D_Vol",    False),
    ("Global 3D Airway Dice",         "T2_Dice",  "A_Dice",   "D3_Dice",   "D_Dice",   False),
    ("Raw Occlusion Recall [%]",      None,       "A_Recall", "D3_Recall", "D_Recall", True),
    ("Open-Airway Over-Erode [%]",    None,       "A_Over",   "D3_Over",   "D_Over",   True),
]:
    sc = 100.0 if is_pct else 1.0
    m2  = round(float(act_all[c2].mean()) * sc, 4) if c2 is not None else "—"
    mA  = round(float(act_all[cA].mean())  * sc, 1 if is_pct else 4)
    mD3 = round(float(act_all[cD3].mean()) * sc, 1 if is_pct else 4)
    mD4 = round(float(act_all[cD4].mean()) * sc, 1 if is_pct else 4)
    dof_rows.append({
        f"Metric (Active n={len(act_all)})": lbl,
        "SSM30": m2,
        "OptA_4DOF": mA,
        "NMF3_4DOF": mD3,
        "NMF4_5DOF": mD4,
        "p(NMF3_vs_A)": _fmt_p(act_all[cA].values,  act_all[cD3].values),
        "p(NMF4_vs_NMF3)": _fmt_p(act_all[cD3].values, act_all[cD4].values),
    })

df_dof = pd.DataFrame(dof_rows)
dof_csv = os.path.join(SIM_DIR, "ablation_apples_to_apples_dof.csv")
df_dof.to_csv(dof_csv, index=False)

print("\n=== MASTER APPLES-TO-APPLES ABLATION TABLE (EQUAL 4-DOF vs. 5-DOF) ===")
print(df_dof.to_string(index=False))
print("\n--- PHASE LOCK & RECIPROCAL EFFICIENCY SUMMARY ---")
print(f"  Option A (3 Anat, 4 DOF) : Phase r = {r_A:+.3f} | Side Acc = {h_A:.1f}% | Med Recip Eff = {100*act_all['A_RecipEff'].median():.1f}%")
print(f"  Option D (3 NMF,  4 DOF) : Phase r = {r_D3:+.3f} | Side Acc = {h_D3:.1f}% | Med Recip Eff = {100*act_all['D3_RecipEff'].median():.1f}%")
print(f"  Option D (4 NMF,  5 DOF) : Phase r = {r_D4:+.3f} | Side Acc = {h_D4:.1f}% | Med Recip Eff = {100*act_all['D_RecipEff'].median():.1f}%")
print(f"\n  -> Saved Master DOF Ablation Table: {dof_csv}")
