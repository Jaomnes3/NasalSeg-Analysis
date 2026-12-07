# """
# 02_nasal_cycle_quantification.py
# Nasal-Cycle Biomarker Extraction, 3D Population Hotspot Atlas,
# SSM-Independence Verification & Parametric Cycle-Swelling CFD Generator
# -----------------------------------------------------------------------
# Consumes read-only outputs from 00_nasal_ssm_master_pipeline.py & 01_ssm_paper_analysis.py:
#   - master_pipeline_v1/processed_domains/               (Stage 1 aligned raw .nrrd)
#   - master_pipeline_v1/optimization_ready/              (Stage 2 repaired .nrrd + pruned 2530 particles)
#   - master_pipeline_v1/optimization_ready/completed_standard_model_final/ (Genus-0 Standard Model)
#   - master_pipeline_v1/optimization_ready/paper_ssm_analysis/             (PC1-PC10 scores & morphometrics)
# """

# +
import os
import glob
import gc
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shapeworks as sw

try:
    from skimage.measure import perimeter as sk_perimeter
except ImportError:
    sk_perimeter = None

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

OUT_DIR    = os.path.join(OPT_DIR, "nasal_cycle_analysis")
SYN_NC_DIR = os.path.join(OUT_DIR, "synthetic_cycle_models")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SYN_NC_DIR, exist_ok=True)

CAV_DOMS           = ["right", "left"]
DOMAIN_ORDER       = ["right", "left", "pharynx"]
PREFERRED_REFS     = {"right": "P112", "left": "P057", "pharynx": "P030"}

# Component 1 tuning
CHOANA_EXCL_YNORM  = 0.94   # Exclude rear 6% flat choanal backstop cap (Pass 0) from cycle occlusion
N_CORONAL_STATIONS = 25     # Coronal slices along y_norm in [0.08, 0.92] for hydraulic conductance
LUMEN_SEARCH_MM    = 2.5    # Search radius around wall landmark to read adjacent medial lumen width
INTENSITY_PCT_THR  = 30.0   # Lower 30% of I_NC = Neutral_Patent (auto-calibrated & printed for tuning)
LATERALITY_THR     = 0.20   # |Psi_NC| > 0.20 => Unilateral Right/Left Congested; else Bilateral In-Phase

# Component 2 tuning (Parametric Swelling on Standard Model)
MIN_SAFE_GAP_MM    = 0.35   # Minimum opposing-wall clearance preserved for healthy CFD boundary layers
FIELD_SMOOTH_ITERS = 6      # Mesh-graph Laplacian passes on clamped swelling field (prevents creases)
EXPORT_SYN_STLS    = True

SYNTHETIC_CYCLE_STATES = [
    # (Tag, Right_Max_Swelling_mm, Left_Max_Swelling_mm, Description)
    ("NC0_Baseline_Neutral",      0.00, 0.00, "Unmodified Genus-0 Standard Model"),
    ("NC1_RightMild_LeftOpen",    0.80, 0.00, "Mild Right Turbinate/Common-Meatus Engorgement"),
    ("NC2_RightSevere_LeftOpen",  1.60, 0.00, "Severe Right Congestion (Left-Dominant Flow)"),
    ("NC3_LeftSevere_RightOpen",  0.00, 1.60, "Severe Left Congestion (Right-Dominant Flow)"),
    ("NC4_BilateralModerate",     1.00, 1.00, "In-Phase Bilateral Moderate Engorgement"),
]

EXCLUDE_SET = {
    "P002", "P005", "P009", "P015", "P016", "P021", "P025", "P026", "P028",
    "P031", "P033", "P039", "P040", "P042", "P043", "P046", "P047", "P048",
    "P049", "P053", "P056", "P060", "P061", "P067", "P073", "P074", "P076",
    "P077", "P078", "P079", "P080", "P081", "P083", "P087", "P089", "P090",
    "P093", "P096", "P100", "P101", "P103", "P105", "P108", "P110", "P111",
    "P114", "P117", "P118", "P121", "P122", "P124", "P126", "P127", "P129",
    "P130", "P013"
}


# +
# =========================================================================
# 2. FILE DISCOVERY & GEOMETRY HELPERS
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
    """Auto-discovers Stage-1 aligned raw binary .nrrd mask across naming conventions."""
    dom_num = {"right": "3", "left": "4", "pharynx": "5"}[dom]
    cands = [
        os.path.join(RAW_DIR, f"{subj}_{dom}.nrrd"),
        os.path.join(RAW_DIR, f"{subj}_{dom}_aligned.nrrd"),
        os.path.join(RAW_DIR, f"{subj}_{dom}_registered.nrrd"),
        os.path.join(RAW_DIR, f"{subj}_{dom}_raw.nrrd"),
        os.path.join(RAW_DIR, f"{subj}_label{dom_num}.nrrd"),
        os.path.join(OPT_DIR, f"{subj}_{dom}_raw.nrrd"),
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    # Glob fallback inside RAW_DIR
    hits = sorted(glob.glob(os.path.join(RAW_DIR, f"{subj}*{dom}*.nrrd")))
    return hits[0] if hits else None


def phys_to_zyx_indices(pts_xyz, sitk_img):
    """Vectorized LPS physical (x, y, z) -> integer numpy array indices (iz, iy, ix)."""
    org = np.array(sitk_img.GetOrigin(), dtype=np.float64)
    sp  = np.array(sitk_img.GetSpacing(), dtype=np.float64)
    dr  = np.array(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    idx_xyz = np.round(((pts_xyz - org[None, :]) @ dr) / sp[None, :]).astype(np.int64)
    shp_zyx = sitk.GetArrayViewFromImage(sitk_img).shape  # (Z, Y, X)
    ix = np.clip(idx_xyz[:, 0], 0, shp_zyx[2] - 1)
    iy = np.clip(idx_xyz[:, 1], 0, shp_zyx[1] - 1)
    iz = np.clip(idx_xyz[:, 2], 0, shp_zyx[0] - 1)
    return iz, iy, ix


def slice_perimeter_mm(mask_2d, sz, sx):
    if not np.any(mask_2d):
        return 0.0
    if sk_perimeter is not None and abs(sz - sx) < 1e-4:
        return float(sk_perimeter(mask_2d, neighborhood=4) * sz)
    # Pure-NumPy fallback with Crofton/Cauchy staircase factor (~pi/4)
    m = np.pad(mask_2d.astype(np.int8), 1, mode="constant", constant_values=0)
    eh = np.sum(np.abs(m[:, 1:] - m[:, :-1])) * sz
    ev = np.sum(np.abs(m[1:, :] - m[:-1, :])) * sx
    return float(0.7854 * (eh + ev))


def coronal_hydraulic_profile(mask_zyx, sp_zyx, y_indices):
    """
    Computes coronal area A [mm^2], perimeter P [mm], hydraulic diameter Dh [mm],
    and laminar Poiseuille conductance proxy G = A * Dh^2 [mm^4] across normalized Y slices.
    """
    sz, sy, sx = sp_zyx
    pix_area = sz * sx
    A_arr, P_arr, Dh_arr, G_arr = [], [], [], []
    for iy in y_indices:
        sl = mask_zyx[:, iy, :]
        a = float(np.sum(sl)) * pix_area
        if a <= 0.0:
            A_arr.append(0.0); P_arr.append(0.0); Dh_arr.append(0.0); G_arr.append(0.0)
            continue
        p = max(slice_perimeter_mm(sl, sz, sx), 1e-6)
        dh = 4.0 * a / p
        A_arr.append(a); P_arr.append(p); Dh_arr.append(dh); G_arr.append(a * (dh ** 2))
    A_arr, Dh_arr, G_arr = np.array(A_arr), np.array(Dh_arr), np.array(G_arr)
    dy_step = float(np.mean(np.diff(y_indices))) * sy if len(y_indices) > 1 else sy
    # Integrated resistance proxy R = sum(dy / max(G, floor)) [mm^-3]
    # Floor of 1.0 mm^4 (~0.7mm x 0.7mm pinhole) prevents inf while penalizing total closure sharply
    R_tot = float(np.sum(dy_step / np.maximum(G_arr, 1.0)))
    return {
        "A": A_arr, "Dh": Dh_arr, "G": G_arr,
        "Dh_min": float(np.min(Dh_arr)), "Dh_mean": float(np.mean(Dh_arr)),
        "A_min": float(np.min(A_arr)),   "R_proxy": R_tot
    }


def load_vtk_vf(vtk_path):
    m = sw.Mesh(vtk_path)
    v = np.array(m.points(), dtype=np.float64)
    f = np.array(m.faces(), dtype=np.int64)
    del m
    return v, f


def mesh_normals_and_volume(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vol_mm3 = float(np.sum(v[f[:, 0]] * fn)) / 6.0
    if vol_mm3 < 0.0:
        fn = -fn
        vol_mm3 = -vol_mm3
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn); np.add.at(vn, f[:, 1], fn); np.add.at(vn, f[:, 2], fn)
    vn_u = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vol_mm3, vn_u, fn_u


def mesh_topology_and_folds(v, f, fn_u):
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    es = np.sort(edges, axis=1)
    uniq_e, counts = np.unique(es, axis=0, return_counts=True)
    n_boundary = int(np.sum(counts == 1))
    adj = csr_matrix((np.ones(len(uniq_e), dtype=np.int8), (uniq_e[:, 0], uniq_e[:, 1])), shape=(len(v), len(v)))
    n_comp = int(connected_components(adj, directed=False)[0])
    genus = float(n_comp - 0.5 * (len(v) - len(uniq_e) + len(f)))
    f_ids = np.tile(np.arange(len(f)), 3)
    ord_i = np.lexsort((es[:, 1], es[:, 0]))
    eo, fo = es[ord_i], f_ids[ord_i]
    same = np.all(eo[:-1] == eo[1:], axis=1)
    ang = np.degrees(np.arccos(np.clip(np.sum(fn_u[fo[:-1][same]] * fn_u[fo[1:][same]], axis=1), -1.0, 1.0)))
    return {
        "Genus": round(genus, 2), "Watertight": (n_boundary == 0),
        "Folds_120": int(np.sum(ang > 120.0)), "Folds_150": int(np.sum(ang > 150.0))
    }


def write_vtk_and_stl(dom_vf_dict, out_vtk, out_stl=None):
    all_v, all_f, off = [], [], 0
    for d in [k for k in DOMAIN_ORDER if k in dom_vf_dict]:
        v, f = dom_vf_dict[d]
        all_v.append(v); all_f.append(f + off); off += len(v)
    V, F = np.vstack(all_v), np.vstack(all_f)
    with open(out_vtk, "w", encoding="utf-8") as fp:
        fp.write("# vtk DataFile Version 3.0\nSynthetic Nasal-Cycle Airway\nASCII\nDATASET POLYDATA\n")
        fp.write(f"POINTS {len(V)} float\n"); np.savetxt(fp, V, fmt="%.6f")
        fp.write(f"POLYGONS {len(F)} {len(F) * 4}\n")
        np.savetxt(fp, np.column_stack([np.full(len(F), 3, dtype=np.int64), F]), fmt="%d")
    if out_stl is not None:
        sw.Mesh(out_vtk).write(out_stl)


def classify_cavity_zones(pts_xyz, dom):
    """
    Assigns each 3D point (landmark or voxel centroid) into 5 standardized nasal zones
    using normalized AP (y_norm), SI (z_norm), and medial-vs-lateral position.
    LPS frame: Right cavity is -X (medial = max X), Left cavity is +X (medial = min X).
    """
    y0, y1 = float(np.percentile(pts_xyz[:, 1], 1)), float(np.percentile(pts_xyz[:, 1], 99))
    z0, z1 = float(np.percentile(pts_xyz[:, 2], 1)), float(np.percentile(pts_xyz[:, 2], 99))
    yn = (pts_xyz[:, 1] - y0) / max(y1 - y0, 1e-6)
    zn = (pts_xyz[:, 2] - z0) / max(z1 - z0, 1e-6)

    # Medial wall reference X: 95th pct for Right (-X cavity), 5th pct for Left (+X cavity)
    x_med = float(np.percentile(pts_xyz[:, 0], 95)) if dom == "right" else float(np.percentile(pts_xyz[:, 0], 5))
    lat_dist = (x_med - pts_xyz[:, 0]) if dom == "right" else (pts_xyz[:, 0] - x_med)

    zones = np.full(len(pts_xyz), "Common_Meatus", dtype=object)
    zones[yn <= 0.25] = "Vestibule_Valve"
    zones[(yn > 0.25) & (zn >= 0.78)] = "Olfactory_Roof"
    zones[(yn > 0.25) & (zn < 0.36)] = "Inferior_Meatus"
    zones[(yn > 0.25) & (zn >= 0.36) & (zn < 0.78) & (lat_dist > 4.5)] = "Middle_Meatus"
    zones[yn > CHOANA_EXCL_YNORM] = "Posterior_Choana"
    return zones, yn, zn


# +
# =========================================================================
# 3. COMPONENT 1: COHORT NASAL-CYCLE EXTRACTION & TROUBLESHOOTING GATE 0
# =========================================================================
r_files = sorted(glob.glob(os.path.join(P_DIR, "P*_right*world.particles"))) or \
          sorted(glob.glob(os.path.join(P_DIR, "P*_right*local.particles")))
cand_subjs = [s for s in sorted({os.path.basename(f).split("_")[0] for f in r_files}) if s not in EXCLUDE_SET]

valid_subjs, dom_clouds = [], {d: [] for d in CAV_DOMS}
missing_raw, grid_mismatch, subset_violations = [], [], []

print("=========================================================================")
print(" 02 NASAL CYCLE QUANTIFICATION & PARAMETRIC SWELLING GENERATOR           ")
print("=========================================================================")

for s in cand_subjs:
    p_ok = all(find_pfile(s, d) for d in CAV_DOMS)
    rep_ok = all(os.path.exists(os.path.join(OPT_DIR, f"{s}_{d}_repaired.nrrd")) for d in CAV_DOMS)
    raw_paths = {d: find_raw_nrrd(s, d) for d in CAV_DOMS}
    if not (p_ok and rep_ok):
        continue
    if not all(raw_paths.values()):
        missing_raw.append(s)
        continue
    valid_subjs.append(s)
    for d in CAV_DOMS:
        dom_clouds[d].append(np.loadtxt(find_pfile(s, d)))

N = len(valid_subjs)
print(f"--- TROUBLESHOOTING GATE 0: RAW vs. REPAIRED FILE AUDIT ---")
print(f"  Matched Subjects (Raw + Repaired + Pruned Particles): {N} / {len(cand_subjs)}")
if missing_raw:
    print(f"  [WARN] Missing Stage-1 raw .nrrd in {RAW_DIR} for {len(missing_raw)} subjects: {missing_raw[:8]}")
    if N == 0:
        sample_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.nrrd")))[:8]
        raise FileNotFoundError(
            f"Could not match raw .nrrd filenames in {RAW_DIR}. Sample files found: {[os.path.basename(x) for x in sample_files]}"
        )

dom_clouds = {d: np.stack(dom_clouds[d], axis=0) for d in CAV_DOMS}
mean_pts   = {d: np.mean(dom_clouds[d], axis=0) for d in CAV_DOMS}
mean_zones = {d: classify_cavity_zones(mean_pts[d], d)[0] for d in CAV_DOMS}

ZONES_5 = ["Vestibule_Valve", "Inferior_Meatus", "Common_Meatus", "Middle_Meatus", "Olfactory_Roof"]

# Per-subject landmark fields: binary occlusion o_{n,i} & continuous lumen thinning dh_{n,i} [mm]
lm_occ = {d: np.zeros((N, dom_clouds[d].shape[1]), dtype=np.float32) for d in CAV_DOMS}
lm_dh  = {d: np.zeros((N, dom_clouds[d].shape[1]), dtype=np.float32) for d in CAV_DOMS}
lm_h_raw = {d: np.zeros((N, dom_clouds[d].shape[1]), dtype=np.float32) for d in CAV_DOMS}
lm_h_rep = {d: np.zeros((N, dom_clouds[d].shape[1]), dtype=np.float32) for d in CAV_DOMS}

side_rows = []
print(f"\n--- EXTRACTING LAYER A (ZONAL OCCLUSION) & LAYER B (HYDRAULIC CONDUCTANCE) ---")

for idx_s, s in enumerate(valid_subjs):
    for d in CAV_DOMS:
        raw_im = sitk.ReadImage(find_raw_nrrd(s, d))
        rep_im = sitk.ReadImage(os.path.join(OPT_DIR, f"{s}_{d}_repaired.nrrd"))

        raw_arr = (sitk.GetArrayFromImage(raw_im) > 0)
        rep_arr = (sitk.GetArrayFromImage(rep_im) > 0)

        # Gate 0: Verify identical lattice & add-only repair invariant
        if raw_arr.shape != rep_arr.shape:
            grid_mismatch.append((s, d, raw_arr.shape, rep_arr.shape))
            raw_im = sitk.Resample(raw_im, rep_im, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            raw_arr = (sitk.GetArrayFromImage(raw_im) > 0)

        n_outside = int(np.sum(raw_arr & (~rep_arr)))
        if n_outside > 25:
            subset_violations.append((s, d, n_outside))

        sp_xyz = rep_im.GetSpacing()
        sp_zyx = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))
        vox_mm3 = sp_zyx[0] * sp_zyx[1] * sp_zyx[2]
        h_vox = float(np.mean(sp_zyx))

        # Cavity Y and Z bounds on repaired volume (excluding rear choanal cap)
        zs, ys, xs = np.where(rep_arr)
        y_lo, y_hi = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
        z_lo, z_hi = int(np.percentile(zs, 1)), int(np.percentile(zs, 99))
        y_cho_cut  = int(round(y_lo + CHOANA_EXCL_YNORM * max(y_hi - y_lo, 1)))

        # Layer A: Occlusion mask excluding Pass 0 flat choanal backstop
        occ_all = rep_arr & (~raw_arr)
        occ_cyc = occ_all.copy()
        occ_cyc[:, y_cho_cut:, :] = False
        occ_cho = occ_all & (~occ_cyc)

        vol_raw_mm3 = float(np.sum(raw_arr)) * vox_mm3
        vol_rep_mm3 = float(np.sum(rep_arr)) * vox_mm3
        occ_vol_mm3 = float(np.sum(occ_cyc)) * vox_mm3
        cho_vol_mm3 = float(np.sum(occ_cho)) * vox_mm3
        occ_frac    = occ_vol_mm3 / max(vol_rep_mm3, 1e-6)

        # Zonal breakdown of occlusion voxels using same LPS normalized rules
        z_vols = {zn: 0.0 for zn in ZONES_5}
        if np.any(occ_cyc):
            oz, oy, ox = np.where(occ_cyc)
            yn_o = (oy - y_lo) / max(y_hi - y_lo, 1.0)
            zn_o = (oz - z_lo) / max(z_hi - z_lo, 1.0)
            x_med_vox = float(np.percentile(xs, 95)) if d == "right" else float(np.percentile(xs, 5))
            lat_mm = ((x_med_vox - ox) if d == "right" else (ox - x_med_vox)) * sp_zyx[2]

            m_vest = (yn_o <= 0.25)
            m_roof = (yn_o > 0.25) & (zn_o >= 0.78)
            m_inf  = (yn_o > 0.25) & (zn_o < 0.36)
            m_mid  = (yn_o > 0.25) & (zn_o >= 0.36) & (zn_o < 0.78) & (lat_mm > 4.5)
            m_com  = (yn_o > 0.25) & (zn_o >= 0.36) & (zn_o < 0.78) & (lat_mm <= 4.5)
            z_vols["Vestibule_Valve"] = float(np.sum(m_vest)) * vox_mm3
            z_vols["Olfactory_Roof"]  = float(np.sum(m_roof)) * vox_mm3
            z_vols["Inferior_Meatus"] = float(np.sum(m_inf))  * vox_mm3
            z_vols["Middle_Meatus"]   = float(np.sum(m_mid))  * vox_mm3
            z_vols["Common_Meatus"]   = float(np.sum(m_com))  * vox_mm3

        # Layer B: 3D Medial Lumen Width (2 * EDT) + 25-Station Coronal Hydraulic Profile
        # Local maximum filter (radius = LUMEN_SEARCH_MM) lets boundary landmarks read adjacent passage width
        rad_v = max(1, int(round(LUMEN_SEARCH_MM / h_vox)))
        w_raw_3d = 2.0 * ndimage.distance_transform_edt(raw_arr, sampling=sp_zyx).astype(np.float32)
        w_rep_3d = 2.0 * ndimage.distance_transform_edt(rep_arr, sampling=sp_zyx).astype(np.float32)
        w_raw_adj = ndimage.maximum_filter(w_raw_3d, size=2 * rad_v + 1)
        w_rep_adj = ndimage.maximum_filter(w_rep_3d, size=2 * rad_v + 1)

        # Sample continuous narrowing & binary occlusion onto subject's homologous landmarks
        iz, iy, ix = phys_to_zyx_indices(dom_clouds[d][idx_s], rep_im)
        h_raw_s = w_raw_adj[iz, iy, ix]
        h_rep_s = w_rep_adj[iz, iy, ix]
        dh_s    = np.maximum(0.0, h_rep_s - h_raw_s)

        # Binary occlusion indicator at landmark: occ_cyc within 1.5 mm (3 voxels)
        occ_dil = ndimage.binary_dilation(occ_cyc, iterations=2)
        occ_s   = occ_dil[iz, iy, ix].astype(np.float32)

        lm_h_raw[d][idx_s] = h_raw_s
        lm_h_rep[d][idx_s] = h_rep_s
        lm_dh[d][idx_s]    = dh_s
        lm_occ[d][idx_s]   = occ_s

        # 25 coronal stations across y_norm in [0.08, 0.92]
        y_st = np.unique(np.round(np.linspace(y_lo + 0.08 * (y_hi - y_lo),
                                              y_lo + 0.92 * (y_hi - y_lo),
                                              N_CORONAL_STATIONS)).astype(int))
        prof_raw = coronal_hydraulic_profile(raw_arr, sp_zyx, y_st)
        prof_rep = coronal_hydraulic_profile(rep_arr, sp_zyx, y_st)

        r_ratio = prof_raw["R_proxy"] / max(prof_rep["R_proxy"], 1e-9)
        log_r_amp = float(np.log(max(r_ratio, 1.0)))
        dh_thin_frac = float(np.clip(1.0 - prof_raw["Dh_mean"] / max(prof_rep["Dh_mean"], 1e-6), 0.0, 1.0))

        row = {
            "Subject": s, "Domain": d,
            "Vol_Raw_cm3": round(vol_raw_mm3 / 1000.0, 3),
            "Vol_Rep_cm3": round(vol_rep_mm3 / 1000.0, 3),
            "Occ_Cyc_mm3": round(occ_vol_mm3, 1),
            "Occ_ChoanaCap_mm3": round(cho_vol_mm3, 1),
            "Occ_Frac": round(occ_frac, 5),
            "Dh_Raw_Mean_mm": round(prof_raw["Dh_mean"], 3),
            "Dh_Rep_Mean_mm": round(prof_rep["Dh_mean"], 3),
            "Dh_Raw_Min_mm":  round(prof_raw["Dh_min"], 3),
            "Dh_Thin_Frac":   round(dh_thin_frac, 5),
            "R_Raw_Proxy":    round(prof_raw["R_proxy"], 5),
            "R_Rep_Proxy":    round(prof_rep["R_proxy"], 5),
            "R_Amp_Ratio":    round(r_ratio, 4),
            "Log_R_Amp":      round(log_r_amp, 5),
            "LM_Mean_dH_mm":  round(float(np.mean(dh_s)), 4),
            "LM_Occ_Pct":     round(100.0 * float(np.mean(occ_s)), 2),
        }
        for zn in ZONES_5:
            row[f"Occ_{zn}_mm3"] = round(z_vols[zn], 1)
        side_rows.append(row)

    if (idx_s + 1) % 15 == 0 or (idx_s + 1) == N:
        gc.collect()
        print(f"  [{idx_s+1:2d}/{N}] Processed {s}")

print(f"  [GATE 0 AUDIT] Grid mismatches: {len(grid_mismatch)} | Add-only violations (>25 vox): {len(subset_violations)}")

df_side = pd.DataFrame(side_rows)
df_side.to_csv(os.path.join(OUT_DIR, "nasal_cycle_per_side_metrics.csv"), index=False)

# +
# =========================================================================
# 4. COMPOSITE 2D NASAL-CYCLE STATE (I_NC, Psi_NC) & PCA INDEPENDENCE AUDIT
# =========================================================================
# Normalize each non-negative congestion component by its cohort RMS (anchor at 0 = open)
rms_occ = max(float(np.sqrt(np.mean(df_side["Occ_Frac"].values ** 2))), 1e-6)
rms_logr = max(float(np.sqrt(np.mean(df_side["Log_R_Amp"].values ** 2))), 1e-6)
rms_dh  = max(float(np.sqrt(np.mean(df_side["Dh_Thin_Frac"].values ** 2))), 1e-6)

df_side["C_Side"] = (
    (df_side["Occ_Frac"] / rms_occ) +
    (df_side["Log_R_Amp"] / rms_logr) +
    (df_side["Dh_Thin_Frac"] / rms_dh)
) / 3.0

df_r = df_side[df_side["Domain"] == "right"].set_index("Subject")
df_l = df_side[df_side["Domain"] == "left"].set_index("Subject")

sub_rows = []
for s in valid_subjs:
    cr, cl = float(df_r.loc[s, "C_Side"]), float(df_l.loc[s, "C_Side"])
    i_nc = float(np.sqrt(cr ** 2 + cl ** 2))
    psi_nc = float((cr - cl) / (cr + cl + 0.15))  # Regularized so open/open -> 0
    phi_deg = float(np.degrees(np.arctan2(cr, cl))) if (cr + cl) > 1e-6 else 45.0
    # Raw vs Repaired airflow conductance split proxy (G_tot ~ 1/R_proxy)
    gr_raw, gl_raw = 1.0 / max(df_r.loc[s, "R_Raw_Proxy"], 1e-9), 1.0 / max(df_l.loc[s, "R_Raw_Proxy"], 1e-9)
    gr_rep, gl_rep = 1.0 / max(df_r.loc[s, "R_Rep_Proxy"], 1e-9), 1.0 / max(df_l.loc[s, "R_Rep_Proxy"], 1e-9)
    split_raw = (gr_raw - gl_raw) / max(gr_raw + gl_raw, 1e-9)
    split_rep = (gr_rep - gl_rep) / max(gr_rep + gl_rep, 1e-9)
    sub_rows.append({
        "Subject": s,
        "C_Right": round(cr, 4), "C_Left": round(cl, 4),
        "I_NC_Intensity": round(i_nc, 4),
        "Psi_NC_Laterality": round(psi_nc, 4),
        "Phi_NC_deg": round(phi_deg, 1),
        "Occ_Total_mm3": round(float(df_r.loc[s, "Occ_Cyc_mm3"] + df_l.loc[s, "Occ_Cyc_mm3"]), 1),
        "R_Amp_Right": round(float(df_r.loc[s, "R_Amp_Ratio"]), 3),
        "R_Amp_Left":  round(float(df_l.loc[s, "R_Amp_Ratio"]), 3),
        "FlowSplit_Raw_RL": round(split_raw, 4),
        "FlowSplit_Rep_RL": round(split_rep, 4),
        "FlowSplit_CycleDelta": round(split_raw - split_rep, 4),
    })

df_nc = pd.DataFrame(sub_rows)
i_thr = float(np.percentile(df_nc["I_NC_Intensity"].values, INTENSITY_PCT_THR))


def _assign_state(row):
    if row["I_NC_Intensity"] < i_thr:
        return "Neutral_Patent"
    if row["Psi_NC_Laterality"] > LATERALITY_THR:
        return "Right_Congested"
    if row["Psi_NC_Laterality"] < -LATERALITY_THR:
        return "Left_Congested"
    return "Bilateral_InPhase"


df_nc["NC_State"] = df_nc.apply(_assign_state, axis=1)
df_nc.to_csv(os.path.join(OUT_DIR, "nasal_cycle_subject_states.csv"), index=False)

print(f"\n=== COHORT NASAL-CYCLE STATE BREAKDOWN (N={N}, Neutral Threshold I_NC < {i_thr:.3f}) ===")
print(df_nc["NC_State"].value_counts().to_string())
print("\n--- TOP 10 MOST INTENSE NASAL-CYCLE CASES ---")
print(df_nc.nlargest(10, "I_NC_Intensity")[
    ["Subject", "NC_State", "I_NC_Intensity", "Psi_NC_Laterality", "Occ_Total_mm3", "R_Amp_Right", "R_Amp_Left", "FlowSplit_CycleDelta"]
].to_string(index=False))

# Zonal population summary
z_tot_rows = []
for zn in ZONES_5:
    col = f"Occ_{zn}_mm3"
    vals = df_side[col].values
    z_tot_rows.append({
        "Zone": zn,
        "Mean_mm3_per_Side": round(float(np.mean(vals)), 1),
        "Median_mm3": round(float(np.median(vals)), 1),
        "Affected_Sides_gt5mm3": f"{int(np.sum(vals > 5.0))}/{len(vals)} ({100.0*np.mean(vals > 5.0):.1f}%)",
        "Share_of_Total_Occ_Pct": round(100.0 * float(np.sum(vals)) / max(float(df_side["Occ_Cyc_mm3"].sum()), 1e-6), 1)
    })
df_zones = pd.DataFrame(z_tot_rows)
df_zones.to_csv(os.path.join(OUT_DIR, "nasal_cycle_zonal_summary.csv"), index=False)
print("\n=== ZONAL OCCLUSION DISTRIBUTION (EXCLUDING CHOANAL BACKSTOP) ===")
print(df_zones.to_string(index=False))

# Independence check against 01 SSM PCA scores (PC1..PC10) & Septal Midline
rel_csv = os.path.join(PAPER_DIR, "target_geometries_relative_to_standard.csv")
nc_check_cols = ["I_NC_Intensity", "Psi_NC_Laterality", "Occ_Total_mm3", "FlowSplit_CycleDelta"]
ssm_cols = [f"PC{m+1}_Z" for m in range(10)] + ["Septal_Midline_X_mm", "LR_Vol_Asym"]
r_indep, p_indep = None, None
if os.path.exists(rel_csv):
    df_rel = pd.read_csv(rel_csv)
    df_m = df_nc.merge(df_rel[["Subject"] + [c for c in ssm_cols if c in df_rel.columns]], on="Subject", how="inner")
    ssm_present = [c for c in ssm_cols if c in df_m.columns]
    r_indep = np.zeros((len(nc_check_cols), len(ssm_present)))
    p_indep = np.zeros((len(nc_check_cols), len(ssm_present)))
    for i, c1 in enumerate(nc_check_cols):
        for j, c2 in enumerate(ssm_present):
            r_indep[i, j], p_indep[i, j] = pearsonr(df_m[c1].values, df_m[c2].values)
    df_ind = pd.DataFrame(np.round(r_indep, 3), index=nc_check_cols, columns=ssm_present)
    df_ind.to_csv(os.path.join(OUT_DIR, "nasal_cycle_vs_ssm_independence_r.csv"))
    print("\n=== INDEPENDENCE AUDIT: NASAL CYCLE FEATURES vs. STRUCTURAL SSM (PEARSON r) ===")
    print(df_ind.to_string())

# Publication 3-Panel Cohort Cycle Diagnostic Figure
plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
fig_d, axes_d = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)

# Panel A: (C_Right, C_Left) State Plane
state_colors = {
    "Neutral_Patent": "#64748b", "Right_Congested": "#d97706",
    "Left_Congested": "#be123c", "Bilateral_InPhase": "#1d4ed8"
}
for st, col in state_colors.items():
    sub = df_nc[df_nc["NC_State"] == st]
    axes_d[0].scatter(sub["C_Right"], sub["C_Left"], s=42, color=col, alpha=0.85, edgecolor="white", lw=0.5, label=f"{st} ({len(sub)})")
mx_c = max(float(df_nc[["C_Right", "C_Left"]].values.max()) * 1.08, 1.5)
th = np.linspace(0, np.pi / 2, 100)
axes_d[0].plot(i_thr * np.cos(th), i_thr * np.sin(th), "k--", lw=1.0, alpha=0.6)
axes_d[0].plot([0, mx_c], [0, mx_c], "k:", lw=0.9, alpha=0.5)
axes_d[0].set_xlim(-0.05, mx_c); axes_d[0].set_ylim(-0.05, mx_c); axes_d[0].set_aspect("equal")
axes_d[0].set_xlabel("Right Cavity Congestion Score ($C_R$)")
axes_d[0].set_ylabel("Left Cavity Congestion Score ($C_L$)")
axes_d[0].set_title("(a) 2D Cohort Nasal-Cycle State Plane")
axes_d[0].grid(alpha=0.25); axes_d[0].legend(frameon=False, fontsize=8, loc="upper right")

# Panel B: Zonal Occlusion Share
axes_d[1].barh(df_zones["Zone"], df_zones["Share_of_Total_Occ_Pct"], color="#1E64B4", alpha=0.85)
for idx_z, val in enumerate(df_zones["Share_of_Total_Occ_Pct"]):
    axes_d[1].text(val + 0.8, idx_z, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
axes_d[1].set_xlabel("Share of Total Cyclic Occlusion Volume (%)")
axes_d[1].set_title("(b) Anatomical Localization of Mucosal Collapse")
axes_d[1].set_xlim(0, max(df_zones["Share_of_Total_Occ_Pct"].max() * 1.22, 10.0))
axes_d[1].grid(axis="x", alpha=0.25)

# Panel C: Independence Heatmap vs PC1-PC10
if r_indep is not None:
    im = axes_d[2].imshow(r_indep, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    axes_d[2].set_xticks(range(len(ssm_present)))
    axes_d[2].set_xticklabels([c.replace("_Z", "").replace("Septal_Midline_X_mm", "SeptX").replace("LR_Vol_Asym", "LR_Asym") for c in ssm_present], rotation=45, ha="right", fontsize=7.5)
    axes_d[2].set_yticks(range(len(nc_check_cols)))
    axes_d[2].set_yticklabels(["Intensity I_NC", "Laterality Psi", "Occ Vol", "FlowSplit Δ"], fontsize=8)
    for i in range(r_indep.shape[0]):
        for j in range(r_indep.shape[1]):
            if abs(r_indep[i, j]) >= 0.23 and p_indep[i, j] < 0.05:
                axes_d[2].text(j, i, f"{r_indep[i,j]:+.2f}", ha="center", va="center", fontsize=7,
                               color="white" if abs(r_indep[i,j]) > 0.35 else "black", fontweight="bold")
    fig_d.colorbar(im, ax=axes_d[2], fraction=0.04, pad=0.02, label="Pearson $r$")
    axes_d[2].set_title("(c) Decoupling Audit: Cycle vs. Structural SSM")
fig_d.tight_layout()
diag_fig_path = os.path.join(OUT_DIR, "fig_nasal_cycle_diagnostics.png")
fig_d.savefig(diag_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"  -> Saved Cohort Nasal-Cycle Diagnostic Figure: {diag_fig_path}")

# +
# =========================================================================
# 5. SEPTAL-ADJUSTED LATERALITY + 3D HOTSPOT ATLAS & ERECTILE SWELL WEIGHT
# =========================================================================
USE_PHYSIOLOGICAL_ERECTILE_TAPER = True   # Focuses swelling on turbinate erectile tissue & ant. septal swell body
MIN_SAFE_GAP_MM                  = 0.45   # Strict opposing-wall clearance floor enforced at every sub-step
MAX_STEP_MM                      = 0.15   # Small sub-step size prevents concave focal-center folding
MAX_ALLOWED_DIHEDRAL_DEG         = 135.0  # Roll back any vertex move that would crease > 135°

# Add septal-deviation-adjusted cycle laterality residual (disentangles bony septum from mucosal phase)
if os.path.exists(rel_csv):
    df_sep = pd.read_csv(rel_csv)[["Subject", "Septal_Midline_X_mm"]]
    df_tmp = df_nc.merge(df_sep, on="Subject", how="left")
    sx = df_tmp["Septal_Midline_X_mm"].values
    py = df_tmp["Psi_NC_Laterality"].values
    slope_s, intercept_s = np.polyfit(sx, py, 1)
    df_nc["Psi_NC_SeptalResidual"] = np.round(py - (slope_s * sx + intercept_s), 4)
    df_nc.to_csv(os.path.join(OUT_DIR, "nasal_cycle_subject_states.csv"), index=False)
    r_res, _ = pearsonr(df_nc["Psi_NC_SeptalResidual"].values, sx)
    print(f"  -> Saved Septal-Adjusted Laterality Residual (Psi_NC_SeptalResidual vs Septal_Midline_X r = {r_res:+.3f})")

std_vf = {
    "right":   load_vtk_vf(os.path.join(FINAL_DIR, f"mean_right_{PREFERRED_REFS['right']}.vtk")),
    "left":    load_vtk_vf(os.path.join(FINAL_DIR, f"mean_left_{PREFERRED_REFS['left']}.vtk")),
    "pharynx": load_vtk_vf(os.path.join(FINAL_DIR, f"mean_pharynx_{PREFERRED_REFS['pharynx']}.vtk")),
}


def project_lm_scalar_to_mesh(lm_pts, lm_vals, mesh_verts, k_nn=8, sigma_mm=3.5):
    dists, idx = cKDTree(lm_pts).query(mesh_verts, k=k_nn)
    w = np.exp(-0.5 * (dists / sigma_mm) ** 2)
    return np.sum(w * lm_vals[idx], axis=1) / np.maximum(np.sum(w, axis=1), 1e-12)


hotspot_occ_v, hotspot_dh_v, swell_weight_v = {}, {}, {}
for d in CAV_DOMS:
    mv, mf = std_vf[d]
    _, vn0, _ = mesh_normals_and_volume(mv, mf)
    occ_freq_lm = 100.0 * np.mean(lm_occ[d], axis=0)
    dh_mean_lm  = np.mean(lm_dh[d], axis=0)

    occ_v = project_lm_scalar_to_mesh(mean_pts[d], occ_freq_lm, mv)
    dh_v  = project_lm_scalar_to_mesh(mean_pts[d], dh_mean_lm,  mv)
    hotspot_occ_v[d] = occ_v
    hotspot_dh_v[d]  = dh_v

    # Empirical normalized spatial template w_emp(v) in [0, 1]
    raw_w = (dh_v / max(float(np.percentile(dh_v, 95)), 1e-6)) + 0.5 * (occ_v / max(float(np.percentile(occ_v, 95)), 1e-6))
    w_emp = np.clip(raw_w / max(float(np.percentile(raw_w, 95)), 1e-6), 0.0, 1.0)

    # Smooth boundary taper: zero swelling at nostril inlet (y_norm < 0.08) and choanal interface (y_norm > 0.88)
    y0, y1 = float(np.percentile(mv[:, 1], 1)), float(np.percentile(mv[:, 1], 99))
    z0, z1 = float(np.percentile(mv[:, 2], 1)), float(np.percentile(mv[:, 2], 99))
    yn_v = (mv[:, 1] - y0) / max(y1 - y0, 1e-6)
    zn_v = (mv[:, 2] - z0) / max(z1 - z0, 1e-6)

    taper_ant  = np.clip((yn_v - 0.08) / 0.10, 0.0, 1.0)
    taper_post = np.clip((0.90 - yn_v) / 0.10, 0.0, 1.0)

    if USE_PHYSIOLOGICAL_ERECTILE_TAPER:
        # 1) Protect rigid olfactory roof (z_norm > 0.72) and rigid hard palate floor (z_norm < 0.06)
        taper_olf   = np.clip((0.76 - zn_v) / 0.14, 0.0, 1.0)
        taper_floor = np.clip((zn_v - 0.04) / 0.08, 0.0, 1.0)

        # 2) Separate medial septal wall vs lateral turbinate walls using LPS outward normal X
        #    Right cavity (-X): medial septum has outward normal +X (vn_x > +0.45); lateral turbinate has vn_x < +0.45
        #    Left  cavity (+X): medial septum has outward normal -X (vn_x < -0.45); lateral turbinate has vn_x > -0.45
        med_sign = vn0[:, 0] if d == "right" else (-vn0[:, 0])
        is_septal = np.clip((med_sign - 0.35) / 0.40, 0.0, 1.0)

        # Anterior septal swell body (y_norm ~ 0.22-0.52, z_norm ~ 0.28-0.62) swells moderately (0.65);
        # posterior rigid bony septum stays mostly stationary (0.20)
        swell_body = np.exp(-0.5 * ((yn_v - 0.36) / 0.14) ** 2 - 0.5 * ((zn_v - 0.45) / 0.16) ** 2)
        wall_gain = (1.0 - is_septal) * 1.0 + is_septal * (0.18 + 0.52 * swell_body)

        # Blend 55% empirical cohort pattern + 45% anatomical turbinate baseline so inferior turbinate always responds
        w_base = 0.55 * w_emp + 0.45 * wall_gain
        w_final = w_base * wall_gain * taper_ant * taper_post * taper_olf * taper_floor
        swell_weight_v[d] = np.clip(w_final / max(float(np.percentile(w_final, 98)), 1e-6), 0.0, 1.0)
    else:
        swell_weight_v[d] = w_emp * taper_ant * taper_post

# Interactive 3D Population Hotspot Atlas HTML
fig_h3d = make_subplots(
    rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
    subplot_titles=["Population Mucosal Collapse Frequency (%)", "Mean Lumen Narrowing Δh (mm)"],
    horizontal_spacing=0.02
)
for col_i, (fld_dict, cmax_v, ctitle, cscale) in enumerate([
    (hotspot_occ_v, max(float(max(v.max() for v in hotspot_occ_v.values())), 10.0), "Collapse<br>Freq [%]", "YlOrRd"),
    (hotspot_dh_v,  max(float(max(v.max() for v in hotspot_dh_v.values())), 0.5),   "Mean Δh<br>[mm]",       "Inferno"),
], start=1):
    for d in CAV_DOMS:
        mv, mf = std_vf[d]
        fig_h3d.add_trace(go.Mesh3d(
            x=mv[:, 0], y=mv[:, 1], z=mv[:, 2], i=mf[:, 0], j=mf[:, 1], k=mf[:, 2],
            intensity=fld_dict[d], colorscale=cscale, cmin=0.0, cmax=cmax_v,
            showscale=(d == "right"), colorbar=dict(title=ctitle, x=0.46 if col_i == 1 else 1.0) if d == "right" else None,
            flatshading=False, lighting=dict(ambient=0.65, diffuse=0.45, specular=0.10),
            name=f"{d}", showlegend=False
        ), row=1, col=col_i)
    vp, fp = std_vf["pharynx"]
    fig_h3d.add_trace(go.Mesh3d(
        x=vp[:, 0], y=vp[:, 1], z=vp[:, 2], i=fp[:, 0], j=fp[:, 1], k=fp[:, 2],
        color="#cbd5e1", opacity=0.45, flatshading=True, showlegend=False, hoverinfo="skip"
    ), row=1, col=col_i)

cam_h = dict(eye=dict(x=1.75, y=-0.65, z=0.22))
fig_h3d.update_layout(
    title=f"3D Population Nasal-Cycle Hotspot Atlas on Genus-0 Standard Model (N={N})",
    scene=dict(aspectmode="data", camera=cam_h),
    scene2=dict(aspectmode="data", camera=cam_h),
    height=620, margin=dict(l=10, r=10, t=65, b=10)
)
atlas_html = os.path.join(OUT_DIR, "nasal_cycle_hotspot_atlas_3d.html")
fig_h3d.write_html(atlas_html, include_plotlyjs="cdn")
print(f"  -> Saved 3D Population Mucosal Hotspot Atlas: {atlas_html}")

# +
# # +
# =========================================================================
# 6. COMPONENT 2: 3-RING MASKED CLEARANCE + NON-LOCAL COLLISION GUARD
# =========================================================================
from scipy.sparse import eye as sp_eye

print("\n=========================================================================")
print(" COMPONENT 2: PARAMETRIC NASAL-CYCLE SWELLING GENERATOR & CFD AUDIT      ")
print("=========================================================================")

_DIRS_26 = np.array([
    np.array([dx, dy, dz], dtype=np.float64) / np.linalg.norm([dx, dy, dz])
    for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
])


def build_mesh_graph_and_edges(nv, f):
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    adj = csr_matrix(
        (np.ones(len(edges) * 2, dtype=np.float64),
         (np.concatenate([edges[:, 0], edges[:, 1]]),
          np.concatenate([edges[:, 1], edges[:, 0]]))),
        shape=(nv, nv)
    )
    adj.data[:] = 1.0
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)

    # 3-ring topological neighborhood mask (excludes local tip/ridge neighbors within ~1.5 mm along surface)
    a1 = (adj + sp_eye(nv, format="csr")).astype(np.bool_)
    a2 = (a1 @ a1).astype(np.bool_)
    adj3 = (a2 @ a1).astype(np.bool_).tocsr()

    # Shared interior edge pairs for fast dihedral fold checking
    es = np.sort(edges, axis=1)
    f_ids = np.tile(np.arange(len(f)), 3)
    ord_i = np.lexsort((es[:, 1], es[:, 0]))
    eo, fo = es[ord_i], f_ids[ord_i]
    same = np.all(eo[:-1] == eo[1:], axis=1)
    return adj, deg, adj3, fo[:-1][same], fo[1:][same], eo[:-1][same]


def compute_exact_opposing_clearance(v, vn, adj3, max_cap_mm=15.0):
    """
    O(N log N) non-local opposing-wall clearance using 26 wider normal-cone KD-trees
    (60° half-angle) with 3-ring topological exclusion so local crease tips never self-trigger
    and angled concave corners (dot < -0.25) are caught before pinching.
    """
    nv = len(v)
    clear = np.full(nv, float(max_cap_mm), dtype=np.float64)
    dots = vn @ _DIRS_26.T

    trees = {}
    for b in range(26):
        idx_b = np.where(dots[:, b] >= 0.50)[0]
        if len(idx_b) > 0:
            trees[b] = (idx_b, cKDTree(v[idx_b]))

    opp_bucket = np.argmax((-vn) @ _DIRS_26.T, axis=1)
    for b in range(26):
        if b not in trees:
            continue
        q_idx = np.where(opp_bucket == b)[0]
        if len(q_idx) == 0:
            continue
        t_idx, tree_b = trees[b]
        k_q = min(32, len(t_idx))
        dists, loc = tree_b.query(v[q_idx], k=k_q)
        if k_q == 1:
            dists = dists[:, None]; loc = loc[:, None]
        nbr_g = t_idx[loc]

        q_rep = np.repeat(q_idx, k_q)
        is_local = np.asarray(adj3[q_rep, nbr_g.ravel()]).ravel().reshape(len(q_idx), k_q)
        vec = v[nbr_g] - v[q_idx][:, None, :]
        n_q = vn[q_idx][:, None, :]
        n_j = vn[nbr_g]

        valid = (
            (~is_local)
            & (dists > 1e-6)
            & (np.sum(n_j * n_q, axis=2) < -0.25)
            & (np.sum(vec * (-n_q), axis=2) > 0.25 * dists)
        )
        clear[q_idx] = np.min(np.where(valid, dists, float(max_cap_mm)), axis=1)
    return clear


def min_nonlocal_gap_mm(v, adj3, active_mask=None, search_r=2.0):
    """Exact minimum Euclidean distance between any two topologically non-local (>3 rings) vertices."""
    pairs = cKDTree(v).query_pairs(r=float(search_r), output_type="ndarray")
    if len(pairs) == 0:
        return float(search_r)
    non_loc = ~np.asarray(adj3[pairs[:, 0], pairs[:, 1]]).ravel()
    if active_mask is not None:
        non_loc &= (active_mask[pairs[:, 0]] | active_mask[pairs[:, 1]])
    if not np.any(non_loc):
        return float(search_r)
    vp = pairs[non_loc]
    return float(np.min(np.linalg.norm(v[vp[:, 0]] - v[vp[:, 1]], axis=1)))


def apply_substepped_guarded_swelling(v0, f, adj, deg, adj3, sh_fa, sh_fb, sh_e, spatial_w, max_swell_mm):
    """
    Sub-stepped normal-flow swelling with:
      1. 3-ring masked opposing-wall clearance clamping
      2. Per-step dihedral fold-guard (>135°) & triangle-area preservation
      3. Normal-independent non-local proximity rollback (prevents all slit & dimple crossings)
    """
    nv = len(v0)
    if max_swell_mm <= 1e-6:
        base_gap = min_nonlocal_gap_mm(v0, adj3, active_mask=None, search_r=2.0)
        return v0.copy(), np.zeros(nv), 0.0, base_gap, base_gap

    area0 = 0.5 * np.linalg.norm(np.cross(v0[f[:, 1]] - v0[f[:, 0]], v0[f[:, 2]] - v0[f[:, 0]]), axis=1)
    cos_fold_lim = float(np.cos(np.radians(MAX_ALLOWED_DIHEDRAL_DEG)))

    n_steps = max(1, int(np.ceil(float(max_swell_mm) / float(MAX_STEP_MM))))
    step_budget = float(max_swell_mm) / float(n_steps)
    target_disp = float(max_swell_mm) * spatial_w

    v_cur = v0.copy()
    cum_disp = np.zeros(nv, dtype=np.float64)
    frozen = np.zeros(nv, dtype=bool)
    sat_ever = np.zeros(nv, dtype=bool)

    for _ in range(n_steps):
        _, vn_cur, fn_cur = mesh_normals_and_volume(v_cur, f)
        clr_cur = compute_exact_opposing_clearance(v_cur, vn_cur, adj3)

        rem = np.maximum(0.0, target_disp - cum_disp)
        step_req = np.minimum(rem, step_budget)
        step_req[frozen] = 0.0

        step_cap = np.maximum(0.0, 0.40 * (clr_cur - float(MIN_SAFE_GAP_MM)))
        sat_ever |= (rem > 0.15) & (step_req >= step_cap - 1e-5)
        step_d = np.minimum(step_req, step_cap)

        for _sm in range(2):
            step_d = 0.5 * step_d + 0.5 * (adj @ step_d) / deg
            step_d[frozen] = 0.0
            step_d = np.minimum(step_d, step_cap)

        # Combined dihedral fold-guard + exact non-local collision rollback
        for _attempt in range(3):
            v_try = v_cur - step_d[:, None] * vn_cur
            fn_raw = np.cross(v_try[f[:, 1]] - v_try[f[:, 0]], v_try[f[:, 2]] - v_try[f[:, 0]])
            area_try = 0.5 * np.linalg.norm(fn_raw, axis=1)
            fn_try = fn_raw / np.maximum(2.0 * area_try[:, None], 1e-12)
            if float(np.sum(v_try[f[:, 0]] * fn_raw)) < 0.0:
                fn_try = -fn_try

            bad_f = (np.sum(fn_try * fn_cur, axis=1) < 0.72) | (area_try < 0.25 * area0)
            bad_e = np.sum(fn_try[sh_fa] * fn_try[sh_fb], axis=1) < cos_fold_lim

            # Normal-independent check: catch ANY non-local vertex pair approaching < MIN_SAFE_GAP_MM
            pairs = cKDTree(v_try).query_pairs(r=float(MIN_SAFE_GAP_MM), output_type="ndarray")
            bad_p = np.empty((0, 2), dtype=np.int64)
            if len(pairs) > 0:
                non_loc = ~np.asarray(adj3[pairs[:, 0], pairs[:, 1]]).ravel()
                moving  = (step_d[pairs[:, 0]] > 1e-6) | (step_d[pairs[:, 1]] > 1e-6)
                bad_p = pairs[non_loc & moving]

            if not (np.any(bad_f) or np.any(bad_e) or len(bad_p) > 0):
                break

            bad_v = np.zeros(nv, dtype=bool)
            if np.any(bad_f):
                bad_v[f[bad_f].ravel()] = True
            if np.any(bad_e):
                bad_v[sh_e[bad_e].ravel()] = True
                bad_v[f[sh_fa[bad_e]].ravel()] = True
                bad_v[f[sh_fb[bad_e]].ravel()] = True
            if len(bad_p) > 0:
                bad_v[bad_p.ravel()] = True
                sat_ever[bad_p.ravel()] = True

            nbr1 = (adj @ bad_v.astype(np.float64)) > 0
            frozen |= bad_v
            step_d[bad_v] = 0.0
            step_d[nbr1 & (~bad_v)] *= 0.35

        v_cur = v_cur - step_d[:, None] * vn_cur
        cum_disp += step_d

    act_mask = cum_disp > 0.05
    glob_gap = min_nonlocal_gap_mm(v_cur, adj3, active_mask=None, search_r=2.0)
    act_gap  = min_nonlocal_gap_mm(v_cur, adj3, active_mask=act_mask if np.any(act_mask) else None, search_r=2.0)
    sat_pct  = 100.0 * float(np.sum(sat_ever)) / max(int(np.sum(target_disp > 0.15)), 1)
    return v_cur, cum_disp, sat_pct, glob_gap, act_gap


cav_precomp = {}
base_vols = {}
for d in CAV_DOMS:
    mv, mf = std_vf[d]
    vol0, vn0, _ = mesh_normals_and_volume(mv, mf)
    base_vols[d] = vol0 / 1000.0
    adj, deg, adj3, sh_fa, sh_fb, sh_e = build_mesh_graph_and_edges(len(mv), mf)
    clr0 = compute_exact_opposing_clearance(mv, vn0, adj3)
    gap0 = min_nonlocal_gap_mm(mv, adj3, active_mask=None, search_r=2.0)
    cav_precomp[d] = (adj, deg, adj3, sh_fa, sh_fb, sh_e)
    print(f"  [{d.upper():5s} Precomp] BaseVol={base_vols[d]:.2f} cm³ | "
          f"Opposing-Wall Clearance: Med={np.median(clr0):.2f}mm, P10={np.percentile(clr0, 10):.2f}mm, "
          f"P90={np.percentile(clr0, 90):.2f}mm | MinNonLocalGap={gap0:.2f}mm")

syn_nc_rows = []
syn_nc_cache = {}
for tag, sr_mm, sl_mm, desc in SYNTHETIC_CYCLE_STATES:
    sw_map = {"right": sr_mm, "left": sl_mm}
    out_vf = {"pharynx": std_vf["pharynx"]}
    vols_cm3, sat_info, min_clr_act, folds150, genera = {}, {}, {}, {}, {}

    for d in CAV_DOMS:
        mv, mf = std_vf[d]
        adj, deg, adj3, sh_fa, sh_fb, sh_e = cav_precomp[d]
        v_sw, disp_d, sat_pct, glob_clr, act_clr = apply_substepped_guarded_swelling(
            mv, mf, adj, deg, adj3, sh_fa, sh_fb, sh_e, swell_weight_v[d], sw_map[d]
        )
        out_vf[d] = (v_sw, mf)
        vol_d, _, fn_d = mesh_normals_and_volume(v_sw, mf)
        topo_d = mesh_topology_and_folds(v_sw, mf, fn_d)
        vols_cm3[d]    = vol_d / 1000.0
        sat_info[d]    = sat_pct
        min_clr_act[d] = act_clr
        folds150[d]    = topo_d["Folds_150"]
        genera[d]      = topo_d["Genus"]

    syn_nc_cache[tag] = out_vf
    out_vtk = os.path.join(SYN_NC_DIR, f"{tag}_3domain.vtk")
    out_stl = os.path.join(SYN_NC_DIR, f"{tag}_3domain.stl") if EXPORT_SYN_STLS else None
    write_vtk_and_stl(out_vf, out_vtk, out_stl)

    dvr = 100.0 * (vols_cm3["right"] - base_vols["right"]) / base_vols["right"]
    dvl = 100.0 * (vols_cm3["left"]  - base_vols["left"])  / base_vols["left"]
    lr_asym = (vols_cm3["right"] - vols_cm3["left"]) / max(vols_cm3["right"] + vols_cm3["left"], 1e-6)
    status = "READY" if (genera["right"] == 0 and genera["left"] == 0 and max(folds150.values()) <= 5 and min(min_clr_act.values()) >= 0.40) else "CHECK"

    syn_nc_rows.append({
        "State_Model": tag,
        "Swell_RL_mm": f"{sr_mm:.1f}/{sl_mm:.1f}",
        "dVol_R_Pct": round(dvr, 1), "dVol_L_Pct": round(dvl, 1),
        "LR_Asym": round(lr_asym, 3),
        "ClampSat_RL_Pct": f"{sat_info['right']:.0f}/{sat_info['left']:.0f}",
        "MinActGap_RL_mm": f"{min_clr_act['right']:.2f}/{min_clr_act['left']:.2f}",
        "Genus_RL": f"{genera['right']:.0f}/{genera['left']:.0f}",
        "Folds150_RL": f"{folds150['right']}/{folds150['left']}",
        "CFD_Status": status,
    })

df_syn_nc = pd.DataFrame(syn_nc_rows)
df_syn_nc.to_csv(os.path.join(SYN_NC_DIR, "synthetic_cycle_models_audit.csv"), index=False)
print("\n=== SYNTHETIC NASAL-CYCLE CFD SUITE AUDIT (3-RING + COLLISION GUARDED) ===")
print(df_syn_nc.to_string(index=False))
print(f"  -> Exported synthetic cycle .vtk/.stl meshes to: {SYN_NC_DIR}")


# +
# =========================================================================
# 7. COMPONENT 2 VISUAL TROUBLESHOOTING: CORONAL SLICE OVERLAY + 3D HTML
# =========================================================================
def slice_mesh_plane_y(v, f, y0):
    dy = v[:, 1] - y0
    d0, d1, d2 = dy[f[:, 0]], dy[f[:, 1]], dy[f[:, 2]]
    cross_f = ~(((d0 > 0) & (d1 > 0) & (d2 > 0)) | ((d0 < 0) & (d1 < 0) & (d2 < 0)))
    segs = []
    for tri in f[cross_f]:
        pts = []
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            da, db = dy[a], dy[b]
            if (da <= 0 < db) or (db <= 0 < da):
                t = -da / (db - da)
                p = v[a] + t * (v[b] - v[a])
                pts.append((p[0], p[2]))
        if len(pts) == 2:
            segs.append(pts)
    return segs


all_cav_y = np.concatenate([std_vf["right"][0][:, 1], std_vf["left"][0][:, 1]])
y_lo_c, y_hi_c = float(np.percentile(all_cav_y, 1)), float(np.percentile(all_cav_y, 99))
slice_stations = [
    ("Anterior Valve (y=0.22)",    y_lo_c + 0.22 * (y_hi_c - y_lo_c)),
    ("Mid-Turbinate (y=0.50)",     y_lo_c + 0.50 * (y_hi_c - y_lo_c)),
    ("Posterior Meatus (y=0.72)",  y_lo_c + 0.72 * (y_hi_c - y_lo_c)),
]

fig_sl, axes_sl = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=300)
compare_models = [
    ("NC0_Baseline_Neutral",     "#111111", 1.8, "-",  "Baseline (Neutral)"),
    ("NC2_RightSevere_LeftOpen", "#dc2626", 1.5, "-",  "Right Severe (1.6 mm)"),
    ("NC4_BilateralModerate",    "#2563eb", 1.2, "--", "Bilateral Mod (1.0 mm)"),
]

for ax, (st_lbl, y0) in zip(axes_sl, slice_stations):
    for mtag, col, lw, ls, leg_lbl in compare_models:
        first_seg = True
        for d in CAV_DOMS:
            mv, mf = syn_nc_cache[mtag][d]
            for (x1, z1), (x2, z2) in slice_mesh_plane_y(mv, mf, y0):
                ax.plot([x1, x2], [z1, z2], color=col, lw=lw, ls=ls, label=leg_lbl if first_seg else None)
                first_seg = False
    ax.set_title(st_lbl, fontweight="bold")
    ax.set_xlabel("X: Right (−) → Left (+) [mm]")
    ax.set_ylabel("Z: Inf → Sup [mm]")
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="lower left")

fig_sl.suptitle("Parametric Nasal-Cycle Swelling Verification: Coronal Cross-Sections (Fold-Guarded, Erectile-Weighted)", fontweight="bold")
fig_sl.tight_layout()
slice_fig_path = os.path.join(OUT_DIR, "fig_synthetic_cycle_slices.png")
fig_sl.savefig(slice_fig_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"  -> Saved Coronal Swelling Troubleshooting Figure: {slice_fig_path}")

fig_s3d = make_subplots(
    rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
    subplot_titles=["NC0: Neutral Standard Model", "NC2: Right Severe Congestion (Red = Inward Wall Swelling [mm])"],
    horizontal_spacing=0.02
)
dom_cols = {"right": "#E6B800", "left": "#A31638", "pharynx": "#1E64B4"}
for d in DOMAIN_ORDER:
    v0, f0 = syn_nc_cache["NC0_Baseline_Neutral"][d]
    fig_s3d.add_trace(go.Mesh3d(
        x=v0[:, 0], y=v0[:, 1], z=v0[:, 2], i=f0[:, 0], j=f0[:, 1], k=f0[:, 2],
        color=dom_cols[d], flatshading=False, lighting=dict(ambient=0.65, diffuse=0.45, specular=0.10),
        showlegend=False, hoverinfo="skip"
    ), row=1, col=1)

    v2, f2 = syn_nc_cache["NC2_RightSevere_LeftOpen"][d]
    shift_mm = np.linalg.norm(v2 - v0, axis=1)
    fig_s3d.add_trace(go.Mesh3d(
        x=v2[:, 0], y=v2[:, 1], z=v2[:, 2], i=f2[:, 0], j=f2[:, 1], k=f2[:, 2],
        intensity=shift_mm, colorscale=[[0.0, "#e2e8f0"], [0.4, "#f97316"], [1.0, "#b91c1c"]],
        cmin=0.0, cmax=1.5, showscale=(d == "right"),
        colorbar=dict(title="Inward<br>Swell [mm]") if d == "right" else None,
        flatshading=False, lighting=dict(ambient=0.65, diffuse=0.45, specular=0.10),
        showlegend=False, hoverinfo="skip"
    ), row=1, col=2)

fig_s3d.update_layout(
    title="Parametric Nasal-Cycle Swelling on Genus-0 Standard Model (NC0 vs. NC2)",
    scene=dict(aspectmode="data", camera=cam_h),
    scene2=dict(aspectmode="data", camera=cam_h),
    height=620, margin=dict(l=10, r=10, t=65, b=10)
)
syn_html = os.path.join(OUT_DIR, "synthetic_cycle_states_3d.html")
fig_s3d.write_html(syn_html, include_plotlyjs="cdn")
print(f"  -> Saved 3D Synthetic Cycle Comparison HTML: {syn_html}")

# +
# # +
# =========================================================================
# 8. STANDALONE 3D PROCESS VERIFICATION EXPLORER (0 MB KERNEL RAM, 1:1:1 MM)
# =========================================================================
import json
import base64
from skimage import measure as sk_measure

print("\n--- COMPILING INTERACTIVE 3D NASAL-CYCLE VERIFICATION EXPLORER ---")

VERIFY_N_TOP_INTENSE = 8     # Top 8 most congested subjects
VERIFY_N_BILATERAL   = 2     # + 2 Bilateral_InPhase cases
VERIFY_N_NEUTRAL     = 2     # + 2 Neutral_Patent baselines (prefers P020, P011)
DISP_STD_REMESH_PCT  = 0.20  # Lightweight display copy of Standard Model (~12k verts total)


def _b64_f32(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _b64_u16(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<u2").tobytes()).decode("ascii")


def _b64_u32(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<u4").tobytes()).decode("ascii")


def _b64_q16(arr):
    a = np.asarray(arr, dtype=np.float64)
    scale = max(float(np.max(np.abs(a))) / 32760.0, 1e-6)
    q = np.clip(np.round(a / scale), -32767, 32767).astype("<i2")
    return {"s": round(scale, 8), "b": base64.b64encode(np.ascontiguousarray(q).tobytes()).decode("ascii")}


def _zyx_to_phys_lps(zyx_coords, sitk_img):
    """Exact inverse of phys_to_zyx_indices: (z, y, x) voxel coords -> LPS physical (x, y, z) [mm]."""
    ijk = np.column_stack((zyx_coords[:, 2], zyx_coords[:, 1], zyx_coords[:, 0])).astype(np.float64)
    org = np.array(sitk_img.GetOrigin(), dtype=np.float64)
    spc = np.array(sitk_img.GetSpacing(), dtype=np.float64)
    dr  = np.array(sitk_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    return org[None, :] + (ijk * spc[None, :]) @ dr.T


# -------------------------------------------------------------------------
# A. LIGHTWEIGHT STANDARD MODEL + TRANSFER OF SCALAR MAPS & NC0..NC4 DELTAS
# -------------------------------------------------------------------------
ZONE_TO_ID = {
    "Vestibule_Valve": 0, "Inferior_Meatus": 1, "Common_Meatus": 2,
    "Middle_Meatus": 3, "Olfactory_Roof": 4, "Posterior_Choana": 5
}

std_disp_payload = {}
all_std_v_list = []

for d in DOMAIN_ORDER:
    ref_vtk = os.path.join(FINAL_DIR, f"mean_{d}_{PREFERRED_REFS[d]}.vtk")
    m_tmp = sw.Mesh(ref_vtk)
    if m_tmp.numPoints() > 1500:
        m_tmp.remeshPercent(percentage=float(DISP_STD_REMESH_PCT), adaptivity=0.0)
    dv = np.array(m_tmp.points(), dtype=np.float64)
    df = np.array(m_tmp.faces(), dtype=np.int64)
    del m_tmp
    all_std_v_list.append(dv)

    # Map each display vertex to its exact nearest vertex on the full 0.60 Standard Model
    full_v0 = std_vf[d][0]
    _, nn_full = cKDTree(full_v0).query(dv, k=1)

    use_u16 = (len(dv) < 65535)
    entry = {
        "nv": int(len(dv)),
        "v0": _b64_f32(dv),
        "f":  _b64_u16(df) if use_u16 else _b64_u32(df),
        "f16": use_u16,
    }
    if d in CAV_DOMS:
        z_lbls, _, _ = classify_cavity_zones(dv, d)
        z_ids = np.array([ZONE_TO_ID.get(str(z), 2) for z in z_lbls], dtype=np.float32)
        entry["occ_freq"] = _b64_f32(hotspot_occ_v[d][nn_full])
        entry["dh_mean"]  = _b64_f32(hotspot_dh_v[d][nn_full])
        entry["swell_w"]  = _b64_f32(swell_weight_v[d][nn_full])
        entry["zone_id"]  = _b64_f32(z_ids)

        # Exact transferred displacement vectors for all 5 synthetic states (NC0..NC4)
        state_deltas = {}
        for tag, _, _, _ in SYNTHETIC_CYCLE_STATES:
            dv_sw = syn_nc_cache[tag][d][0][nn_full] - full_v0[nn_full]
            state_deltas[tag] = _b64_q16(dv_sw)
        entry["states"] = state_deltas
    std_disp_payload[d] = entry

# -------------------------------------------------------------------------
# B. SELECT 12 REPRESENTATIVE PATIENTS FOR STEP-BY-STEP COMPONENT 1 AUDIT
# -------------------------------------------------------------------------
sel_ids = []
for s in df_nc.nlargest(VERIFY_N_TOP_INTENSE, "I_NC_Intensity")["Subject"].tolist():
    if s not in sel_ids:
        sel_ids.append(s)
for s in df_nc[df_nc["NC_State"] == "Bilateral_InPhase"].nlargest(VERIFY_N_BILATERAL, "I_NC_Intensity")["Subject"].tolist():
    if s not in sel_ids:
        sel_ids.append(s)
for pref in ("P020", "P011"):
    if pref in valid_subjs and pref not in sel_ids:
        sel_ids.append(pref)
for s in df_nc[df_nc["NC_State"] == "Neutral_Patent"].nsmallest(VERIFY_N_NEUTRAL, "I_NC_Intensity")["Subject"].tolist():
    if len(sel_ids) >= (VERIFY_N_TOP_INTENSE + VERIFY_N_BILATERAL + VERIFY_N_NEUTRAL):
        break
    if s not in sel_ids:
        sel_ids.append(s)

subj_to_idx = {s: i for i, s in enumerate(valid_subjs)}
df_nc_idx = df_nc.set_index("Subject")
df_side_idx = df_side.set_index(["Subject", "Domain"])

patient_payload = []
print(f"  -> Extracting 3D Layer-A/B verification data for {len(sel_ids)} subjects: {sel_ids}")

for s in sel_ids:
    i_s = subj_to_idx[s]
    raw_meshes_s = {}
    occ_zones_pts = {zn: [] for zn in (ZONES_5 + ["Posterior_Choana"])}
    lm_pts_s, lm_dh_s = [], []
    hyd_profiles = {}
    bottleneck_y = None
    bottleneck_side = None
    min_dh_overall = 1e9

    for d in CAV_DOMS:
        raw_im = sitk.ReadImage(find_raw_nrrd(s, d))
        rep_im = sitk.ReadImage(os.path.join(OPT_DIR, f"{s}_{d}_repaired.nrrd"))
        raw_arr = (sitk.GetArrayFromImage(raw_im) > 0)
        rep_arr = (sitk.GetArrayFromImage(rep_im) > 0)
        if raw_arr.shape != rep_arr.shape:
            raw_im = sitk.Resample(raw_im, rep_im, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            raw_arr = (sitk.GetArrayFromImage(raw_im) > 0)

        # 1) Lightweight 3D surface of Raw Airway via marching_cubes (step_size=3 -> ~2k verts/cavity)
        v_zyx, f_mc, _, _ = sk_measure.marching_cubes(raw_arr.astype(np.uint8), level=0.5, step_size=3)
        v_phys = _zyx_to_phys_lps(v_zyx, rep_im)
        c_off = np.mean(v_phys, axis=0)
        use_u16 = (len(v_phys) < 65535)
        raw_meshes_s[d] = {
            "nv": int(len(v_phys)),
            "c":  [round(float(x), 3) for x in c_off],
            "v":  _b64_q16(v_phys - c_off),
            "f":  _b64_u16(f_mc) if use_u16 else _b64_u32(f_mc),
            "f16": use_u16,
        }

        # 2) Exact 6-category Occlusion Voxels (5 anatomical zones + excluded Pass-0 Choana Cap)
        sp_xyz = rep_im.GetSpacing()
        sp_zyx = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))
        zs, ys, xs = np.where(rep_arr)
        y_lo, y_hi = int(np.percentile(ys, 1)), int(np.percentile(ys, 99))
        z_lo, z_hi = int(np.percentile(zs, 1)), int(np.percentile(zs, 99))
        y_cho_cut  = int(round(y_lo + CHOANA_EXCL_YNORM * max(y_hi - y_lo, 1)))

        occ_all = rep_arr & (~raw_arr)
        occ_cyc = occ_all.copy(); occ_cyc[:, y_cho_cut:, :] = False
        occ_cho = occ_all & (~occ_cyc)

        if np.any(occ_cyc):
            oz, oy, ox = np.where(occ_cyc)
            yn_o = (oy - y_lo) / max(y_hi - y_lo, 1.0)
            zn_o = (oz - z_lo) / max(z_hi - z_lo, 1.0)
            x_med_vox = float(np.percentile(xs, 95)) if d == "right" else float(np.percentile(xs, 5))
            lat_mm = ((x_med_vox - ox) if d == "right" else (ox - x_med_vox)) * sp_zyx[2]
            phys_o = _zyx_to_phys_lps(np.column_stack([oz, oy, ox]), rep_im)

            z_masks = {
                "Vestibule_Valve": (yn_o <= 0.25),
                "Olfactory_Roof":  (yn_o > 0.25) & (zn_o >= 0.78),
                "Inferior_Meatus": (yn_o > 0.25) & (zn_o < 0.36),
                "Middle_Meatus":   (yn_o > 0.25) & (zn_o >= 0.36) & (zn_o < 0.78) & (lat_mm > 4.5),
                "Common_Meatus":   (yn_o > 0.25) & (zn_o >= 0.36) & (zn_o < 0.78) & (lat_mm <= 4.5),
            }
            for zn, zm in z_masks.items():
                if np.any(zm):
                    occ_zones_pts[zn].append(phys_o[zm])
        if np.any(occ_cho):
            cz, cy, cx = np.where(occ_cho)
            occ_zones_pts["Posterior_Choana"].append(_zyx_to_phys_lps(np.column_stack([cz, cy, cx]), rep_im))

        # 3) Homologous landmarks + sampled continuous narrowing dH [mm]
        lm_pts_s.append(dom_clouds[d][i_s])
        lm_dh_s.append(lm_dh[d][i_s])

        # 4) 25-station coronal hydraulic profile (Raw vs Repaired)
        y_st = np.unique(np.round(np.linspace(y_lo + 0.08 * (y_hi - y_lo),
                                              y_lo + 0.92 * (y_hi - y_lo),
                                              N_CORONAL_STATIONS)).astype(int))
        prof_raw = coronal_hydraulic_profile(raw_arr, sp_zyx, y_st)
        prof_rep = coronal_hydraulic_profile(rep_arr, sp_zyx, y_st)
        y_st_phys = _zyx_to_phys_lps(
            np.column_stack([np.full(len(y_st), z_lo), y_st, np.full(len(y_st), int(np.median(xs)))]), rep_im
        )[:, 1]
        y_norm_st = np.round((y_st - y_lo) / max(y_hi - y_lo, 1.0), 3)
        hyd_profiles[d] = {
            "yn": y_norm_st.tolist(),
            "y_mm": [round(float(v), 2) for v in y_st_phys],
            "dh_raw": [round(float(v), 3) for v in prof_raw["Dh"]],
            "dh_rep": [round(float(v), 3) for v in prof_rep["Dh"]],
            "a_raw":  [round(float(v), 1) for v in prof_raw["A"]],
            "a_rep":  [round(float(v), 1) for v in prof_rep["A"]],
        }
        # Track worst aerodynamic bottleneck across the two sides (preferring congested side)
        b_idx = int(np.argmin(prof_raw["Dh"]))
        if float(prof_raw["Dh"][b_idx]) < min_dh_overall:
            min_dh_overall = float(prof_raw["Dh"][b_idx])
            bottleneck_y = float(y_st_phys[b_idx])
            bottleneck_side = d

    # Pack occlusion points per zone (stride down if >1,800 voxels in one zone to keep HTML nimble)
    occ_packed = {}
    for zn, chunks in occ_zones_pts.items():
        if not chunks:
            continue
        pts_z = np.vstack(chunks)
        n_vox_exact = int(len(pts_z))
        if len(pts_z) > 1800:
            step = int(np.ceil(len(pts_z) / 1800.0))
            pts_z = pts_z[::step]
        zc = np.mean(pts_z, axis=0)
        occ_packed[zn] = {
            "n_vox": n_vox_exact,
            "c": [round(float(x), 3) for x in zc],
            "p": _b64_q16(pts_z - zc),
        }

    lm_all_p = np.vstack(lm_pts_s)
    lm_all_dh = np.concatenate(lm_dh_s).astype(np.float32)
    lm_c = np.mean(lm_all_p, axis=0)

    r_row = df_nc_idx.loc[s]
    sr = df_side_idx.loc[(s, "right")]
    sl = df_side_idx.loc[(s, "left")]
    patient_payload.append({
        "id": s,
        "state": str(r_row["NC_State"]),
        "i_nc": round(float(r_row["I_NC_Intensity"]), 3),
        "psi": round(float(r_row["Psi_NC_Laterality"]), 3),
        "psi_res": round(float(r_row["Psi_NC_SeptalResidual"]), 3) if "Psi_NC_SeptalResidual" in r_row else 0.0,
        "occ_mm3": round(float(r_row["Occ_Total_mm3"]), 1),
        "r_amp_r": round(float(r_row["R_Amp_Right"]), 3),
        "r_amp_l": round(float(r_row["R_Amp_Left"]), 3),
        "split_d": round(float(r_row["FlowSplit_CycleDelta"]), 3),
        "zone_mm3": {zn: round(float(sr[f"Occ_{zn}_mm3"] + sl[f"Occ_{zn}_mm3"]), 1) for zn in ZONES_5},
        "cho_mm3": round(float(sr["Occ_ChoanaCap_mm3"] + sl["Occ_ChoanaCap_mm3"]), 1),
        "bn_y": round(float(bottleneck_y), 2) if bottleneck_y is not None else None,
        "bn_side": bottleneck_side,
        "bn_dh": round(float(min_dh_overall), 2),
        "raw_meshes": raw_meshes_s,
        "occ": occ_packed,
        "lm": {"c": [round(float(x), 3) for x in lm_c], "p": _b64_q16(lm_all_p - lm_c), "dh": _b64_f32(lm_all_dh)},
        "hyd": hyd_profiles,
    })

# Global 1:1:1 physical bounds & exact aspect ratio
all_v_cat = np.vstack(all_std_v_list)
v_min = np.floor((np.min(all_v_cat, axis=0) - 18.0) / 10.0) * 10.0
v_max = np.ceil((np.max(all_v_cat, axis=0) + 18.0) / 10.0) * 10.0
spans = v_max - v_min
max_span = float(np.max(spans))

verifier_payload = {
    "N": N,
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
    "slice_ys": [{"label": lbl, "y": round(float(yv), 2)} for lbl, yv in slice_stations],
    "std_mesh": std_disp_payload,
    "states_meta": [
        {
            "tag": row["State_Model"], "swell": row["Swell_RL_mm"],
            "dvr": row["dVol_R_Pct"], "dvl": row["dVol_L_Pct"], "asym": row["LR_Asym"],
            "gap": row["MinActGap_RL_mm"], "folds": row["Folds150_RL"], "status": row["CFD_Status"],
            "desc": next((dsc for tg, _, _, dsc in SYNTHETIC_CYCLE_STATES if tg == row["State_Model"]), "")
        }
        for _, row in df_syn_nc.iterrows()
    ],
    "patients": patient_payload,
}

NC_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>02 Nasal Cycle 3D Process Verifier</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: #f4f6f9; color: #1e293b; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 390px; min-width: 340px; background: #ffffff; border-right: 1px solid #cbd5e1; display: flex; flex-direction: column; height: 100vh; }
  #header { padding: 12px 14px; background: #0f172a; color: #f8fafc; }
  #header h1 { margin: 0; font-size: 15px; font-weight: 700; }
  #header p { margin: 3px 0 0; font-size: 11.5px; color: #94a3b8; }
  .tabs { display: flex; border-bottom: 1px solid #cbd5e1; background: #f8fafc; }
  .tab-btn { flex: 1; padding: 9px 4px; border: none; background: transparent; cursor: pointer; font-size: 11.5px; font-weight: 600; color: #475569; border-bottom: 3px solid transparent; }
  .tab-btn.active { color: #1d4ed8; border-bottom-color: #1d4ed8; background: #ffffff; }
  .panel { flex: 1; overflow-y: auto; padding: 12px 14px; display: none; }
  .panel.active { display: block; }
  .box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 9px 10px; margin-bottom: 10px; font-size: 11.5px; line-height: 1.5; }
  .box h3 { margin: 0 0 6px; font-size: 12px; color: #0f172a; }
  select { width: 100%; padding: 6px; font-size: 12px; border: 1px solid #cbd5e1; border-radius: 5px; margin-top: 4px; }
  .chk-row { display: flex; align-items: center; gap: 7px; margin: 4px 0; font-size: 12px; cursor: pointer; }
  .dot { display: inline-block; width: 11px; height: 11px; border-radius: 3px; flex-shrink: 0; }
  .nav-row { display: flex; gap: 6px; margin-top: 6px; }
  .btn { flex: 1; padding: 5px 8px; font-size: 11.5px; font-weight: 600; border: 1px solid #cbd5e1; border-radius: 5px; background: #fff; cursor: pointer; }
  .btn:hover { background: #e2e8f0; }
  #main { flex: 1; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  #topbar { padding: 8px 14px; background: #ffffff; border-bottom: 1px solid #cbd5e1; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 12px; }
  #plot-3d-wrap { flex: 1; position: relative; min-height: 0; }
  #vp-title { position: absolute; top: 8px; left: 12px; z-index: 10; background: rgba(255,255,255,0.9); padding: 4px 10px; border-radius: 5px; font-size: 12px; font-weight: 700; border: 1px solid #cbd5e1; pointer-events: none; }
  #bottom-chart { height: 205px; border-top: 1px solid #cbd5e1; background: #ffffff; padding: 4px 8px; }
  .badge { padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 700; }
  .b-ok { background: #dcfce7; color: #166534; }
  .b-warn { background: #fef9c3; color: #854d0e; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 4px; }
  td, th { padding: 3px 5px; border-bottom: 1px solid #e2e8f0; text-align: left; }
</style>
</head>
<body>

<div id="sidebar">
  <div id="header">
    <h1>02 Nasal Cycle 3D Process Verifier</h1>
    <p id="hdr-sub">Exact 1:1:1 mm verification of Layers A, B & Parametric Swelling</p>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('pat')">1. Patient Audit</button>
    <button class="tab-btn" onclick="switchTab('atlas')">2. Atlas &amp; Mask</button>
    <button class="tab-btn" onclick="switchTab('swell')">3. 5-State Swell</button>
  </div>

  <!-- TAB 1: PATIENT-LEVEL COMPONENT 1 VERIFICATION -->
  <div id="panel-pat" class="panel active">
    <div class="box">
      <h3>Select Subject to Audit Component 1</h3>
      <select id="pat-select" onchange="renderActiveTab()"></select>
      <div class="nav-row">
        <button class="btn" onclick="stepPatient(-1)">◀ Prev</button>
        <button class="btn" onclick="stepPatient(1)">Next ▶</button>
      </div>
    </div>

    <div class="box">
      <h3>3D Layer Toggles (Verify What 02 Measures)</h3>
      <label class="chk-row"><input type="checkbox" id="p-show-raw" checked onchange="renderActiveTab()" /> Raw CT Airway (Translucent)</label>
      <label class="chk-row"><input type="checkbox" id="p-show-occ" checked onchange="renderActiveTab()" /> Layer A: Zonal Occlusion Voxels (B_rep \ B_raw)</label>
      <label class="chk-row"><input type="checkbox" id="p-show-cho" checked onchange="renderActiveTab()" /> Excluded Choanal Backstop (Pass 0, y &gt; 0.94)</label>
      <label class="chk-row"><input type="checkbox" id="p-show-lm" onchange="renderActiveTab()" /> Layer B: 2,018 Homologous Landmarks (Colored by Δh)</label>
      <label class="chk-row"><input type="checkbox" id="p-show-bn" checked onchange="renderActiveTab()" /> Hydraulic Bottleneck Plane (Min D_h Slice)</label>
    </div>

    <div class="box">
      <h3>Zonal Occlusion Legend &amp; Volumes</h3>
      <div id="pat-zone-legend"></div>
    </div>

    <div class="box" id="pat-summary"></div>
  </div>

  <!-- TAB 2: POPULATION HOTSPOT ATLAS & ERECTILE WEIGHT MASK -->
  <div id="panel-atlas" class="panel">
    <div class="box">
      <h3>Surface Field on Genus-0 Standard Model</h3>
      <select id="atlas-field" onchange="renderActiveTab()">
        <option value="swell_w">1. Final Erectile Tissue Weight Mask w(v) [0 → 1]</option>
        <option value="occ_freq">2. Population Mucosal Collapse Frequency [%]</option>
        <option value="dh_mean">3. Population Mean Lumen Narrowing Δh [mm]</option>
        <option value="zone_id">4. Standardized 5-Zone Partitioning Map</option>
      </select>
    </div>
    <div class="box" id="atlas-explain"></div>
  </div>

  <!-- TAB 3: COMPONENT 2 (5 SYNTHETIC SWELLING STATES) -->
  <div id="panel-swell" class="panel">
    <div class="box">
      <h3>Select Synthetic CFD Cycle State</h3>
      <select id="state-select" onchange="renderActiveTab()"></select>
      <div class="nav-row">
        <button class="btn" onclick="stepState(-1)">◀ Prev State</button>
        <button class="btn" onclick="stepState(1)">Next State ▶</button>
      </div>
    </div>

    <div class="box">
      <h3>Swelling Visual Controls</h3>
      <label class="chk-row"><input type="radio" name="sw-col" value="shift" checked onchange="renderActiveTab()" /> Inward Swelling Heatmap [mm] (Red = Moving Wall)</label>
      <label class="chk-row"><input type="radio" name="sw-col" value="domain" onchange="renderActiveTab()" /> Solid Domain Colors (R / L / Pharynx)</label>
      <label class="chk-row"><input type="checkbox" id="sw-ghost" checked onchange="renderActiveTab()" /> Overlay Ghost Neutral Baseline (NC0)</label>
      <label class="chk-row"><input type="checkbox" id="sw-planes" checked onchange="renderActiveTab()" /> Show 3 Coronal Slice Planes (y=0.22, 0.50, 0.72)</label>
    </div>

    <div class="box" id="state-audit-box"></div>
  </div>
</div>

<div id="main">
  <div id="topbar">
    <b>Domains:</b>
    <label><input type="checkbox" id="chk-r" checked onchange="renderActiveTab()" /> Right Cavity</label>
    <label><input type="checkbox" id="chk-l" checked onchange="renderActiveTab()" /> Left Cavity</label>
    <label><input type="checkbox" id="chk-p" checked onchange="renderActiveTab()" /> Pharynx</label>
    <span style="color:#64748b; font-size:11.5px; margin-left:auto;">1:1:1 Physical Millimeter Grid (dtick = 20 mm)</span>
  </div>

  <div id="plot-3d-wrap">
    <div id="vp-title">Loading 3D Verifier...</div>
    <div id="plot-3d" style="width:100%; height:100%;"></div>
  </div>

  <div id="bottom-chart">
    <div id="plot-hyd" style="width:100%; height:100%;"></div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
const DOM_COLS = { right: "#E6B800", left: "#A31638", pharynx: "#1E64B4" };
const ZONE_META = [
  { key: "Vestibule_Valve",  color: "#a855f7", label: "Vestibule / Nasal Valve (y ≤ 0.25)" },
  { key: "Inferior_Meatus",  color: "#06b6d4", label: "Inferior Meatus (z < 0.36)" },
  { key: "Common_Meatus",    color: "#f97316", label: "Common Meatus (Medial Corridor)" },
  { key: "Middle_Meatus",    color: "#16a34a", label: "Middle Meatus (Lateral Scroll)" },
  { key: "Olfactory_Roof",   color: "#ef4444", label: "Olfactory Roof (z ≥ 0.78)" },
  { key: "Posterior_Choana", color: "#334155", label: "Excluded Choana Cap (Pass 0, y > 0.94)" }
];

function b64ToBuf(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function decodeFaces(b64, isU16) {
  const raw = isU16 ? new Uint16Array(b64ToBuf(b64)) : new Uint32Array(b64ToBuf(b64));
  const nf = raw.length / 3;
  const fi = new Int32Array(nf), fj = new Int32Array(nf), fk = new Int32Array(nf);
  for (let t = 0; t < nf; t++) { fi[t] = raw[3*t]; fj[t] = raw[3*t+1]; fk[t] = raw[3*t+2]; }
  return { fi, fj, fk };
}

function decodeQ16Points(obj) {
  const q = new Int16Array(b64ToBuf(obj.p ? obj.p.b : obj.v.b));
  const sc = obj.p ? obj.p.s : obj.v.s;
  const c = obj.c;
  const n = q.length / 3;
  const x = new Float32Array(n), y = new Float32Array(n), z = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = c[0] + sc * q[3*i]; y[i] = c[1] + sc * q[3*i+1]; z[i] = c[2] + sc * q[3*i+2];
  }
  return { x, y, z, n };
}

// Decode lightweight Standard Model once
const STD = {};
for (const d of ["right", "left", "pharynx"]) {
  const md = DATA.std_mesh[d];
  const { fi, fj, fk } = decodeFaces(md.f, md.f16);
  const v0 = new Float32Array(b64ToBuf(md.v0));
  const x0 = new Float32Array(md.nv), y0 = new Float32Array(md.nv), z0 = new Float32Array(md.nv);
  for (let i = 0; i < md.nv; i++) { x0[i] = v0[3*i]; y0[i] = v0[3*i+1]; z0[i] = v0[3*i+2]; }
  STD[d] = { nv: md.nv, x0, y0, z0, fi, fj, fk };
  if (d !== "pharynx") {
    STD[d].occ_freq = new Float32Array(b64ToBuf(md.occ_freq));
    STD[d].dh_mean  = new Float32Array(b64ToBuf(md.dh_mean));
    STD[d].swell_w  = new Float32Array(b64ToBuf(md.swell_w));
    STD[d].zone_id  = new Float32Array(b64ToBuf(md.zone_id));
    STD[d].states   = {};
    for (const [tag, qObj] of Object.entries(md.states)) {
      STD[d].states[tag] = { s: qObj.s, q: new Int16Array(b64ToBuf(qObj.b)) };
    }
  }
}

// Populate dropdowns
const patSel = document.getElementById("pat-select");
DATA.patients.forEach((p, idx) => {
  const opt = document.createElement("option");
  opt.value = idx;
  opt.textContent = `${p.id} — ${p.state} (I_NC=${p.i_nc.toFixed(2)}, Occ=${p.occ_mm3} mm³)`;
  patSel.appendChild(opt);
});

const stSel = document.getElementById("state-select");
DATA.states_meta.forEach((st, idx) => {
  const opt = document.createElement("option");
  opt.value = idx;
  opt.textContent = `${st.tag} (${st.swell} mm | ${st.status})`;
  stSel.appendChild(opt);
});
if (DATA.states_meta.length > 2) stSel.value = 2; // Default to NC2_RightSevere

let currentTab = "pat";

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", ["pat","atlas","swell"][i] === tab));
  document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
  document.getElementById(`panel-${tab}`).classList.add("active");
  document.getElementById("bottom-chart").style.display = (tab === "pat") ? "block" : "none";
  setTimeout(() => { Plotly.Plots.resize("plot-3d"); renderActiveTab(); }, 50);
}

function stepPatient(d) {
  const n = DATA.patients.length;
  patSel.value = (parseInt(patSel.value, 10) + d + n) % n;
  renderActiveTab();
}

function stepState(d) {
  const n = DATA.states_meta.length;
  stSel.value = (parseInt(stSel.value, 10) + d + n) % n;
  renderActiveTab();
}

function makeYPlaneTrace(yVal, color, opacity, name) {
  const [x0, x1] = DATA.bounds.x;
  const [z0, z1] = DATA.bounds.z;
  return {
    type: "mesh3d", name,
    x: [x0 + 8, x1 - 8, x1 - 8, x0 + 8],
    y: [yVal, yVal, yVal, yVal],
    z: [z0 + 8, z0 + 8, z1 - 8, z1 - 8],
    i: [0, 0], j: [1, 2], k: [2, 3],
    color, opacity, flatshading: true, hoverinfo: "skip", showlegend: false
  };
}

function getSceneLayout() {
  return {
    margin: { l: 0, r: 0, t: 0, b: 0 },
    uirevision: "keep-cam-02",
    scene: {
      aspectmode: "manual",
      aspectratio: DATA.aspect,
      xaxis: { title: "X (R→L) [mm]", range: DATA.bounds.x, dtick: 20 },
      yaxis: { title: "Y (Ant→Post) [mm]", range: DATA.bounds.y, dtick: 20 },
      zaxis: { title: "Z (Inf→Sup) [mm]", range: DATA.bounds.z, dtick: 20 },
      camera: { eye: { x: 1.65, y: -0.95, z: 0.25 } }
    }
  };
}

function renderActiveTab() {
  const showDom = {
    right: document.getElementById("chk-r").checked,
    left: document.getElementById("chk-l").checked,
    pharynx: document.getElementById("chk-p").checked
  };
  if (currentTab === "pat") renderPatientTab(showDom);
  else if (currentTab === "atlas") renderAtlasTab(showDom);
  else renderSwellTab(showDom);
}

function renderPatientTab(showDom) {
  const p = DATA.patients[parseInt(patSel.value, 10)];
  const showRaw = document.getElementById("p-show-raw").checked;
  const showOcc = document.getElementById("p-show-occ").checked;
  const showCho = document.getElementById("p-show-cho").checked;
  const showLm  = document.getElementById("p-show-lm").checked;
  const showBn  = document.getElementById("p-show-bn").checked;

  const traces = [];
  const lighting = { ambient: 0.7, diffuse: 0.4, specular: 0.1 };

  if (showRaw) {
    for (const d of ["right", "left"]) {
      if (!showDom[d]) continue;
      const rm = p.raw_meshes[d];
      const pts = decodeQ16Points(rm);
      const { fi, fj, fk } = decodeFaces(rm.f, rm.f16);
      traces.push({
        type: "mesh3d", name: `${p.id} ${d} Raw`,
        x: pts.x, y: pts.y, z: pts.z, i: fi, j: fj, k: fk,
        color: d === "right" ? "#cbd5e1" : "#94a3b8",
        opacity: 0.26, flatshading: false, lighting, hoverinfo: "skip"
      });
    }
  }

  for (const zm of ZONE_META) {
    const isCho = (zm.key === "Posterior_Choana");
    if (isCho && !showCho) continue;
    if (!isCho && !showOcc) continue;
    const zObj = p.occ[zm.key];
    if (!zObj) continue;
    const pts = decodeQ16Points(zObj);
    traces.push({
      type: "scatter3d", mode: "markers", name: zm.label,
      x: pts.x, y: pts.y, z: pts.z,
      marker: { size: isCho ? 2.5 : 3.2, color: zm.color, opacity: isCho ? 0.55 : 0.90 },
      hoverinfo: "name"
    });
  }

  if (showLm) {
    const lmPts = decodeQ16Points(p.lm);
    const lmDh  = new Float32Array(b64ToBuf(p.lm.dh));
    traces.push({
      type: "scatter3d", mode: "markers", name: "2,018 Landmarks (Δh mm)",
      x: lmPts.x, y: lmPts.y, z: lmPts.z,
      marker: {
        size: 2.6, color: lmDh, colorscale: "Inferno", cmin: 0.0, cmax: 3.0,
        colorbar: { title: "Δh [mm]", len: 0.65, thickness: 14 }
      },
      hovertemplate: "Δh = %{marker.color:.2f} mm<extra>Landmark</extra>"
    });
  }

  if (showBn && p.bn_y !== null) {
    traces.push(makeYPlaneTrace(p.bn_y, "#dc2626", 0.14, `Bottleneck (${p.bn_side}, Dh=${p.bn_dh}mm)`));
  }

  document.getElementById("vp-title").textContent =
    `Component 1 Audit: ${p.id} (${p.state}) | I_NC=${p.i_nc.toFixed(2)}, Ψ=${p.psi >= 0 ? "+" : ""}${p.psi.toFixed(2)}`;
  Plotly.react("plot-3d", traces, getSceneLayout(), { displayModeBar: true, responsive: true });

  // Legend + summary
  let legHtml = "";
  for (const zm of ZONE_META) {
    const vol = (zm.key === "Posterior_Choana") ? p.cho_mm3 : (p.zone_mm3[zm.key] || 0);
    legHtml += `<div style="display:flex; justify-content:space-between; align-items:center; margin:2px 0;">
      <span><span class="dot" style="background:${zm.color}; margin-right:6px;"></span>${zm.label}</span>
      <b style="font-family:monospace;">${vol.toFixed(1)} mm³</b></div>`;
  }
  document.getElementById("pat-zone-legend").innerHTML = legHtml;

  document.getElementById("pat-summary").innerHTML = `
    <h3>Computed Nasal-Cycle Biomarkers (${p.id})</h3>
    <table>
      <tr><td>Cycle State</td><td><b>${p.state}</b></td></tr>
      <tr><td>Intensity (I_NC)</td><td><b>${p.i_nc.toFixed(3)}</b></td></tr>
      <tr><td>Laterality (Ψ_NC / Septal Res.)</td><td><b>${p.psi >= 0 ? "+" : ""}${p.psi.toFixed(3)}</b> / ${p.psi_res >= 0 ? "+" : ""}${p.psi_res.toFixed(3)}</td></tr>
      <tr><td>Cyclic Occlusion (Excl. Choana)</td><td><b>${p.occ_mm3.toFixed(1)} mm³</b></td></tr>
      <tr><td>Hydraulic R_amp (R / L)</td><td><b>${p.r_amp_r.toFixed(2)}× / ${p.r_amp_l.toFixed(2)}×</b></td></tr>
      <tr><td>Airflow Split Cycle Δ</td><td><b>${p.split_d >= 0 ? "+" : ""}${p.split_d.toFixed(3)}</b></td></tr>
      <tr><td>Tightest Bottleneck Slice</td><td><b>${p.bn_side.toUpperCase()} @ Y=${p.bn_y} mm (D_h=${p.bn_dh} mm)</b></td></tr>
    </table>`;

  // Bottom 25-station Hydraulic Diameter curve (Raw vs Repaired)
  const hr = p.hyd.right, hl = p.hyd.left;
  const hTraces = [
    { x: hr.yn, y: hr.dh_rep, mode: "lines", name: "Right Repaired D_h", line: { color: "#d97706", dash: "dot", width: 2 } },
    { x: hr.yn, y: hr.dh_raw, mode: "lines+markers", name: "Right Raw D_h", line: { color: "#d97706", width: 2.5 }, marker: { size: 4 } },
    { x: hl.yn, y: hl.dh_rep, mode: "lines", name: "Left Repaired D_h", line: { color: "#be123c", dash: "dot", width: 2 } },
    { x: hl.yn, y: hl.dh_raw, mode: "lines+markers", name: "Left Raw D_h", line: { color: "#be123c", width: 2.5 }, marker: { size: 4 } }
  ];
  Plotly.react("plot-hyd", hTraces, {
    margin: { l: 48, r: 16, t: 28, b: 36 },
    title: { text: `Layer B Verification: 25-Station Coronal Hydraulic Diameter D_h(y) — Solid=Raw vs. Dotted=Repaired (${p.id})`, font: { size: 12 } },
    xaxis: { title: "Normalized AP Station y_norm (0=Nostril → 1=Choana)", range: [0.05, 0.95] },
    yaxis: { title: "D_h [mm]", rangemode: "tozero" },
    legend: { orientation: "h", y: -0.28, font: { size: 10.5 } }
  }, { displayModeBar: false, responsive: true });
}

function renderAtlasTab(showDom) {
  const fld = document.getElementById("atlas-field").value;
  const traces = [];
  const lighting = { ambient: 0.65, diffuse: 0.45, specular: 0.12 };

  const cfgMap = {
    swell_w:  { title: "Erectile<br>Weight w", cmin: 0, cmax: 1.0, scale: [[0,"#e2e8f0"],[0.35,"#fbbf24"],[0.7,"#f97316"],[1,"#b91c1c"]],
                desc: "<b>Final Physiological Erectile Weight Mask w(v):</b> Blends 55% cohort empirical thinning with 45% anatomical turbinate weighting. Notice the rigid <b>olfactory roof</b>, <b>hard palate floor</b>, <b>nostril inlet</b>, <b>choana</b>, and <b>posterior bony septum</b> stay neutral gray (w ≈ 0) while the inferior/middle turbinates and anterior septal swell body glow red (w → 1)." },
    occ_freq: { title: "Collapse<br>Freq [%]", cmin: 0, cmax: 45.0, scale: "YlOrRd",
                desc: "<b>Population Collapse Frequency (%):</b> Percentage of the 73 NasalSeg patients whose raw CT scan was completely sealed/occluded at each homologous landmark location." },
    dh_mean:  { title: "Mean Δh<br>[mm]", cmin: 0, cmax: 1.2, scale: "Inferno",
                desc: "<b>Population Mean Lumen Narrowing Δh (mm):</b> Average reduction in local 3D airway caliber (h_rep − h_raw) across all 73 subjects projected onto the Standard Model." },
    zone_id:  { title: "Zone ID", cmin: 0, cmax: 5,
                scale: [[0.0,"#a855f7"],[0.2,"#06b6d4"],[0.4,"#f97316"],[0.6,"#16a34a"],[0.8,"#ef4444"],[1.0,"#334155"]],
                desc: "<b>5-Zone Partitioning Map:</b> Verifies the exact spatial boundaries used by Layer A:<br>• Purple = Vestibule/Valve<br>• Cyan = Inferior Meatus<br>• Orange = Common Meatus<br>• Green = Middle Meatus<br>• Red = Olfactory Roof<br>• Dark Gray = Excluded Choana Cap (y > 0.94)" }
  };
  const cfg = cfgMap[fld];
  document.getElementById("atlas-explain").innerHTML = cfg.desc;
  let barAdded = false;

  for (const d of ["right", "left"]) {
    if (!showDom[d]) continue;
    const s = STD[d];
    const tr = {
      type: "mesh3d", name: d,
      x: s.x0, y: s.y0, z: s.z0, i: s.fi, j: s.fj, k: s.fk,
      intensity: s[fld], colorscale: cfg.scale, cmin: cfg.cmin, cmax: cfg.cmax,
      flatshading: false, lighting, hoverinfo: "skip",
      showscale: !barAdded
    };
    if (!barAdded) { tr.colorbar = { title: cfg.title, len: 0.65, thickness: 14 }; barAdded = true; }
    traces.push(tr);
  }
  if (showDom.pharynx) {
    const sp = STD.pharynx;
    traces.push({
      type: "mesh3d", name: "pharynx",
      x: sp.x0, y: sp.y0, z: sp.z0, i: sp.fi, j: sp.fj, k: sp.fk,
      color: "#cbd5e1", opacity: 0.45, flatshading: true, hoverinfo: "skip", showlegend: false
    });
  }

  document.getElementById("vp-title").textContent = `Bridge 1 → 2: ${document.getElementById("atlas-field").selectedOptions[0].textContent}`;
  Plotly.react("plot-3d", traces, getSceneLayout(), { displayModeBar: true, responsive: true });
}

function renderSwellTab(showDom) {
  const st = DATA.states_meta[parseInt(stSel.value, 10)];
  const colMode = document.querySelector('input[name="sw-col"]:checked').value;
  const showGhost = document.getElementById("sw-ghost").checked;
  const showPlanes = document.getElementById("sw-planes").checked;
  const traces = [];
  const lighting = { ambient: 0.65, diffuse: 0.45, specular: 0.12 };
  let barAdded = false;

  for (const d of ["right", "left"]) {
    if (!showDom[d]) continue;
    const s = STD[d];
    const dq = s.states[st.tag];
    const nv = s.nv;
    const x = new Float32Array(nv), y = new Float32Array(nv), z = new Float32Array(nv), mag = new Float32Array(nv);
    for (let i = 0; i < nv; i++) {
      const dx = dq.s * dq.q[3*i], dy = dq.s * dq.q[3*i+1], dz = dq.s * dq.q[3*i+2];
      x[i] = s.x0[i] + dx; y[i] = s.y0[i] + dy; z[i] = s.z0[i] + dz;
      mag[i] = Math.sqrt(dx*dx + dy*dy + dz*dz);
    }
    const tr = {
      type: "mesh3d", name: `${st.tag}_${d}`,
      x, y, z, i: s.fi, j: s.fj, k: s.fk,
      flatshading: false, lighting, hoverinfo: "skip"
    };
    if (colMode === "domain") {
      tr.color = DOM_COLS[d];
    } else {
      tr.intensity = mag; tr.cmin = 0.0; tr.cmax = 1.6;
      tr.colorscale = [[0.0,"#e2e8f0"],[0.35,"#fbbf24"],[0.7,"#f97316"],[1.0,"#b91c1c"]];
      tr.showscale = !barAdded;
      if (!barAdded) { tr.colorbar = { title: "Inward<br>Swell [mm]", len: 0.65, thickness: 14 }; barAdded = true; }
    }
    traces.push(tr);

    if (showGhost) {
      traces.push({
        type: "mesh3d", name: `${d}_baseline`,
        x: s.x0, y: s.y0, z: s.z0, i: s.fi, j: s.fj, k: s.fk,
        color: "#334155", opacity: 0.16, flatshading: true, hoverinfo: "skip", showlegend: false
      });
    }
  }
  if (showDom.pharynx) {
    const sp = STD.pharynx;
    traces.push({
      type: "mesh3d", name: "pharynx",
      x: sp.x0, y: sp.y0, z: sp.z0, i: sp.fi, j: sp.fj, k: sp.fk,
      color: colMode === "domain" ? DOM_COLS.pharynx : "#cbd5e1",
      opacity: colMode === "domain" ? 1.0 : 0.6, flatshading: false, lighting, hoverinfo: "skip", showlegend: false
    });
  }
  if (showPlanes) {
    for (const sl of DATA.slice_ys) {
      traces.push(makeYPlaneTrace(sl.y, "#2563eb", 0.09, sl.label));
    }
  }

  document.getElementById("vp-title").textContent = `Component 2 CFD State: ${st.tag} (dVol R/L = ${st.dvr}% / ${st.dvl}%)`;
  Plotly.react("plot-3d", traces, getSceneLayout(), { displayModeBar: true, responsive: true });

  document.getElementById("state-audit-box").innerHTML = `
    <h3>CFD Readiness Audit — ${st.tag}</h3>
    <div style="margin-bottom:6px; color:#475569;">${st.desc}</div>
    <table>
      <tr><td>Max Swell (R / L)</td><td><b>${st.swell} mm</b></td></tr>
      <tr><td>Volume Change (R / L)</td><td><b>${st.dvr}% / ${st.dvl}%</b></td></tr>
      <tr><td>L/R Asymmetry</td><td><b>${st.asym}</b></td></tr>
      <tr><td>Min Opposing Gap (R / L)</td><td><b>${st.gap} mm</b></td></tr>
      <tr><td>Folds &gt;150° (R / L)</td><td><b>${st.folds}</b></td></tr>
      <tr><td>Status</td><td><span class="badge ${st.status === "READY" ? "b-ok" : "b-warn"}">${st.status}</span></td></tr>
    </table>`;
}

renderActiveTab();
</script>
</body>
</html>
"""

nc_html_path = os.path.join(OUT_DIR, "interactive_nasal_cycle_verifier.html")
with open(nc_html_path, "w", encoding="utf-8") as fp:
    fp.write(NC_HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(verifier_payload)))

mb_sz = os.path.getsize(nc_html_path) / (1024.0 * 1024.0)
print(f"  [SUCCESS] Interactive 3D Nasal-Cycle Verifier built ({mb_sz:.2f} MB, 0 MB Kernel RAM):")
print(f"    -> {nc_html_path}")
print("    Open directly in Chrome or Edge to verify Layers A/B, the erectile weight mask, and all 5 swelling states.")
