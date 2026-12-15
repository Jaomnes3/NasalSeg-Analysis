# """
# 01_ssm_paper_analysis.py
# Standalone Paper Analytics, PCA Mode Interpretation, Target Profiling &
# Gap-Filling Synthetic Airway Generator (Consumes 00 Master Pipeline Outputs)
# ---------------------------------------------------------------------------
# Inputs (produced by 00_nasal_ssm_master_pipeline.py Cell 7):
#   - master_pipeline_v1/optimization_ready/phase2_filtered_2530_particles/
#   - master_pipeline_v1/optimization_ready/completed_standard_model_final/_iso_ref_*.vtk
#   - master_pipeline_v1/optimization_ready/P*_*_target.vtk (for cohort morphometrics)
# """

import os
import gc
import glob
import json
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.spatial import cKDTree
from scipy.stats import shapiro, pearsonr
from scipy.interpolate import RBFInterpolator
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shapeworks as sw

# +
# =========================================================================
# 1. CONFIGURATION
# =========================================================================
BASE_DIR  = os.getcwd()
OPT_DIR   = os.path.join(BASE_DIR, "master_pipeline_v1", "optimization_ready")
FINAL_DIR = os.path.join(OPT_DIR, "completed_standard_model_final")
AUDIT_DIR = os.path.join(OPT_DIR, "visual_audits_master")

P_DIR_PRUNED = os.path.join(OPT_DIR, "phase2_filtered_2530_particles")
P_DIR_FULL   = os.path.join(OPT_DIR, "phase2_unified_full_cohort_particles")

OUT_DIR   = os.path.join(OPT_DIR, "paper_ssm_analysis")
SYN_DIR   = os.path.join(OUT_DIR, "synthetic_gap_models")
CACHE_DIR = os.path.join(OUT_DIR, "_display_cache")
for _d in (OUT_DIR, SYN_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

DOMAIN_ORDER         = ["right", "left", "pharynx"]
PREFERRED_REFS       = {"right": "P112", "left": "P057", "pharynx": "P030"}
TPS_SMOOTHING_BY_DOM = {"right": 25.0, "left": 25.0, "pharynx": 15.0}

RUN_FULL_VS_PRUNED_ABLATION = True
SPECIFICITY_SAMPLES         = 1000
MAX_EVAL_MODES              = 30
N_INTERPRET_MODES           = 10
EXPLORER_K_BASIS            = 30     # 30-mode basis (>90% cumulative variance; captures minor traits)
RNG_SEED                    = 42

# Set True once after re-running 00 so _display_cache/ refreshes from the new target VTKs; set False afterward
FORCE_REFRESH_DISPLAY_CACHE = True

# Lightweight display remesh settings (ONLY for interactive HTML; STL export uses full 0.60)
DISPLAY_REF_REMESH_PCT      = 0.15   # ~4,500 verts/cavity + ~2,000 pharynx = ~11k verts total
DISPLAY_TARGET_REMESH_PCT   = 0.25   # ~4,500 verts total per embedded comparison target
EMBED_ALL_73_TARGET_MESHES  = True   # Embeds all 73 decimated 3D target meshes
CURATED_TARGET_MESHES       = [
    "P011", "P020", "P045", "P058", "P019", "P057", "P112",
    "P030", "P006", "P017", "P032", "P068", "P029", "P102"
]
SPOTLIGHT_RECON_SUBJECTS    = ["P091", "P004", "P007", "P003", "P030", "P012", "P020"]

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
# 2. GEOMETRY, PARTICLE & ENCODING HELPERS
# =========================================================================
def find_pfile(p_dir, subj, dom):
    for pat in (
        f"{subj}_{dom}_target_world.particles", f"{subj}_{dom}_world.particles",
        f"{subj}_{dom}_target_local.particles", f"{subj}_{dom}_local.particles"
    ):
        fp = os.path.join(p_dir, pat)
        if os.path.exists(fp):
            return fp
    return None


def load_particle_cohort(p_dir):
    if not os.path.isdir(p_dir):
        raise FileNotFoundError(f"Particle folder not found: {p_dir}. Run Cell 7 of 00_nasal_ssm_master_pipeline.py first.")
    r_files = sorted(glob.glob(os.path.join(p_dir, "P*_right*world.particles"))) or \
              sorted(glob.glob(os.path.join(p_dir, "P*_right*local.particles")))
    cand = [s for s in sorted({os.path.basename(f).split("_")[0] for f in r_files}) if s not in EXCLUDE_SET]

    subjs, clouds, ref_counts = [], {d: [] for d in DOMAIN_ORDER}, None
    for s in cand:
        paths = {d: find_pfile(p_dir, s, d) for d in DOMAIN_ORDER}
        if not all(paths.values()):
            continue
        pts = {d: np.loadtxt(paths[d]) for d in DOMAIN_ORDER}
        if ref_counts is None:
            ref_counts = {d: pts[d].shape[0] for d in DOMAIN_ORDER}
        if not all(pts[d].ndim == 2 and pts[d].shape == (ref_counts[d], 3) for d in DOMAIN_ORDER):
            continue
        subjs.append(s)
        for d in DOMAIN_ORDER:
            clouds[d].append(pts[d])
    return subjs, {d: np.stack(clouds[d], axis=0) for d in DOMAIN_ORDER}


def load_vtk_vf(vtk_path):
    m = sw.Mesh(vtk_path)
    v = np.array(m.points(), dtype=np.float64)
    f = np.array(m.faces(), dtype=np.int64)
    del m
    return v, f


def get_cached_decimated_vf(src_vtk, cache_name, pct):
    """Caches lightweight equilateral display meshes so interactive HTML stays tiny and fast."""
    c_path = os.path.join(CACHE_DIR, cache_name)
    if FORCE_REFRESH_DISPLAY_CACHE or not os.path.exists(c_path):
        m = sw.Mesh(src_vtk)
        if m.numPoints() > 1200:
            m.remeshPercent(percentage=float(pct), adaptivity=0.0)
        m.write(c_path)
        del m
    return load_vtk_vf(c_path)


def mesh_normals_and_volume(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vol_mm3 = float(np.sum(v[f[:, 0]] * fn)) / 6.0
    if vol_mm3 < 0.0:
        fn = -fn
        vol_mm3 = -vol_mm3
    area_mm2 = 0.5 * float(np.sum(np.linalg.norm(fn, axis=1)))
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn); np.add.at(vn, f[:, 1], fn); np.add.at(vn, f[:, 2], fn)
    vn_u = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vol_mm3, area_mm2, vn_u, fn_u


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
        "Genus": round(genus, 2),
        "Watertight": (n_boundary == 0),
        "BoundaryEdges": n_boundary,
        "Folds_120": int(np.sum(ang > 120.0)),
        "Folds_150": int(np.sum(ang > 150.0)),
    }


def write_vtk_and_stl(dom_vf_dict, out_vtk, out_stl=None):
    all_v, all_f, off = [], [], 0
    for d in [k for k in DOMAIN_ORDER if k in dom_vf_dict]:
        v, f = dom_vf_dict[d]
        all_v.append(v); all_f.append(f + off); off += len(v)
    V, F = np.vstack(all_v), np.vstack(all_f)
    with open(out_vtk, "w", encoding="utf-8") as fp:
        fp.write("# vtk DataFile Version 3.0\nSynthetic 3-Domain Nasal Airway\nASCII\nDATASET POLYDATA\n")
        fp.write(f"POINTS {len(V)} float\n"); np.savetxt(fp, V, fmt="%.6f")
        fp.write(f"POLYGONS {len(F)} {len(F) * 4}\n")
        np.savetxt(fp, np.column_stack([np.full(len(F), 3, dtype=np.int64), F]), fmt="%d")
    if out_stl is not None:
        sw.Mesh(out_vtk).write(out_stl)


def b64_f32(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def b64_u16(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<u2").tobytes()).decode("ascii")


def b64_u32(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<u4").tobytes()).decode("ascii")


def b64_q16(arr):
    """Quantizes float array to int16 (precision < 0.001 mm) to keep browser HTML lightweight."""
    a = np.asarray(arr, dtype=np.float64)
    scale = max(float(np.max(np.abs(a))) / 32760.0, 1e-6)
    q = np.clip(np.round(a / scale), -32767, 32767).astype("<i2")
    return {"s": round(scale, 8), "b": base64.b64encode(np.ascontiguousarray(q).tobytes()).decode("ascii")}


def extract_airway_morphometrics(dom_vf_dict):
    vr, fr = dom_vf_dict["right"]
    vl, fl = dom_vf_dict["left"]
    vp, fp = dom_vf_dict["pharynx"]

    vol_r, area_r, _, _ = mesh_normals_and_volume(vr, fr)
    vol_l, area_l, _, _ = mesh_normals_and_volume(vl, fl)
    vol_p, area_p, _, _ = mesh_normals_and_volume(vp, fp)

    vol_r_cm3, vol_l_cm3, vol_p_cm3 = vol_r / 1000.0, vol_l / 1000.0, vol_p / 1000.0
    cav_vol = vol_r_cm3 + vol_l_cm3
    tot_vol = cav_vol + vol_p_cm3
    lr_asym = (vol_r_cm3 - vol_l_cm3) / max(cav_vol, 1e-6)

    vcav = np.vstack([vr, vl])
    cav_ap_len = float(np.percentile(vcav[:, 1], 99) - np.percentile(vcav[:, 1], 1))
    cav_height = float(np.percentile(vcav[:, 2], 99) - np.percentile(vcav[:, 2], 1))
    cav_tot_w  = float(np.percentile(vcav[:, 0], 99) - np.percentile(vcav[:, 0], 1))

    y0, y1 = float(np.percentile(vcav[:, 1], 1)), float(np.percentile(vcav[:, 1], 99))
    y_norm = (vcav[:, 1] - y0) / max(y1 - y0, 1e-6)
    vest_pts = vcav[y_norm <= 0.22]
    mid_pts  = vcav[(y_norm >= 0.35) & (y_norm <= 0.70)]
    vest_w = float(np.percentile(vest_pts[:, 0], 95) - np.percentile(vest_pts[:, 0], 5)) if len(vest_pts) > 20 else np.nan
    mid_w  = float(np.percentile(mid_pts[:, 0], 95) - np.percentile(mid_pts[:, 0], 5)) if len(mid_pts) > 20 else np.nan

    yr_n = (vr[:, 1] - y0) / max(y1 - y0, 1e-6)
    yl_n = (vl[:, 1] - y0) / max(y1 - y0, 1e-6)
    rm = vr[(yr_n >= 0.25) & (yr_n <= 0.75)]
    lm = vl[(yl_n >= 0.25) & (yl_n <= 0.75)]
    x_sep_r = float(np.percentile(rm[:, 0], 95)) if len(rm) > 20 else float(np.max(vr[:, 0]))
    x_sep_l = float(np.percentile(lm[:, 0], 5))  if len(lm) > 20 else float(np.min(vl[:, 0]))
    septal_mid_x = 0.5 * (x_sep_r + x_sep_l)
    septal_gap_mm = x_sep_l - x_sep_r

    pz0, pz1 = float(np.percentile(vp[:, 2], 1)), float(np.percentile(vp[:, 2], 99))
    phx_height = pz1 - pz0
    pz_n = (vp[:, 2] - pz0) / max(phx_height, 1e-6)
    pmid = vp[(pz_n >= 0.25) & (pz_n <= 0.75)]
    phx_mid_ap = float(np.percentile(pmid[:, 1], 95) - np.percentile(pmid[:, 1], 5)) if len(pmid) > 20 else np.nan
    phx_mid_w  = float(np.percentile(pmid[:, 0], 95) - np.percentile(pmid[:, 0], 5)) if len(pmid) > 20 else np.nan

    p_slope_yz = float(np.polyfit(vp[:, 2], vp[:, 1], 1)[0])
    cav_ant_c  = np.mean(vcav[y_norm <= 0.25], axis=0)
    cav_post_c = np.mean(vcav[y_norm >= 0.75], axis=0)
    phx_sup_c  = np.mean(vp[pz_n >= 0.70], axis=0)
    phx_inf_c  = np.mean(vp[pz_n <= 0.30], axis=0)
    v_cav_yz = np.array([cav_post_c[1] - cav_ant_c[1], cav_post_c[2] - cav_ant_c[2]])
    v_phx_yz = np.array([phx_inf_c[1] - phx_sup_c[1], phx_inf_c[2] - phx_sup_c[2]])
    cos_ang = np.dot(v_cav_yz, v_phx_yz) / max(np.linalg.norm(v_cav_yz) * np.linalg.norm(v_phx_yz), 1e-12)
    choana_bend_deg = float(np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0))))
    phx_post_ext_mm = float(np.percentile(vp[:, 1], 95) - np.percentile(vcav[:, 1], 95))

    return {
        "Total_Vol_cm3": round(tot_vol, 3),
        "Cavity_Vol_Total_cm3": round(cav_vol, 3),
        "Right_Vol_cm3": round(vol_r_cm3, 3),
        "Left_Vol_cm3": round(vol_l_cm3, 3),
        "Pharynx_Vol_cm3": round(vol_p_cm3, 3),
        "Total_Area_cm2": round((area_r + area_l + area_p) / 100.0, 2),
        "LR_Vol_Asym": round(lr_asym, 4),
        "Cavity_AP_Len_mm": round(cav_ap_len, 2),
        "Cavity_Height_mm": round(cav_height, 2),
        "Cavity_Total_Width_mm": round(cav_tot_w, 2),
        "Vestibule_Width_mm": round(vest_w, 2),
        "MidTurbinate_Width_mm": round(mid_w, 2),
        "Septal_Midline_X_mm": round(septal_mid_x, 2),
        "Septal_Gap_mm": round(septal_gap_mm, 2),
        "Pharynx_Height_mm": round(phx_height, 2),
        "Pharynx_Mid_AP_mm": round(phx_mid_ap, 2),
        "Pharynx_Mid_Width_mm": round(phx_mid_w, 2),
        "Pharynx_Post_Ext_mm": round(phx_post_ext_mm, 2),
        "Pharynx_Tilt_dYdZ": round(p_slope_yz, 4),
        "Choana_Bend_deg": round(choana_bend_deg, 2),
    }


def audit_interdomain_validity(dom_vf_dict):
    vr, fr = dom_vf_dict["right"]
    vl, fl = dom_vf_dict["left"]
    vp, fp = dom_vf_dict["pharynx"]

    _, _, vnr, fnr = mesh_normals_and_volume(vr, fr)
    _, _, vnl, fnl = mesh_normals_and_volume(vl, fl)
    _, _, vnp, fnp = mesh_normals_and_volume(vp, fp)

    topo = {
        "right":   mesh_topology_and_folds(vr, fr, fnr),
        "left":    mesh_topology_and_folds(vl, fl, fnl),
        "pharynx": mesh_topology_and_folds(vp, fp, fnp),
    }

    d_rl, idx_l = cKDTree(vl).query(vr, k=1)
    near_rl = d_rl < 3.0
    if np.any(near_rl):
        signed_rl = np.sum((vr[near_rl] - vl[idx_l[near_rl]]) * vnl[idx_l[near_rl]], axis=1)
        min_septal_clearance = float(np.min(signed_rl))
        n_septal_collide = int(np.sum(signed_rl < -0.15))
    else:
        min_septal_clearance = float(np.min(d_rl))
        n_septal_collide = 0

    tree_p = cKDTree(vp)
    d_rp, _ = tree_p.query(vr, k=1)
    d_lp, _ = tree_p.query(vl, k=1)
    choana_r_min, choana_l_min = float(np.min(d_rp)), float(np.min(d_lp))

    flags = []
    if any(t["Genus"] != 0.0 for t in topo.values()):
        flags.append("NON_GENUS0")
    if any(not t["Watertight"] for t in topo.values()):
        flags.append("OPEN_BOUNDARY")
    if n_septal_collide > 15:
        flags.append(f"SEPTAL_COLLISION({n_septal_collide}v)")
    elif min_septal_clearance < 0.15:
        flags.append(f"THIN_SEPTUM({min_septal_clearance:.2f}mm)")
    if choana_r_min > 1.0 or choana_l_min > 1.0:
        flags.append("CHOANA_GAP")
    if max(t["Folds_150"] for t in topo.values()) > 5:
        flags.append("SHARP_FOLDS")

    return {
        "Genus_RLP": f"{topo['right']['Genus']:.0f}/{topo['left']['Genus']:.0f}/{topo['pharynx']['Genus']:.0f}",
        "Watertight_All": all(t["Watertight"] for t in topo.values()),
        "Folds150_RLP": f"{topo['right']['Folds_150']}/{topo['left']['Folds_150']}/{topo['pharynx']['Folds_150']}",
        "Min_Septal_Clear_mm": round(min_septal_clearance, 2),
        "Septal_Collide_Verts": n_septal_collide,
        "Choana_MinGap_RL_mm": f"{choana_r_min:.2f}/{choana_l_min:.2f}",
        "CFD_Status": "READY" if not flags else " | ".join(flags),
    }


# +
# =========================================================================
# 3. MODULE 1: LOAD PRUNED COHORT, FIT PCA & DAVIES EVALUATION METRICS
# =========================================================================
valid_subjs, dom_clouds = load_particle_cohort(P_DIR_PRUNED)
N = len(valid_subjs)
subj_to_idx = {s: i for i, s in enumerate(valid_subjs)}

blocks, dom_slices, col_off = [], {}, 0
for d in DOMAIN_ORDER:
    flat = dom_clouds[d].reshape(N, -1)
    blocks.append(flat)
    dom_slices[d] = (col_off, col_off + flat.shape[1])
    col_off += flat.shape[1]

Z_mat = np.hstack(blocks)
M_pts = Z_mat.shape[1] // 3
z_mean = np.mean(Z_mat, axis=0)
X_cent = Z_mat - z_mean[None, :]
_, S_svd, Vt = np.linalg.svd(X_cent, full_matrices=False)

rank = int(np.sum(S_svd > 1e-10))
S_svd, Vt = S_svd[:rank], Vt[:rank]
eigvals = (S_svd ** 2) / max(1, N - 1)
stds = np.sqrt(eigvals)
var_pct = 100.0 * eigvals / np.sum(eigvals)
cum_pct = np.cumsum(var_pct)
scores_mm = X_cent @ Vt.T
scores_z  = scores_mm / np.maximum(stds[None, :], 1e-8)

K_basis = min(EXPLORER_K_BASIS, rank)

print("=========================================================================")
print(f" 01 SSM PAPER ANALYSIS & 30-MODE EXPLORER (N={N}, M={M_pts} LANDMARKS)  ")
print("=========================================================================")


def compute_davies_metrics(Z, M, max_k=MAX_EVAL_MODES, n_spec=SPECIFICITY_SAMPLES, seed=RNG_SEED):
    n_s = Z.shape[0]
    mu = np.mean(Z, axis=0)
    Xc = Z - mu[None, :]
    _, S_l, Vt_l = np.linalg.svd(Xc, full_matrices=False)
    rk = int(np.sum(S_l > 1e-10))
    ev = (S_l[:rk] ** 2) / max(1, n_s - 1)
    sd = np.sqrt(ev)
    comp = np.cumsum(100.0 * ev / np.sum(ev))
    sc = Xc @ Vt_l[:rk].T

    K_max = min(max_k, rk - 1)
    ks = np.arange(1, K_max + 1)

    gen_mat = np.zeros((n_s, K_max))
    idx_all = np.arange(n_s)
    for i in range(n_s):
        Z_tr = Z[idx_all != i]
        mu_tr = np.mean(Z_tr, axis=0)
        X_tr = Z_tr - mu_tr[None, :]
        gv, ge = np.linalg.eigh(X_tr @ X_tr.T)
        ord_g = np.argsort(gv)[::-1]
        gv, ge = gv[ord_g], ge[:, ord_g]
        pos = gv > 1e-10
        gv, ge = gv[pos][:K_max], ge[:, pos][:, :K_max]
        y = Z[i] - mu_tr
        alpha = (ge.T @ (X_tr @ y)) / np.sqrt(gv)
        resid2 = np.maximum(0.0, float(np.dot(y, y)) - np.cumsum(alpha ** 2))
        gen_mat[i] = np.sqrt(resid2 / float(M))

    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(size=(n_spec, K_max))
    spec_m, spec_s = np.zeros(K_max), np.zeros(K_max)
    for ki, k in enumerate(ks):
        syn_k = xi[:, :k] * sd[:k][None, :]
        d2_in = np.sum((syn_k[:, None, :] - sc[None, :, :k]) ** 2, axis=2)
        d2_rm = np.sum(sc[:, k:] ** 2, axis=1)
        mn_rms = np.sqrt(np.min(d2_in + d2_rm[None, :], axis=1) / float(M))
        spec_m[ki], spec_s[ki] = float(np.mean(mn_rms)), float(np.std(mn_rms, ddof=1))

    return {
        "ks": ks, "compact": comp[:K_max], "full_compact": comp,
        "gen_m": np.mean(gen_mat, axis=0), "gen_s": np.std(gen_mat, axis=0, ddof=1),
        "spec_m": spec_m, "spec_s": spec_s
    }


eval_pruned = compute_davies_metrics(Z_mat, M_pts)
eval_full = None
if RUN_FULL_VS_PRUNED_ABLATION and os.path.isdir(P_DIR_FULL):
    subjs_f, clouds_f = load_particle_cohort(P_DIR_FULL)
    if subjs_f == valid_subjs:
        Z_full = np.hstack([clouds_f[d].reshape(N, -1) for d in DOMAIN_ORDER])
        eval_full = compute_davies_metrics(Z_full, Z_full.shape[1] // 3)

df_eval = pd.DataFrame({
    "K_Modes": eval_pruned["ks"],
    "Pruned_Compact_Pct": np.round(eval_pruned["compact"], 2),
    "Pruned_Gen_mm": np.round(eval_pruned["gen_m"], 4),
    "Pruned_Spec_mm": np.round(eval_pruned["spec_m"], 4),
})
if eval_full is not None:
    df_eval["Full2560_Compact_Pct"] = np.round(eval_full["compact"], 2)
    df_eval["Full2560_Gen_mm"] = np.round(eval_full["gen_m"], 4)
    df_eval["Full2560_Spec_mm"] = np.round(eval_full["spec_m"], 4)
df_eval.to_csv(os.path.join(OUT_DIR, "ssm_evaluation_metrics.csv"), index=False)

k80 = int(np.searchsorted(eval_pruned["full_compact"], 80.0) + 1)
k90 = int(np.searchsorted(eval_pruned["full_compact"], 90.0) + 1)
k95 = int(np.searchsorted(eval_pruned["full_compact"], 95.0) + 1)
print(f"  -> Compactness Milestones (Pruned {M_pts} pts): 80%/90%/95% at K = {k80} / {k90} / {k95}")
print(f"  -> Active Explorer Basis: K = {K_basis} modes ({cum_pct[K_basis - 1]:.2f}% cumulative variance)")
print(f"  -> LOOCV Generalization @ K=10/15/20/30: "
      f"{eval_pruned['gen_m'][9]:.3f} / {eval_pruned['gen_m'][14]:.3f} / "
      f"{eval_pruned['gen_m'][19]:.3f} / {eval_pruned['gen_m'][29]:.3f} mm RMS")

# Quick K=15 vs K=30 In-Sample Reconstruction Audit on Spotlight Subjects
print("\n--- RECONSTRUCTION RMS IMPROVEMENT (K=0 -> K=15 -> K=30) ---")
for pid in SPOTLIGHT_RECON_SUBJECTS:
    if pid not in subj_to_idx:
        continue
    i = subj_to_idx[pid]
    rms_vals = {}
    for k_chk in (0, 10, 15, K_basis):
        z_rec = z_mean if k_chk == 0 else (z_mean + scores_mm[i, :k_chk] @ Vt[:k_chk])
        rms_vals[k_chk] = float(np.sqrt(np.sum((Z_mat[i] - z_rec) ** 2) / float(M_pts)))
    print(f"  * {pid}: K=0 ({rms_vals[0]:.2f}mm) -> K=10 ({rms_vals[10]:.2f}mm) -> "
          f"K=15 ({rms_vals[15]:.2f}mm) -> K={K_basis} ({rms_vals[K_basis]:.2f}mm)")

# +
# =========================================================================
# 4. MODULE 2: COHORT MORPHOMETRICS & PCA MODE INTERPRETATION
# =========================================================================
ref_scaffolds = {}
for d in DOMAIN_ORDER:
    ref_id = PREFERRED_REFS[d]
    iso_vtk = os.path.join(FINAL_DIR, f"_iso_ref_{ref_id}_{d}.vtk")
    if not os.path.exists(iso_vtk):
        raise FileNotFoundError(f"Missing cached reference mesh: {iso_vtk}. Run Cell 7 of 00_nasal_ssm_master_pipeline.py.")
    rv, rf = load_vtk_vf(iso_vtk)
    ref_ctrl = dom_clouds[d][subj_to_idx[ref_id]]
    ref_scaffolds[d] = (rv, rf, ref_ctrl, TPS_SMOOTHING_BY_DOM[d], iso_vtk)


def warp_shape_vector_to_meshes(z_vec):
    """Full-resolution 0.60 TPS warp used for exact CFD STL export and morphometrics."""
    out_vf = {}
    for d in DOMAIN_ORDER:
        c0, c1 = dom_slices[d]
        tar_ctrl = z_vec[c0:c1].reshape(-1, 3)
        rv, rf, ref_ctrl, sm, _ = ref_scaffolds[d]
        rbf = RBFInterpolator(ref_ctrl, tar_ctrl - ref_ctrl, kernel="thin_plate_spline", smoothing=float(sm))
        out_vf[d] = (rv + rbf(rv), rf)
    return out_vf


mean_vf = warp_shape_vector_to_meshes(z_mean)
std_morph = extract_airway_morphometrics(mean_vf)

cohort_morph_rows = []
for s in valid_subjs:
    vf_s = {d: load_vtk_vf(os.path.join(OPT_DIR, f"{s}_{d}_target.vtk")) for d in DOMAIN_ORDER}
    row = {"Subject": s}
    row.update(extract_airway_morphometrics(vf_s))
    cohort_morph_rows.append(row)
df_morph = pd.DataFrame(cohort_morph_rows)
df_morph.to_csv(os.path.join(OUT_DIR, "cohort_morphometrics_73.csv"), index=False)
feat_cols = [c for c in df_morph.columns if c != "Subject"]

# Compute feature correlations across all K_basis modes (top N_INTERPRET_MODES shown in heatmap)
r_mat_all = np.zeros((len(feat_cols), K_basis))
p_mat_all = np.zeros((len(feat_cols), K_basis))
for fi, fc in enumerate(feat_cols):
    fv = df_morph[fc].values.astype(np.float64)
    ok = ~np.isnan(fv)
    for m in range(K_basis):
        if np.sum(ok) > 10 and np.std(fv[ok]) > 1e-10:
            r_mat_all[fi, m], p_mat_all[fi, m] = pearsonr(fv[ok], scores_z[ok, m])

r_mat = r_mat_all[:, :N_INTERPRET_MODES]
p_mat = p_mat_all[:, :N_INTERPRET_MODES]

df_corr_r = pd.DataFrame(np.round(r_mat, 3), index=feat_cols, columns=[f"PC{m+1}" for m in range(N_INTERPRET_MODES)])
df_corr_p = pd.DataFrame(np.round(p_mat, 5), index=feat_cols, columns=[f"PC{m+1}" for m in range(N_INTERPRET_MODES)])
df_corr_r.to_csv(os.path.join(OUT_DIR, "pca_morphometric_correlations_r.csv"))
df_corr_p.to_csv(os.path.join(OUT_DIR, "pca_morphometric_correlations_p.csv"))

# Short human-readable tags for all K_basis modes + top-10 interpretation summary table
mode_short_labels = []
interp_rows = []
for m in range(K_basis):
    abs_r = np.abs(r_mat_all[:, m])
    top_idx = np.argsort(abs_r)[::-1][:3]
    min_r_tag = 0.35 if m < N_INTERPRET_MODES else 0.28
    best_i = top_idx[0]
    if abs_r[best_i] >= min_r_tag and p_mat_all[best_i, m] < 0.05:
        clean_nm = feat_cols[best_i].replace("_mm", "").replace("_cm3", "").replace("_deg", "")
        short_tag = f"{clean_nm} ({r_mat_all[best_i, m]:+.2f})"
    else:
        short_tag = "Local Morphology"
    mode_short_labels.append(short_tag)

    if m < N_INTERPRET_MODES:
        v_m = Vt[m]
        dom_e = {d: 100.0 * float(np.sum(v_m[dom_slices[d][0]:dom_slices[d][1]] ** 2)) for d in DOMAIN_ORDER}
        _, p_sh = shapiro(scores_z[:, m])
        drivers = [f"{feat_cols[i]} (r={r_mat[i, m]:+.2f})" for i in top_idx if abs_r[i] >= 0.30 and p_mat[i, m] < 0.01]
        interp_level = "HIGH" if abs_r[best_i] >= 0.55 else ("MODERATE" if abs_r[best_i] >= 0.40 else "COMPLEX/LOCAL")
        interp_rows.append({
            "Mode": f"PC{m+1}", "Var%": round(float(var_pct[m]), 2), "Cum%": round(float(cum_pct[m]), 2),
            "R/L/P %": f"{dom_e['right']:.0f}/{dom_e['left']:.0f}/{dom_e['pharynx']:.0f}",
            "Gaussian": f"{'Yes' if p_sh >= 0.05 else 'No'} (p={p_sh:.3f})",
            "Interpretability": interp_level,
            "Top Correlated Physical Features (p<0.01)": "; ".join(drivers) if drivers else "Distributed local shape variation"
        })

df_interp = pd.DataFrame(interp_rows)
df_interp.to_csv(os.path.join(OUT_DIR, "pca_mode_interpretation_table.csv"), index=False)
print("\n=== QUANTITATIVE PCA MODE INTERPRETATION (PC1 - PC10) ===")
print(df_interp.to_string(index=False))

# Export complete cohort relative-to-standard summary table (PC1..PC30 Z-scores + Mahalanobis)
dm_all = np.sqrt(np.sum(scores_z[:, :10] ** 2, axis=1))
df_rel = df_morph.copy()
df_rel.insert(1, "Mahalanobis_PC1_10", np.round(dm_all, 3))
for m in range(K_basis):
    df_rel.insert(2 + m, f"PC{m+1}_Z", np.round(scores_z[:, m], 3))
df_rel.to_csv(os.path.join(OUT_DIR, "target_geometries_relative_to_standard.csv"), index=False)

# +
# =========================================================================
# 5. MODULE 3: PRECOMPUTE EXACT LINEAR TPS DISPLAY BASIS (K=30, LOW-RAM)
# =========================================================================
disp_data = {}
tot_disp_v = 0

print(f"\n--- BUILDING EXACT LINEAR TPS DISPLAY BASIS (K={K_basis} MODES) ---")
for d in DOMAIN_ORDER:
    ref_id = PREFERRED_REFS[d]
    _, _, ref_ctrl, sm, iso_vtk = ref_scaffolds[d]
    dv_ref, df_ref = get_cached_decimated_vf(
        iso_vtk, f"disp_ref_{ref_id}_{d}_p{int(DISPLAY_REF_REMESH_PCT*100)}.vtk", DISPLAY_REF_REMESH_PCT
    )
    c0, c1 = dom_slices[d]
    mean_ctrl = z_mean[c0:c1].reshape(-1, 3)

    # Single multi-output RBF solve for Mean + all K_basis (+1 SD) perturbations
    Y_cols = [mean_ctrl - ref_ctrl]
    for k in range(K_basis):
        mode_d = (stds[k] * Vt[k, c0:c1]).reshape(-1, 3)
        Y_cols.append((mean_ctrl + mode_d) - ref_ctrl)
    Y_all = np.hstack(Y_cols)

    rbf_lin = RBFInterpolator(ref_ctrl, Y_all, kernel="thin_plate_spline", smoothing=float(sm))
    disp_all = rbf_lin(dv_ref)

    v_mean_d = dv_ref + disp_all[:, 0:3]
    _, _, vn_mean_d, _ = mesh_normals_and_volume(v_mean_d, df_ref)
    deltas_d = np.stack([disp_all[:, 3 * (k + 1):3 * (k + 2)] - disp_all[:, 0:3] for k in range(K_basis)], axis=0)

    disp_data[d] = {"v_mean": v_mean_d, "n_mean": vn_mean_d, "faces": df_ref, "deltas": deltas_d}
    tot_disp_v += len(v_mean_d)
    print(f"  [{d.upper():7s}] Display mesh: {len(v_mean_d):5d} verts, {len(df_ref):5d} faces | Precomputed {K_basis} exact TPS modes")

print(f"  -> Total interactive display vertices: {tot_disp_v} (Python RAM released on exit)")

# +
# =========================================================================
# 6. MODULE 4: PUBLICATION STATIC VISUALS (2D SILHOUETTE GALLERY + HEATMAP)
# =========================================================================
plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
fig_gal, axes_gal = plt.subplots(2, 4, figsize=(15.5, 7.6), dpi=300)

for m in range(8):
    ax = axes_gal[m // 4, m % 4]
    v_m0 = np.vstack([disp_data[d]["v_mean"] for d in DOMAIN_ORDER])
    d_mk = np.vstack([disp_data[d]["deltas"][m] for d in DOMAIN_ORDER])
    v_neg = v_m0 - 2.0 * d_mk
    v_pos = v_m0 + 2.0 * d_mk

    e_x = float(np.sum(d_mk[:, 0] ** 2))
    e_y = float(np.sum(d_mk[:, 1] ** 2))
    if e_x > 1.15 * e_y:
        ix, iy, view_lbl, xl, yl = 0, 2, "Coronal (R→L, Inf→Sup)", "Lateral X [mm]", "Vertical Z [mm]"
    else:
        ix, iy, view_lbl, xl, yl = 1, 2, "Sagittal (Ant→Post, Inf→Sup)", "Ant→Post Y [mm]", "Vertical Z [mm]"

    step = 2
    ax.scatter(v_neg[::step, ix], v_neg[::step, iy], s=1.0, alpha=0.16, color="#1565C0", rasterized=True)
    ax.scatter(v_pos[::step, ix], v_pos[::step, iy], s=1.0, alpha=0.16, color="#C62828", rasterized=True)
    ax.scatter(v_m0[::step * 2, ix], v_m0[::step * 2, iy], s=0.5, alpha=0.22, color="#111111", rasterized=True)

    ax.set_title(f"PC{m+1} ({var_pct[m]:.1f}%) | {view_lbl.split(' ')[0]}\n{mode_short_labels[m]}", fontsize=8.8, fontweight="bold")
    ax.set_xlabel(xl, fontsize=8); ax.set_ylabel(yl, fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)

leg_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#1565C0", markersize=7, label="-2 SD Morph"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=6, label="Standard Model (0 SD)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#C62828", markersize=7, label="+2 SD Morph"),
]
fig_gal.legend(handles=leg_handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
fig_gal.suptitle("Visual Guide to Dominant PCA Modes (PC1–PC8, 71.3% Total Variance)", fontsize=12, fontweight="bold", y=1.03)
fig_gal.tight_layout()
gal_path = os.path.join(OUT_DIR, "fig_mode_interpretation_gallery.png")
fig_gal.savefig(gal_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"  -> Saved 2D Visual Mode Silhouette Gallery: {gal_path}")

fig_h, ax_h = plt.subplots(figsize=(10.5, 7.2), dpi=300)
im = ax_h.imshow(r_mat, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
ax_h.set_xticks(range(N_INTERPRET_MODES))
ax_h.set_xticklabels([f"PC{m+1}\n({var_pct[m]:.1f}%)" for m in range(N_INTERPRET_MODES)])
ax_h.set_yticks(range(len(feat_cols)))
ax_h.set_yticklabels(feat_cols)
for i in range(len(feat_cols)):
    for j in range(N_INTERPRET_MODES):
        rv_ij = r_mat[i, j]
        if abs(rv_ij) >= 0.30 and p_mat[i, j] < 0.01:
            star = "**" if p_mat[i, j] < 0.001 else "*"
            ax_h.text(j, i, f"{rv_ij:+.2f}{star}", ha="center", va="center",
                      color="white" if abs(rv_ij) > 0.50 else "black", fontsize=8, fontweight="bold")
cbar = fig_h.colorbar(im, ax=ax_h, fraction=0.03, pad=0.02)
cbar.set_label("Pearson Correlation ($r$) with PC Score")
ax_h.set_title("Anatomical Interpretation of Joint 3-Domain PCA Modes (* p<0.01, ** p<0.001)")
fig_h.tight_layout()
corr_fig_p = os.path.join(OUT_DIR, "fig_pca_morphometric_heatmap.png")
fig_h.savefig(corr_fig_p, dpi=300, bbox_inches="tight")
plt.show()
print(f"  -> Saved Morphometric Correlation Heatmap: {corr_fig_p}")

# +
# =========================================================================
# 7. MODULE 5: LINEAR FEATURE-TO-PCA INVERSE MAPPER & GAP SYNTHESIS
# =========================================================================
F_raw = df_morph[feat_cols].values.astype(np.float64)
F_mu  = np.nanmean(F_raw, axis=0)
F_sd  = np.maximum(np.nanstd(F_raw, axis=0, ddof=1), 1e-8)
F_imp = np.where(np.isnan(F_raw), F_mu[None, :], F_raw)
A_feat_per_z = ((F_imp - F_mu[None, :]).T @ scores_z[:, :K_basis]) / float(N - 1)   # (P, K_basis)
A_norm = A_feat_per_z / F_sd[:, None]                                               # = r_{i,k} for k=1..K_basis
feat_r2_k = np.clip(np.sum(A_norm ** 2, axis=1), 0.0, 1.0)

# Detect genuine anatomical gaps (respecting PC2 <= +1.40 SD pharynx cutoff ceiling)
g1, g2, g3 = np.meshgrid(np.linspace(-2.2, 2.2, 13), np.linspace(-2.2, 1.4, 11), np.linspace(-2.2, 2.2, 13), indexing="ij")
cand_grid = np.column_stack([g1.ravel(), g2.ravel(), g3.ravel()])
cand_grid = cand_grid[np.linalg.norm(cand_grid, axis=1) <= 2.6]
d_gap, nn_gap = cKDTree(scores_z[:, :3]).query(cand_grid, k=1)

selected_gaps = []
for gi in np.argsort(d_gap)[::-1]:
    pt = cand_grid[gi]
    if all(np.linalg.norm(pt - sg[0]) >= 1.45 for sg in selected_gaps):
        selected_gaps.append((pt, float(d_gap[gi]), valid_subjs[int(nn_gap[gi])]))
    if len(selected_gaps) >= 5:
        break

print("\n=== AUTO-DETECTED ANATOMICAL GAPS (PC2 <= +1.4 SD CUTOFF CEILING) ===")
for idx_g, (pt, dist_z, nn_s) in enumerate(selected_gaps, start=1):
    print(f"  Gap #{idx_g}: PC1={pt[0]:+.2f} SD, PC2={pt[1]:+.2f} SD, PC3={pt[2]:+.2f} SD | Nearest: {nn_s} ({dist_z:.2f} SD)")


def solve_z_from_feature_targets(feature_deltas_dict, ridge=0.05):
    rows_A, targets_norm = [], []
    for fk, delta_val in feature_deltas_dict.items():
        fi = feat_cols.index(fk)
        rows_A.append(A_norm[fi])
        targets_norm.append(float(delta_val) / F_sd[fi])
    A_s = np.vstack(rows_A)
    y_s = np.array(targets_norm, dtype=np.float64)
    b_z = A_s.T @ np.linalg.solve(A_s @ A_s.T + ridge * np.eye(len(y_s)), y_s)
    return {f"PC{k+1}": float(b_z[k]) for k in range(len(b_z))}


def synthesize_custom_airway(name_tag, pc_weights_sd=None, feature_deltas=None, export_stl=True):
    if feature_deltas is not None:
        pc_weights_sd = solve_z_from_feature_targets(feature_deltas)
    b_vec = np.zeros(rank, dtype=np.float64)
    for k_name, w_sd in (pc_weights_sd or {}).items():
        m_idx = int(k_name.upper().replace("PC", "").replace("MODE_", "")) - 1
        if 0 <= m_idx < rank:
            b_vec[m_idx] = float(w_sd)
    z_syn = z_mean + (b_vec * stds) @ Vt
    syn_vf = warp_shape_vector_to_meshes(z_syn)
    d_rms_all = np.sqrt(np.sum((Z_mat - z_syn[None, :]) ** 2, axis=1) / float(M_pts))
    nn_i = int(np.argmin(d_rms_all))
    morph_syn = extract_airway_morphometrics(syn_vf)
    audit_syn = audit_interdomain_validity(syn_vf)
    out_vtk = os.path.join(SYN_DIR, f"{name_tag}_3domain.vtk")
    out_stl = os.path.join(SYN_DIR, f"{name_tag}_3domain.stl") if export_stl else None
    write_vtk_and_stl(syn_vf, out_vtk, out_stl)
    return {
        "Model": name_tag, "Mahalanobis_SD": round(float(np.sqrt(np.sum(b_vec ** 2))), 2),
        "Nearest_Real": f"{valid_subjs[nn_i]} ({d_rms_all[nn_i]:.2f}mm)",
        "Total_Vol_cm3": morph_syn["Total_Vol_cm3"], "LR_Vol_Asym": morph_syn["LR_Vol_Asym"],
        "Phx_AP_mm": morph_syn["Pharynx_Mid_AP_mm"], "Septal_Clear_mm": audit_syn["Min_Septal_Clear_mm"],
        "Genus_RLP": audit_syn["Genus_RLP"], "Folds150_RLP": audit_syn["Folds150_RLP"],
        "CFD_Status": audit_syn["CFD_Status"],
    }


SYNTHETIC_RECIPES = [
    ("Gap01_AutoAnatVoid", {"PC1": selected_gaps[0][0][0], "PC2": selected_gaps[0][0][1], "PC3": selected_gaps[0][0][2]}, None),
    ("FeatTarget_LargeCav_NarrowPhx", None, {"Cavity_Vol_Total_cm3": +6.0, "Pharynx_Mid_AP_mm": -4.0}),
    ("FeatTarget_HighLRAsym", None, {"LR_Vol_Asym": +0.20, "Cavity_Vol_Total_cm3": 0.0}),
]
df_syn = pd.DataFrame([synthesize_custom_airway(t, w, f) for t, w, f in SYNTHETIC_RECIPES])
df_syn.to_csv(os.path.join(SYN_DIR, "synthetic_models_audit.csv"), index=False)
print("\n=== SYNTHETIC CFD MODEL AUDIT (FULL 0.60 MESHES) ===")
print(df_syn.to_string(index=False))

# +
# # +
# =========================================================================
# 8. MODULE 6: STANDALONE ZERO-KERNEL-RAM 3D EXPLORER (K=30, ALL 73 TARGETS)
# =========================================================================
print(f"\n--- COMPILING STANDALONE 3D EXPLORER (K={K_basis} MODES, BROWSER ENGINE) ---")

mesh_payload = {}
for d in DOMAIN_ORDER:
    faces_d = disp_data[d]["faces"]
    use_u16 = (len(disp_data[d]["v_mean"]) < 65535)
    mesh_payload[d] = {
        "nv": int(len(disp_data[d]["v_mean"])),
        "v0": b64_f32(disp_data[d]["v_mean"]),
        "n0": b64_f32(disp_data[d]["n_mean"]),
        "f":  b64_u16(faces_d) if use_u16 else b64_u32(faces_d),
        "f16": use_u16,
        "dk": [b64_q16(disp_data[d]["deltas"][k]) for k in range(K_basis)],
    }

mesh_target_list = sorted(valid_subjs) if EMBED_ALL_73_TARGET_MESHES else sorted(set(CURATED_TARGET_MESHES) & set(valid_subjs))
target_meshes_payload = {}
print(f"  -> Loading {len(mesh_target_list)} target 3D meshes (FORCE_REFRESH={FORCE_REFRESH_DISPLAY_CACHE})...")

for idx_t, s in enumerate(mesh_target_list, start=1):
    dom_m = {}
    for d in DOMAIN_ORDER:
        tv, tf = get_cached_decimated_vf(
            os.path.join(OPT_DIR, f"{s}_{d}_target.vtk"),
            f"disp_tar_{s}_{d}_p{int(DISPLAY_TARGET_REMESH_PCT*100)}.vtk",
            DISPLAY_TARGET_REMESH_PCT
        )
        c_off = np.mean(tv, axis=0)
        use_u16 = (len(tv) < 65535)
        dom_m[d] = {
            "nv": int(len(tv)),
            "c":  [round(float(x), 3) for x in c_off],
            "v":  b64_q16(tv - c_off),
            "f":  b64_u16(tf) if use_u16 else b64_u32(tf),
            "f16": use_u16,
        }
    target_meshes_payload[s] = dom_m
    if idx_t % 15 == 0 or idx_t == len(mesh_target_list):
        gc.collect()
        print(f"     [{idx_t:2d}/{len(mesh_target_list)}] Encoded through {s}")

subj_payload = []
for i, s in enumerate(valid_subjs):
    rms_by_k = []
    for k in range(K_basis + 1):
        z_rec = z_mean if k == 0 else (z_mean + scores_mm[i, :k] @ Vt[:k])
        rms_by_k.append(round(float(np.sqrt(np.sum((Z_mat[i] - z_rec) ** 2) / float(M_pts))), 3))

    rec_s = {
        "id": s,
        "has_mesh": (s in target_meshes_payload),
        "z": [round(float(x), 4) for x in scores_z[i, :K_basis]],
        "dm": round(float(np.sqrt(np.sum(scores_z[i, :10] ** 2))), 2),
        "rms_k": rms_by_k,
        "feat": [round(float(F_imp[i, fi]), 4) for fi in range(len(feat_cols))],
    }
    if not rec_s["has_mesh"]:
        pts_all = Z_mat[i].reshape(-1, 3)[::2]
        p_c = np.mean(pts_all, axis=0)
        rec_s["pc"] = {"c": [round(float(x), 3) for x in p_c], "p": b64_q16(pts_all - p_c)}
    subj_payload.append(rec_s)

all_v0 = np.vstack([disp_data[d]["v_mean"] for d in DOMAIN_ORDER])
v_min = np.floor((np.min(all_v0, axis=0) - 15.0) / 10.0) * 10.0
v_max = np.ceil((np.max(all_v0, axis=0) + 15.0) / 10.0) * 10.0
spans = v_max - v_min
max_span = float(np.max(spans))

explorer_payload = {
    "N": N, "M": M_pts, "K": K_basis,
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
    "modes": [
        {"k": m + 1, "var": round(float(var_pct[m]), 2), "cum": round(float(cum_pct[m]), 2),
         "label": mode_short_labels[m]}
        for m in range(K_basis)
    ],
    "features": [
        {"name": fc, "std_val": round(float(std_morph[fc]), 4), "cohort_mu": round(float(F_mu[fi]), 4),
         "sd": round(float(F_sd[fi]), 4), "r2": round(float(feat_r2_k[fi]), 3),
         "a_per_z": [round(float(x), 5) for x in A_feat_per_z[fi]],
         "a_norm":  [round(float(x), 5) for x in A_norm[fi]]}
        for fi, fc in enumerate(feat_cols)
    ],
    "meshes": mesh_payload,
    "subjects": subj_payload,
    "target_meshes": target_meshes_payload,
}

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Interactive 3D Nasal Airway SSM Explorer (30 Modes)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: #f4f6f9; color: #1e293b; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 395px; min-width: 350px; background: #ffffff; border-right: 1px solid #cbd5e1; display: flex; flex-direction: column; height: 100vh; }
  #header { padding: 12px 14px; background: #0f172a; color: #f8fafc; }
  #header h1 { margin: 0; font-size: 15px; font-weight: 700; }
  #header p { margin: 3px 0 0; font-size: 11.5px; color: #94a3b8; }
  .tabs { display: flex; border-bottom: 1px solid #cbd5e1; background: #f8fafc; }
  .tab-btn { flex: 1; padding: 9px 6px; border: none; background: transparent; cursor: pointer; font-size: 12px; font-weight: 600; color: #475569; border-bottom: 3px solid transparent; }
  .tab-btn.active { color: #1d4ed8; border-bottom-color: #1d4ed8; background: #ffffff; }
  .panel { flex: 1; overflow-y: auto; padding: 12px 14px; display: none; }
  .panel.active { display: block; }
  .control-bar { padding: 9px 14px; border-top: 1px solid #e2e8f0; background: #f8fafc; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .btn { padding: 5px 10px; font-size: 11.5px; font-weight: 600; border: 1px solid #cbd5e1; border-radius: 5px; background: #ffffff; cursor: pointer; color: #1e293b; }
  .btn:hover { background: #e2e8f0; }
  .btn-primary { background: #1d4ed8; color: #ffffff; border-color: #1d4ed8; }
  .btn-primary:hover { background: #1e40af; }
  .slider-row { margin-bottom: 9px; padding-bottom: 7px; border-bottom: 1px solid #f1f5f9; }
  .slider-top { display: flex; justify-content: space-between; align-items: center; font-size: 11.5px; margin-bottom: 2px; }
  .slider-name { font-weight: 600; color: #0f172a; }
  .slider-sub { font-size: 10.5px; color: #64748b; }
  .slider-val { font-family: monospace; font-size: 11.5px; font-weight: 700; color: #1d4ed8; }
  input[type=range] { width: 100%; accent-color: #1d4ed8; cursor: pointer; }
  .feat-active { background: #eff6ff; padding: 5px 6px; border-radius: 5px; border: 1px solid #bfdbfe; }
  .audit-nav { display: flex; gap: 6px; align-items: center; margin-top: 6px; }
  .audit-nav .btn { flex: 1; }
  #audit-pos { font-family: monospace; font-size: 11.5px; font-weight: 700; color: #475569; min-width: 62px; text-align: center; }
  #main { flex: 1; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  #topbar { padding: 8px 14px; background: #ffffff; border-bottom: 1px solid #cbd5e1; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; }
  #topbar select { padding: 4px 8px; border-radius: 4px; border: 1px solid #cbd5e1; font-size: 12px; }
  .badge { padding: 3px 8px; border-radius: 12px; font-size: 11px; font-weight: 700; }
  .b-ok { background: #dcfce7; color: #166534; }
  .b-warn { background: #fef9c3; color: #854d0e; }
  .b-ood { background: #fee2e2; color: #991b1b; }
  #viewports { flex: 1; display: flex; min-height: 0; }
  .vp-wrap { flex: 1; position: relative; min-width: 0; height: 100%; }
  #vp-target-wrap { display: none; }
  .vp-title { position: absolute; top: 6px; left: 12px; z-index: 10; background: rgba(255,255,255,0.88); padding: 3px 8px; border-radius: 4px; font-size: 12px; font-weight: 700; border: 1px solid #e2e8f0; pointer-events: none; }
  #metrics-bar { max-height: 155px; overflow-y: auto; background: #ffffff; border-top: 1px solid #cbd5e1; padding: 8px 14px; font-size: 11.5px; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; }
  th, td { text-align: left; padding: 3px 6px; border-bottom: 1px solid #f1f5f9; font-family: monospace; }
  th { font-family: inherit; color: #475569; font-weight: 700; background: #f8fafc; position: sticky; top: 0; }
  .pos { color: #b91c1c; font-weight: 700; }
  .neg { color: #1d4ed8; font-weight: 700; }
  #toast { position: fixed; bottom: 16px; right: 16px; background: #0f172a; color: #fff; padding: 8px 14px; border-radius: 6px; font-size: 12px; display: none; z-index: 99; }
</style>
</head>
<body>

<div id="sidebar">
  <div id="header">
    <h1>3-Domain Nasal Airway SSM Explorer</h1>
    <p id="hdr-meta">Loading exact TPS basis...</p>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('pca')">1. PCA Modes</button>
    <button class="tab-btn" onclick="switchTab('target')">2. Target Audit</button>
    <button class="tab-btn" onclick="switchTab('feat')">3. 20 Features</button>
  </div>

  <!-- TAB 1: PCA SLIDERS -->
  <div id="panel-pca" class="panel active">
    <div style="font-size:11.5px; color:#475569; margin-bottom:10px;">
      Drag any combination of orthogonal PCA modes (in SD) to morph the Standard Model via exact regularized TPS superposition.
    </div>
    <div id="pca-sliders"></div>
  </div>

  <!-- TAB 2: TARGET AUDIT & SNAP -->
  <div id="panel-target" class="panel">
    <div style="font-size:11.5px; color:#475569; margin-bottom:8px;">
      Audit any of the 73 NasalSeg subjects side-by-side against its PCA-morphed Standard Model reconstruction.
    </div>
    <div class="slider-row">
      <label class="slider-name" for="target-sort">Sort Audit Queue By:</label>
      <select id="target-sort" style="width:100%; margin-top:4px; padding:5px; font-size:12px;" onchange="rebuildTargetDropdown(true)">
        <option value="id">Subject ID (P001 → P128)</option>
        <option value="dm_desc">Most Atypical First (Mahalanobis D_M ↓)</option>
        <option value="rms_desc" id="opt-rms-desc">Highest Recon Error First (RMS@30 ↓)</option>
        <option value="pc1_asc">PC1 Score (Low → High)</option>
        <option value="pc2_asc">PC2 Score (Low → High)</option>
        <option value="pc3_asc">PC3 Score (Low → High)</option>
      </select>
    </div>
    <div class="slider-row">
      <label class="slider-name" for="target-select">Target Subject:</label>
      <select id="target-select" style="width:100%; margin-top:4px; padding:6px; font-size:12px;" onchange="snapToTarget()"></select>
      <div class="audit-nav">
        <button class="btn" onclick="stepTarget(-1)">◀ Prev</button>
        <span id="audit-pos">1 / 73</span>
        <button class="btn" onclick="stepTarget(1)">Next ▶</button>
      </div>
    </div>
    <div class="slider-row">
      <div class="slider-top">
        <span class="slider-name">Active Reconstruction Modes (K)</span>
        <span class="slider-val" id="k-recon-val">30 modes</span>
      </div>
      <input type="range" id="k-recon-slider" min="0" max="30" step="1" value="30" oninput="snapToTarget()" />
      <div class="slider-sub" id="k-recon-sub">Slide from K=0 (Standard Model) to K=30 to watch the Standard Model converge onto the target.</div>
    </div>
    <div id="target-summary" style="font-size:11.5px; line-height:1.5; background:#f8fafc; padding:8px; border-radius:6px; border:1px solid #e2e8f0;"></div>
  </div>

  <!-- TAB 3: 20 ANATOMICAL FEATURES -->
  <div id="panel-feat" class="panel">
    <div id="feat-intro" style="font-size:11.5px; color:#475569; margin-bottom:8px;">
      Drag any feature to morph the Standard Model via ridge-regularized inverse PCA (top 30 modes). Active moving walls glow <b>Red (expanding)</b> / <b>Blue (contracting)</b>. Check <b>Lock</b> to hold a feature fixed while changing others.
    </div>
    <div style="margin-bottom:8px; display:flex; gap:6px;">
      <button class="btn" onclick="resetFeatures()">Clear All Features</button>
    </div>
    <div id="feat-sliders"></div>
  </div>

  <div class="control-bar">
    <button class="btn" onclick="resetToStandard()">Reset to Standard (0 SD)</button>
    <button class="btn btn-primary" onclick="copyRecipe()">Copy CFD Export Recipe</button>
  </div>
</div>

<div id="main">
  <div id="topbar">
    <label><b>Color Mode:</b>
      <select id="color-mode" onchange="renderMorphPlot()">
        <option value="domain">Domain Colors (R/L/Pharynx)</option>
        <option value="signed">Morphing Indicator: Signed Shift [mm] (Red+/Blue-)</option>
        <option value="mag">Morphing Indicator: Total Shift Magnitude [mm]</option>
      </select>
    </label>
    <label><input type="checkbox" id="chk-ghost" onchange="renderMorphPlot()" /> Ghost Standard Model</label>
    <label><input type="checkbox" id="chk-right" checked onchange="onDomainFilterChange()" /> Right</label>
    <label><input type="checkbox" id="chk-left" checked onchange="onDomainFilterChange()" /> Left</label>
    <label><input type="checkbox" id="chk-pharynx" checked onchange="onDomainFilterChange()" /> Pharynx</label>
    <button class="btn" id="btn-swap-lr" style="display:none;" onclick="toggleSwapViews()" title="Flip Left/Right viewport positions">⇄ Swap L/R (Actual | Morphed)</button>
    <span id="status-badge" class="badge b-ok">Standard Model (D_M = 0.00 SD)</span>
    <span id="nearest-badge" style="color:#475569; font-size:11.5px;"></span>
  </div>

  <div id="viewports">
    <div class="vp-wrap" id="vp-morph-wrap">
      <div class="vp-title" id="morph-title">Morphed Standard Model</div>
      <div id="plot-morph" style="width:100%; height:100%;"></div>
    </div>
    <div class="vp-wrap" id="vp-target-wrap">
      <div class="vp-title" id="target-title">Actual Target Geometry</div>
      <div id="plot-target" style="width:100%; height:100%;"></div>
    </div>
  </div>

  <div id="metrics-bar">
    <div id="metrics-table-wrap"></div>
  </div>
</div>
<div id="toast"></div>

<script>
const DATA = __PAYLOAD_JSON__;
const DOMS = ["right", "left", "pharynx"];
const DOM_COLORS = { right: "#E6B800", left: "#A31638", pharynx: "#1E64B4" };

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

const MESH = {};
for (const d of DOMS) {
  const md = DATA.meshes[d];
  const { fi, fj, fk } = decodeFaces(md.f, md.f16);
  MESH[d] = {
    nv: md.nv,
    v0: new Float32Array(b64ToBuf(md.v0)),
    n0: new Float32Array(b64ToBuf(md.n0)),
    fi, fj, fk,
    dk: md.dk.map(q => ({ s: q.s, q: new Int16Array(b64ToBuf(q.b)) }))
  };
}

let bWeights = new Float64Array(DATA.K);
let featActive = new Array(DATA.features.length).fill(false);
let featDelta  = new Float64Array(DATA.features.length);
let currentTab = "pca";
let activeTargetIdx = -1;
let sortedOrder = DATA.subjects.map((_, i) => i);
let syncingCam = false;
let morphInitialized = false;
let targetInitialized = false;
let swapViews = false; // false = Actual Target on Left (audience default); true = Morphed on Left

const nMeshesEmbedded = Object.keys(DATA.target_meshes).length;
document.getElementById("hdr-meta").textContent =
  `N=${DATA.N} | M=${DATA.M} pts | K=${DATA.K} Modes (${DATA.modes[DATA.K - 1].cum.toFixed(1)}%) | ${nMeshesEmbedded}/${DATA.N} Targets`;

document.getElementById("opt-rms-desc").textContent = `Highest Recon Error First (RMS@${DATA.K} ↓)`;
const kSlider = document.getElementById("k-recon-slider");
kSlider.max = DATA.K;
kSlider.value = DATA.K;
document.getElementById("k-recon-val").textContent = `${DATA.K} modes`;
document.getElementById("k-recon-sub").textContent =
  `Slide from K=0 (Standard Model) to K=${DATA.K} to watch the Standard Model converge onto the target.`;
document.getElementById("feat-intro").innerHTML =
  `Drag any feature to morph the Standard Model via ridge-regularized inverse PCA (top ${DATA.K} modes). Active moving walls glow <b>Red (expanding)</b> / <b>Blue (contracting)</b>. Check <b>Lock</b> to hold a feature fixed while changing others.`;

const pcaBox = document.getElementById("pca-sliders");
function makePcaRow(k) {
  const m = DATA.modes[k];
  const row = document.createElement("div");
  row.className = "slider-row";
  row.innerHTML = `
    <div class="slider-top">
      <span class="slider-name">PC${m.k} <span class="slider-sub">(${m.var}% | ${m.label})</span></span>
      <span class="slider-val" id="pca-val-${k}">+0.00 SD</span>
    </div>
    <input type="range" id="pca-sl-${k}" min="-3.0" max="3.0" step="0.05" value="0" oninput="onPcaSlider(${k}, this.value)" />
  `;
  return row;
}
for (let k = 0; k < Math.min(10, DATA.K); k++) pcaBox.appendChild(makePcaRow(k));
if (DATA.K > 10) {
  const det = document.createElement("details");
  det.style.marginTop = "8px";
  det.innerHTML = `<summary style="cursor:pointer; font-size:12px; font-weight:700; color:#1d4ed8; margin-bottom:8px;">Minor Modes: PC11 – PC${DATA.K} (Up to ${DATA.modes[DATA.K - 1].cum.toFixed(1)}% Variance)</summary>`;
  for (let k = 10; k < DATA.K; k++) det.appendChild(makePcaRow(k));
  pcaBox.appendChild(det);
}

function rebuildTargetDropdown(preserveCurrent) {
  const tarSel = document.getElementById("target-select");
  const prevIdx = preserveCurrent && tarSel.value !== "" ? parseInt(tarSel.value, 10) : DATA.subjects.findIndex(s => s.id === "P020");
  const sortBy = document.getElementById("target-sort").value;

  sortedOrder = DATA.subjects.map((_, i) => i);
  sortedOrder.sort((ia, ib) => {
    const a = DATA.subjects[ia], b = DATA.subjects[ib];
    if (sortBy === "dm_desc")  return b.dm - a.dm;
    if (sortBy === "rms_desc") return b.rms_k[DATA.K] - a.rms_k[DATA.K];
    if (sortBy === "pc1_asc")  return a.z[0] - b.z[0];
    if (sortBy === "pc2_asc")  return a.z[1] - b.z[1];
    if (sortBy === "pc3_asc")  return a.z[2] - b.z[2];
    return a.id.localeCompare(b.id);
  });

  tarSel.innerHTML = "";
  sortedOrder.forEach((idx, pos) => {
    const s = DATA.subjects[idx];
    const opt = document.createElement("option");
    opt.value = idx;
    const tag = sortBy.startsWith("pc")
      ? `PC${sortBy[2]}=${s.z[parseInt(sortBy[2], 10) - 1].toFixed(2)}SD`
      : `D_M=${s.dm.toFixed(2)}, RMS=${s.rms_k[DATA.K].toFixed(2)}mm`;
    opt.textContent = `${pos + 1}. ${s.has_mesh ? "★ " : ""}${s.id}  (${tag})`;
    tarSel.appendChild(opt);
  });

  tarSel.value = (prevIdx >= 0) ? prevIdx : sortedOrder[0];
  if (currentTab === "target") snapToTarget();
}

function stepTarget(delta) {
  const tarSel = document.getElementById("target-select");
  const curIdx = parseInt(tarSel.value, 10);
  const pos = sortedOrder.indexOf(curIdx);
  const nextPos = (pos + delta + sortedOrder.length) % sortedOrder.length;
  tarSel.value = sortedOrder[nextPos];
  snapToTarget();
}

rebuildTargetDropdown(false);

const featBox = document.getElementById("feat-sliders");
DATA.features.forEach((ft, fi) => {
  const maxD = +(2.5 * ft.sd).toFixed(3);
  const stepD = +(maxD / 50).toFixed(4);
  const row = document.createElement("div");
  row.className = "slider-row";
  row.id = `feat-row-${fi}`;
  row.innerHTML = `
    <div class="slider-top">
      <label style="display:flex; align-items:center; gap:5px; cursor:pointer;">
        <input type="checkbox" id="feat-chk-${fi}" onchange="onFeatToggle(${fi}, this.checked)" title="Activate / Lock this feature constraint" />
        <span class="slider-name">${ft.name}</span>
      </label>
      <span class="slider-val" id="feat-val-${fi}">Δ 0.00</span>
    </div>
    <input type="range" id="feat-sl-${fi}" min="${-maxD}" max="${maxD}" step="${stepD}" value="0" oninput="onFeatSlider(${fi}, this.value)" />
    <div class="slider-sub">Std=${ft.std_val} | Cohort SD=±${ft.sd.toFixed(2)} | PCA R²=${(100*ft.r2).toFixed(0)}%</div>
  `;
  featBox.appendChild(row);
});

function applyViewportOrder() {
  const vpMorph = document.getElementById("vp-morph-wrap");
  const vpTar   = document.getElementById("vp-target-wrap");
  const btn     = document.getElementById("btn-swap-lr");
  if (currentTab !== "target") {
    vpMorph.style.order = "1";
    vpMorph.style.borderLeft = "none";
    vpTar.style.borderLeft = "none";
    btn.style.display = "none";
    return;
  }
  btn.style.display = "inline-block";
  btn.textContent = swapViews ? "⇄ Swap L/R (Morphed | Actual)" : "⇄ Swap L/R (Actual | Morphed)";
  if (!swapViews) {
    // Audience default: Actual Target (Left) | Morphed Standard Model (Right)
    vpTar.style.order = "1";
    vpTar.style.borderLeft = "none";
    vpMorph.style.order = "2";
    vpMorph.style.borderLeft = "2px solid #cbd5e1";
  } else {
    // User preference: Morphed Standard Model (Left) | Actual Target (Right)
    vpMorph.style.order = "1";
    vpMorph.style.borderLeft = "none";
    vpTar.style.order = "2";
    vpTar.style.borderLeft = "2px solid #cbd5e1";
  }
}

function toggleSwapViews() {
  swapViews = !swapViews;
  applyViewportOrder();
  setTimeout(() => {
    Plotly.Plots.resize("plot-morph");
    if (currentTab === "target") Plotly.Plots.resize("plot-target");
  }, 50);
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", ["pca","target","feat"][i] === tab));
  document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
  document.getElementById(`panel-${tab}`).classList.add("active");

  const vpTar = document.getElementById("vp-target-wrap");
  if (tab === "target") {
    vpTar.style.display = "block";
    applyViewportOrder();
    snapToTarget();
  } else {
    vpTar.style.display = "none";
    applyViewportOrder();
    activeTargetIdx = -1;
    if (tab === "feat" && document.getElementById("color-mode").value === "domain") {
      document.getElementById("color-mode").value = "signed";
    }
    renderMorphPlot();
  }
  setTimeout(() => { Plotly.Plots.resize("plot-morph"); if (tab === "target") Plotly.Plots.resize("plot-target"); }, 60);
}

function onDomainFilterChange() {
  renderMorphPlot();
  if (currentTab === "target" && activeTargetIdx >= 0) {
    renderTargetPlot(DATA.subjects[activeTargetIdx]);
  }
}

function syncPcaSliderUI() {
  for (let k = 0; k < DATA.K; k++) {
    const sl = document.getElementById(`pca-sl-${k}`);
    const vl = document.getElementById(`pca-val-${k}`);
    if (!sl || !vl) continue;
    sl.value = Math.max(-3.0, Math.min(3.0, bWeights[k]));
    vl.textContent = `${bWeights[k] >= 0 ? "+" : ""}${bWeights[k].toFixed(2)} SD`;
  }
}

function onPcaSlider(k, val) {
  bWeights[k] = parseFloat(val);
  document.getElementById(`pca-val-${k}`).textContent = `${bWeights[k] >= 0 ? "+" : ""}${bWeights[k].toFixed(2)} SD`;
  renderMorphPlot();
}

function onFeatSlider(fi, val) {
  featDelta[fi] = parseFloat(val);
  featActive[fi] = true;
  document.getElementById(`feat-chk-${fi}`).checked = true;
  document.getElementById(`feat-row-${fi}`).classList.add("feat-active");
  document.getElementById(`feat-val-${fi}`).textContent = `Δ ${featDelta[fi] >= 0 ? "+" : ""}${featDelta[fi].toFixed(2)}`;
  solveInverseFeatures();
}

function onFeatToggle(fi, checked) {
  featActive[fi] = checked;
  document.getElementById(`feat-row-${fi}`).classList.toggle("feat-active", checked);
  if (!checked) {
    featDelta[fi] = 0;
    document.getElementById(`feat-sl-${fi}`).value = 0;
    document.getElementById(`feat-val-${fi}`).textContent = "Δ 0.00";
  }
  solveInverseFeatures();
}

function resetFeatures() {
  for (let fi = 0; fi < DATA.features.length; fi++) {
    featActive[fi] = false;
    featDelta[fi] = 0;
    document.getElementById(`feat-chk-${fi}`).checked = false;
    document.getElementById(`feat-sl-${fi}`).value = 0;
    document.getElementById(`feat-val-${fi}`).textContent = "Δ 0.00";
    document.getElementById(`feat-row-${fi}`).classList.remove("feat-active");
  }
  bWeights.fill(0);
  syncPcaSliderUI();
  renderMorphPlot();
}

function resetToStandard() {
  resetFeatures();
  if (currentTab === "target") {
    document.getElementById("k-recon-slider").value = 0;
    snapToTarget();
  }
}

function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
    [M[i], M[piv]] = [M[piv], M[i]];
    const diag = Math.abs(M[i][i]) > 1e-12 ? M[i][i] : 1e-12;
    for (let c = i; c <= n; c++) M[i][c] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = M[r][i];
      for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c];
    }
  }
  return M.map(r => r[n]);
}

function solveInverseFeatures() {
  const actIdx = [];
  for (let fi = 0; fi < DATA.features.length; fi++) if (featActive[fi]) actIdx.push(fi);
  bWeights.fill(0);
  if (actIdx.length > 0) {
    const m = actIdx.length, K = DATA.K, ridge = 0.05;
    const As = actIdx.map(fi => DATA.features[fi].a_norm);
    const ys = actIdx.map(fi => featDelta[fi] / DATA.features[fi].sd);
    const G = Array.from({ length: m }, (_, i) =>
      Array.from({ length: m }, (_, j) => {
        let s = (i === j) ? ridge : 0.0;
        for (let k = 0; k < K; k++) s += As[i][k] * As[j][k];
        return s;
      })
    );
    const w = solveLinearSystem(G, ys);
    for (let k = 0; k < K; k++) {
      let bk = 0.0;
      for (let i = 0; i < m; i++) bk += As[i][k] * w[i];
      bWeights[k] = bk;
    }
  }
  syncPcaSliderUI();
  renderMorphPlot();
}

function snapToTarget() {
  const idx = parseInt(document.getElementById("target-select").value, 10);
  const kRec = parseInt(document.getElementById("k-recon-slider").value, 10);
  document.getElementById("k-recon-val").textContent = `${kRec} mode${kRec === 1 ? "" : "s"}`;
  const pos = sortedOrder.indexOf(idx);
  document.getElementById("audit-pos").textContent = `${pos + 1} / ${sortedOrder.length}`;
  activeTargetIdx = idx;
  const s = DATA.subjects[idx];
  bWeights.fill(0);
  for (let k = 0; k < kRec; k++) bWeights[k] = s.z[k];
  syncPcaSliderUI();

  const k15 = Math.min(15, DATA.K);
  const topPrimary = s.z.slice(0, Math.min(10, DATA.K))
    .map((z, i) => ({ k: i + 1, z, lbl: DATA.modes[i].label }))
    .sort((a, b) => Math.abs(b.z) - Math.abs(a.z)).slice(0, 4);
  const topMinor = s.z.slice(10, DATA.K)
    .map((z, i) => ({ k: i + 11, z, lbl: DATA.modes[i + 10].label }))
    .filter(m => Math.abs(m.z) >= 1.5)
    .sort((a, b) => Math.abs(b.z) - Math.abs(a.z)).slice(0, 3);

  const minorHtml = topMinor.length
    ? `<br/><b>Active Minor Modes (|Z| ≥ 1.5 SD):</b><br/>` +
      topMinor.map(m => `• PC${m.k}: <b>${m.z >= 0 ? "+" : ""}${m.z.toFixed(2)} SD</b> (${m.lbl})`).join("<br/>")
    : "";

  document.getElementById("target-summary").innerHTML = `
    <b>Target ${s.id}</b> | Mahalanobis (PC1–10): <b>${s.dm.toFixed(2)} SD</b><br/>
    Recon RMS @ K=${kRec}: <b>${s.rms_k[kRec].toFixed(2)} mm</b> (K=${k15}: ${s.rms_k[k15].toFixed(2)}mm | K=0: ${s.rms_k[0].toFixed(2)}mm)<br/>
    <b>Top Primary Deviations (PC1–10):</b><br/>
    ${topPrimary.map(m => `• PC${m.k}: <b>${m.z >= 0 ? "+" : ""}${m.z.toFixed(2)} SD</b> (${m.lbl})`).join("<br/>")}${minorHtml}
  `;
  renderMorphPlot();
  renderTargetPlot(s);
}

function computeDomainMorph(d) {
  const md = MESH[d];
  const nv = md.nv, v0 = md.v0, n0 = md.n0;
  const x = new Float32Array(nv), y = new Float32Array(nv), z = new Float32Array(nv);
  const signed = new Float32Array(nv), mag = new Float32Array(nv);

  for (let i = 0; i < nv; i++) {
    x[i] = v0[3*i]; y[i] = v0[3*i+1]; z[i] = v0[3*i+2];
  }
  for (let k = 0; k < DATA.K; k++) {
    const bk = bWeights[k];
    if (Math.abs(bk) < 1e-6) continue;
    const sc = bk * md.dk[k].s;
    const q = md.dk[k].q;
    for (let i = 0; i < nv; i++) {
      x[i] += sc * q[3*i];
      y[i] += sc * q[3*i+1];
      z[i] += sc * q[3*i+2];
    }
  }
  for (let i = 0; i < nv; i++) {
    const dx = x[i] - v0[3*i], dy = y[i] - v0[3*i+1], dz = z[i] - v0[3*i+2];
    signed[i] = dx * n0[3*i] + dy * n0[3*i+1] + dz * n0[3*i+2];
    mag[i] = Math.sqrt(dx*dx + dy*dy + dz*dz);
  }
  return { x, y, z, signed, mag };
}

function getLayout() {
  return {
    margin: { l: 0, r: 0, t: 0, b: 0 },
    uirevision: "keep-cam",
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

function renderMorphPlot() {
  const colorMode = document.getElementById("color-mode").value;
  const showGhost = document.getElementById("chk-ghost").checked;
  const showDom = {
    right: document.getElementById("chk-right").checked,
    left: document.getElementById("chk-left").checked,
    pharynx: document.getElementById("chk-pharynx").checked
  };

  const traces = [];
  const lighting = { ambient: 0.65, diffuse: 0.45, specular: 0.12, roughness: 0.75 };
  let colorbarAdded = false;

  for (const d of DOMS) {
    if (!showDom[d]) continue;
    const md = MESH[d];
    const m = computeDomainMorph(d);
    const tr = {
      type: "mesh3d", name: d,
      x: m.x, y: m.y, z: m.z, i: md.fi, j: md.fj, k: md.fk,
      flatshading: false, lighting, hoverinfo: "skip"
    };
    if (colorMode === "domain") {
      tr.color = DOM_COLORS[d];
    } else if (colorMode === "signed") {
      tr.intensity = m.signed;
      tr.cmin = -5.0; tr.cmax = 5.0;
      tr.colorscale = [[0.0, "#1d4ed8"], [0.44, "#93c5fd"], [0.5, "#e2e8f0"], [0.56, "#fca5a5"], [1.0, "#b91c1c"]];
      tr.showscale = !colorbarAdded;
      if (!colorbarAdded) { tr.colorbar = { title: "Shift [mm]<br>+Out / -In", len: 0.65, thickness: 14 }; colorbarAdded = true; }
    } else {
      tr.intensity = m.mag;
      tr.cmin = 0.0; tr.cmax = 6.0;
      tr.colorscale = [[0.0, "#e2e8f0"], [0.4, "#f59e0b"], [1.0, "#b91c1c"]];
      tr.showscale = !colorbarAdded;
      if (!colorbarAdded) { tr.colorbar = { title: "|Shift| [mm]", len: 0.65, thickness: 14 }; colorbarAdded = true; }
    }
    traces.push(tr);

    if (showGhost) {
      const nv = md.nv, gx = new Float32Array(nv), gy = new Float32Array(nv), gz = new Float32Array(nv);
      for (let i = 0; i < nv; i++) { gx[i] = md.v0[3*i]; gy[i] = md.v0[3*i+1]; gz[i] = md.v0[3*i+2]; }
      traces.push({
        type: "mesh3d", name: `${d}_ghost`,
        x: gx, y: gy, z: gz, i: md.fi, j: md.fj, k: md.fk,
        color: "#64748b", opacity: 0.16, flatshading: true, hoverinfo: "skip", showlegend: false
      });
    }
  }

  const div = document.getElementById("plot-morph");
  Plotly.react(div, traces, getLayout(), { displayModeBar: true, responsive: true });
  if (!morphInitialized) {
    morphInitialized = true;
    div.on("plotly_relayout", ev => syncCamera("plot-morph", "plot-target", ev));
  }
  updateStatusAndMetrics();
}

function renderTargetPlot(subj) {
  const showDom = {
    right: document.getElementById("chk-right").checked,
    left: document.getElementById("chk-left").checked,
    pharynx: document.getElementById("chk-pharynx").checked
  };
  const traces = [];
  const lighting = { ambient: 0.65, diffuse: 0.45, specular: 0.12, roughness: 0.75 };

  if (subj.has_mesh) {
    document.getElementById("target-title").textContent = `Actual Target Geometry: ${subj.id} (Full 3D Mesh)`;
    const tm = DATA.target_meshes[subj.id];
    for (const d of DOMS) {
      if (!showDom[d]) continue;
      const md = tm[d];
      const q = new Int16Array(b64ToBuf(md.v.b)), sc = md.v.s, c = md.c;
      const { fi, fj, fk } = decodeFaces(md.f, md.f16);
      const nv = md.nv, x = new Float32Array(nv), y = new Float32Array(nv), z = new Float32Array(nv);
      for (let i = 0; i < nv; i++) {
        x[i] = c[0] + sc * q[3*i]; y[i] = c[1] + sc * q[3*i+1]; z[i] = c[2] + sc * q[3*i+2];
      }
      traces.push({
        type: "mesh3d", name: `${subj.id}_${d}`,
        x, y, z, i: fi, j: fj, k: fk,
        color: DOM_COLORS[d], flatshading: false, lighting, hoverinfo: "skip"
      });
    }
  } else {
    document.getElementById("target-title").textContent = `Actual Target Geometry: ${subj.id} (3D Landmark Cloud)`;
    const q = new Int16Array(b64ToBuf(subj.pc.p.b)), sc = subj.pc.p.s, c = subj.pc.c;
    const np = q.length / 3, x = new Float32Array(np), y = new Float32Array(np), z = new Float32Array(np);
    for (let i = 0; i < np; i++) {
      x[i] = c[0] + sc * q[3*i]; y[i] = c[1] + sc * q[3*i+1]; z[i] = c[2] + sc * q[3*i+2];
    }
    traces.push({
      type: "scatter3d", mode: "markers", x, y, z,
      marker: { size: 2.3, color: "#0f172a", opacity: 0.75 }, hoverinfo: "skip"
    });
  }

  const div = document.getElementById("plot-target");
  Plotly.react(div, traces, getLayout(), { displayModeBar: true, responsive: true });
  if (!targetInitialized) {
    targetInitialized = true;
    div.on("plotly_relayout", ev => syncCamera("plot-target", "plot-morph", ev));
  }
}

function syncCamera(srcId, dstId, ev) {
  if (syncingCam || currentTab !== "target" || !ev || !ev["scene.camera"]) return;
  syncingCam = true;
  Plotly.relayout(dstId, { "scene.camera": ev["scene.camera"] }).finally(() => { syncingCam = false; });
}

function updateStatusAndMetrics() {
  let dm2 = 0.0;
  const kDm = Math.min(10, DATA.K);
  for (let k = 0; k < kDm; k++) dm2 += bWeights[k] * bWeights[k];
  const dm = Math.sqrt(dm2);

  let bestS = null, bestD = 1e9;
  for (const s of DATA.subjects) {
    let d2 = 0.0;
    for (let k = 0; k < DATA.K; k++) { const df = bWeights[k] - s.z[k]; d2 += df * df; }
    const dd = Math.sqrt(d2);
    if (dd < bestD) { bestD = dd; bestS = s.id; }
  }

  const badge = document.getElementById("status-badge");
  if (dm < 0.02) {
    badge.className = "badge b-ok"; badge.textContent = "Standard Model (D_M = 0.00 SD)";
  } else if (dm <= 4.0) {
    badge.className = "badge b-ok"; badge.textContent = `In-Distribution (PC1–10 D_M = ${dm.toFixed(2)} SD)`;
  } else if (dm <= 4.8) {
    badge.className = "badge b-warn"; badge.textContent = `Edge / Gap Region (PC1–10 D_M = ${dm.toFixed(2)} SD)`;
  } else {
    badge.className = "badge b-ood"; badge.textContent = `Out-of-Distribution Extreme (PC1–10 D_M = ${dm.toFixed(2)} SD)`;
  }
  document.getElementById("nearest-badge").textContent = `Nearest NasalSeg: ${bestS} (Dist=${bestD.toFixed(2)} SD in PC1–${DATA.K})`;

  const tarS = (activeTargetIdx >= 0) ? DATA.subjects[activeTargetIdx] : null;
  document.getElementById("morph-title").textContent = tarS
    ? `Morphed Standard Model → ${tarS.id} (${document.getElementById("k-recon-slider").value} Modes)`
    : `Morphed Standard Model (PC1–10 D_M = ${dm.toFixed(2)} SD)`;

  const keyFeats = [
    "Total_Vol_cm3", "Cavity_Vol_Total_cm3", "LR_Vol_Asym", "Cavity_AP_Len_mm",
    "Cavity_Height_mm", "Cavity_Total_Width_mm", "Septal_Midline_X_mm",
    "Pharynx_Height_mm", "Pharynx_Mid_AP_mm", "Pharynx_Mid_Width_mm", "Choana_Bend_deg"
  ];
  let html = `<table><thead><tr><th>Feature</th><th>Standard Model</th><th>Morphed (Linear Est.)</th><th>Delta</th>${tarS ? `<th>Actual ${tarS.id}</th>` : ""}</tr></thead><tbody>`;
  for (const fn of keyFeats) {
    const fi = DATA.features.findIndex(f => f.name === fn);
    if (fi < 0) continue;
    const ft = DATA.features[fi];
    let delta = 0.0;
    for (let k = 0; k < DATA.K; k++) delta += ft.a_per_z[k] * bWeights[k];
    const pred = ft.std_val + delta;
    const cls = Math.abs(delta) < 0.01 ? "" : (delta > 0 ? "pos" : "neg");
    html += `<tr><td>${fn}</td><td>${ft.std_val.toFixed(2)}</td><td><b>${pred.toFixed(2)}</b></td><td class="${cls}">${delta >= 0 ? "+" : ""}${delta.toFixed(2)}</td>${tarS ? `<td>${tarS.feat[fi].toFixed(2)}</td>` : ""}</tr>`;
  }
  html += "</tbody></table>";
  document.getElementById("metrics-table-wrap").innerHTML = html;
}

function copyRecipe() {
  const parts = [];
  for (let k = 0; k < DATA.K; k++) {
    if (Math.abs(bWeights[k]) >= 0.02) parts.push(`"PC${k+1}": ${bWeights[k] >= 0 ? "+" : ""}${bWeights[k].toFixed(2)}`);
  }
  const snippet = `("Custom_Browser_Design", {${parts.join(", ")}}, None)`;
  navigator.clipboard.writeText(snippet).catch(() => {});
  const t = document.getElementById("toast");
  t.textContent = `Copied CFD export recipe: ${snippet}`;
  t.style.display = "block";
  setTimeout(() => { t.style.display = "none"; }, 3500);
}

applyViewportOrder();
renderMorphPlot();
</script>
</body>
</html>
"""

html_out = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(explorer_payload))
explorer_path = os.path.join(OUT_DIR, "interactive_ssm_explorer.html")
with open(explorer_path, "w", encoding="utf-8") as fp:
    fp.write(html_out)

size_mb = os.path.getsize(explorer_path) / (1024.0 * 1024.0)
print(f"  [SUCCESS] 30-Mode Interactive 3D SSM Explorer built ({size_mb:.2f} MB, {len(target_meshes_payload)}/{N} targets embedded):")
print(f"    -> {explorer_path}")
