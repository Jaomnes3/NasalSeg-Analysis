# %%
# +
# =========================================================================
# 04_SEMINAR_EXPLAINER_VISUALS.PY (100% READ-ONLY — DOES NOT MODIFY 00~03)
# Generates 5 modular, interactive 3D explainer HTMLs with Slide-Capture
# mode and on-demand KaTeX discrete tensor math drawers.
# =========================================================================
import os
import glob
import json
import gzip
import base64
import time
import numpy as np
import pandas as pd
import SimpleITK as sitk
import shapeworks as sw
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
from scipy.stats import pearsonr
from skimage import measure

# --- PATHS (READ-ONLY FROM FROZEN master_pipeline_v1) ---
WORKING_DIR = os.getcwd()
RUN_DIR     = os.path.join(WORKING_DIR, "master_pipeline_v1")
RAW_DIR     = os.path.join(RUN_DIR, "processed_domains")
OPT_DIR     = os.path.join(RUN_DIR, "optimization_ready")
P_RAW_DIR   = os.path.join(OPT_DIR, "phase2_unified_full_cohort_particles")
P_FLT_DIR   = os.path.join(OPT_DIR, "phase2_filtered_2530_particles")
FINAL_DIR   = os.path.join(OPT_DIR, "completed_standard_model_final")
PAPER_DIR   = os.path.join(OPT_DIR, "paper_ssm_analysis")
SIM_DIR     = os.path.join(OPT_DIR, "dual_factor_simulator")
OUT_DIR     = os.path.join(OPT_DIR, "seminar_explainer_htmls")
os.makedirs(OUT_DIR, exist_ok=True)

# --- MODULAR BUILD SWITCHES (Flip individual stages True/False while iterating) ---
BUILD_STAGE_1 = True   # Topological Repair, Medial Peel & Saved Occlusion Tensor
BUILD_STAGE_2 = True   # Dual-Entropy Particle Forces & Stability Pruning
BUILD_STAGE_3 = True   # Genus-0 Scaffold Screening & Regularized 3D TPS Warp
BUILD_STAGE_4 = True   # 30-Mode PCA Sensitivity Heatmap & 20-Feature Bridge
BUILD_STAGE_5 = True   # Unsupervised NMF-4 Zones & Live Bilateral Coronal SDF

# --- SPOTLIGHT CONFIGURATION (Easy to tune between iterations) ---
STAGE1_SUBJECTS = ["P099", "P035", "P038", "P020"]
PREFERRED_REFS  = {"right": "P112", "left": "P057", "pharynx": "P030"}
TPS_SMOOTHING   = {"right": 25.0, "left": 25.0, "pharynx": 15.0}
DOMAIN_ORDER    = ["right", "left", "pharynx"]
CAV_DOMS        = ["right", "left"]

print(f"04 SEMINAR EXPLAINER BUILDER -> Output: {OUT_DIR}")


# +
# =========================================================================
# SHARED GEOMETRY, COMPRESSION & UNIFIED HTML SHELL HELPERS
# =========================================================================
def gz_b64(arr, dtype):
    raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")


def pack_mesh_vf(v, f):
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return None
    c = np.mean(v, axis=0)
    dv = v - c
    s = max(float(np.max(np.abs(dv))) / 32700.0, 1e-6)
    q = np.clip(np.round(dv / s), -32767, 32767).astype("<i2")
    u16 = (len(v) < 65535)
    return {
        "nv": int(len(v)), "c": [round(float(x), 3) for x in c],
        "vb": gz_b64(q, "<i2"), "vs": round(s, 7),
        "fb": gz_b64(f, "<u2" if u16 else "<u4"), "f16": u16,
    }


def zyx_to_phys_lps(zyx, ref_img):
    ijk = np.column_stack((zyx[:, 2], zyx[:, 1], zyx[:, 0])).astype(np.float64)
    org = np.array(ref_img.GetOrigin(), dtype=np.float64)
    spc = np.array(ref_img.GetSpacing(), dtype=np.float64)
    dr  = np.array(ref_img.GetDirection(), dtype=np.float64).reshape(3, 3)
    return org + (ijk * spc) @ dr.T


def mask_to_packed_mesh(arr_bin, ref_img, step_size=2):
    if arr_bin is None or int(np.sum(arr_bin > 0)) < 12:
        return None
    try:
        # Pad by 1 so boundary faces close cleanly
        pad = np.pad((arr_bin > 0).astype(np.uint8), 1, mode="constant", constant_values=0)
        v_z, f, _, _ = measure.marching_cubes(pad, level=0.5, step_size=step_size)
        v_p = zyx_to_phys_lps(v_z - 1.0, ref_img)
        return pack_mesh_vf(v_p, f)
    except Exception:
        return None


def find_pfile(pdir, sid, dom):
    for pat in (f"{sid}_{dom}_target_world.particles", f"{sid}_{dom}_world.particles",
                f"{sid}_{dom}_target_local.particles", f"{sid}_{dom}_local.particles"):
        fp = os.path.join(pdir, pat)
        if os.path.exists(fp):
            return fp
    return None


def load_decimated_ref_mesh(dom, max_pts=3000, pct=0.26):
    ref_id = PREFERRED_REFS[dom]
    vtk_p = os.path.join(FINAL_DIR, f"_iso_ref_{ref_id}_{dom}.vtk")
    if not os.path.exists(vtk_p):
        vtk_p = os.path.join(OPT_DIR, f"{ref_id}_{dom}_target.vtk")
    m = sw.Mesh(vtk_p)
    if m.numPoints() > max_pts:
        m.remeshPercent(percentage=pct, adaptivity=0.0)
    return np.array(m.points(), dtype=np.float64), np.array(m.faces(), dtype=np.int64)


def load_cohort_particles(pdir):
    files = sorted(glob.glob(os.path.join(pdir, "P*_right*world.particles")))
    if not files:
        files = sorted(glob.glob(os.path.join(pdir, "P*_right*local.particles")))
    subjs = sorted({os.path.basename(f).split("_")[0] for f in files})
    clouds = {d: [] for d in DOMAIN_ORDER}
    valid = []
    for s in subjs:
        pfs = [find_pfile(pdir, s, d) for d in DOMAIN_ORDER]
        if all(pfs):
            for d, pf in zip(DOMAIN_ORDER, pfs):
                clouds[d].append(np.loadtxt(pf, dtype=np.float64))
            valid.append(s)
    for d in DOMAIN_ORDER:
        clouds[d] = np.stack(clouds[d], axis=0)  # (N, M_d, 3)
    return valid, clouds


def tps_warp_points(ref_v, ref_ctrl, tar_ctrl, smoothing):
    rbf = RBFInterpolator(ref_ctrl, tar_ctrl - ref_ctrl, kernel="thin_plate_spline", smoothing=float(smoothing))
    return ref_v + rbf(ref_v)


# Preload shared 2,530-particle cohort & decimated reference scaffolds once
print("Loading frozen 2,530-particle cohort and Genus-0 reference scaffolds...")
VALID_SUBJS, FLT_CLOUDS = load_cohort_particles(P_FLT_DIR)
N_SUBJ = len(VALID_SUBJS)
SUBJ_IDX = {s: i for i, s in enumerate(VALID_SUBJS)}
MEAN_FLT = {d: np.mean(FLT_CLOUDS[d], axis=0) for d in DOMAIN_ORDER}

REF_VF = {
    "right":   load_decimated_ref_mesh("right",   max_pts=3200, pct=0.26),
    "left":    load_decimated_ref_mesh("left",    max_pts=3200, pct=0.26),
    "pharynx": load_decimated_ref_mesh("pharynx", max_pts=1400, pct=0.22),
}
STD_VF = {}
for d in DOMAIN_ORDER:
    rv, rf = REF_VF[d]
    ref_ctrl = FLT_CLOUDS[d][SUBJ_IDX[PREFERRED_REFS[d]]]
    STD_VF[d] = (tps_warp_points(rv, ref_ctrl, MEAN_FLT[d], TPS_SMOOTHING[d]), rf)

print(f"  -> Loaded N={N_SUBJ} subjects | Retained landmarks: "
      f"R={MEAN_FLT['right'].shape[0]}, L={MEAN_FLT['left'].shape[0]}, P={MEAN_FLT['pharynx'].shape[0]}")

# Shared HTML/CSS/JS shell (with KaTeX on-demand Math Drawer + Slide Clean-Capture toggle)
EXPLAINER_SHELL = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>__TITLE__</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
        onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}]});"></script>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; background: #ffffff; color: #0f172a; display: flex; height: 100vh; overflow: hidden; }
  #sidebar { width: 350px; min-width: 320px; background: #f8fafc; border-right: 1px solid #cbd5e1; display: flex; flex-direction: column; height: 100vh; transition: margin-left 0.2s; }
  body.clean-mode #sidebar { display: none; }
  #hdr { padding: 12px 14px; background: #0f172a; color: #f8fafc; }
  #hdr h1 { margin: 0; font-size: 14.5px; line-height: 1.3; }
  #hdr p { margin: 4px 0 0; font-size: 11px; color: #94a3b8; }
  #sb-body { flex: 1; overflow-y: auto; padding: 11px 13px; }
  .card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 7px; padding: 10px 11px; margin-bottom: 10px; }
  .card h3 { margin: 0 0 7px; font-size: 12px; color: #0f172a; text-transform: uppercase; letter-spacing: 0.3px; }
  .chk-row { display: flex; align-items: center; gap: 7px; font-size: 12px; margin: 5px 0; cursor: pointer; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; flex-shrink: 0; border: 1px solid rgba(0,0,0,0.2); }
  select, input[type=range] { width: 100%; }
  select { padding: 5px 7px; border: 1px solid #cbd5e1; border-radius: 5px; font-size: 12px; background: #fff; }
  .sl-top { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 2px; font-weight: 600; }
  .sl-val { font-family: monospace; color: #1d4ed8; }
  .btn { padding: 6px 10px; font-size: 11.5px; font-weight: 600; border: 1px solid #cbd5e1; border-radius: 5px; background: #fff; cursor: pointer; }
  .btn:hover { background: #e2e8f0; }
  .btn-math { background: #1e293b; color: #fff; border-color: #1e293b; width: 100%; margin-top: 4px; }
  .btn-math:hover { background: #334155; }
  .btn-blue { background: #1d4ed8; color: #fff; border-color: #1d4ed8; }
  .btn-row { display: flex; gap: 6px; margin-top: 6px; }
  .stat-tbl { width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 4px; }
  .stat-tbl td, .stat-tbl th { padding: 3px 5px; border-bottom: 1px solid #e2e8f0; text-align: left; }
  .stat-tbl td:last-child { text-align: right; font-family: monospace; font-weight: 700; }
  #main { flex: 1; display: flex; flex-direction: column; height: 100vh; position: relative; min-width: 0; }
  #topbar { padding: 7px 14px; background: #fff; border-bottom: 1px solid #e2e8f0; display: flex; align-items: center; gap: 12px; font-size: 12px; }
  #stage-area { flex: 1; display: flex; min-height: 0; position: relative; }
  .vp { flex: 1; min-width: 0; height: 100%; position: relative; }
  #math-drawer {
    position: absolute; right: 14px; bottom: 14px; width: min(640px, 92%); max-height: 78%;
    overflow-y: auto; background: rgba(255,255,255,0.97); border: 1.5px solid #1e293b;
    border-radius: 9px; padding: 14px 18px; box-shadow: 0 10px 30px rgba(15,23,42,0.22);
    z-index: 40; display: none; font-size: 12.5px; line-height: 1.5;
  }
  #math-drawer h4 { margin: 0 0 8px; font-size: 13.5px; color: #0f172a; border-bottom: 1px solid #cbd5e1; padding-bottom: 5px; display: flex; justify-content: space-between; }
  .lib-tag { display: inline-block; background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; border-radius: 4px; padding: 1px 6px; font-size: 10.5px; font-weight: 700; margin-right: 4px; }
  .sym-list { font-size: 11.5px; color: #334155; margin: 6px 0 0; padding-left: 16px; }
  .sym-list li { margin-bottom: 2px; }
</style>
</head>
<body>
<div id="sidebar">
  <div id="hdr"><h1>__TITLE__</h1><p>__SUBTITLE__</p></div>
  <div id="sb-body">
    __SIDEBAR_HTML__
    <button class="btn btn-math" onclick="toggleMath()">∑ Toggle Discrete Math &amp; Library Credits</button>
  </div>
</div>
<div id="main">
  <div id="topbar">
    <button class="btn" id="btn-clean" onclick="toggleClean()">Clean Slide Capture</button>
    <label style="display:flex;align-items:center;gap:5px;cursor:pointer;"><input type="checkbox" id="chk-axes" checked onchange="onGlobalVis()" /> Show 3D Axes</label>
    <button class="btn" onclick="toggleMath()">∑ Discrete Math</button>
    <span id="top-status" style="margin-left:auto;font-family:monospace;font-size:11.5px;color:#475569;"></span>
  </div>
  <div id="stage-area">
    __VIEWPORTS_HTML__
    <div id="math-drawer">
      <h4><span>__MATH_TITLE__</span><button class="btn" style="padding:2px 8px;" onclick="toggleMath()">✕</button></h4>
      __MATH_HTML__
    </div>
  </div>
</div>
<script>
const DATA = __PAYLOAD_JSON__;
const LT = { ambient: 0.72, diffuse: 0.42, specular: 0.10, roughness: 0.80 };

async function gunzip(b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
async function decMesh(o) {
  if (!o) return null;
  const [vb, fb] = await Promise.all([gunzip(o.vb), gunzip(o.fb)]);
  const q = new Int16Array(vb), sc = o.vs, c = o.c, nv = o.nv;
  const x = new Float32Array(nv), y = new Float32Array(nv), z = new Float32Array(nv);
  for (let i = 0; i < nv; i++) { x[i] = c[0]+sc*q[3*i]; y[i] = c[1]+sc*q[3*i+1]; z[i] = c[2]+sc*q[3*i+2]; }
  const rf = o.f16 ? new Uint16Array(fb) : new Uint32Array(fb), nf = rf.length / 3;
  const iA = new Int32Array(nf), jA = new Int32Array(nf), kA = new Int32Array(nf);
  for (let t = 0; t < nf; t++) { iA[t] = rf[3*t]; jA[t] = rf[3*t+1]; kA[t] = rf[3*t+2]; }
  return { x, y, z, i: iA, j: jA, k: kA };
}
function makeSceneLayout(cam, uirev="cam1") {
  const axOn = document.getElementById("chk-axes").checked;
  const ax = t => ({ title: axOn ? t : "", visible: axOn, showgrid: axOn, zeroline: false, showbackground: false });
  return {
    margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: "#ffffff", uirevision: uirev,
    legend: { x: 0.01, y: 0.99, bgcolor: "rgba(255,255,255,0.85)", bordercolor: "#cbd5e1", borderwidth: 1, font: { size: 11 } },
    scene: { aspectmode: "data", xaxis: ax("X (R→L) [mm]"), yaxis: ax("Y (Ant→Post) [mm]"), zaxis: ax("Z (Inf→Sup) [mm]"), camera: cam }
  };
}
function toggleMath() {
  const el = document.getElementById("math-drawer");
  el.style.display = (el.style.display === "block") ? "none" : "block";
}
function toggleClean() {
  document.body.classList.toggle("clean-mode");
  document.getElementById("btn-clean").textContent = document.body.classList.contains("clean-mode") ? "Exit Clean Capture" : "Clean Slide Capture";
  setTimeout(() => { if (typeof resizePlots === "function") resizePlots(); }, 80);
}
function onGlobalVis() { if (typeof renderStage === "function") renderStage(); }

__STAGE_JS__
</script>
</body>
</html>
"""


def write_explainer_html(filename, title, subtitle, sidebar_html, viewports_html, math_title, math_html, stage_js, payload):
    html = (
        EXPLAINER_SHELL
        .replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__SIDEBAR_HTML__", sidebar_html)
        .replace("__VIEWPORTS_HTML__", viewports_html)
        .replace("__MATH_TITLE__", math_title)
        .replace("__MATH_HTML__", math_html)
        .replace("__STAGE_JS__", stage_js)
        .replace("__PAYLOAD_JSON__", json.dumps(payload))
    )
    out_p = os.path.join(OUT_DIR, filename)
    with open(out_p, "w", encoding="utf-8") as fp:
        fp.write(html)
    print(f"  [SAVED] {filename} ({os.path.getsize(out_p)/(1024*1024):.2f} MB) -> {out_p}")


# +
# %%
# =========================================================================
# STAGE 1: TOPOLOGICAL REPAIR, SOLID BEFORE/AFTER & MEDIAL PEEL EXPLAINER
# =========================================================================
S1_MC_STEP = 2   # 2 = fast & crisp (~1 mm); set 1 for full 0.5 mm native voxel detail


def split_medial_lateral_peel(raw_arr, dom):
    """Separates medial common meatus (d_lat <= d_cut) from lateral turbinate scrolls."""
    z_idx, y_idx, x_idx = np.where(raw_arr > 0)
    if len(x_idx) == 0:
        return raw_arr, np.zeros_like(raw_arr), 5.0
    s_d = -1.0 if dom == "right" else 1.0
    df_ray = pd.DataFrame({"z": z_idx, "y": y_idx, "x": x_idx})
    med = df_ray.groupby(["z", "y"])["x"].max() if dom == "right" else df_ray.groupby(["z", "y"])["x"].min()
    med = med.reset_index()
    z_q75 = float(np.percentile(med["z"], 75))
    w = np.where(med["z"] >= z_q75, 4.0, 1.0)
    A = np.column_stack([np.ones(len(med)), med["z"].values, med["y"].values])
    coef = np.linalg.lstsq(A * w[:, None], med["x"].values * w, rcond=None)[0]
    x_sep = coef[0] + coef[1] * z_idx + coef[2] * y_idx
    d_lat = s_d * (x_idx - x_sep)
    bins = np.arange(0, 26)
    hist, _ = np.histogram(d_lat, bins=bins)
    sm = ndimage.gaussian_filter1d(hist.astype(np.float64), sigma=1.0)
    d_cut = 5.0
    for u in range(3, min(9, len(sm) - 1)):
        if sm[u] <= sm[u - 1] and sm[u] <= sm[u + 1]:
            d_cut = float(u); break
    med_mask = np.zeros_like(raw_arr, dtype=np.uint8)
    lat_mask = np.zeros_like(raw_arr, dtype=np.uint8)
    is_med = (d_lat <= d_cut)
    med_mask[z_idx[is_med], y_idx[is_med], x_idx[is_med]] = 1
    lat_mask[z_idx[~is_med], y_idx[~is_med], x_idx[~is_med]] = 1
    return med_mask, lat_mask, d_cut


if BUILD_STAGE_1:
    print("\n--- BUILDING STAGE 1 HTML: SOLID BEFORE/AFTER & MEDIAL PEEL ---")
    s1_models = []
    for sid in STAGE1_SUBJECTS:
        if not all(os.path.exists(os.path.join(RAW_DIR, f"{sid}_{d}.nrrd")) for d in DOMAIN_ORDER):
            continue
        raw_imgs = {d: sitk.ReadImage(os.path.join(RAW_DIR, f"{sid}_{d}.nrrd")) for d in DOMAIN_ORDER}
        raw_arrs = {d: (sitk.GetArrayFromImage(raw_imgs[d]) > 0).astype(np.uint8) for d in DOMAIN_ORDER}
        rep_arrs = {d: (sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(OPT_DIR, f"{sid}_{d}_repaired.nrrd"))) > 0).astype(np.uint8) for d in CAV_DOMS}
        vox_mm3 = float(np.prod(raw_imgs["right"].GetSpacing()))

        occ_counts = {d: int(np.sum((rep_arrs[d] > 0) & (raw_arrs[d] == 0))) for d in CAV_DOMS}
        dom_focus = "right" if occ_counts["right"] >= occ_counts["left"] else "left"
        dom_other = "left" if dom_focus == "right" else "right"

        raw_f, rep_f, img_f = raw_arrs[dom_focus], rep_arrs[dom_focus], raw_imgs[dom_focus]
        donated = ((rep_f > 0) & (raw_f == 0)).astype(np.uint8)
        ys_rep = np.where(rep_f > 0)[1]
        y_cho = int(round(np.percentile(ys_rep, 1) + 0.94 * max(np.percentile(ys_rep, 99) - np.percentile(ys_rep, 1), 1)))
        phx_dil = ndimage.binary_dilation(raw_arrs["pharynx"] > 0, iterations=4)
        choana_patch = ((donated > 0) & (phx_dil | (np.arange(donated.shape[1])[None, :, None] >= y_cho))).astype(np.uint8)
        cycle_patch  = ((donated > 0) & (choana_patch == 0)).astype(np.uint8)

        med_m, lat_m, d_cut = split_medial_lateral_peel(raw_f, dom_focus)

        s1_models.append({
            "id": sid, "focus_dom": dom_focus, "other_dom": dom_other,
            "d_cut_vox": round(d_cut, 1), "d_cut_mm": round(d_cut * float(img_f.GetSpacing()[0]), 2),
            "raw_vol_cm3": round(float(np.sum(raw_f)) * vox_mm3 / 1000.0, 2),
            "rep_vol_cm3": round(float(np.sum(rep_f)) * vox_mm3 / 1000.0, 2),
            "cho_mm3": round(float(np.sum(choana_patch)) * vox_mm3, 1),
            "occ_mm3": round(float(np.sum(cycle_patch)) * vox_mm3, 1),
            "meshes": {
                "raw_solid": mask_to_packed_mesh(raw_f, img_f, step_size=S1_MC_STEP),
                "rep_solid": mask_to_packed_mesh(rep_f, img_f, step_size=S1_MC_STEP),
                "med_raw":   mask_to_packed_mesh(med_m, img_f, step_size=S1_MC_STEP),
                "lat_raw":   mask_to_packed_mesh(lat_m, img_f, step_size=S1_MC_STEP),
                "choana":    mask_to_packed_mesh(choana_patch, img_f, step_size=S1_MC_STEP),
                "cycle":     mask_to_packed_mesh(cycle_patch, img_f, step_size=S1_MC_STEP),
                "other":     mask_to_packed_mesh(raw_arrs[dom_other], raw_imgs[dom_other], step_size=3),
                "pharynx":   mask_to_packed_mesh(raw_arrs["pharynx"], raw_imgs["pharynx"], step_size=3),
            }
        })

    s1_sidebar = r"""
    <div class="card">
      <h3>1. Spotlight Patient</h3>
      <select id="s1-sel" onchange="loadS1()"></select>
      <table class="stat-tbl" id="s1-stats"></table>
    </div>
    <div class="card">
      <h3>2. Viewport Layout</h3>
      <select id="s1-layout" onchange="onLayoutChange()">
        <option value="3panel">3-Panel Synced: Raw | Peel &amp; Patches | Repaired</option>
        <option value="2panel">2-Panel Synced: Raw Solid vs. Repaired Solid</option>
        <option value="1panel">1-Panel Focus (Story Presets)</option>
      </select>
      <div id="s1-presets" style="display:none;margin-top:7px;">
        <div class="btn-row">
          <button class="btn" onclick="setStory('raw')">1. Raw Solid</button>
          <button class="btn btn-blue" onclick="setStory('peel')">2. Peel + Patches</button>
        </div>
        <div class="btn-row">
          <button class="btn" onclick="setStory('graft')">3. Solid + Grafts</button>
          <button class="btn" onclick="setStory('rep')">4. Repaired Solid</button>
        </div>
      </div>
      <label class="chk-row" style="margin-top:8px;"><input type="checkbox" id="l-rep-hl" onchange="renderStage()" />Highlight Grafts on Repaired Solid</label>
      <label class="chk-row"><input type="checkbox" id="l-leg" onchange="renderStage()" />Show In-Plot Legend</label>
    </div>
    <div class="card">
      <h3>3. Decomposed Peel &amp; Context Layers</h3>
      <label class="chk-row"><input type="checkbox" id="l-med" checked onchange="renderStage()" /><span class="swatch" style="background:#b91c1c;"></span>Medial Common Meatus ($d \le d_{\text{cut}}$)</label>
      <label class="chk-row"><input type="checkbox" id="l-lat" checked onchange="renderStage()" /><span class="swatch" style="background:#f59e0b;"></span>Lateral Turbinate Scrolls ($d > d_{\text{cut}}$)</label>
      <label class="chk-row"><input type="checkbox" id="l-cyc" checked onchange="renderStage()" /><span class="swatch" style="background:#10b981;"></span>Saved Cycle Occlusion ($\Omega^{\text{occ}}$)</label>
      <label class="chk-row"><input type="checkbox" id="l-cho" checked onchange="renderStage()" /><span class="swatch" style="background:#06b6d4;"></span>Pass 0 Choanal Backstop ($\Delta B^{(0)}$)</label>
      <label class="chk-row"><input type="checkbox" id="l-nbr" onchange="renderStage()" /><span class="swatch" style="background:#64748b;"></span>Context Guardrail ($F_d$: Phx + Opp.)</label>
      <div style="margin-top:8px;">
        <div class="sl-top"><span>Lateral Scroll Opacity</span><span class="sl-val" id="v-latop">0.35</span></div>
        <input type="range" id="sl-latop" min="0" max="1" step="0.05" value="0.35" oninput="renderStage()" />
      </div>
    </div>
    """
    badge_css = "position:absolute;top:8px;left:10px;z-index:12;background:rgba(255,255,255,0.92);border:1px solid #cbd5e1;border-radius:5px;padding:3px 9px;font-size:11.5px;font-weight:700;color:#0f172a;pointer-events:none;"
    s1_viewports = (
        f'<div class="vp" id="vp1-a-wrap" style="border-right:1px solid #e2e8f0;"><div id="t-a" style="{badge_css}">1. Raw CT (Solid)</div><div id="vp1-a" style="width:100%;height:100%;"></div></div>'
        f'<div class="vp" id="vp1-b-wrap" style="border-right:1px solid #e2e8f0;"><div id="t-b" style="{badge_css}">2. Medial Peel &amp; Patches</div><div id="vp1-b" style="width:100%;height:100%;"></div></div>'
        f'<div class="vp" id="vp1-c-wrap"><div id="t-c" style="{badge_css}">3. Repaired (Solid)</div><div id="vp1-c" style="width:100%;height:100%;"></div></div>'
    )
    s1_math = r"""
      <div><span class="lib-tag">Custom Discrete Voxel Engine</span><span class="lib-tag">SimpleITK / SciPy ndimage</span></div>
      <p>Every repair patch $\Delta B_d(\mathbf{i}) \in \{0,1\}$ obeys an <b>add-only lock</b> and <b>zero inter-domain overlap</b> against the forbidden neighbor mask $F_d(\mathbf{i}) = \max(B^{\text{raw}}_{d'}, B^{\text{raw}}_P)(1 - B^{\text{raw}}_d)$:</p>
      $$B^{\text{rep}}_d(\mathbf{i}) = \max\!\Big(B^{\text{raw}}_d(\mathbf{i}),\; \big(1 - F_d(\mathbf{i})\big)\,\Delta B_d(\mathbf{i})\Big)$$
      <p>Removing the raw airway and Pass 0 choanal backstop $\Delta B^{(0)}_d$ isolates the exact cyclic occlusion tensor passed to Scripts 02 &amp; 03, verified via exact 3D Betti duality:</p>
      $$\Omega^{\text{occ}}_d(\mathbf{i}) = B^{\text{rep}}_d(\mathbf{i})\big(1 - B^{\text{raw}}_d(\mathbf{i})\big)\big(1 - \Delta B^{(0)}_d(\mathbf{i})\big), \qquad \beta_1 = \beta_0 + \beta_2 - \chi_{26}$$
      <ul class="sym-list">
        <li>$\mathbf{i} \in \Omega \subset \mathbb{Z}^3$: discrete isotropic voxel ($h = 0.50\text{ mm}$); $d \in \{R, L\}$ target cavity, $d' \neq d$ contralateral cavity.</li>
        <li>$d_{\text{cut}} \in [3, 8]\text{ vox}$: first local minimum of the lateral-depth histogram separating the medial sheet from lateral scrolls.</li>
        <li>$\beta_0, \beta_1, \beta_2, \chi_{26}$: connected components, 3D handles/perforations, internal voids, and 26-connected Euler characteristic.</li>
      </ul>
    """
    s1_js = r"""
    let curM = null, dec = {}, storyMode = "peel", syncing = false, inited = {};
    const sel = document.getElementById("s1-sel");
    sel.innerHTML = DATA.models.map((m, i) => `<option value="${i}">${m.id} — Focus: ${m.focus_dom.toUpperCase()} (Occ: ${m.occ_mm3} mm³)</option>`).join("");

    function bindSync(id) {
      if (inited[id]) return;
      inited[id] = true;
      document.getElementById(id).on("plotly_relayout", ev => {
        if (syncing || !ev || !ev["scene.camera"]) return;
        syncing = true;
        const targets = ["vp1-a","vp1-b","vp1-c"].filter(t => t !== id && document.getElementById(t + "-wrap").style.display !== "none");
        Promise.all(targets.map(t => Plotly.relayout(t, { "scene.camera": ev["scene.camera"] }))).finally(() => { syncing = false; });
      });
    }
    function setStory(m) { storyMode = m; renderStage(); }
    function onLayoutChange() {
      const lay = document.getElementById("s1-layout").value;
      document.getElementById("s1-presets").style.display = (lay === "1panel") ? "block" : "none";
      document.getElementById("vp1-a-wrap").style.display = (lay === "1panel") ? "none" : "block";
      document.getElementById("vp1-b-wrap").style.display = (lay === "2panel") ? "none" : "block";
      document.getElementById("vp1-c-wrap").style.display = (lay === "1panel") ? "none" : "block";
      renderStage();
      setTimeout(resizePlots, 50);
    }
    async function loadS1() {
      curM = DATA.models[+sel.value]; dec = {};
      const entries = await Promise.all(Object.entries(curM.meshes).map(async ([k, v]) => [k, await decMesh(v)]));
      entries.forEach(([k, v]) => dec[k] = v);
      document.getElementById("s1-stats").innerHTML = `
        <tr><td>Focus Cavity</td><td>${curM.focus_dom.toUpperCase()}</td></tr>
        <tr><td>Raw → Repaired Vol</td><td>${curM.raw_vol_cm3} → ${curM.rep_vol_cm3} cm³</td></tr>
        <tr><td>Adaptive Peel d_cut</td><td>${curM.d_cut_vox} vox (${curM.d_cut_mm} mm)</td></tr>
        <tr><td>Cycle Occlusion Ω_occ</td><td style="color:#059669;">${curM.occ_mm3} mm³</td></tr>
        <tr><td>Choanal Backstop ΔB⁽⁰⁾</td><td style="color:#0891b2;">${curM.cho_mm3} mm³</td></tr>`;
      onLayoutChange();
    }
    function meshTr(k, name, col, op) {
      const m = dec[k]; if (!m) return null;
      return { type:"mesh3d", name, x:m.x, y:m.y, z:m.z, i:m.i, j:m.j, k:m.k, color:col, opacity:op, flatshading:false, lighting:LT, hoverinfo:"name" };
    }
    function buildTraces(kind) {
      const trs = [], push = t => { if (t) trs.push(t); };
      const domCol = curM.focus_dom === "right" ? "#E6B800" : "#A31638";
      const latOp  = +document.getElementById("sl-latop").value;
      const showNbr = document.getElementById("l-nbr").checked;
      if (kind === "raw") {
        push(meshTr("raw_solid", `Raw CT (${curM.focus_dom})`, domCol, 1.0));
      } else if (kind === "rep") {
        const hl = document.getElementById("l-rep-hl").checked;
        if (hl) {
          push(meshTr("raw_solid", `Raw Base (${curM.focus_dom})`, domCol, 0.96));
          push(meshTr("cycle", "Cycle Occlusion Ω_occ", "#10b981", 0.98));
          push(meshTr("choana", "Choanal Backstop ΔB⁽⁰⁾", "#06b6d4", 0.95));
        } else {
          push(meshTr("rep_solid", `Repaired Solid (${curM.focus_dom})`, domCol, 1.0));
        }
      } else if (kind === "graft") {
        push(meshTr("raw_solid", `Raw Base (${curM.focus_dom})`, domCol, 0.95));
        if (document.getElementById("l-cyc").checked) push(meshTr("cycle", "Cycle Occlusion Ω_occ", "#10b981", 0.98));
        if (document.getElementById("l-cho").checked) push(meshTr("choana", "Choanal Backstop ΔB⁽⁰⁾", "#06b6d4", 0.95));
      } else {
        if (document.getElementById("l-med").checked) push(meshTr("med_raw", "Medial Common Meatus", "#b91c1c", 0.94));
        if (document.getElementById("l-lat").checked && latOp > 0) push(meshTr("lat_raw", "Lateral Turbinate Scrolls", "#f59e0b", latOp));
        if (document.getElementById("l-cyc").checked) push(meshTr("cycle", "Saved Cycle Occlusion Ω_occ", "#10b981", 0.98));
        if (document.getElementById("l-cho").checked) push(meshTr("choana", "Pass 0 Choanal Backstop", "#06b6d4", 0.95));
      }
      if (showNbr) {
        push(meshTr("pharynx", "Pharynx (Guardrail)", "#1e64b4", 0.28));
        push(meshTr("other", "Contralateral (Guardrail)", "#94a3b8", 0.16));
      }
      return trs;
    }
    function renderPanel(id, kind, cam, uirev) {
      const lay = makeSceneLayout(cam, uirev);
      lay.showlegend = document.getElementById("l-leg").checked;
      Plotly.react(id, buildTraces(kind), lay, { displayModeBar: true, responsive: true });
      bindSync(id);
    }
    function renderStage() {
      if (!curM || !dec.raw_solid) return;
      document.getElementById("v-latop").textContent = (+document.getElementById("sl-latop").value).toFixed(2);
      const lay = document.getElementById("s1-layout").value;
      const eyeX = curM.focus_dom === "right" ? -1.28 : 1.28;
      const cam  = { eye: { x: eyeX, y: -0.35, z: 0.12 }, center: { x: 0, y: 0, z: 0 } };
      if (lay === "3panel") {
        document.getElementById("t-a").textContent = `1. Raw CT Solid (${curM.id} ${curM.focus_dom.toUpperCase()})`;
        document.getElementById("t-b").textContent = "2. Medial Peel & Detected Patches";
        document.getElementById("t-c").textContent = document.getElementById("l-rep-hl").checked ? "3. Solid + Grafted Patches" : "3. Final Repaired (Solid)";
        renderPanel("vp1-a", "raw",  cam, "s1-3");
        renderPanel("vp1-b", "peel", cam, "s1-3");
        renderPanel("vp1-c", "rep",  cam, "s1-3");
      } else if (lay === "2panel") {
        document.getElementById("t-a").textContent = `Before: Raw CT Solid (${curM.id})`;
        document.getElementById("t-c").textContent = document.getElementById("l-rep-hl").checked ? "After: Solid + Grafted Patches" : `After: Repaired Solid (${curM.id})`;
        renderPanel("vp1-a", "raw", cam, "s1-2");
        renderPanel("vp1-c", "rep", cam, "s1-2");
      } else {
        const titles = { raw: "1. Raw CT (Solid Body)", peel: "2. Medial Peel & Detected Patches", graft: "3. Solid Body + Grafted Patches", rep: "4. Final Repaired (Solid Body)" };
        document.getElementById("t-b").textContent = `${curM.id}: ${titles[storyMode]}`;
        renderPanel("vp1-b", storyMode, cam, "s1-1");
      }
      document.getElementById("top-status").textContent = `${curM.id} (${curM.focus_dom}) | Vol: ${curM.raw_vol_cm3} → ${curM.rep_vol_cm3} cm³ | Ω_occ = ${curM.occ_mm3} mm³`;
    }
    function resizePlots() {
      ["vp1-a","vp1-b","vp1-c"].forEach(id => {
        if (document.getElementById(id + "-wrap").style.display !== "none") Plotly.Plots.resize(id);
      });
    }
    loadS1();
    """
    write_explainer_html(
        "01_stage_topological_repair.html",
        "Stage 1: Add-Only Topological Repair & Cycle Isolation",
        "Raw Solid → Medial Peel & Patches → Watertight Repaired Solid",
        s1_sidebar, s1_viewports,
        "Discrete Add-Only Topological Repair (Script 00, Stage 2)", s1_math, s1_js,
        {"models": s1_models}
    )
# -

# =========================================================================
# STAGE 2: DUAL-ENTROPY PARTICLE INTERACTIONS & STABILITY PRUNING EXPLAINER
# =========================================================================
if BUILD_STAGE_2:
    print("\n--- BUILDING STAGE 2 HTML: PARTICLE INTERACTIONS & PRUNING ---")
    valid_raw, RAW_CLOUDS = load_cohort_particles(P_RAW_DIR)
    MEAN_RAW = {d: np.mean(RAW_CLOUDS[d], axis=0) for d in DOMAIN_ORDER}

    # Identify exact pruned particles by matching MEAN_RAW against MEAN_FLT + reading audit CSV if present
    audit_csv = os.path.join(FINAL_DIR, "filtered_particles_audit.csv")
    df_aud = pd.read_csv(audit_csv) if os.path.exists(audit_csv) else None

    pruned_pts, pruned_lbls, retained_pts = [], [], []
    spotlights = []

    for d in DOMAIN_ORDER:
        mr = MEAN_RAW[d]
        mf = MEAN_FLT[d]
        dists, _ = cKDTree(mf).query(mr, k=1)
        is_pruned = dists > 1e-3
        for idx_p in np.where(is_pruned)[0]:
            pruned_pts.append(mr[idx_p].tolist())
            pruned_lbls.append(f"{d.upper()} #{idx_p} (Pruned)")
        for idx_p in np.where(~is_pruned)[0]:
            retained_pts.append(mr[idx_p].tolist())

    # Build 5 instructive particle interaction spotlights (showing q != p local neighbors + m = 1..73 cohort cloud)
    def make_spotlight(name, dom, pt_idx, note):
        mc = MEAN_RAW[dom]
        p_xyz = mc[pt_idx]
        # 12 nearest neighbors on the SAME mean surface (q != p)
        _, nn = cKDTree(mc).query(p_xyz, k=13)
        q_idx = [int(i) for i in nn[1:]]
        q_pts = mc[q_idx]
        # 73-subject homologous trajectory cloud for this SAME landmark p (m = 1..73)
        cohort_pts = RAW_CLOUDS[dom][:, pt_idx, :]
        # Estimate outward surface normal from Standard Model mesh
        sv, sf = STD_VF[dom]
        fn = np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]])
        if float(np.sum(sv[sf[:, 0]] * fn)) / 6.0 < 0.0:
            fn = -fn
        vn = np.zeros_like(sv)
        np.add.at(vn, sf[:, 0], fn); np.add.at(vn, sf[:, 1], fn); np.add.at(vn, sf[:, 2], fn)
        vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        _, vnn = cKDTree(sv).query(p_xyz, k=1)
        n_vec = vn[vnn]
        return {
            "name": name, "dom": dom, "idx": int(pt_idx), "note": note,
            "p": [round(float(x), 2) for x in p_xyz],
            "normal": [round(float(x), 3) for x in n_vec],
            "neighbors_q": np.round(q_pts, 2).tolist(),
            "cohort_m": np.round(cohort_pts, 2).tolist(),
            "cohort_std_mm": round(float(np.sqrt(np.mean(np.sum((cohort_pts - p_xyz) ** 2, axis=1)))), 2),
        }

    # Select representative anatomical locations automatically from Right/Left/Pharynx mean clouds
    mr_r = MEAN_RAW["right"]
    yn_r = (mr_r[:, 1] - np.min(mr_r[:, 1])) / max(float(np.ptp(mr_r[:, 1])), 1e-6)
    zn_r = (mr_r[:, 2] - np.min(mr_r[:, 2])) / max(float(np.ptp(mr_r[:, 2])), 1e-6)
    idx_mid  = int(np.argmin((yn_r - 0.50) ** 2 + (zn_r - 0.50) ** 2))
    idx_ant  = int(np.argmin((yn_r - 0.14) ** 2 + (zn_r - 0.25) ** 2))
    idx_roof = int(np.argmin((yn_r - 0.55) ** 2 + (zn_r - 0.90) ** 2))
    idx_phx  = int(np.argmin(np.sum((MEAN_RAW["pharynx"] - np.mean(MEAN_RAW["pharynx"], axis=0)) ** 2, axis=1)))
    dists_r, _ = cKDTree(MEAN_FLT["right"]).query(mr_r, k=1)
    pruned_r_idx = np.where(dists_r > 1e-3)[0]

    spotlights.append(make_spotlight("Mid-Turbinate Wall (Right)", "right", idx_mid, "Well-behaved interior landmark: smooth geodesic neighbors q and tight 73-subject correspondence cluster."))
    spotlights.append(make_spotlight("Anterior Vestibule (Right)", "right", idx_ant, "High anatomical shape variance across N=73 subjects (large amber cohort spread along PC1/PC4)."))
    spotlights.append(make_spotlight("Olfactory Roof (Right)", "right", idx_roof, "Thin superior ridge: normal coupling prevents repulsion across opposing roof walls."))
    spotlights.append(make_spotlight("Nasopharynx Posterior Wall", "pharynx", idx_phx, "Dominated by PC2 vertical height and anterior-posterior depth variation across the cohort."))
    if len(pruned_r_idx) > 0:
        spotlights.append(make_spotlight(f"Pruned Scroll-Crest Particle (#{int(pruned_r_idx[0])})", "right", int(pruned_r_idx[0]), "Flagged by stability audit (Spread > 45° or Opposing-Wall Inversion >= 20%) and excluded from TPS warping & PCA."))

    s2_payload = {
        "std_meshes": {d: pack_mesh_vf(STD_VF[d][0], STD_VF[d][1]) for d in DOMAIN_ORDER},
        "retained": np.round(np.array(retained_pts), 2).tolist(),
        "pruned":   np.round(np.array(pruned_pts), 2).tolist() if pruned_pts else [],
        "pruned_lbls": pruned_lbls,
        "spotlights": spotlights,
    }

    s2_sidebar = r"""
    <div class="card">
      <h3>1. Particle Interaction Spotlight ($p$)</h3>
      <select id="s2-spot" onchange="renderStage()"></select>
      <p id="s2-note" style="font-size:11.5px;color:#334155;margin:7px 0 0;"></p>
    </div>
    <div class="card">
      <h3>2. Discrete Force &amp; Pruning Layers</h3>
      <label class="chk-row"><input type="checkbox" id="p-mesh" checked onchange="renderStage()" /><span class="swatch" style="background:#cbd5e1;"></span>Semi-Transparent Standard Model</label>
      <label class="chk-row"><input type="checkbox" id="p-ret" checked onchange="renderStage()" /><span class="swatch" style="background:#64748b;"></span>2,530 Retained Landmarks</label>
      <label class="chk-row"><input type="checkbox" id="p-pru" checked onchange="renderStage()" /><span class="swatch" style="background:#d946ef;"></span>30 Pruned Scroll-Crest Landmarks</label>
      <label class="chk-row"><input type="checkbox" id="p-rep" checked onchange="renderStage()" /><span class="swatch" style="background:#16a34a;"></span>Intra-Surface Neighbors ($q \neq p$, Repulsion)</label>
      <label class="chk-row"><input type="checkbox" id="p-ens" checked onchange="renderStage()" /><span class="swatch" style="background:#f97316;"></span>73-Subject Homologous Cloud ($m = 1 \dots 73$)</label>
      <label class="chk-row"><input type="checkbox" id="p-nrm" checked onchange="renderStage()" /><span class="swatch" style="background:#06b6d4;"></span>Surface Normal $\hat{n}_p$ (Tangent Lock)</label>
    </div>
    """
    s2_math = r"""
      <div><span class="lib-tag">ShapeWorks C++ Engine</span><span class="lib-tag">Custom Stability Pruning</span></div>
      <p>Every particle $p$ on subject $n$ updates via two opposing discrete forces projected onto its local surface tangent plane $P_{n,p,\alpha\beta} = \delta_{\alpha\beta} - \hat{n}_{n,p,\alpha}\hat{n}_{n,p,\beta}$:</p>
      $$X^{(t+1)}_{n,p,\alpha} = \Pi_{\mathcal{M}_n}\!\Bigg(X^{(t)}_{n,p,\alpha} + \gamma\, P_{n,p,\alpha\beta}\bigg[\underbrace{\frac{1}{\sigma_{n,p}^2}\sum_{q \neq p} w_{n,pq}\big(X_{n,p,\beta} - X_{n,q,\beta}\big)}_{\text{Green: Intra-surface geodesic repulsion}} - \alpha_{\text{rel}}\underbrace{\sum_{m=1}^{N} G_{nm}\big(X_{m,p,\beta} - \bar{X}_{p,\beta}\big)}_{\text{Orange: Inter-surface ensemble attraction}}\bigg]\Bigg)$$
      <p>Post-convergence, landmarks with cohort normal spread $> 45^\circ$ or opposing-wall inversion $\ge 20\%$ are pruned ($2{,}560 \to 2{,}530$; magenta diamonds).</p>
      <ul class="sym-list">
        <li>$\alpha, \beta \in \{x,y,z\}$: Cartesian axes (repeated $\beta$ summed); $(n,m) \in \{1..73\}$ subjects; $(p,q)$ particles.</li>
        <li>$w_{n,pq}$: geodesic + normal-aligned Parzen weights (vanish across opposing turbinate walls where $\hat{n}_p \cdot \hat{n}_q \le 0$).</li>
        <li>$G_{nm} = [(\mathbf{Y}\mathbf{Y}^\top + \epsilon_{\text{reg}}\mathbf{I})^{-1}]_{nm}$: regularized dual Gram inverse minimizing global shape-space entropy.</li>
      </ul>
    """
    s2_js = r"""
    let stdM = {};
    const spSel = document.getElementById("s2-spot");
    spSel.innerHTML = DATA.spotlights.map((s, i) => `<option value="${i}">${s.name} (RMS=${s.cohort_std_mm} mm)</option>`).join("");
    async function initS2() {
      for (const d of ["right","left","pharynx"]) stdM[d] = await decMesh(DATA.std_meshes[d]);
      renderStage();
    }
    function renderStage() {
      if (!stdM.right) return;
      const sp = DATA.spotlights[+spSel.value];
      document.getElementById("s2-note").textContent = sp.note;
      const trs = [];
      if (document.getElementById("p-mesh").checked) {
        const cols = { right: "#eab308", left: "#be123c", pharynx: "#1e64b4" };
        for (const d of ["right","left","pharynx"]) {
          const m = stdM[d];
          trs.push({ type:"mesh3d", name:`Std ${d}`, x:m.x, y:m.y, z:m.z, i:m.i, j:m.j, k:m.k, color:cols[d], opacity: d === sp.dom ? 0.24 : 0.10, flatshading:true, hoverinfo:"skip", showlegend:false });
        }
      }
      if (document.getElementById("p-ret").checked) {
        const P = DATA.retained;
        trs.push({ type:"scatter3d", mode:"markers", name:"Retained (2,530)", x:P.map(a=>a[0]), y:P.map(a=>a[1]), z:P.map(a=>a[2]), marker:{ size:2.0, color:"#64748b", opacity:0.45 }, hoverinfo:"skip" });
      }
      if (document.getElementById("p-pru").checked && DATA.pruned.length) {
        const P = DATA.pruned;
        trs.push({ type:"scatter3d", mode:"markers", name:`Pruned (${P.length})`, x:P.map(a=>a[0]), y:P.map(a=>a[1]), z:P.map(a=>a[2]), text:DATA.pruned_lbls, marker:{ size:5.0, symbol:"diamond", color:"#d946ef", line:{color:"#fff",width:0.6} }, hoverinfo:"text" });
      }
      // Spotlight particle p
      trs.push({ type:"scatter3d", mode:"markers", name:`Target Particle p (#${sp.idx})`, x:[sp.p[0]], y:[sp.p[1]], z:[sp.p[2]], marker:{ size:8.5, color:"#0f172a", line:{color:"#fff",width:1.5} } });
      if (document.getElementById("p-rep").checked) {
        const Q = sp.neighbors_q;
        trs.push({ type:"scatter3d", mode:"markers", name:"Repelling Neighbors q", x:Q.map(a=>a[0]), y:Q.map(a=>a[1]), z:Q.map(a=>a[2]), marker:{ size:5.0, color:"#16a34a" } });
        const lx=[], ly=[], lz=[];
        Q.forEach(q => { lx.push(q[0], sp.p[0], null); ly.push(q[1], sp.p[1], null); lz.push(q[2], sp.p[2], null); });
        trs.push({ type:"scatter3d", mode:"lines", name:"Repulsion Links (q→p)", x:lx, y:ly, z:lz, line:{ color:"#16a34a", width:3 }, showlegend:false, hoverinfo:"skip" });
      }
      if (document.getElementById("p-ens").checked) {
        const C = sp.cohort_m;
        trs.push({ type:"scatter3d", mode:"markers", name:"Cohort Homologs X_{m,p} (N=73)", x:C.map(a=>a[0]), y:C.map(a=>a[1]), z:C.map(a=>a[2]), marker:{ size:3.4, color:"#f97316", opacity:0.85 } });
      }
      if (document.getElementById("p-nrm").checked) {
        const n = sp.normal, L = 7.0;
        trs.push({ type:"scatter3d", mode:"lines", name:"Surface Normal n_p", x:[sp.p[0], sp.p[0]+L*n[0]], y:[sp.p[1], sp.p[1]+L*n[1]], z:[sp.p[2], sp.p[2]+L*n[2]], line:{ color:"#06b6d4", width:6 } });
      }
      Plotly.react("vp2", trs, makeSceneLayout({ eye: { x: 1.55, y: -0.9, z: 0.25 } }, "s2"), { displayModeBar: true, responsive: true });
      document.getElementById("top-status").textContent = `Spotlight: ${sp.name} | Cohort Spread RMS = ${sp.cohort_std_mm} mm`;
    }
    function resizePlots() { Plotly.Plots.resize("vp2"); }
    initS2();
    """
    write_explainer_html(
        "02_stage_particle_mechanics.html",
        "Stage 2: Dual-Entropy Particle Interactions & Pruning",
        "Intra-Surface Repulsion (q ≠ p) vs. Cross-Cohort Attraction (m = 1..73)",
        s2_sidebar, '<div class="vp" id="vp2"></div>',
        "Discrete Interacting Particle Mechanics (Script 00, Stages 5–6)", s2_math, s2_js,
        s2_payload
    )

# =========================================================================
# STAGE 3: GENUS-0 SCAFFOLD SCREENING & REGULARIZED 3D TPS EXPLAINER
# =========================================================================
if BUILD_STAGE_3:
    print("\n--- BUILDING STAGE 3 HTML: GENUS-0 SCAFFOLDS & 3D TPS WARP ---")
    s3_doms = {}
    for d in DOMAIN_ORDER:
        rv, rf = REF_VF[d]
        sv, sf = STD_VF[d]
        disp_mag = np.linalg.norm(sv - rv, axis=1)
        ref_ctrl = FLT_CLOUDS[d][SUBJ_IDX[PREFERRED_REFS[d]]]
        tar_ctrl = MEAN_FLT[d]
        # Subsample ~120 displacement arrows per domain for clean 3D visibility
        step = max(1, len(ref_ctrl) // 120)
        s3_doms[d] = {
            "ref_id": PREFERRED_REFS[d], "smooth": TPS_SMOOTHING[d],
            "ref_mesh": pack_mesh_vf(rv, rf),
            "std_mesh": pack_mesh_vf(sv, sf),
            "disp_mm":  np.round(disp_mag, 2).tolist(),
            "mean_disp_mm": round(float(np.mean(disp_mag)), 2),
            "max_disp_mm":  round(float(np.max(disp_mag)), 2),
            "vec_start": np.round(ref_ctrl[::step], 2).tolist(),
            "vec_end":   np.round(tar_ctrl[::step], 2).tolist(),
        }

    s3_sidebar = r"""
    <div class="card">
      <h3>1. Display Layers</h3>
      <label class="chk-row"><input type="checkbox" id="t-std" checked onchange="renderStage()" /><span class="swatch" style="background:#1d4ed8;"></span>TPS-Warped Standard Model (Genus 0)</label>
      <label class="chk-row"><input type="checkbox" id="t-ref" checked onchange="renderStage()" /><span class="swatch" style="background:#94a3b8;"></span>Original Genus-0 Scaffolds (P112/P057/P030)</label>
      <label class="chk-row"><input type="checkbox" id="t-vec" checked onchange="renderStage()" /><span class="swatch" style="background:#dc2626;"></span>Control-Point Warp Vectors ($\Delta T_p$)</label>
      <div style="margin-top:8px;">
        <div class="sl-top"><span>Standard Model Coloring</span></div>
        <select id="t-col" onchange="renderStage()">
          <option value="disp">3D TPS Warp Magnitude [mm]</option>
          <option value="domain">Anatomical Domain Colors</option>
        </select>
      </div>
    </div>
    <div class="card">
      <h3>2. Active Domains</h3>
      <label class="chk-row"><input type="checkbox" id="t-r" checked onchange="renderStage()" />Right Cavity (Ref: P112, $s=25$)</label>
      <label class="chk-row"><input type="checkbox" id="t-l" checked onchange="renderStage()" />Left Cavity (Ref: P057, $s=25$)</label>
      <label class="chk-row"><input type="checkbox" id="t-p" checked onchange="renderStage()" />Nasopharynx (Ref: P030, $s=15$)</label>
    </div>
    <div class="card">
      <h3>3. Quality vs. Studio Exact Warper</h3>
      <table class="stat-tbl">
        <tr><td>Standard Model Genus</td><td style="color:#059669;">0.0 / 0.0 / 0.0</td></tr>
        <tr><td>Cavity Folds (&gt;150°)</td><td style="color:#059669;">0 / 0 (vs. 85 / 52)</td></tr>
        <tr><td>Median Surface Fit</td><td>0.27 – 0.32 mm</td></tr>
        <tr><td>20 PCA Mode Meshes</td><td style="color:#059669;">20 / 20 Genus-0</td></tr>
      </table>
    </div>
    """
    s3_math = r"""
      <div><span class="lib-tag">SciPy RBFInterpolator</span><span class="lib-tag">Custom Genus-0 Screening</span></div>
      <p>Screened cohort templates satisfying discrete Euler–Poincaré genus $g_d = C_d - \tfrac{1}{2}(V_d - E_d + F_d) = 0$ are deformed onto any target landmark cloud $T_{p,\alpha}$ by solving the regularized Thin-Plate Spline (TPS) linear system ($\phi_{\text{tps}}(r) = r^2 \ln r$):</p>
      $$\sum_{q=1}^{M'_d}\big(K_{pq} + s_d\delta_{pq}\big) W_{q,\alpha} + \sum_{c=0}^{3} P_{p,c} C_{c,\alpha} = T_{p,\alpha} - R_{p,\alpha}, \qquad \sum_{q=1}^{M'_d} P_{q,c} W_{q,\alpha} = 0$$
      $$V^{\text{warp}}_{v,\alpha} = V^{\text{ref}}_{v,\alpha} + \sum_{q=1}^{M'_d} \phi_{\text{tps}}\!\left(\sqrt{(V^{\text{ref}}_{v,\beta}-R_{q,\beta})(V^{\text{ref}}_{v,\beta}-R_{q,\beta})}\right) W_{q,\alpha} + C_{0,\alpha} + V^{\text{ref}}_{v,\beta} C_{\beta,\alpha}$$
      <ul class="sym-list">
        <li>$R_{p,\alpha}, T_{p,\alpha}$: reference scaffold landmarks and target (cohort-mean or 30-mode PCA) landmarks.</li>
        <li>$s_d$: bending-energy regularization ($25.0$ cavities, $15.0$ pharynx) trading $0.3\text{ mm}$ sub-voxel tolerance to eliminate $>150^\circ$ folding.</li>
      </ul>
    """
    s3_js = r"""
    let decR = {}, decS = {};
    async function initS3() {
      for (const d of ["right","left","pharynx"]) {
        decR[d] = await decMesh(DATA.doms[d].ref_mesh);
        decS[d] = await decMesh(DATA.doms[d].std_mesh);
      }
      renderStage();
    }
    function renderStage() {
      if (!decS.right) return;
      const showStd = document.getElementById("t-std").checked;
      const showRef = document.getElementById("t-ref").checked;
      const showVec = document.getElementById("t-vec").checked;
      const cmode   = document.getElementById("t-col").value;
      const domOn   = { right: document.getElementById("t-r").checked, left: document.getElementById("t-l").checked, pharynx: document.getElementById("t-p").checked };
      const dCols   = { right: "#E6B800", left: "#A31638", pharynx: "#1E64B4" };
      const trs = [];
      let barShown = false;
      for (const d of ["right","left","pharynx"]) {
        if (!domOn[d]) continue;
        const info = DATA.doms[d];
        if (showRef) {
          const m = decR[d];
          trs.push({ type:"mesh3d", name:`Ref ${info.ref_id} (${d})`, x:m.x, y:m.y, z:m.z, i:m.i, j:m.j, k:m.k, color:"#94a3b8", opacity: showStd ? 0.20 : 0.85, flatshading:true, hoverinfo:"skip" });
        }
        if (showStd) {
          const m = decS[d];
          const tr = { type:"mesh3d", name:`Std Model (${d})`, x:m.x, y:m.y, z:m.z, i:m.i, j:m.j, k:m.k, flatshading:false, lighting:LT, hoverinfo:"skip" };
          if (cmode === "domain") tr.color = dCols[d];
          else {
            tr.intensity = info.disp_mm; tr.cmin = 0; tr.cmax = 8.0; tr.colorscale = "Turbo";
            tr.showscale = !barShown;
            if (!barShown) { tr.colorbar = { title: "TPS Warp<br>[mm]", len: 0.65, thickness: 14 }; barShown = true; }
          }
          trs.push(tr);
        }
        if (showVec) {
          const lx=[], ly=[], lz=[];
          for (let k = 0; k < info.vec_start.length; k++) {
            const a = info.vec_start[k], b = info.vec_end[k];
            lx.push(a[0], b[0], null); ly.push(a[1], b[1], null); lz.push(a[2], b[2], null);
          }
          trs.push({ type:"scatter3d", mode:"lines", name:`Warp ΔT (${d})`, x:lx, y:ly, z:lz, line:{ color:"#dc2626", width:2.5 }, hoverinfo:"skip", showlegend:false });
        }
      }
      Plotly.react("vp3", trs, makeSceneLayout({ eye: { x: 1.65, y: -0.95, z: 0.25 } }, "s3"), { displayModeBar: true, responsive: true });
      document.getElementById("top-status").textContent = "Scaffolds: P112 (R) / P057 (L) / P030 (P) -> Genus-0 Standard Model";
    }
    function resizePlots() { Plotly.Plots.resize("vp3"); }
    initS3();
    """
    write_explainer_html(
        "03_stage_tps_reconstruction.html",
        "Stage 3: Genus-0 Scaffold & Regularized 3D TPS Warp",
        "Deforming Screened Watertight Scaffolds Onto the Cohort Mean Cloud",
        s3_sidebar, '<div class="vp" id="vp3"></div>',
        "Regularized 3D Thin-Plate Spline Warping (Script 00, Stage 6)", s3_math, s3_js,
        {"doms": s3_doms}
    )

# =========================================================================
# STAGE 4: 30-MODE PCA SENSITIVITY HEATMAP & 20-FEATURE ANATOMY BRIDGE
# =========================================================================
if BUILD_STAGE_4:
    print("\n--- BUILDING STAGE 4 HTML: PCA SENSITIVITY & 20-FEATURE BRIDGE ---")
    # Joint 3-domain SVD on 2,530 retained landmarks (exact match to 00/01)
    Z_mat = np.hstack([FLT_CLOUDS[d].reshape(N_SUBJ, -1) for d in DOMAIN_ORDER])  # (73, 7590)
    z_mean = np.mean(Z_mat, axis=0)
    U_s, S_s, Vt_s = np.linalg.svd(Z_mat - z_mean, full_matrices=False)
    eigvals = (S_s ** 2) / (N_SUBJ - 1)
    sigmas  = np.sqrt(eigvals)
    var_pct = 100.0 * eigvals / np.sum(eigvals)
    z_scores = ((Z_mat - z_mean) @ Vt_s[:10].T) / sigmas[:10]

    # Slice offsets in Z_mat
    dom_slices = {}
    off = 0
    for d in DOMAIN_ORDER:
        n_c = MEAN_FLT[d].size
        dom_slices[d] = (off, off + n_c)
        off += n_c

    # Compute exact linear +1 SD surface displacement basis for PC1..PC10
    K_SHOW = 10
    mode_deltas = {d: [] for d in DOMAIN_ORDER}
    mode_mags   = {d: [] for d in DOMAIN_ORDER}
    for d in DOMAIN_ORDER:
        rv, _ = REF_VF[d]
        sv, _ = STD_VF[d]
        ref_ctrl = FLT_CLOUDS[d][SUBJ_IDX[PREFERRED_REFS[d]]]
        c0, c1 = dom_slices[d]
        for k in range(K_SHOW):
            tar_p1 = (z_mean + sigmas[k] * Vt_s[k])[c0:c1].reshape(-1, 3)
            v_p1 = tps_warp_points(rv, ref_ctrl, tar_p1, TPS_SMOOTHING[d])
            dv = v_p1 - sv
            mode_deltas[d].append(np.round(dv, 3).tolist())
            mode_mags[d].append(np.round(np.linalg.norm(dv, axis=1), 2).tolist())

    # Load 20 anatomical features from 01 CSV and compute Pearson r against PC1..PC10
    morph_csv = os.path.join(PAPER_DIR, "cohort_morphometrics_73.csv")
    feat_corrs = [[] for _ in range(K_SHOW)]
    if os.path.exists(morph_csv):
        df_m = pd.read_csv(morph_csv).set_index("Subject").reindex(VALID_SUBJS)
        feat_cols = [c for c in df_m.columns if pd.api.types.is_numeric_dtype(df_m[c])]
        for k in range(K_SHOW):
            rows_k = []
            for fc in feat_cols:
                vals = df_m[fc].values.astype(np.float64)
                if np.std(vals) < 1e-9 or np.any(np.isnan(vals)):
                    continue
                r_v, p_v = pearsonr(vals, z_scores[:, k])
                rows_k.append({"feat": fc, "r": round(float(r_v), 3), "p": float(p_v)})
            rows_k.sort(key=lambda x: abs(x["r"]), reverse=True)
            feat_corrs[k] = rows_k[:8]

    # Precompute vertex region tags for Anatomical Measurement Band highlight
    cav_all_v = np.vstack([STD_VF["right"][0], STD_VF["left"][0]])
    y_c0, y_c1 = float(np.percentile(cav_all_v[:, 1], 1)), float(np.percentile(cav_all_v[:, 1], 99))
    z_p0, z_p1 = float(np.percentile(STD_VF["pharynx"][0][:, 2], 1)), float(np.percentile(STD_VF["pharynx"][0][:, 2], 99))
    band_masks = {}
    for d in CAV_DOMS:
        yn = (STD_VF[d][0][:, 1] - y_c0) / max(y_c1 - y_c0, 1e-6)
        # 1=Vestibule (0-22%), 2=Mid-Turbinate (35-70%), 0=Other
        band_masks[d] = np.where(yn <= 0.22, 1, np.where((yn >= 0.35) & (yn <= 0.70), 2, 0)).tolist()
    zn_p = (STD_VF["pharynx"][0][:, 2] - z_p0) / max(z_p1 - z_p0, 1e-6)
    band_masks["pharynx"] = np.where((zn_p >= 0.25) & (zn_p <= 0.75), 3, 0).tolist()

    s4_payload = {
        "std_meshes": {d: pack_mesh_vf(STD_VF[d][0], STD_VF[d][1]) for d in DOMAIN_ORDER},
        "modes": [{
            "k": k + 1, "var_pct": round(float(var_pct[k]), 2),
            "cum_pct": round(float(np.sum(var_pct[:k + 1])), 2),
            "sigma_mm": round(float(sigmas[k]), 1),
            "corrs": feat_corrs[k],
        } for k in range(K_SHOW)],
        "deltas": mode_deltas,
        "mags": mode_mags,
        "bands": band_masks,
    }

    s4_sidebar = r"""
    <div class="card">
      <h3>1. Select Structural PCA Mode</h3>
      <select id="pc-sel" onchange="onPcChange()"></select>
      <div style="margin-top:9px;">
        <div class="sl-top"><span>Morph Amplitude (Z-Score)</span><span class="sl-val" id="v-zsc">+0.0 SD</span></div>
        <input type="range" id="sl-zsc" min="-2.5" max="2.5" step="0.1" value="0.0" oninput="renderStage()" />
        <div class="btn-row">
          <button class="btn" onclick="setZ(-2.0)">-2 SD</button>
          <button class="btn" onclick="setZ(0.0)">0 SD (Mean)</button>
          <button class="btn btn-blue" onclick="setZ(2.0)">+2 SD</button>
        </div>
      </div>
    </div>
    <div class="card">
      <h3>2. 3D Surface Highlighting</h3>
      <select id="pc-col" onchange="renderStage()">
        <option value="sens">PC Sensitivity Heatmap [mm per +1 SD]</option>
        <option value="bands">20-Feature Measurement Bands</option>
        <option value="domain">Anatomical Domain Colors</option>
      </select>
      <label class="chk-row" style="margin-top:8px;"><input type="checkbox" id="pc-ghost" checked onchange="renderStage()" />Show Neutral Mean Ghost</label>
      <p style="font-size:11px;color:#475569;margin:6px 0 0;">Switch to <b>Measurement Bands</b> to show Vestibule (0–22%), Mid-Turbinate (35–70%), and Pharynx Mid-Band (25–75%).</p>
    </div>
    <div class="card">
      <h3>3. Top Correlated Anatomy ($R_{f,k}$)</h3>
      <div id="bar-corr" style="width:100%;height:235px;"></div>
    </div>
    """
    s4_math = r"""
      <div><span class="lib-tag">NumPy SVD</span><span class="lib-tag">Custom 20-Feature Bridge &amp; Ridge Solver</span></div>
      <p>Discrete SVD on the centered $73 \times 7{,}590$ retained landmark matrix yields orthogonal structural modes $V_{k,p,\alpha}$ ($K=30$ explains $&gt;90\%$ variance). Post-hoc Pearson correlation bridges blind eigenvectors to 20 surface measurements $F_{n,f}$:</p>
      $$\hat{X}^{(30)}_{n,p,\alpha} = \bar{X}_{p,\alpha} + \sum_{k=1}^{30} z_{n,k}\,\sigma_k\,V_{k,p,\alpha}, \qquad R_{f,k} = \frac{\sum_{n=1}^{N}(F_{n,f}-\bar{F}_f)z_{n,k}}{\sqrt{\sum_n(F_{n,f}-\bar{F}_f)^2 \sum_n z_{n,k}^2}}$$
      <p>Inverse feature-targeted synthesis solves minimum-norm ridge least squares ($\gamma = 0.05$) for the 30-mode weights $b^*_k$:</p>
      $$b^*_k = \sum_{f,f'\in\mathcal{S}} R_{f,k}\Big[\big(\mathbf{R}_{\mathcal{S}}\mathbf{R}_{\mathcal{S}}^\top + \gamma\mathbf{I}\big)^{-1}\Big]_{ff'}\Delta\tilde{F}_{f'}$$
    """
    s4_js = r"""
    let stdM = {};
    const pcSel = document.getElementById("pc-sel");
    pcSel.innerHTML = DATA.modes.map((m, i) => `<option value="${i}">PC${m.k} — ${m.var_pct}% Var (Cum: ${m.cum_pct}%)</option>`).join("");
    function setZ(v) { document.getElementById("sl-zsc").value = v; renderStage(); }
    function onPcChange() { renderCorrBar(); renderStage(); }
    async function initS4() {
      for (const d of ["right","left","pharynx"]) stdM[d] = await decMesh(DATA.std_meshes[d]);
      renderCorrBar(); renderStage();
    }
    function renderCorrBar() {
      const m = DATA.modes[+pcSel.value], cs = m.corrs;
      if (!cs || !cs.length) { document.getElementById("bar-corr").innerHTML = "<small>No morphometrics CSV found.</small>"; return; }
      const rev = [...cs].reverse();
      Plotly.react("bar-corr", [{
        type: "bar", orientation: "h",
        y: rev.map(c => c.feat.replace(/_mm|_cm3|_cm2|_deg/g, "")),
        x: rev.map(c => c.r),
        marker: { color: rev.map(c => c.r >= 0 ? "#1d4ed8" : "#dc2626") },
        text: rev.map(c => (c.r >= 0 ? "+" : "") + c.r.toFixed(2)), textposition: "outside",
      }], {
        margin: { l: 108, r: 34, t: 6, b: 26 }, xaxis: { range: [-1.05, 1.05], zeroline: true, dtick: 0.5, tickfont: { size: 9.5 } },
        yaxis: { tickfont: { size: 9.5 } }, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
      }, { displayModeBar: false, responsive: true });
    }
    function renderStage() {
      if (!stdM.right) return;
      const k = +pcSel.value, zVal = +document.getElementById("sl-zsc").value;
      const cmode = document.getElementById("pc-col").value, ghost = document.getElementById("pc-ghost").checked;
      document.getElementById("v-zsc").textContent = (zVal >= 0 ? "+" : "") + zVal.toFixed(1) + " SD";
      const dCols = { right: "#E6B800", left: "#A31638", pharynx: "#1E64B4" };
      const trs = []; let barShown = false;
      for (const d of ["right","left","pharynx"]) {
        const m = stdM[d], dv = DATA.deltas[d][k], nv = m.x.length;
        const nx = new Float32Array(nv), ny = new Float32Array(nv), nz = new Float32Array(nv);
        for (let i = 0; i < nv; i++) { nx[i] = m.x[i] + zVal*dv[i][0]; ny[i] = m.y[i] + zVal*dv[i][1]; nz[i] = m.z[i] + zVal*dv[i][2]; }
        const tr = { type:"mesh3d", name:d, x:nx, y:ny, z:nz, i:m.i, j:m.j, k:m.k, flatshading:false, lighting:LT, hoverinfo:"skip" };
        if (cmode === "domain") tr.color = dCols[d];
        else if (cmode === "sens") {
          tr.intensity = DATA.mags[d][k]; tr.cmin = 0; tr.cmax = 4.0; tr.colorscale = "Inferno";
          tr.showscale = !barShown;
          if (!barShown) { tr.colorbar = { title: "Move / +1 SD<br>[mm]", len: 0.65, thickness: 14 }; barShown = true; }
        } else {
          tr.intensity = DATA.bands[d]; tr.cmin = 0; tr.cmax = 3;
          tr.colorscale = [[0,"#cbd5e1"],[0.33,"#f59e0b"],[0.66,"#10b981"],[1,"#2563eb"]];
          tr.showscale = !barShown;
          if (!barShown) { tr.colorbar = { title: "Bands", tickvals:[0,1,2,3], ticktext:["Other","Vestib.","MidTurb","PhxMid"], len:0.55, thickness:14 }; barShown = true; }
        }
        trs.push(tr);
        if (ghost && Math.abs(zVal) > 0.05) {
          trs.push({ type:"mesh3d", x:m.x, y:m.y, z:m.z, i:m.i, j:m.j, k:m.k, color:"#64748b", opacity:0.13, flatshading:true, hoverinfo:"skip", showlegend:false });
        }
      }
      Plotly.react("vp4", trs, makeSceneLayout({ eye: { x: 1.65, y: -0.95, z: 0.25 } }, "s4"), { displayModeBar: true, responsive: true });
      const info = DATA.modes[k];
      document.getElementById("top-status").textContent = `PC${info.k} (${info.var_pct}% var) @ ${(zVal>=0?"+":"")+zVal.toFixed(1)} SD`;
    }
    function resizePlots() { Plotly.Plots.resize("vp4"); Plotly.Plots.resize("bar-corr"); }
    initS4();
    """
    write_explainer_html(
        "04_stage_pca_anatomy_bridge.html",
        "Stage 4: 30-Mode Structural PCA & 20-Feature Bridge",
        "Mapping Blind Principal Components Onto Physical Nasal-Airway Anatomy",
        s4_sidebar, '<div class="vp" id="vp4"></div>',
        "Joint 3-Domain SVD/PCA & Anatomical Bridge (Script 01)", s4_math, s4_js,
        s4_payload
    )

# +
# =========================================================================
# STAGE 5: UNSUPERVISED NMF-4 ZONES & LIVE BILATERAL CORONAL SDF EXPLAINER
# =========================================================================
if BUILD_STAGE_5:
    print("\n--- BUILDING STAGE 5 HTML: NMF-4 ZONES & LIVE CORONAL SDF ---")
    std_json_p = os.path.join(SIM_DIR, "_subject_cache_v4", "STANDARD_MODEL.json")
    if not os.path.exists(std_json_p):
        raise FileNotFoundError(f"Missing frozen Script 03 cache: {std_json_p}")
    with open(std_json_p, "r", encoding="utf-8") as fp:
        std_sim = json.load(fp)

    def _unpack_cav_fields(c_rec):
        sp, wsp, clamp = float(c_rec["sp"]), float(c_rec["w_sp"]), float(c_rec["clamp"])
        nx, ny, nz = [int(x) for x in c_rec["shp"]]
        wnx, wny, wnz = [int(x) for x in c_rec["w_shp"]]
        org = np.array(c_rec["org"], dtype=np.float64)
        phi0 = np.frombuffer(gzip.decompress(base64.b64decode(c_rec["sdf"])), dtype=np.int8).reshape(nz, ny, nx).astype(np.float32) * (clamp / 127.0)
        z_ax = org[2] + np.arange(nz) * sp
        y_ax = org[1] + np.arange(ny) * sp
        x_ax = org[0] + np.arange(nx) * sp
        wz_ax = org[2] + np.arange(wnz) * wsp
        wy_ax = org[1] + np.arange(wny) * wsp
        wx_ax = org[0] + np.arange(wnx) * wsp
        wn_itps = []
        for b64_w in c_rec["wn"]:
            w_arr = np.frombuffer(gzip.decompress(base64.b64decode(b64_w)), dtype=np.uint8).reshape(wnz, wny, wnx).astype(np.float32) / 255.0
            wn_itps.append(RegularGridInterpolator((wz_ax, wy_ax, wx_ax), w_arr, bounds_error=False, fill_value=0.0))
        phi_itp = RegularGridInterpolator((z_ax, y_ax, x_ax), phi0, bounds_error=False, fill_value=-clamp)
        return phi_itp, wn_itps, org, sp, (nz, ny, nx), clamp

    cav_itps = {d: _unpack_cav_fields(std_sim["cavities"][d]) for d in CAV_DOMS}
    nmf_k = len(cav_itps["right"][1])

    # Read NMF metadata from 03 CSV if available
    nmf_meta_p = os.path.join(SIM_DIR, "nmf_basis_characterization.csv")
    if os.path.exists(nmf_meta_p):
        df_nm = pd.read_csv(nmf_meta_p)
        nmf_labels = [f"{r['Short_Label']} ({r['Energy_Share_Pct']}%)" for _, r in df_nm.iterrows()]
    else:
        nmf_labels = [f"NMF-{k+1}" for k in range(nmf_k)]

    # Sample the 4 NMF weight fields directly onto the 3D Standard Model cavity vertices
    vert_wn = {}
    for d in CAV_DOMS:
        sv = STD_VF[d][0]
        zyx = sv[:, [2, 1, 0]]
        w_stack = np.vstack([itp(zyx) for itp in cav_itps[d][1]])  # (K, V)
        vert_wn[d] = np.round(w_stack, 3).tolist()

    # Build a unified bilateral coronal SDF slice stack (21 Y stations from front to back)
    all_cav = np.vstack([STD_VF["right"][0], STD_VF["left"][0]])
    x_lo, x_hi = float(np.min(all_cav[:, 0]) - 3.0), float(np.max(all_cav[:, 0]) + 3.0)
    z_lo, z_hi = float(np.min(all_cav[:, 2]) - 3.0), float(np.max(all_cav[:, 2]) + 3.0)
    y_lo, y_hi = float(np.percentile(all_cav[:, 1], 6)), float(np.percentile(all_cav[:, 1], 92))

    N_SL = 21
    y_slices = np.linspace(y_lo, y_hi, N_SL)
    x_grid = np.arange(x_lo, x_hi + 0.01, 0.85)
    z_grid = np.arange(z_lo, z_hi + 0.01, 0.85)
    ZZ, XX = np.meshgrid(z_grid, x_grid, indexing="ij")
    n_zg, n_xg = len(z_grid), len(x_grid)

    sl_pack = []
    for yi, y_val in enumerate(y_slices):
        pts_zyx = np.column_stack([ZZ.ravel(), np.full(ZZ.size, y_val), XX.ravel()])
        # Evaluate Right & Left SDF + 4 NMF weights on this bilateral coronal plane
        phi_r = cav_itps["right"][0](pts_zyx).reshape(n_zg, n_xg)
        phi_l = cav_itps["left"][0](pts_zyx).reshape(n_zg, n_xg)
        w_r = [itp(pts_zyx).reshape(n_zg, n_xg) for itp in cav_itps["right"][1]]
        w_l = [itp(pts_zyx).reshape(n_zg, n_xg) for itp in cav_itps["left"][1]]
        sl_pack.append({
            "y_mm": round(float(y_val), 1),
            "y_norm": round(float((y_val - y_lo) / max(y_hi - y_lo, 1e-6)), 2),
            "pr": gz_b64(np.clip(np.round((phi_r / 3.5) * 127.0), -127, 127), np.int8),
            "pl": gz_b64(np.clip(np.round((phi_l / 3.5) * 127.0), -127, 127), np.int8),
            "wr": [gz_b64(np.clip(np.round(w * 255.0), 0, 255), np.uint8) for w in w_r],
            "wl": [gz_b64(np.clip(np.round(w * 255.0), 0, 255), np.uint8) for w in w_l],
        })

    s5_payload = {
        "std_meshes": {d: pack_mesh_vf(STD_VF[d][0], STD_VF[d][1]) for d in DOMAIN_ORDER},
        "nmf_k": nmf_k, "nmf_labels": nmf_labels, "vert_wn": vert_wn,
        "x_grid": np.round(x_grid, 2).tolist(), "z_grid": np.round(z_grid, 2).tolist(),
        "slices": sl_pack,
    }

    s5_sidebar = r"""
    <div class="card">
      <h3>1. 3D NMF Spatial Compartment View</h3>
      <select id="n-view" onchange="render3D()">
        <option value="all">All 4 Learned NMF Zones (Color-Coded)</option>
      </select>
      <div style="font-size:11px;color:#475569;margin-top:6px;">
        <span class="swatch" style="background:#a855f7;"></span> NMF-1 &nbsp;
        <span class="swatch" style="background:#06b6d4;"></span> NMF-2 &nbsp;
        <span class="swatch" style="background:#f97316;"></span> NMF-3 &nbsp;
        <span class="swatch" style="background:#ef4444;"></span> NMF-4
      </div>
    </div>
    <div class="card">
      <h3>2. Live Coronal SDF Slice &amp; Cycle</h3>
      <div class="sl-top"><span>Coronal Plane ($\tilde{y}$ Ant→Post)</span><span class="sl-val" id="v-sl">0.50</span></div>
      <input type="range" id="sl-y" min="0" max="20" step="1" value="10" oninput="onSliceChange()" />
      <div class="sl-top" style="margin-top:8px;"><span>Reciprocal Phase ($\theta$)</span><span class="sl-val" id="v-th">0°</span></div>
      <input type="range" id="sl-th" min="0" max="360" step="10" value="0" oninput="render2D()" />
      <div class="sl-top" style="margin-top:8px;"><span>Peak Swelling Amplitude ($a$)</span><span class="sl-val" id="v-amp">1.60 mm</span></div>
      <input type="range" id="sl-amp" min="0" max="2.6" step="0.1" value="1.6" oninput="render2D()" />
      <div class="btn-row">
        <button class="btn btn-blue" id="btn-anim" onclick="toggleAnim()">▶ Play Cycle</button>
        <button class="btn" onclick="setPhase(0)">0° R-Peak</button>
        <button class="btn" onclick="setPhase(180)">180° L-Peak</button>
      </div>
    </div>
    <div class="card">
      <h3>3. Reading the 2D SDF Cross-Section</h3>
      <p style="font-size:11px;color:#334155;margin:0;">
        <b>Blue ($\phi &gt; 0$):</b> Open airway lumen.<br/>
        <b>Red ($\phi &lt; 0$):</b> Mucosal wall / occluded tissue.<br/>
        <b>Solid Black Line:</b> Active airway wall ($\phi^{\text{sm}} = 0$).<br/>
        <b>Dashed Gray Line:</b> Neutral unswollen boundary ($\phi^{(0)} = 0$).
      </p>
    </div>
    """
    s5_viewports = r"""
      <div class="vp" id="vp5-3d" style="flex:1.15;border-right:1px solid #e2e8f0;"></div>
      <div class="vp" id="vp5-2d" style="flex:0.85;padding:6px;"></div>
    """
    s5_math = r"""
      <div><span class="lib-tag">scikit-learn NMF (NNDSVDA + CD)</span><span class="lib-tag">Custom Balanced NMF &amp; Implicit SDF</span></div>
      <p>Mirror-pooling all 146 cavity collapse maps ($\mathbf{X}_{\text{pool}} \in \mathbb{R}_{\ge 0}^{146 \times 1{,}008}$) with unsupervised damped column-RMS balancing ($\gamma = 0.70$) and guarded elastic-net NMF discovers 4 balanced spatial zones with zero anatomical rules:</p>
      $$\tilde{X}^{\text{bal}}_{s,p} = \frac{X^{\text{pool}}_{s,p}}{\max(\text{RMS}_p, \tau)^{\gamma}}, \qquad \min_{\mathbf{W},\mathbf{H}\ge 0}\;\frac{1}{2}\sum_{s=1}^{2N}\sum_{p=1}^{M'_R}\!\left(\tilde{X}^{\text{bal}}_{s,p} - \sum_{k=1}^{K} W_{s,k} H_{k,p}\right)^2 + \alpha_W\mathcal{R}_\rho(\mathbf{W}) + \alpha_H\mathcal{R}_\rho(\mathbf{H})$$
      <p>Sharp 3-NN Gaussian projection ($\sigma = 1.80\text{ mm}$) maps $\mathbf{H}$ onto the 3D SDF grid ($\mathcal{W}_{d,k,\mathbf{i}}$), where phase-modulated subtraction opens watertight perforations wherever $\phi^{\text{sm}}$ drops below zero:</p>
      $$\phi^{\text{sm}}_{d,\mathbf{i}}(\theta,\mathbf{a}) = \mathcal{S}_6\!\left(\phi^{(0)}_{d,\mathbf{i}} - \sum_{k=1}^{K} a_k\,\frac{1\pm\cos\theta}{2}\,\mathcal{W}_{d,k,\mathbf{i}}\right), \qquad \hat{M}_{d,\mathbf{i}} = \mathbb{I}\!\left[\phi^{\text{sm}}_{d,\mathbf{i}} > 0\right]$$
    """
    s5_js = r"""
    let stdM = {}, sliceCache = {}, animT = null;
    const nSel = document.getElementById("n-view");
    DATA.nmf_labels.forEach((lb, k) => { const op = document.createElement("option"); op.value = String(k); op.textContent = `Solo: ${lb}`; nSel.appendChild(op); });

    async function initS5() {
      for (const d of ["right","left","pharynx"]) stdM[d] = await decMesh(DATA.std_meshes[d]);
      await onSliceChange();
    }
    async function getSlice(idx) {
      if (sliceCache[idx]) return sliceCache[idx];
      const s = DATA.slices[idx], nz = DATA.z_grid.length, nx = DATA.x_grid.length;
      const [prB, plB, ...wBs] = await Promise.all([gunzip(s.pr), gunzip(s.pl), ...s.wr.map(gunzip), ...s.wl.map(gunzip)]);
      const toF = (b, sc) => { const a = new Int8Array(b), o = new Float32Array(a.length); for (let i=0;i<a.length;i++) o[i]=a[i]*sc; return o; };
      const toU = b => { const a = new Uint8Array(b), o = new Float32Array(a.length); for (let i=0;i<a.length;i++) o[i]=a[i]/255; return o; };
      const K = DATA.nmf_k;
      const obj = {
        y_mm: s.y_mm, y_norm: s.y_norm, nz, nx,
        pr: toF(prB, 3.5/127), pl: toF(plB, 3.5/127),
        wr: wBs.slice(0, K).map(toU), wl: wBs.slice(K).map(toU)
      };
      sliceCache[idx] = obj;
      return obj;
    }
    function render3D() {
      if (!stdM.right) return;
      const mode = nSel.value, sl = DATA.slices[+document.getElementById("sl-y").value];
      const trs = []; let barShown = false;
      for (const d of ["right","left"]) {
        const m = stdM[d], wn = DATA.vert_wn[d], nv = m.x.length;
        const tr = { type:"mesh3d", name:d, x:m.x, y:m.y, z:m.z, i:m.i, j:m.j, k:m.k, flatshading:false, lighting:LT, hoverinfo:"skip" };
        if (mode === "all") {
          const domId = new Float32Array(nv);
          for (let i = 0; i < nv; i++) {
            let bestK = 0, bestV = 0.30;
            for (let k = 0; k < DATA.nmf_k; k++) { if (wn[k][i] > bestV) { bestV = wn[k][i]; bestK = k + 1; } }
            domId[i] = bestK;
          }
          tr.intensity = domId; tr.cmin = 0; tr.cmax = 4;
          tr.colorscale = [[0,"#e2e8f0"],[0.25,"#a855f7"],[0.50,"#06b6d4"],[0.75,"#f97316"],[1,"#ef4444"]];
          tr.showscale = !barShown;
          if (!barShown) { tr.colorbar = { title:"NMF Zone", tickvals:[0,1,2,3,4], ticktext:["Base","NMF-1","NMF-2","NMF-3","NMF-4"], len:0.6, thickness:14 }; barShown = true; }
        } else {
          const k = +mode;
          tr.intensity = wn[k]; tr.cmin = 0; tr.cmax = 1;
          tr.colorscale = [[0,"#e2e8f0"],[0.4,"#fbbf24"],[0.75,"#f97316"],[1,"#b91c1c"]];
          tr.showscale = !barShown;
          if (!barShown) { tr.colorbar = { title:`NMF-${k+1}<br>Weight`, len:0.6, thickness:14 }; barShown = true; }
        }
        trs.push(tr);
      }
      const mp = stdM.pharynx;
      trs.push({ type:"mesh3d", name:"Pharynx", x:mp.x, y:mp.y, z:mp.z, i:mp.i, j:mp.j, k:mp.k, color:"#cbd5e1", opacity:0.65, flatshading:false, lighting:LT, hoverinfo:"skip", showlegend:false });
      // Cyan translucent cutting plane at current Y station
      const xg = DATA.x_grid, zg = DATA.z_grid, yv = sl.y_mm;
      trs.push({
        type:"mesh3d", name:`Coronal Slice (ỹ=${sl.y_norm})`,
        x:[xg[0], xg[xg.length-1], xg[xg.length-1], xg[0]],
        y:[yv, yv, yv, yv],
        z:[zg[0], zg[0], zg[zg.length-1], zg[zg.length-1]],
        i:[0,0], j:[1,2], k:[2,3], color:"#06b6d4", opacity:0.25, hoverinfo:"skip"
      });
      Plotly.react("vp5-3d", trs, makeSceneLayout({ eye: { x: 1.70, y: -0.95, z: 0.28 } }, "s5"), { displayModeBar: true, responsive: true });
    }
    async function render2D() {
      const idx = +document.getElementById("sl-y").value, sd = await getSlice(idx);
      const deg = +document.getElementById("sl-th").value, amp = +document.getElementById("sl-amp").value;
      const rad = deg * Math.PI / 180, fR = 0.5*(1+Math.cos(rad)), fL = 0.5*(1-Math.cos(rad));
      document.getElementById("v-sl").textContent  = `${sd.y_norm.toFixed(2)} (Y=${sd.y_mm} mm)`;
      document.getElementById("v-th").textContent  = `${deg}°`;
      document.getElementById("v-amp").textContent = `${amp.toFixed(2)} mm`;
      const mode = nSel.value, K = DATA.nmf_k, nz = sd.nz, nx = sd.nx;
      const zAct = [], zNeu = [];
      for (let iz = 0; iz < nz; iz++) {
        const rAct = new Array(nx), rNeu = new Array(nx);
        for (let ix = 0; ix < nx; ix++) {
          const p = iz * nx + ix;
          let erR = 0, erL = 0;
          if (mode === "all") { for (let k=0;k<K;k++) { erR += amp*fR*sd.wr[k][p]; erL += amp*fL*sd.wl[k][p]; } }
          else { const k = +mode; erR = amp*fR*sd.wr[k][p]; erL = amp*fL*sd.wl[k][p]; }
          rNeu[ix] = Math.max(sd.pr[p], sd.pl[p]);
          rAct[ix] = Math.max(sd.pr[p] - erR, sd.pl[p] - erL);
        }
        zNeu.push(rNeu); zAct.push(rAct);
      }
      Plotly.react("vp5-2d", [
        {
          type:"heatmap", x:DATA.x_grid, y:DATA.z_grid, z:zAct, zmin:-2.5, zmax:2.5,
          colorscale:[[0,"#991b1b"],[0.35,"#fca5a5"],[0.5,"#ffffff"],[0.65,"#93c5fd"],[1,"#1d4ed8"]],
          colorbar:{ title:"SDF φ<br>[mm]", len:0.75, thickness:13 }, hovertemplate:"X=%{x}mm, Z=%{y}mm<br>φ=%{z:.2f} mm<extra></extra>"
        },
        {
          type:"contour", x:DATA.x_grid, y:DATA.z_grid, z:zNeu, showscale:false,
          contours:{ start:0, end:0, size:1, coloring:"lines" }, line:{ color:"#475569", width:1.6, dash:"dot" }, hoverinfo:"skip"
        },
        {
          type:"contour", x:DATA.x_grid, y:DATA.z_grid, z:zAct, showscale:false,
          contours:{ start:0, end:0, size:1, coloring:"lines" }, line:{ color:"#0f172a", width:2.5 }, hoverinfo:"skip"
        }
      ], {
        title: { text: `Coronal SDF Slice (ỹ=${sd.y_norm}) | θ=${deg}° (R:${(100*fR).toFixed(0)}% / L:${(100*fL).toFixed(0)}%)`, font: { size: 12.5 } },
        margin: { l: 48, r: 16, t: 38, b: 44 }, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
        xaxis: { title: "X: Right ← Septum → Left [mm]" },
        yaxis: { title: "Z (Inf → Sup) [mm]", scaleanchor: "x", scaleratio: 1 }
      }, { displayModeBar: true, responsive: true });
      document.getElementById("top-status").textContent = `Coronal ỹ=${sd.y_norm} | θ=${deg}° | Amp=${amp.toFixed(1)} mm`;
    }
    async function onSliceChange() { render3D(); await render2D(); }
    function renderStage() { render3D(); render2D(); }
    function setPhase(deg) { stopAnim(); document.getElementById("sl-th").value = deg; render2D(); }
    function toggleAnim() {
      if (animT) { stopAnim(); return; }
      document.getElementById("btn-anim").textContent = "❚❚ Pause";
      animT = setInterval(() => { document.getElementById("sl-th").value = (+document.getElementById("sl-th").value + 15) % 360; render2D(); }, 180);
    }
    function stopAnim() { if (animT) { clearInterval(animT); animT = null; } document.getElementById("btn-anim").textContent = "▶ Play Cycle"; }
    function resizePlots() { Plotly.Plots.resize("vp5-3d"); Plotly.Plots.resize("vp5-2d"); }
    initS5();
    """
    write_explainer_html(
        "05_stage_nmf_sdf_cycle.html",
        "Stage 5: Unsupervised NMF-4 Zones & Live Coronal SDF",
        "Visualizing Data-Driven Compartments & Implicit Zero-Isosurface Erosion",
        s5_sidebar, s5_viewports,
        "Mirror-Pooled Landmark NMF & Implicit SDF Cycle Erosion (Script 03)", s5_math, s5_js,
        s5_payload
    )

print("\n[DONE] All enabled seminar explainer HTMLs saved to:", OUT_DIR)
