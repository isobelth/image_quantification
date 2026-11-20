"""
Vascular network morphology from confocal stacks (LIF).

Pipeline per image
------------------
1. Load one timepoint / channel from a .lif series  -> ZYX stack + voxel size (um)
2. 2D: max-intensity projection -> gaussian -> threshold -> clean mask
3. Skeletonise, prune short spurs, build a node/branch graph
4. Metrics: vessel area fraction, skeleton length, nodes, junction connectivity,
   vessel diameter, pores, lacunarity
5. Optional 3D: resample to isotropic voxels, segment + skeletonise in 3D,
   vessel cross-sectional area (pi * r^2 from the distance transform on the skeleton)
6. A minimal image QC figure per image (MIP / segmentation / skeleton / pores);
   all metrics go to the results CSV, plus a group summary plot

Only needs numpy / scipy / scikit-image / matplotlib / pandas / liffile / tifffile.

Notes on definitions
--------------------
- Nodes: junction nodes (clusters of skeleton px with >= 3 neighbours) + end points.
- Junction connectivity: mean number of branches meeting at a junction node.
- Vessel diameter: 2 x Euclidean distance transform sampled on the skeleton.
  "length weighted" = mean over skeleton px; "per branch" = median of branch means.
- Pores: background regions enclosed by vessels. Pores touching the image border
  are truncated, so they're excluded from the counts/areas (but shown in QC).
- Lacunarity: gliding-box lacunarity of the vessel mask, L(r) = E[M^2] / E[M]^2
  for box side r; "lacunarity_mean" is the mean over the box sizes used
  (same idea as AngioTool's mean lacunarity). Higher = more heterogeneous gaps.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
import itertools
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi
from skimage import filters, morphology, measure, segmentation
from skimage.morphology import skeletonize


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    timepoint: int = 0
    channel: int = 0
    smooth_sigma_um: float = 6.8        # ~3 px at 2.27 um/px (matches sigma=3 used before)
    threshold: str | float = "multiotsu"  # "multiotsu" (3 classes, top 2 positive), "li", "otsu", "triangle" or a fixed intensity
    min_object_um2: float = 2000.0      # drop specks smaller than this
    fill_holes_um2: float = 200.0       # fill holes in vessels smaller than this
    prune_spur_um: float = 20.0         # remove terminal branches shorter than this
    merge_junctions_um: float = 30.0    # junctions joined by a branch shorter than this count as one
                                        # (skeletonize splits 4-way crossings into two 3-way ones)
    min_pore_um2: float = 200.0         # ignore pores smaller than this
    lacunarity_box_px: tuple = (2, 4, 8, 16, 32, 64, 128)
    run_3d: bool = False
    min_object_um3: float = 20000.0


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def iter_lif_images(lif_path, timepoint=0, channel=0, name_filter=None):
    """Yield (name, zyx array, (z_um, y_um, x_um)) for every series in a .lif."""
    from liffile import LifFile

    with LifFile(lif_path) as lif:
        for im in lif.images:
            if name_filter and not re.search(name_filter, im.name):
                continue
            dims = tuple(im.dims)
            data = im.asarray()
            idx = []
            for d in dims:
                if d == "T":
                    idx.append(timepoint)
                elif d == "C":
                    idx.append(channel)
                elif d in "ZYX":
                    idx.append(slice(None))
                else:
                    idx.append(0)
            stack = data[tuple(idx)]
            if "Z" not in dims:
                stack = stack[None]
            spacing = tuple(_coord_step_um(im.coords, ax) for ax in "ZYX")
            yield im.name, np.asarray(stack), spacing


def _coord_step_um(coords, ax):
    c = coords.get(ax)
    if c is None or len(c) < 2:
        return 1.0
    return float(np.mean(np.diff(c)) * 1e6)  # metres -> um


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def _threshold(img, method):
    if isinstance(method, (int, float)):
        return float(method)
    if method == "multiotsu":
        # 3 classes; top two classes are positive -> cut at the lower threshold
        return float(filters.threshold_multiotsu(img, classes=4)[1])
    return {"li": filters.threshold_li,
            "otsu": filters.threshold_otsu,
            "triangle": filters.threshold_triangle,
            "minimum": filters.threshold_minimum,
            "mean": filters.threshold_mean}[method](img)


def segment(img, spacing, p: Params, min_size_um=None):
    """Gaussian smooth (physical sigma) -> threshold -> remove specks / fill small holes.
    Works for 2D (spacing=(y,x)) or 3D (spacing=(z,y,x))."""
    img = img.astype(np.float32)
    sigma_px = [p.smooth_sigma_um / s for s in spacing]
    smooth = filters.gaussian(img, sigma=sigma_px, preserve_range=True)
    thr = _threshold(smooth, p.threshold)
    mask = smooth > thr
    px_size = float(np.prod(spacing))
    min_size_um = p.min_object_um2 if min_size_um is None else min_size_um
    mask = morphology.remove_small_objects(mask, max_size=int(min_size_um / px_size))
    if img.ndim == 2:
        mask = morphology.remove_small_holes(mask, max_size=int(p.fill_holes_um2 / px_size))
    return mask, smooth, thr


# --------------------------------------------------------------------------- #
# Skeleton graph (nD, no skan dependency)
# --------------------------------------------------------------------------- #
def _offsets(ndim):
    return [o for o in itertools.product((-1, 0, 1), repeat=ndim) if any(o)]


def _shift(arr, off, fill=0):
    """out[x] = arr[x + off] (zero padded)."""
    out = np.full_like(arr, fill)
    src = tuple(slice(max(o, 0), arr.shape[i] + min(o, 0)) for i, o in enumerate(off))
    dst = tuple(slice(max(-o, 0), arr.shape[i] + min(-o, 0)) for i, o in enumerate(off))
    out[dst] = arr[src]
    return out


def skeleton_graph(skel, spacing, merge_junctions_um=0.0):
    """Wrapper: optionally fold short junction-junction branches into the junctions."""
    g = _skeleton_graph(skel, spacing)
    total_length = float(g["branches"]["length_um"].sum())  # unaffected by merging
    if merge_junctions_um > 0:
        b = g["branches"]
        short = b.loc[(b.n_junctions == 2) & (b.length_um < merge_junctions_um), "branch"]
        if len(short):
            extra = np.isin(g["br_lab"], short.to_numpy())
            g = _skeleton_graph(skel, spacing, extra_junction=extra)
    g["total_length_um"] = total_length
    return g


def _skeleton_graph(skel, spacing, extra_junction=None):
    """Decompose a skeleton into junction nodes, end points and branches.

    Returns dict with label images and per-branch / per-junction tables.
    """
    skel = skel.astype(bool)
    nd = skel.ndim
    spacing = np.asarray(spacing, float)
    full = np.ones((3,) * nd, bool)

    nb = ndi.convolve(skel.astype(np.uint8), full.astype(np.uint8), mode="constant") - 1
    nb = np.where(skel, nb, 0)
    endpoints = skel & (nb == 1)
    junction_px = skel & (nb >= 3)
    if extra_junction is not None:
        junction_px |= extra_junction & skel

    junc_lab, n_junc = ndi.label(junction_px, structure=full)
    branch_px = skel & ~junction_px
    br_lab, n_br = ndi.label(branch_px, structure=full)

    # ---- branch lengths: within-branch steps (each pair once) + step into junction
    length = np.zeros(n_br + 1)
    offs = _offsets(nd)
    half = [o for o in offs if o > tuple(0 for _ in o)]  # lexicographically positive half
    for o in half:
        d = np.sqrt(np.sum((np.array(o) * spacing) ** 2))
        sh = _shift(br_lab, o)
        m = (br_lab > 0) & (sh == br_lab)
        length += d * np.bincount(br_lab[m], minlength=n_br + 1)
    # branch px -> nearest adjacent junction px (min distance, once per branch px)
    to_junc = np.full(skel.shape, np.inf)
    pairs = set()
    for o in offs:
        d = np.sqrt(np.sum((np.array(o) * spacing) ** 2))
        shj = _shift(junc_lab, o)
        m = (br_lab > 0) & (shj > 0)
        to_junc[m] = np.minimum(to_junc[m], d)
        pairs.update(zip(br_lab[m].tolist(), shj[m].tolist()))
    fin = np.isfinite(to_junc)
    length += np.bincount(br_lab[fin], weights=to_junc[fin], minlength=n_br + 1)
    # single-pixel branches with no neighbours inside the branch still have ~0 length,
    # that's fine: they're tiny connectors between junction clusters.

    # ---- junction degree = number of distinct branches touching each junction cluster
    degree = np.zeros(n_junc + 1, int)
    br_n_junc = np.zeros(n_br + 1, int)
    for b, j in pairs:
        degree[j] += 1
        br_n_junc[b] += 1
    br_has_end = np.zeros(n_br + 1, bool)
    br_has_end[np.unique(br_lab[endpoints & (br_lab > 0)])] = True

    branches = pd.DataFrame({
        "branch": np.arange(1, n_br + 1),
        "length_um": length[1:],
        "n_junctions": br_n_junc[1:],
        "terminal": br_has_end[1:],
    })
    junctions = pd.DataFrame({"junction": np.arange(1, n_junc + 1), "degree": degree[1:]})
    return dict(skel=skel, endpoints=endpoints, junction_px=junction_px,
                junc_lab=junc_lab, br_lab=br_lab, branches=branches, junctions=junctions)


def prune_spurs(skel, spacing, max_len_um, n_iter=3):
    """Iteratively remove terminal branches shorter than max_len_um that hang off a
    junction (isolated fragments are kept; remove them with min_object instead)."""
    skel = skel.copy()
    for _ in range(n_iter):
        g = skeleton_graph(skel, spacing)
        b = g["branches"]
        drop = b.loc[b.terminal & (b.n_junctions == 1) & (b.length_um < max_len_um), "branch"]
        if drop.empty:
            break
        skel[np.isin(g["br_lab"], drop.to_numpy())] = False
        skel = skeletonize(skel)  # tidy the junction left behind
    return skel


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def lacunarity(mask, box_sizes):
    """Gliding-box lacunarity L(r) = E[M^2]/E[M]^2 for each box side r (px)."""
    m = mask.astype(np.float64)
    ii = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    out = {}
    for r in box_sizes:
        if r >= min(m.shape):
            continue
        s = ii[r:, r:] - ii[:-r, r:] - ii[r:, :-r] + ii[:-r, :-r]
        mu = s.mean()
        out[r] = float((s ** 2).mean() / mu ** 2) if mu > 0 else np.nan
    return out


def pores(mask, spacing, min_pore_um2):
    """Label background regions; returns (label img, table, interior label ids)."""
    px_area = spacing[0] * spacing[1]
    bg = ~mask
    lab = measure.label(bg, connectivity=1)  # 4-conn bg pairs with 8-conn vessels
    lab = morphology.remove_small_objects(lab, max_size=int(min_pore_um2 / px_area))
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    props = measure.regionprops_table(lab, properties=("label", "area"))
    df = pd.DataFrame(props)
    df["area_um2"] = df["area"] * px_area
    df["eq_diameter_um"] = 2 * np.sqrt(df["area_um2"] / np.pi)
    df["touches_border"] = df["label"].isin(border)
    return lab, df


def graph_metrics(g, dist_um, prefix=""):
    skel = g["skel"]
    br, jn = g["branches"], g["junctions"]
    diam_px = 2 * dist_um[skel]
    br_lab = g["br_lab"]
    if br_lab.max() > 0:
        br_mean_d = ndi.mean(2 * dist_um, labels=br_lab, index=br["branch"].to_numpy())
    else:
        br_mean_d = np.array([])
    n_end = int(g["endpoints"].sum())
    n_j = len(jn)
    return {
        f"{prefix}total_skeleton_length_um": g.get("total_length_um", float(br["length_um"].sum())),
        f"{prefix}n_nodes": n_j + n_end,
        f"{prefix}n_junctions": n_j,
        f"{prefix}n_endpoints": n_end,
        f"{prefix}n_branches": len(br),
        f"{prefix}mean_branch_length_um": float(br["length_um"].mean()) if len(br) else np.nan,
        f"{prefix}junction_connectivity_mean": float(jn["degree"].mean()) if n_j else np.nan,
        f"{prefix}vessel_diameter_mean_um": float(diam_px.mean()) if diam_px.size else np.nan,
        f"{prefix}vessel_diameter_median_um": float(np.median(diam_px)) if diam_px.size else np.nan,
        f"{prefix}vessel_diameter_branch_median_um": float(np.median(br_mean_d)) if br_mean_d.size else np.nan,
    }


@dataclass
class Result:
    name: str
    metrics: dict
    images: dict = field(repr=False)
    tables: dict = field(repr=False)


def analyse_2d(stack, spacing_zyx, p: Params, name=""):
    sp = spacing_zyx[1:]
    mip = stack.max(axis=0)
    mask, smooth, thr = segment(mip, sp, p)
    skel = skeletonize(mask)
    skel = prune_spurs(skel, sp, p.prune_spur_um)
    g = skeleton_graph(skel, sp, p.merge_junctions_um)
    dist = ndi.distance_transform_edt(mask, sampling=sp)
    plab, pdf = pores(mask, sp, p.min_pore_um2)
    inner = pdf[~pdf.touches_border]
    lac = lacunarity(mask, p.lacunarity_box_px)

    fov_um2 = mask.size * sp[0] * sp[1]
    m = {
        "name": name,
        "pixel_um": sp[1],
        "threshold": thr,
        "vessel_area_fraction": float(mask.mean()),
        **graph_metrics(g, dist),
        "n_pores": len(inner),
        "pores_per_mm2": len(inner) / (fov_um2 / 1e6),
        "pore_area_mean_um2": float(inner.area_um2.mean()) if len(inner) else np.nan,
        "pore_area_median_um2": float(inner.area_um2.median()) if len(inner) else np.nan,
        "pore_eq_diameter_mean_um": float(inner.eq_diameter_um.mean()) if len(inner) else np.nan,
        "lacunarity_mean": float(np.nanmean(list(lac.values()))),
        **{f"lacunarity_r{r}px": v for r, v in lac.items()},
    }
    m["skeleton_length_density_um_per_mm2"] = m["total_skeleton_length_um"] / (fov_um2 / 1e6)
    m["junctions_per_mm2"] = m["n_junctions"] / (fov_um2 / 1e6)

    images = dict(mip=mip, mask=mask, skel=skel, dist=dist, pores=plab,
                  endpoints=g["endpoints"], junc_lab=g["junc_lab"])
    tables = dict(branches=g["branches"], junctions=g["junctions"], pores=pdf, lacunarity=lac)
    return Result(name, m, images, tables)


def analyse_3d(stack, spacing_zyx, p: Params, name=""):
    """Isotropic resample (to the XY pixel size) -> 3D segment -> 3D skeleton.
    Adds cross-sectional area pi*r^2 along the skeleton."""
    iso = spacing_zyx[2]
    zoom = [s / iso for s in spacing_zyx]
    vol = ndi.zoom(stack.astype(np.float32), zoom, order=1)
    sp = (iso, iso, iso)
    mask, _, _ = segment(vol, sp, p, min_size_um=p.min_object_um3)
    skel = skeletonize(mask)
    skel = prune_spurs(skel, sp, p.prune_spur_um)
    g = skeleton_graph(skel, sp, p.merge_junctions_um)
    dist = ndi.distance_transform_edt(mask, sampling=sp)
    r = dist[skel]
    xs = np.pi * r ** 2
    m = {
        **graph_metrics(g, dist, prefix="3d_"),
        "3d_vessel_volume_fraction": float(mask.mean()),
        "3d_xs_area_mean_um2": float(xs.mean()) if xs.size else np.nan,
        "3d_xs_area_median_um2": float(np.median(xs)) if xs.size else np.nan,
    }
    images = dict(mask3d=mask, skel3d=skel, xs3d=np.where(skel, np.pi * dist ** 2, 0))
    return m, images, g


# --------------------------------------------------------------------------- #
# QC plotting
# --------------------------------------------------------------------------- #
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
JUNC_C, END_C = "#eb6834", "#2a78d6"
GROUP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _contrast(img):
    lo, hi = np.percentile(img, (1, 99.5))
    return np.clip((img - lo) / max(hi - lo, 1e-9), 0, 1)


def _node_coords(res):
    j = res.images["junc_lab"]
    jc = np.array(ndi.center_of_mass(j > 0, j, range(1, j.max() + 1))) if j.max() else np.empty((0, 2))
    ec = np.argwhere(res.images["endpoints"])
    return jc, ec


def qc_figure(res: Result, save_path=None):
    """Minimal image QC: MIP, segmentation outline, skeleton + nodes, pores.
    All numbers go to the results CSV, not the figure."""
    im, m, t = res.images, res.metrics, res.tables
    fig, a = plt.subplots(1, 4, figsize=(18, 4.8), gridspec_kw=dict(wspace=0.05))
    raw = _contrast(im["mip"])
    jc, ec = _node_coords(res)

    a[0].imshow(raw, cmap="gray"); a[0].set_title("Max projection")
    a[1].imshow(raw, cmap="gray")
    a[1].contour(im["mask"], levels=[0.5], colors=["#1baf7a"], linewidths=0.7)
    a[1].set_title("Segmentation")

    a[2].imshow(im["mask"], cmap=ListedColormap(["white", "#e9e8e4"]))
    a[2].imshow(np.where(ndi.binary_dilation(im["skel"]), 1, np.nan),
                cmap=ListedColormap([INK]), interpolation="nearest")
    a[2].scatter(jc[:, 1], jc[:, 0], s=10, c=JUNC_C, edgecolors="white", linewidths=0.5, label="junction")
    a[2].scatter(ec[:, 1], ec[:, 0], s=10, c=END_C, edgecolors="white", linewidths=0.5, label="end point")
    a[2].legend(loc="lower right", fontsize=7, framealpha=0.9)
    a[2].set_title("Skeleton + nodes")

    pl, pdf = im["pores"], t["pores"]
    rng = np.random.default_rng(0)
    lut = np.zeros((pl.max() + 1, 4))
    lut[1:, :3] = rng.uniform(0.35, 0.95, (pl.max(), 3))
    lut[1:, 3] = 1
    lut[pdf.loc[pdf.touches_border, "label"].to_numpy(), :] = [0.85, 0.85, 0.85, 1]
    a[3].imshow(np.where(im["mask"], 0.15, 1), cmap="gray", vmin=0, vmax=1)
    a[3].imshow(lut[pl])
    a[3].set_title("Pores (grey = border, excluded)")

    for ax in a:
        ax.axis("off")
        ax.title.set_fontsize(10)
    fig.suptitle(res.name, fontsize=12, color=INK, x=0.01, ha="left")
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


def summary_plot(df, group_col="group", metrics=None, save_path=None):
    """Strip + median plot of each metric per group (one small panel per metric)."""
    metrics = metrics or [
        "vessel_area_fraction", "total_skeleton_length_um", "n_nodes",
        "junction_connectivity_mean", "vessel_diameter_median_um", "n_pores",
        "pore_area_mean_um2", "lacunarity_mean",
    ]
    metrics = [c for c in metrics if c in df]
    groups = sorted(df[group_col].unique(), key=lambda s: (s != "WT", s))  # control first
    ncol = 4
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.4 * nrow), squeeze=False)
    rng = np.random.default_rng(1)
    for ax, col in zip(axs.ravel(), metrics):
        for i, gname in enumerate(groups):
            v = df.loc[df[group_col] == gname, col].dropna()
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=22,
                       color=GROUP_COLORS[i % len(GROUP_COLORS)], alpha=0.8,
                       edgecolors="white", linewidths=0.6)
            if len(v):
                ax.hlines(v.median(), i - 0.28, i + 0.28, color=INK, lw=1.5)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(col, fontsize=9, color=INK)
        _style(ax)
    for ax in axs.ravel()[len(metrics):]:
        ax.axis("off")
    fig.suptitle("Per image (dots) and median (line)", x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------- #
# Batch runner
# --------------------------------------------------------------------------- #
def default_group(name):
    """'WP_C1_TS3_p1' -> 'WP'."""
    return name.split("_")[0]


def run_pipeline(lif_paths, out_dir, p: Params = Params(), name_filter=None,
                 group_fn=default_group, save_masks=True, show=False):
    import tifffile

    out_dir = Path(out_dir)
    (out_dir / "qc").mkdir(parents=True, exist_ok=True)
    if save_masks:
        (out_dir / "masks").mkdir(exist_ok=True)

    rows = []
    for lif_path in lif_paths:
        for name, stack, spacing in iter_lif_images(lif_path, p.timepoint, p.channel, name_filter):
            print(f"{name}  {stack.shape}  voxel(um)={tuple(round(s, 3) for s in spacing)}")
            try:
                res = analyse_2d(stack, spacing, p, name)
                if p.run_3d:
                    m3, _, _ = analyse_3d(stack, spacing, p, name)
                    res.metrics.update(m3)
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                continue
            res.metrics.update(file=Path(lif_path).name, group=group_fn(name),
                               z_um=spacing[0], n_z=stack.shape[0])
            rows.append(res.metrics)
            fig = qc_figure(res, save_path=None if show else out_dir / "qc" / f"{name}.png")
            if show:
                plt.show()
            if save_masks:
                tifffile.imwrite(out_dir / "masks" / f"{name}_mask.tif",
                                 res.images["mask"].astype(np.uint8) * 255, compression="zlib")
                tifffile.imwrite(out_dir / "masks" / f"{name}_skeleton.tif",
                                 res.images["skel"].astype(np.uint8) * 255, compression="zlib")

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    first = ["name", "group", "file"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(out_dir / "vessel_morphology_results.csv", index=False)
    pd.Series(asdict(p)).to_csv(out_dir / "parameters.csv", header=["value"])
    summary_plot(df, save_path=out_dir / "summary_by_group.png")
    return df
