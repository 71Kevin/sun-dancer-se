"""Carries the finished UBE pieces of Sun Dancer over to CBBE 3BA (runs inside Blender).

  blender --background --factory-startup --python tools/build_3ba.py -- <work> <out> <parts.pkl>

<parts.pkl> is written by tools/build_meshes.py when MK_SAVE_PARTS names it: every piece fitted to UBE, with its
texture islands. The pieces are converted the way a conversion in Outfit Studio does it, with UBE's own conversion
reference ("3BA to UBE 2.0" from the UBE 2.0 page, in <work>\\refs\\ube_convref: UBE's topology, whose base shape is the
3BA body and whose slider "3ba" turns it into UBE):
- correspondence: each point of the UBE body has its place on the 3BA body (the reference's base under it);
- geometry: every garment vertex moves by the UBE->3BA displacement under it, smoothed over the item; rigid pieces
  (gold, coins, medallions) move as a whole; the cloth physics chains move with their cloth;
- bone weights: the garment's own weighting (panels without thighs, the belt's smoothed weights, rigid rings, chains)
  plus the difference between the 3BA and the UBE skin weights under it; at most 4 bones per vertex. The Sandals take
  their weights from the 3BA body and CBBE's feet directly;
- slider data: 3BA's sliders from the 3BA body under each vertex, smoothed over the item, kept in front of the body
  slider by slider (the intimate sliders as an envelope on the briefs and loincloths), then fitted sample by sample to
  the installed 3BA presets (mk_conform), like the UBE pieces;
- the Wrap's skin is the 3BA body itself (3BA, 3BA_Vagina, 3BA_Anus) trimmed under the cups and pulled in where a
  preset would push it through; the Sheer Wrap keeps the whole body; the Sandals carry CBBE's feet.
The islands and uvs are the UBE pieces' own: one set of textures serves both bodies.

Writes <out>\\data\\meshes\\Tinesh\\SunDancer (the 3BA meshes, the ground models and the circlet for both bodies),
<out>\\data\\CalienteTools\\BodySlide (ShapeData "Sun Dancer 3BA", projects "Sun Dancer 3BA - ...", group "Sun Dancer
3BA", also listed in the "3BA" and "CBBE" groups) and the 3BA items into <out>\\meshes_report.json ("bodies")."""
import json
import os
import pickle
import sys
import time

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
_argv = sys.argv[sys.argv.index("--") + 1:]
WORK, OUT, PARTS = _argv[0], _argv[1], _argv[2]
sys.argv = sys.argv[:sys.argv.index("--") + 1] + [WORK, OUT]
import build_meshes as B  # noqa: E402
import mk_blend  # noqa: E402
import mk_bs  # noqa: E402
import mk_conform as MC  # noqa: E402
import mk_export  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import mk_nif  # noqa: E402
import mk_preset  # noqa: E402
import piece_wrap  # noqa: E402
import mk_rigid as rigid  # noqa: E402

REF3 = os.path.join(WORK, "ref_3ba")
CONV = os.path.join(WORK, "refs", "ube_convref", "3BA to UBE 2.0")
BODY3 = ("3BA", "3BA_Vagina", "3BA_Anus")
MESH_REL = "Tinesh\\SunDancer"
MESH_DIR = os.path.join(OUT, "data", "meshes", "Tinesh", "SunDancer")
SHAPEDATA = os.path.join(B.BS_DIR, "ShapeData", "Sun Dancer 3BA")
GROUP = "Sun Dancer 3BA"
INTIMATE_ITEMS = ("briefs", "loincloth", "loinclothnobriefs", "sheerbriefs", "sheerloincloth", "sheerloinclothnobriefs")
SANDALS = ("sandals", "goldsandals")     # carry the feet (round 8: the Golden Sandals too)
log = B.log


# ---------------------------------------------------------------- correspondence
def correspondence(ube):
    """UBE->3BA displacement of every (welded) UBE body vertex, from UBE's conversion reference."""
    nif = mk_nif.NifFile(CONV + ".nif")
    sh = [mk_nif.read_shape(s) for s in nif.shapes if s.name == "3BA to UBE"][0]
    idx, d = mk_bs.read_osd(CONV + ".osd")["3BA to UBE3ba"]
    base = np.asarray(sh["v"], dtype=np.float64)
    us = base.copy()
    us[idx] += d
    t = np.asarray(sh["t"])
    loc, _, face, _ = mk_blend.nearest(mk_blend.bvh(us, t), ube.v)
    tri = t[face]
    bc = mk_blend.barycentric(loc, us[tri[:, 0]], us[tri[:, 1]], us[tri[:, 2]])
    p3 = np.einsum("nk,nkd->nd", bc, base[tri]) + (ube.v - loc)
    disp = p3 - ube.v
    # a little smoothing over the body (the reference's triangles are not UBE's; its genitals are 3BA's)
    disp = mk_geom.smooth(disp, mk_geom.neighbor_pairs(ube.t, len(ube.v)), 6, 0.5)
    log("correspondence: UBE->3BA displacement median %.2f, 99%% %.2f, max %.2f"
        % tuple(np.percentile(np.linalg.norm(disp, axis=1), [50, 99, 100])))
    return disp


class Field:
    """The UBE->3BA displacement as a smooth field in space: at any point, the Gaussian-weighted mean of the body
    vertices' displacements around it. Every item is moved by the same field, so pieces worn over one another (the
    loincloth's belt over the briefs, the collar over the halter, the fringe on the cups) keep their gaps; a piece
    smoothed on its own drifted against its neighbours."""

    def __init__(self, ube, disp, sigma=1.2, k=48):
        from mathutils.kdtree import KDTree
        self.kd = KDTree(len(ube.v))
        for i, x in enumerate(ube.v.tolist()):
            self.kd.insert(x, i)
        self.kd.balance()
        self.disp, self.sigma, self.k = disp, sigma, k

    def __call__(self, pts):
        out = np.zeros((len(pts), 3))
        s2 = 2.0 * self.sigma ** 2
        for i, x in enumerate(np.asarray(pts, dtype=np.float64).tolist()):
            hits = self.kd.find_n(x, self.k)
            idx = np.array([h[1] for h in hits])
            d = np.array([h[2] for h in hits])
            w = np.exp(-(d - d.min()) ** 2 / s2)
            out[i] = (w[:, None] * self.disp[idx]).sum(0) / w.sum()
        return out


def body_attrs_at(ube, disp, b3):
    """3BA skin weights and slider data at the 3BA place of every UBE body vertex."""
    tri, bc, _, _, _ = b3.project(ube.v + disp)
    W = np.einsum("nk,nkb->nb", bc, b3.w[tri])
    D = np.einsum("nk,nksd->nsd", bc, b3.D[tri])
    return W, D


# ---------------------------------------------------------------- converting a piece
def thigh_free(bones):
    return np.array(["Thigh" in b for b in bones])


def convert_item(key, parts, ube, disp, b3, W3u, D3u, done, field):
    """Moves the parts of one item to the 3BA body and gives them 3BA weights and sliders (in place)."""
    todo = [p for p in parts if id(p) not in done]
    if not todo:
        return
    allv = np.concatenate([p.v for p in todo])
    off = np.cumsum([0] + [len(p.v) for p in todo[:-1]])
    allt = np.concatenate([p.t + o for p, o in zip(todo, off)])
    tri, bc, loc, nrm, dist = ube.project(allv)
    dv = field(allv)
    wv, wt, first, inv = mk_fit.welded(allv, allt)
    pairs = mk_geom.neighbor_pairs(wt, len(wv))
    Wu = np.einsum("nk,nkb->nb", bc, ube.w[tri])
    W3 = np.einsum("nk,nkb->nb", bc, W3u[tri])
    D3 = np.einsum("nk,nksd->nsd", bc, D3u[tri])
    D3 = mk_geom.smooth(D3[first].reshape(len(wv), -1), pairs, 4, 0.5).reshape((len(wv),) + D3.shape[1:])[inv]
    names3 = list(b3.slider_names)
    intim = np.array([any(k in n for k in mk_export.NO_GARMENT) for n in names3])
    allow_int = key in INTIMATE_ITEMS
    for p, o in zip(todo, off):
        sl = slice(o, o + len(p.v))
        rig = MC.is_rigid(p)
        d = dv[sl].mean(0, keepdims=True).repeat(len(p.v), 0) if rig else dv[sl]
        p.v = p.v + d
        # weights: the garment's own, plus the 3BA - UBE skin weights under it (where it lies on the body)
        if not p.shape.startswith("EV_PhysBody"):
            U = list(p.bones) + [b for b in b3.bones if b not in p.bones]
            W = np.zeros((len(p.v), len(U)))
            W[:, :len(p.bones)] = p.w
            dW = np.zeros_like(W)
            for j, b in enumerate(ube.bones):
                if b in U:
                    dW[:, U.index(b)] -= Wu[sl, j]
            for j, b in enumerate(b3.bones):
                dW[:, U.index(b)] += W3[sl, j]
            chain = np.array([b.startswith("EV ") for b in U])
            share = W[:, ~chain].sum(1) * np.clip((3.0 - dist[sl]) / 2.0, 0, 1)
            W = np.clip(W + dW * share[:, None], 0, None)
            if p.name.startswith("panel_") or p.shape.startswith("EV_PhysCloth"):
                th = thigh_free(U)
                pel = U.index("NPC Pelvis [Pelv]")
                W[:, pel] += W[:, th].sum(1)
                W[:, th] = 0.0
            W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
            if rig:
                W = np.repeat(W.mean(0, keepdims=True), len(W), 0)
            elif len(p.t):
                W, _ = mk_fit.limit_influences(W, p.t)
            used = W.max(0) > 1e-6
            used[[U.index(b) for b in p.bones if b.startswith("EV ")]] = True
            p.bones = [b for b, u in zip(U, used) if u]
            p.w = W[:, used]
        # slider data: 3BA's, from the body under the piece
        D = np.array(D3[sl], dtype=np.float64)
        if rig:
            D = np.repeat(D.mean(0, keepdims=True), len(D), 0)
        if not (allow_int and getattr(p, "keep_all_sliders", False)):
            D[:, intim] = 0.0
        elif not rig:
            D[:, intim] = 0.0      # rebuilt below as an envelope
        p.D = D.astype(np.float32)
        p.sliders = names3
    # per slider in front of the 3BA body (cloth: along its own normals; the intimate sliders as a wide envelope on
    # the briefs and loincloths)
    for p in todo:
        if MC.is_rigid(p) or p.mat == "collision" or len(p.t) == 0:
            continue
        n = mk_geom.normalize(mk_geom.smooth(mk_geom.vertex_normals(p.v, p.t),
                                             mk_geom.neighbor_pairs(p.t, len(p.v)), 6, 0.5))
        n = n * np.sign(((p.v - b3.project(p.v)[2]) * n).sum(1) + 1e-9)[:, None]
        hanging = p.name.startswith("panel_")
        D = mk_fit.garment_conform(p.v, p.D, b3, slack_margin=0.6 if hanging else 0.45, normals=n, smooth_tris=p.t,
                                   smooth_iters=120 if hanging else 40, along_normals=hanging, min_cos=0.65)
        if allow_int and getattr(p, "keep_all_sliders", False) and not hanging:
            Di = mk_fit.garment_conform(p.v, np.zeros_like(D), b3, slack_margin=0.45, normals=n, smooth_tris=p.t,
                                        smooth_iters=160, min_cos=0.65)
            D[:, intim] = Di[:, intim]
        else:
            D[:, intim] = 0.0
        p.D = D.astype(np.float32)
        p.keep_all_sliders = True
    done |= {id(p) for p in todo}


def rest_clear(parts, b3, margin=0.1, rounds=4):
    """The cloth moved out where the 3BA body comes through it at rest (3BA's nipples stand out more than UBE's under
    the cups shaped on UBE): skin points near the cloth that end up outside it push the faces they come through, the
    push spread smoothly over the cloth along its outward normals; gold left as it is. Returns the largest push."""
    # (the linen of the cups and band and its lining: the straps and the gold are left alone)
    cloth = [p for p in parts if not MC.is_rigid(p) and p.mat in ("linen", "lining")]
    if not cloth:
        return 0.0
    allv = np.concatenate([p.v for p in cloth])
    off = np.cumsum([0] + [len(p.v) for p in cloth[:-1]])
    allt = np.concatenate([p.t + o for p, o in zip(cloth, off)])
    wv, wt, first, inv = mk_fit.welded(allv, allt)
    v0 = wv.copy()
    pairs = mk_geom.neighbor_pairs(wt, len(wv))
    _, _, _, dist = mk_blend.nearest(MC.fast_bvh(wv, wt), b3.v)
    idx = np.nonzero(dist < 1.2)[0]
    if not len(idx):
        return 0.0
    skin = MC.Skin(b3.v, b3.t, b3.D, b3.slider_names).local(idx)
    x0 = np.zeros(len(b3.slider_names))
    for _ in range(rounds):
        ids, depth, hf, sn = MC.poke_test(skin, x0, MC.fast_bvh(wv, wt), exposed=False)
        ok = depth < 0.8      # (a ray back in that meets the cloth farther than that is not coming through it)
        ids, depth, hf, sn = ids[ok], depth[ok], hf[ok], sn[ok]
        if not len(ids):
            break
        need = np.zeros(len(wv))
        for c in range(3):
            np.maximum.at(need, wt[hf][:, c], depth + margin)
        g = need.copy()
        for _ in range(20):
            g = np.maximum(need, g + 0.5 * mk_geom.laplacian(g, pairs))
        n = mk_geom.normalize(mk_geom.smooth(mk_geom.vertex_normals(wv, wt), pairs, 8, 0.5))
        sd, loc, _, _ = b3.signed_distance(wv)
        n = n * np.where(((wv - loc) * n).sum(1) < 0, -1.0, 1.0)[:, None]
        wv = wv + n * g[:, None]
    dv = (wv - v0)[inv]
    for p, o in zip(cloth, off):
        p.v = p.v + dv[o:o + len(p.v)]
    return float(np.linalg.norm(wv - v0, axis=1).max())


def convert_sandals(parts, ube, disp, b3, feet3, field):
    """The Sandals sit on CBBE's feet (almost UBE's) and follow the 3BA body and the CBBE feet directly."""
    import piece_sandals
    union = piece_sandals.Union(b3, feet3)
    # (round 8) the soles are made again under CBBE's feet: the same slab (same rings, same vertex order, so the atlas
    # uv stays) with its footbed, underside, weights and slider data from the CBBE foot above it
    soles = {}
    for side in (-1, 1):
        sp, _ = piece_sandals.sole_parts(feet3, union, side)
        soles[sp.name] = sp
    for p in parts:
        if p.name in soles and len(soles[p.name].v) == len(p.v):
            s = soles[p.name]
            p.v, p.t, p.w, p.D = s.v, s.t, s.w, s.D
            p.bones, p.sliders = list(union.bones), list(union.sliders)
            p.keep_all_sliders = False
            continue
        d = field(p.v) * np.clip((p.v[:, 2] - 8.0) / 6.0, 0, 1)[:, None]
        if MC.is_rigid(p):
            d = np.repeat(d.mean(0, keepdims=True), len(d), 0)
        p.v = p.v + d
        w, D = union.bind(p.v, p.t if len(p.t) and not MC.is_rigid(p) else None)
        if MC.is_rigid(p):
            w = np.repeat(w.mean(0, keepdims=True), len(w), 0)
            D = np.repeat(D.mean(0, keepdims=True), len(D), 0)
        elif len(p.t):
            w, _ = mk_fit.limit_influences(w, p.t)
        p.w, p.D, p.bones, p.sliders = w, D, list(union.bones), list(union.sliders)
        p.keep_all_sliders = False
    return union


def move_fx(fx, ube, disp, field):
    """The physics chain bones move with their cloth."""
    out = dict(fx)
    glob = {}
    names = list(fx["globals"])
    pos = np.array([fx["globals"][n][:3, 3] for n in names])
    d = field(pos)
    for n, dd in zip(names, d):
        m = np.array(fx["globals"][n], dtype=np.float64)
        if n.startswith("EV "):
            m[:3, 3] += dd
        glob[n] = m
    out["globals"] = glob
    return out


# ---------------------------------------------------------------- the Wrap's skin
def wrap_skin(b3, cups, keep_all=False):
    """Triangles of each 3BA body shape that stay under the Wrap: all but the skin covered by the cups and band."""
    if keep_all:
        return {s: np.ones(len(b3.orig_t[s]), dtype=bool) for s in BODY3}
    covered = piece_wrap.covered_mask(b3.v, b3.n, cups)
    pairs = mk_geom.neighbor_pairs(b3.t, len(b3.v))
    free = ~covered
    lab = mk_geom.components(len(b3.v), pairs[0], pairs[1], free)
    sizes = np.bincount(lab[free], minlength=len(b3.v))
    keep = free & (sizes[lab] >= 60)
    grow = keep.copy()
    np.logical_or.at(grow, pairs[0], keep[pairs[1]])
    keep = grow
    return {s: ~(~keep)[b3.inv[b3.orig_t[s]]].all(1) for s in BODY3}, covered


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    ube = mk_fit.Body(pickle.load(open(os.path.join(B.REF, "body.pkl"), "rb")))
    ref3 = pickle.load(open(os.path.join(REF3, "body.pkl"), "rb"))
    b3 = mk_fit.Body(ref3, shape_names=BODY3)
    feet_ref3 = pickle.load(open(os.path.join(REF3, "feet.pkl"), "rb"))
    feet3 = mk_fit.Body(feet_ref3, shape_names=("Feet",))
    skel = pickle.load(open(os.path.join(B.REF, "skeleton.pkl"), "rb"))
    built, extra, layout = pickle.load(open(PARTS, "rb"))
    log("3BA body: %d verts, %d sliders, %d bones; %d items from %s"
        % (len(b3.v), len(b3.slider_names), len(b3.bones), len(built), PARTS))
    disp = correspondence(ube)
    W3u, D3u = body_attrs_at(ube, disp, b3)
    done = set()
    field = Field(ube, disp)
    for key in built:
        if key in SANDALS + ("circlet",):    # the circlet sits on the head: one model for both bodies
            continue
        convert_item(key, built[key], ube, disp, b3, W3u, D3u, done, field)
        if key in ("wrap", "sheerwrap"):
            log("%s: cloth moved out up to %.2f where the 3BA body came through at rest"
                % (key, rest_clear(built[key], b3)))
        if key == "sheerwrap":
            B.nipple_envelope(B.tested(built[key]), b3, list(b3.slider_names))
        if extra[key].get("fx"):
            extra[key] = dict(extra[key], fx=move_fx(extra[key]["fx"], ube, disp, field))
    union = None
    for key in SANDALS:          # (round 8) the Golden Sandals the same way as the Sandals
        if key in built:
            union = convert_sandals(built[key], ube, disp, b3, feet3, field)
    log("converted %.0fs" % (time.time() - t0))
    # the Wrap's skin: the 3BA body under the cups trimmed, pulled in where a preset pushes it through
    attrs3 = list(b3.slider_attrs) + [a for a in feet3.slider_attrs if a["name"] not in b3.slider_names]
    real, synth, ends = mk_preset.fit_samples(attrs3, WORK, set_filter="CBBE")    # CBBE and 3BA presets
    samples = [v for _, v in real + synth + ends]
    log("3BA body samples: %d (%d from presets, %d mixed, %d slider ends)" % (len(samples), len(real), len(synth),
                                                                             len(ends)))
    skins = {}
    if "wrap" in built:
        # (round 9: the halter straps are gold now; they still count as the Wrap's outer surface, as in UBE)
        # (round 10: the band is gold too, flagged .band; it still counts, as in UBE)
        outer = [p for p in built["wrap"] if (p.mat in ("linen", "leather") or p.name in ("halterL", "halterR") or
                                              getattr(p, "band", False))
                 and not p.name.endswith(("_in", "_rim")) and not p.name.startswith(("halter_knot", "halter_tail"))]
        keep, covered = wrap_skin(b3, outer)
        tri = np.concatenate([b3.inv[b3.orig_t[s]][keep[s]] for s in BODY3])
        kept = np.zeros(len(b3.v), dtype=bool)
        kept[np.unique(tri)] = True
        vs = np.concatenate([p.v for p in outer])
        ts = np.concatenate([p.t + o for p, o in zip(outer, np.cumsum([0] + [len(p.v) for p in outer[:-1]]))])
        cov = MC.covered(MC.Skin(b3.v, tri, b3.D, b3.slider_names), vs, ts)
        _, _, _, dist = mk_blend.nearest(mk_blend.bvh(vs, ts), b3.v)
        near = np.union1d(np.nonzero(kept & (dist < 1.2))[0], cov[kept[cov]])
        D_conf, _ = MC.conform_skin(b3, b3.D, tri, near, outer, samples, skip=mk_export.NO_GARMENT, rounds=24,
                                    log=log, label="3BA wrap skin")
        under = np.union1d(np.nonzero(kept & covered)[0], near)
        skins["wrap"] = (keep, D_conf, under)
        extra["wrap"] = dict(extra["wrap"], keep_tris=None, D_conf=D_conf, under=under)
    if "sheerwrap" in built:
        skins["sheerwrap"] = (wrap_skin(b3, None, keep_all=True), None, None)
    # sample fitting in 3BA space, like the UBE pieces
    fit = fit_3ba(built, skins, b3, feet3, samples)
    with open(os.path.join(OUT, "fit_report_3ba.json"), "w", encoding="utf-8") as f:
        json.dump(fit, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    export_3ba(built, extra, skins, ref3, b3, feet_ref3, feet3, union, skel)
    log("done %.0fs" % (time.time() - t0))


def fit_3ba(built, skins, b3, feet3, samples):
    hidden = MC.hidden_mask(b3.v, b3.tree, MC.pelvis_region(b3.v))
    body_skin = MC.Skin(b3.v, b3.t, b3.D, b3.slider_names, hidden)
    nip = [k for k, n in enumerate(b3.slider_names) if any(x in n for x in ("Nipple", "Areola"))]
    sheer_skin = MC.Skin(b3.v, b3.t, b3.D, b3.slider_names, hidden | (np.abs(b3.D[:, nip]).max((1, 2)) > 0.03))
    report = {}
    done = set()

    def nog(n):
        return any(k in n for k in mk_export.NO_GARMENT)

    def run(label, carriers, others, sk, intimate=False, nipples=False, parallel=False):  # noqa: E306
        names = list(carriers[0].sliders)
        carriers = [p for p in carriers if list(p.sliders) == names]
        allowed = [not nog(n) or (intimate and any(k in n for k in B.FIT_INTIMATE)) or
                   (nipples and any(k in n for k in ("Nipple", "Areola"))) for n in names]
        rep = MC.conform_garment(carriers, sk, samples, names, allowed, rigid=[MC.is_rigid(p) for p in carriers],
                                 parallel=parallel, log=log, label=label, spread=40 if nipples else 14)
        rep["propagated_parts"] = MC.propagate(carriers, others, names)
        report[label] = rep

    def skin_of(parts):
        gv = np.concatenate([p.v for p in parts])
        off = np.cumsum([0] + [len(p.v) for p in parts[:-1]])
        gt = np.concatenate([p.t + o for p, o in zip(parts, off)])
        names = list(parts[0].sliders)
        gD = np.concatenate(MC.columns(parts, names))
        wv, wt, first, _ = mk_fit.welded(gv, gt)
        return MC.Skin(wv, wt, gD[first], names)

    order = ["briefs", "loincloth", "loinclothnobriefs", "wrap", "navel", "sandals", "goldsandals", "bracelets",
             "armlets", "veils", "collar", "sheerbriefs", "sheerloincloth", "sheerloinclothnobriefs", "sheerwrap"]
    for key in order:
        if key not in built:
            continue
        parts = [p for p in built[key] if id(p) not in done]
        if not parts:
            continue
        carriers = B.tested(parts)
        others = [p for p in parts if p not in carriers and not p.shape.startswith("EV_PhysBody")]
        if key == "wrap":
            keep, D_conf, _ = skins["wrap"]
            tri = np.concatenate([b3.inv[b3.orig_t[s]][keep[s]] for s in BODY3])
            run("3BA Wrap vs skin", carriers, others, [MC.Skin(b3.v, tri, D_conf, b3.slider_names)])
            gold = [p for p in carriers if p.shape == "WrapGold"]
            cups = [p for p in carriers if p.shape in ("Wrap", piece_wrap.BAND_SHAPE)]     # (round 10, as in UBE)
            run("3BA Fringe vs cups", gold, [], [skin_of(cups)])
            # (round 9) the straps follow the converted, fitted cups, in front of them
            piece_wrap.attach_halter(parts)
            straps = piece_wrap.strap_carriers(carriers)     # (round 10: the sun clasps are sewn on, not fitted)
            if straps:
                run("3BA Straps vs cups", straps, [], [skin_of(cups)])
                piece_wrap.sync_clasp_beads(parts)      # (round 10) the clasps' beads move with their discs
        elif key in SANDALS:
            run("3BA %s vs body+feet" % ("Sandals" if key == "sandals" else "Golden Sandals"), carriers, others,
                [body_skin, MC.Skin(feet3.v, feet3.t, feet3.D, feet3.slider_names)])
        else:
            run("3BA %s vs body" % key, carriers, others, [body_skin], intimate=key in INTIMATE_ITEMS,
                nipples=key == "sheerwrap")
            if key == "sheerwrap":
                piece_wrap.attach_halter(parts)
                straps = piece_wrap.strap_carriers(carriers)     # (round 10: the sun clasps are sewn on)
                cups = [p for p in carriers if p.shape == "WrapSheer"]
                if straps and cups:
                    run("3BA Sheer straps vs cups", straps, [], [skin_of(cups)])
                    piece_wrap.sync_clasp_beads(parts)      # (round 10) the clasps' beads move with their discs
            if key == "collar" and "wrap" in built:
                halter = [p for p in built["wrap"] if p.shape in ("Wrap", piece_wrap.STRAPS, piece_wrap.BAND_SHAPE)]
                run("3BA Collar vs halter", [p for p in carriers if p.shape == "CollarGold"], [], [skin_of(halter)])
            briefs_key = {"loincloth": "briefs", "loinclothnobriefs": "briefs", "sheerloincloth": "sheerbriefs",
                          "sheerloinclothnobriefs": "sheerbriefs"}.get(key)
            if briefs_key in built:
                briefs = [p for p in built[briefs_key] if p.shape in ("Briefs", "BriefsSheer")]
                if briefs:
                    run("3BA %s vs briefs" % key, carriers, others, [skin_of(briefs)], intimate=True, parallel=True)
        done |= {id(p) for p in parts}
    return report


def export_3ba(built, extra, skins, ref3, b3, feet_ref3, feet3, union, skel):
    import piece_sandals
    os.makedirs(MESH_DIR, exist_ok=True)
    os.makedirs(SHAPEDATA, exist_ok=True)
    B.MESH_DIR = MESH_DIR      # write_first_person writes there
    globals_ = B.bone_globals(skel, b3, feet3)
    for res in extra.values():
        if res.get("fx"):
            globals_.update(res["fx"]["globals"])
    report = {"items": {}}
    sets, names = [], []
    for key, stem, out_name, partition, bodyslide in B.ITEMS:
        if key not in built:
            continue
        res = extra[key]
        ns = mk_export.NifSet(stem, out_name, partition, globals_)
        if res.get("fx"):
            ns.nodes = [(n, parent, globals_[n]) for n, parent in res["fx"]["hierarchy"]]
            ns.root_extras.append((B.SMP_KEY, "meshes\\%s\\%s.xml" % (MESH_REL, out_name)))
            with open(os.path.join(MESH_DIR, out_name + ".xml"), "w", encoding="utf-8", newline="\r\n") as f:
                f.write(res["fx"]["xml"])
        slider_attrs = list(b3.slider_attrs)
        if key in ("wrap", "sheerwrap"):
            keep, D_conf, under = skins[key]
            for s in BODY3:
                bdata, bsh = mk_export.body_shape_data(ref3, b3, keep[s], shape=s, D_weld=D_conf, changed=under)
                ns.add_shape(s, bdata, shader=bsh["shader"], textures=bsh["textures"], keep_all=True, partition=32)
                if s == "3BA" and key == "wrap":
                    full, fsh = mk_export.body_shape_data(ref3, b3, np.ones(len(ref3["shapes"][s]["t"]), bool), shape=s)
                    B.write_first_person(full, fsh, globals_)
            have = {a["name"] for a in slider_attrs}
            slider_attrs += [a for a in b3.uv_attrs if a["name"] not in have]
        if key in SANDALS:
            sdata, ssh, sattrs = piece_sandals.feet_skin(feet_ref3, feet3)
            ns.add_shape("Feet", sdata, shader=ssh["shader"], textures=ssh["textures"], keep_all=True)
            have = {a["name"] for a in slider_attrs}
            slider_attrs += [a for a in sattrs if a["name"] not in have and a.get("uv") != "true"]
        for name, group in B.group_by_shape(built[key]):
            bones = union.bones if key in SANDALS else None
            data = mk_export.merge_parts(group, bones)
            data["w"], data["D"] = mk_fit.weld_attributes(data["v"], [data["w"], data["D"]])
            ns.add_shape(name, data, B.shader_for(group), extras=res.get("extras", {}).get(name, ()))
        if bodyslide:
            ns.write_shapedata(SHAPEDATA)
            ns.write_meshes(MESH_DIR, "%s\\%s.tri" % (MESH_REL, out_name), slider_attrs)
            title = "Sun Dancer 3BA - %s" % B.TITLES.get(stem, stem)
            sets.append(ns.slider_set(title, GROUP, "meshes\\" + MESH_REL, slider_attrs))
            names.append(title)
        else:
            ns.write_single(os.path.join(MESH_DIR, "%s.nif" % out_name))
        allv = np.concatenate([s["data"]["v"] for s in ns.shapes if s["name"] not in BODY3 + ("Feet",)])
        heavy = ("wrap", "loincloth", "loinclothnobriefs", "sheerwrap", "sheerloincloth", "sheerloinclothnobriefs")
        report["items"][key] = {"shapes": {s["name"]: [len(s["data"]["v"]), len(s["data"]["t"])] for s in ns.shapes},
                                "sliders": {s["name"]: len(s["diffs"]) for s in ns.shapes},
                                "bounds": rigid.bounds(allv),
                                "gnd": B.write_gnd(os.path.join(MESH_DIR, "%s_gnd.nif" % out_name), built[key],
                                                   1.5 if key in heavy else 1.0, "SunDancer%sGnd" % stem)}
        log("3BA %s exported" % key)
    if sets:
        mk_bs.write_osp(os.path.join(B.BS_DIR, "SliderSets", "Sun Dancer 3BA.osp"), sets)
        mk_bs.write_groups(os.path.join(B.BS_DIR, "SliderGroups", "Sun Dancer 3BA.xml"),
                           {GROUP: names, "3BA": names, "CBBE": names})
    path = os.path.join(OUT, "meshes_report.json")
    rep = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"items": {}}
    rep["items_3ba"] = report["items"]
    rep["bodies"] = ["3ba", "ube"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
