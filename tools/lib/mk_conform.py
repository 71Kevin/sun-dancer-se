"""Fitting garments to body presets sample by sample (runs inside Blender for the ray casts).

Per-slider fitting (mk_fit.garment_conform) keeps a garment in front of the body for each slider on its own, at
positive values. Real presets combine dozens of sliders, use some at negative values and include the intimate sliders
that garments used to leave out; in 1.0 most of the installed UBE presets pushed the skin through the briefs.

conform_garment: for every body sample (installed presets at several weights, mixes of them, each slider at the ends
of its range) the skin covered by the garment at rest is tested as the clipping test does (tools/clip_test.py): a ray
out along the skin's normal must meet the garment. Where it does not and the garment is found behind the skin, the
garment is pushed out (by the depth plus a margin) at the faces the skin went through, the push spread smoothly over
the cloth (max-preserving diffusion) or applied to a rigid piece as a whole, and written into the slider data of that
sample's active sliders: weighted minimal norm, the weight of each slider its motion of the skin there, so the
correction goes to the sliders that moved the skin and is exact for the sample. Samples are revisited until none
pokes (or the rounds run out); every change is linear slider data, like all BodySlide data.

propagate: the change of the tested surfaces (outer cloth, rims, gold) carried to the rest of the item (linings,
colliders) from the nearest tested vertex, so the layers keep their thickness."""
import numpy as np

import mk_blend
import mk_geom

POKE_MIN = 0.05
DEBUG = [0, 0] if __import__("os").environ.get("MK_FIT_DEBUG") else None
DEN_MIN = 0.02      # floor of sum a x^2 in the slider split (see conform_garment)
STEP_MAX = 1.0      # largest change of one slider's data at one vertex from one sample
SLIP_MAX = 1.0      # a poke whose ray back in meets the garment farther than this from where it covered the skin
TURN_MIN = 0.3      # ... or whose skin normal turned away from its rest direction (cos below this)
DEPTH_MAX = 3.0     # ... or deeper than this: not mended (counted apart; see conform_garment)
CAP_SCALE, CAP_ADD = 1.25, 0.05   # bound of a fitted change: CAP_SCALE x the skin's motion with that slider + CAP_ADD
FIX_MIN = 0.01      # pokes the fitting pushes out (with the margin they end about 0.05 inside)
SELF_REACH = 1.0    # a skin point whose way out meets the skin within this is hidden (slit, navel, cleft)


def fast_bvh(v, t):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(np.asarray(v, dtype=np.float64).tolist(), np.asarray(t).tolist(), all_triangles=True)


def cast(tree, origins, dirs, reach):
    """Ray casts; returns (hit face, distance, hit normal) with -1 / inf where nothing was hit."""
    n = len(origins)
    face = np.full(n, -1, dtype=np.int64)
    dist = np.full(n, np.inf)
    nrm = np.zeros((n, 3))
    o = np.asarray(origins, dtype=np.float64).tolist()
    d = np.asarray(dirs, dtype=np.float64).tolist()
    rc = tree.ray_cast
    for i in range(n):
        hit = rc(o[i], d[i], reach)
        if hit[0] is not None:
            face[i] = hit[2]
            dist[i] = hit[3]
            nrm[i] = hit[1]
    return face, dist, nrm


def columns(parts, names):
    """Slider data of parts mapped onto `names` (zero where a part has no such slider)."""
    out = []
    for p in parts:
        d = np.zeros((len(p.v), len(names), 3), dtype=np.float32)
        if p.D is not None and len(getattr(p, "sliders", ())):
            pos = {s: j for j, s in enumerate(p.sliders)}
            for k, n in enumerate(names):
                j = pos.get(n)
                if j is not None:
                    d[:, k] = p.D[:, j]
        out.append(d)
    return out


class Skin:
    """A surface tested against a garment: positions, triangles and slider data on `names`, kept only round the
    vertices under test (`idx`) and their triangles, so a sample is cheap to pose."""

    def __init__(self, v, t, D, names, hidden=None):
        self.v = np.asarray(v, dtype=np.float64)
        self.t = np.asarray(t, dtype=np.int64)
        self.D = np.asarray(D, dtype=np.float32)
        self.names = list(names)
        self.hidden = np.zeros(len(self.v), dtype=bool) if hidden is None else np.asarray(hidden, dtype=bool)

    def local(self, idx):
        inc = np.isin(self.t, idx).any(1)
        tt = self.t[inc]
        used = np.unique(np.concatenate([tt.ravel(), idx]))
        remap = -np.ones(len(self.v), dtype=np.int64)
        remap[used] = np.arange(len(used))
        out = object.__new__(Skin)
        out.v, out.D, out.t, out.names = self.v[used], self.D[used], remap[tt], self.names
        out.idx = remap[idx]
        out.orig = np.asarray(idx)
        return out

    def posed(self, x, full=False):
        p = self.v + np.einsum("k,nkd->nd", x, self.D)
        n = mk_geom.vertex_normals(p, self.t)[self.idx]
        if full:
            return p[self.idx], n, p
        return p[self.idx], n


def merge_skins(skins):
    names = []
    for s in skins:
        for n in s.names:
            if n not in names:
                names.append(n)
    vs, ts, ds, hs = [], [], [], []
    off = 0
    for s in skins:
        d = np.zeros((len(s.v), len(names), 3), dtype=np.float32)
        for j, n in enumerate(s.names):
            d[:, names.index(n)] = s.D[:, j]
        vs.append(s.v)
        ts.append(s.t + off)
        ds.append(d)
        hs.append(s.hidden)
        off += len(s.v)
    return Skin(np.concatenate(vs), np.concatenate(ts), np.concatenate(ds), names, np.concatenate(hs))


def hidden_mask(v, tree, region, n_dirs=48, reach=4.0, open_min=0.2):
    """Skin vertices hidden inside the body's own folds and cavities (the vulva's slit and canal, the anus, the
    navel, the cleft's depth): fewer than open_min of n_dirs rays from the vertex escape within 
each. They are
    never seen, so they are not tested for clipping (in 1.0 the tests counted canal walls under the gusset)."""
    import piece_wrap
    idx = np.nonzero(region)[0]
    esc = np.zeros(len(idx))
    for d in piece_wrap.fibonacci_dirs(n_dirs):
        _, dist, _ = cast(tree, v[idx] + d * 0.01, np.tile(d, (len(idx), 1)), reach)
        esc += ~np.isfinite(dist)
    out = np.zeros(len(v), dtype=bool)
    out[idx[esc < open_min * n_dirs]] = True
    return out


def pelvis_region(v):
    return ((np.abs(v[:, 0]) < 5.0) & (v[:, 2] > 56.0) & (v[:, 2] < 76.0)) | \
        ((np.abs(v[:, 0]) < 3.0) & (v[:, 2] > 76.0) & (v[:, 2] < 84.0) & (v[:, 1] > 0.0))


def covered(skin, gv, gt, reach=1.6, parallel=False):
    """Skin vertices covered by the garment at rest (as tools/clip_test.candidates)."""
    n = mk_geom.vertex_normals(skin.v, skin.t)
    tree = fast_bvh(gv, gt)
    face, dist, gn = cast(tree, skin.v + n * 0.005, n, reach)
    ok = np.isfinite(dist) & ~skin.hidden
    if parallel:
        fn = mk_geom.normalize(mk_geom.face_normals(gv, gt))
        dot = np.zeros(len(skin.v))
        dot[ok] = (fn[face[ok]] * n[ok]).sum(1)
        ok &= dot > 0.5
    return np.nonzero(ok)[0]


def sample_matrix(samples, names, allowed=None):
    S = np.array([[vals.get(n, 0.0) for n in names] for vals in samples], dtype=np.float64)
    if allowed is not None:
        S = S * np.asarray(allowed, dtype=np.float64)[None, :]
    return S


def poke_test(sk, x_skin, tree, reach=2.5, exposed=True):
    """Skin points under test that end up outside the garment: (local ids, depth, hit face, skin normals).
    exposed: only points whose way out is not blocked by the skin itself (inside the vulva's slit, the navel or the
    cleft a ray out along the normal meets the other side of the skin first: hidden, not clipping)."""
    p, n, pf = sk.posed(x_skin, full=True)
    face, dout, _ = cast(tree, p + n * 0.005, n, reach)
    out = ~np.isfinite(dout)
    ids = np.nonzero(out)[0]
    if not len(ids):
        return ids, np.zeros(0), ids, n[ids]
    f2, din, gn = cast(tree, p[ids] + n[ids] * 0.005, -n[ids], reach)
    bad = np.isfinite(din) & ((gn * n[ids]).sum(1) > 0)
    ids, din, f2, nn = ids[bad], din[bad], f2[bad], n[ids][bad]
    if exposed and len(ids):
        _, dself, _ = cast(fast_bvh(pf, sk.t), p[ids] + nn * 0.02, nn, SELF_REACH)
        vis = ~np.isfinite(dself)
        ids, din, f2, nn = ids[vis], din[vis], f2[vis], nn[vis]
    return ids, din, f2, nn


def conform_garment(carriers, skins, samples, names, allowed, rounds=10, margin=0.05, spread=14,
                    parallel=False, rigid=None, log=print, label="", min_cos=0.65, reach_cover=1.6):
    """Fits the slider data of the tested surfaces `carriers` (Parts, changed in place) to the sample bodies.

    skins: Skin objects (their slider names may differ); samples: list of {slider: value}; names: the garment's
    slider names (the columns that may change); allowed: bool per name (sliders the garment may follow).
    rigid: per carrier part, True if it moves as a whole (gold rings, medallions, beads): one push for the part.
    Returns a report dict. The change of each part's data is kept in p.attrs['dD'] (on `names`) for propagate()."""
    import mk_fit
    sk = merge_skins(skins)
    cols = columns(carriers, names)
    gv = np.concatenate([p.v for p in carriers])
    off = np.cumsum([0] + [len(p.v) for p in carriers[:-1]])
    gt = np.concatenate([p.t + o for p, o in zip(carriers, off)])
    gD = np.concatenate(cols).astype(np.float64)
    part_of = np.concatenate([np.full(len(p.v), k) for k, p in enumerate(carriers)])
    wv, wt, first, inv = mk_fit.welded(gv, gt)
    D = gD[first]
    D0 = D.copy()
    wpart = part_of[first]
    is_rigid = np.zeros(len(wv), dtype=bool)
    if rigid is not None:
        rig = np.asarray(rigid, dtype=bool)
        is_rigid = rig[wpart]
    pairs = mk_geom.neighbor_pairs(wt, len(wv))
    cloth_pairs = mk_geom.sub_pairs(pairs, ~is_rigid)
    # push directions: the cloth's smoothed normals, turned away from the body
    nrm = mk_geom.vertex_normals(wv, wt)
    nrm = mk_geom.normalize(mk_geom.smooth(nrm, pairs, 10, 0.5))
    sdir = mk_geom.vertex_normals(sk.v, sk.t)
    tree0 = fast_bvh(sk.v, sk.t)
    _, _, face2, _ = mk_blend.nearest(tree0, wv)
    near_n = mk_geom.normalize(sdir[sk.t[face2]].mean(1))
    nrm = nrm * np.where((nrm * near_n).sum(1) < 0, -1.0, 1.0)[:, None]
    idx = covered(sk, wv, wt, reach_cover, parallel)
    if not len(idx):
        log("%s: no skin under the garment" % label)
        return {"covered": 0}
    loc_sk = sk.local(idx)
    S_skin = sample_matrix(samples, sk.names)
    S_g = sample_matrix(samples, names, allowed)
    # relevance of each garment slider to each covered skin vertex: how far it moves it
    pos = {n: j for j, n in enumerate(sk.names)}
    gcols = np.array([pos.get(n, -1) for n in names])
    rel = np.zeros((len(idx), len(names)))
    have = gcols >= 0
    rel[:, have] = np.linalg.norm(loc_sk.D[loc_sk.idx][:, gcols[have]], axis=2)
    # the skin's slider data on the garment's sliders, and where each covered skin vertex meets the garment at rest
    Dsk = np.zeros((len(idx), len(names), 3))
    Dsk[:, have] = loc_sk.D[loc_sk.idx][:, gcols[have]]
    n0 = mk_geom.vertex_normals(sk.v, sk.t)[idx]
    face0, dist0, _ = cast(fast_bvh(wv, wt), sk.v[idx] + n0 * 0.005, n0, reach_cover)
    cover_pt = wv[wt[np.maximum(face0, 0)]].mean(1)
    # the largest change each garment vertex may take per slider: the motion of the nearest covered skin with that
    # slider, plus a little
    nearest_skin = np.empty(len(wv), dtype=np.int64)
    for a0 in range(0, len(wv), 1024):
        d2 = ((wv[a0:a0 + 1024, None, :] - sk.v[idx][None]) ** 2).sum(2)
        nearest_skin[a0:a0 + 1024] = np.argmin(d2, 1)
    # (or the garment's own motion with it, when that is what has to be undone)
    cap = CAP_SCALE * np.maximum(rel[nearest_skin], np.linalg.norm(D0, axis=2)) + CAP_ADD
    rig = np.asarray(rigid, dtype=bool) if rigid is not None else np.zeros(len(carriers), dtype=bool)
    # only the samples that move the skin under the garment (the others cannot poke)
    Dloc = loc_sk.D[loc_sk.idx]
    reach = np.array([np.abs(np.einsum("k,nkd->nd", S_skin[s], Dloc)).max(initial=0.0) for s in range(len(samples))])
    active = np.nonzero(reach > 0.02)[0]
    if not len(active):
        active = np.arange(len(samples))
    relevant = active.copy()
    history = []
    worst_first = None
    t_start = __import__("time").time()
    rounds = int(__import__("os").environ.get("MK_FIT_ROUNDS", rounds))
    # (1.1 release) guard against feeding back: two samples that need the same slider in opposite directions can push
    # the garment back and forth, each round worse, until the change reaches the cap and throws the garment off in the
    # other samples (the public briefs: 26 pokes -> 1361). A round that finds the same samples (or fewer) worse than
    # the round before undoes that round's steps; the fit then goes on with the full check rounds.
    guard = __import__("os").environ.get("MK_FIT_GUARD", "1") == "1"
    prev = None            # (samples, pokes, D at the start) of the round before
    remeasured = False
    undone = 0
    r = 0
    while r <= rounds:
        snap = D.copy() if guard else None
        total = 0
        nslip = 0
        poked = []
        worst = 0.0
        for s in active:
            x_g = S_g[s]
            gpos = wv + np.einsum("k,nkd->nd", x_g, D)
            tree = fast_bvh(gpos, wt)
            ids, depth, hf, sn = poke_test(loc_sk, S_skin[s], tree)
            if not len(ids):
                continue
            tri = wt[hf]
            hit_rest = wv[tri].mean(1)
            # what the fitting can mend: the skin went out through the cloth that covers it (the ray back in meets
            # that cloth, near where it lay at rest) and its surface did not turn over. A point that slid past the
            # cloth's edge meets some other part far behind it, and a fold of skin that turns over (in the vulva's
            # folds under strong sliders) looks out the wrong way: both are counted apart and left to the test
            # (how far it may meet the garment from where it lay at rest grows with how far the skin itself moved)
            moved = np.linalg.norm(np.einsum("k,nkd->nd", S_skin[s], Dloc[ids]), axis=1)
            # (and with how far the garment moved there: a gold piece over another garment can move more than it)
            moved = moved + np.linalg.norm(gpos[tri] - wv[tri], axis=2).mean(1)
            fixable = (np.linalg.norm(hit_rest - cover_pt[ids], axis=1) < SLIP_MAX + moved) & \
                ((sn * n0[ids]).sum(1) > TURN_MIN) & (depth < DEPTH_MAX)
            real = depth > POKE_MIN
            total += int((real & fixable).sum())
            nslip += int((real & ~fixable).sum())
            if (real & fixable).any():
                worst = max(worst, float(depth[real & fixable].max()))
            if r == rounds:
                if (real & fixable).any():
                    poked.append(s)
                continue
            keep = fixable & (depth > FIX_MIN)
            if not keep.any():
                continue
            ids, depth, tri, sn, hit_rest = ids[keep], depth[keep], tri[keep], sn[keep], hit_rest[keep]
            poked.append(s)
            # the sliders that caused each poke: those whose own motion of the skin, less the garment's, points out at
            # this sample's sign weigh most; weighted minimal norm (c_k = a_k x_k / sum a x^2, exact for the sample),
            # so a slider barely used here never takes a large share (it would throw the garment off elsewhere)
            rmot = np.einsum("pkd,pd->pk", Dsk[ids] - D[tri].mean(1), sn)
            a = np.clip(rmot * np.sign(x_g)[None, :], 0, None)
            a = a + 0.05 * np.maximum(a.max(1, keepdims=True), rel[ids].max(1, keepdims=True))
            # (den floored: a sample whose sliders barely move the skin there would get huge coefficients and throw
            # the garment off in every sample that uses those sliders more; it is fixed in part each round instead)
            den = (a * x_g * x_g).sum(1)
            C = (a * x_g) / np.maximum(den, DEN_MIN)[:, None]
            C[den < 1e-9] = 0.0
            need_v = np.zeros(len(wv))
            for c in range(3):
                vv = tri[:, c]
                cos = np.clip((nrm[vv] * sn).sum(1), min_cos, 1.0)
                np.maximum.at(need_v, vv, (depth + margin) / cos)
            g = need_v * ~is_rigid
            src = g.copy()
            for _ in range(spread):
                g = np.maximum(src, g + 0.5 * mk_geom.laplacian(g, cloth_pairs))
            gdir = nrm.copy()
            sel = np.nonzero(g > 1e-3)[0]
            # each pushed vertex takes the slider split and the direction (the skin's normal: the way the skin went
            # out) of the nearest poke (the deepest few hundred stand for all)
            pick = np.argsort(-depth)[:256]
            near = np.empty(len(sel), dtype=np.int64)
            for a0 in range(0, len(sel), 1024):
                d2 = ((wv[sel[a0:a0 + 1024], None, :] - hit_rest[pick][None]) ** 2).sum(2)
                near[a0:a0 + 1024] = pick[np.argmin(d2, 1)]
            Cv = C[near]
            gdir[sel] = sn[near]
            # rigid parts: one push for the whole part, along the skin's normal where it went deepest
            if is_rigid.any():
                extra_sel, extra_c, extra_g, extra_d = [], [], [], []
                for k in np.unique(wpart[tri.ravel()]):
                    if not rig[k]:
                        continue
                    mask = np.nonzero(wpart == k)[0]
                    hit = np.isin(tri, mask).any(1)
                    j = int(np.argmax(np.where(hit, depth, -1)))
                    extra_sel.append(mask)
                    extra_c.append(np.repeat(C[j][None], len(mask), 0))
                    extra_g.append(np.full(len(mask), depth[j] + margin))
                    extra_d.append(np.repeat(sn[j][None], len(mask), 0))
                if extra_sel:
                    es = np.concatenate(extra_sel)
                    g[es] = np.concatenate(extra_g)
                    gdir[es] = np.concatenate(extra_d)
                    sel = np.concatenate([sel, es])
                    Cv = np.concatenate([Cv, np.concatenate(extra_c)])
            step = np.clip(g[sel, None] * Cv, -STEP_MAX, STEP_MAX)
            D[sel] += step[:, :, None] * gdir[sel, None, :]
            # never more change in a slider's data than the skin under it moves with that slider (and a little): a
            # slider barely used where it poked must not throw the garment off in the presets that use it fully
            dd = D[sel] - D0[sel]
            mag = np.linalg.norm(dd, axis=2)
            lim = cap[sel]
            over = mag > lim
            if over.any():
                f = np.where(over, lim / np.maximum(mag, 1e-12), 1.0)
                D[sel] = D0[sel] + dd * f[:, :, None]
            if DEBUG and DEBUG[0] < 8:
                DEBUG[0] += 1
                gpos2 = wv + np.einsum("k,nkd->nd", x_g, D)
                ids2, depth2, _, _ = poke_test(loc_sk, S_skin[s], fast_bvh(gpos2, wt))
                log("DEBUG sample %d: fixable pokes %d (max %.2f) -> all %d (max %.2f); g max %.2f; |C| max %.2f" % (
                    s, len(depth), depth.max(), len(depth2), depth2.max(initial=0), g.max(), np.abs(Cv).max()))
        if worst_first is None:
            worst_first = worst
        history.append((len(active), total, round(worst, 3), nslip))
        if guard and prev is not None and total > prev[1] and set(active.tolist()) <= prev[0]:
            D[:] = prev[2]
            prev = None
            undone += 1
            active = relevant
            if r == rounds:
                if remeasured:
                    break
                remeasured = True        # measure the restored garment (no steps)
                continue
            r = max(r + 1, rounds - 1)   # one full round with steps, then the final check
            continue
        prev = (set(active.tolist()), total, snap)
        if not poked:
            if len(active) == len(relevant) or r == rounds:
                break
            active = relevant
            r += 1
            continue
        if r == rounds:
            break
        # revisit the samples that poked; the last rounds check all of them again
        active = np.array(poked) if r < rounds - 2 else relevant
        r += 1
    dD = (D - D0)[inv]
    for k, p in enumerate(carriers):
        sel = part_of == k
        p.attrs["dD"] = dD[sel].astype(np.float32)
        p.attrs["dD_names"] = list(names)
        apply_delta(p, dD[sel], names)
    left = history[-1][1] if history else 0
    log("%s: %d covered skin verts, %d samples; rounds (samples, pokes, worst) %s%s; %.0fs"
        % (label, len(idx), len(samples), " ".join("%d/%d/%.2f/%d" % h for h in history),
           " (%d round(s) undone)" % undone if undone else "", __import__("time").time() - t_start))
    return {"covered": int(len(idx)), "history": history, "left": left, "max_change": float(np.abs(D - D0).max()),
            "undone": undone}


def conform_skin(body, D, tris, idx, garment_parts, samples, skip=(), rounds=20, margin=0.05, log=print,
                 label="skin"):
    """The other way round, for skin hidden under a garment (the Wrap's body under the cups and band): skin vertices
    idx that end up outside the garment in a sample are pulled in along their normal, in the slider data of the
    sample's active sliders weighted by how far each moves that vertex (mk_fit.conform_samples did the same with
    equal weights, over the full body for every sample). Returns the new data D (body vertices x sliders x 3)."""
    import time
    t_start = time.time()
    names = body.slider_names
    vs, ts, ds = [], [], []
    off = 0
    for p in garment_parts:
        vs.append(p.v)
        ts.append(p.t + off)
        ds.append(columns([p], names)[0])
        off += len(p.v)
    gv = np.concatenate(vs)
    gt = np.concatenate(ts)
    gD = np.concatenate(ds).astype(np.float64)
    S = sample_matrix(samples, names)
    G = sample_matrix(samples, names, [not any(k in n for k in skip) for n in names])
    out = np.array(D, dtype=np.float64)
    sk = Skin(body.v, tris, out, names).local(np.asarray(idx))
    sk.D = sk.D.astype(np.float64)
    Dloc = sk.D[sk.idx]
    reach = np.array([np.abs(np.einsum("k,nkd->nd", S[s], Dloc)).max(initial=0.0) for s in range(len(S))])
    relevant = np.nonzero(reach > 0.02)[0]
    active = relevant
    history = []
    for r in range(rounds + 1):
        total, poked, worst = 0, [], 0.0
        for s in active:
            p, n = sk.posed(S[s])
            tree = fast_bvh(gv + np.einsum("k,nkd->nd", G[s], gD), gt)
            face, dout, _ = cast(tree, p + n * 0.005, n, 2.5)
            ids = np.nonzero(~np.isfinite(dout))[0]
            if not len(ids):
                continue
            f2, din, gn = cast(tree, p[ids] + n[ids] * 0.005, -n[ids], 1.5)
            bad = np.isfinite(din) & ((gn * n[ids]).sum(1) > 0)
            if not bad.any():
                continue
            ids, din = ids[bad], din[bad]
            real = din > POKE_MIN
            total += int(real.sum())
            worst = max(worst, float(din.max()))
            poked.append(s)
            if r == rounds:
                continue
            x = S[s]
            a = np.linalg.norm(sk.D[sk.idx[ids]], axis=2)          # (pokes, sliders)
            a = a + 0.05 * a.max(1, keepdims=True)
            den = (a * x * x).sum(1)
            ok = den > 1e-9
            c = (a * x)[ok] / den[ok, None]
            rows = sk.idx[ids[ok]]
            sk.D[rows] -= ((din[ok] + margin)[:, None] * c)[:, :, None] * n[ids[ok]][:, None, :]
        history.append((len(active), total, round(worst, 3)))
        if not poked:
            if len(active) == len(relevant) or r == rounds:
                break
            active = relevant
            continue
        if r == rounds:
            break
        active = np.array(poked) if r < rounds - 2 else relevant
    out[sk.orig] = sk.D[sk.idx]
    log("%s: %d skin verts, %d samples (%d relevant); rounds (samples, pokes, worst) %s; %.0fs"
        % (label, len(idx), len(S), len(relevant), " ".join("%d/%d/%.2f" % h for h in history), time.time() - t_start))
    return out, history


def apply_delta(p, dD, names):
    if p.D is None:
        return
    pos = {s: j for j, s in enumerate(p.sliders)}
    D = np.array(p.D, dtype=np.float64)
    for k, n in enumerate(names):
        j = pos.get(n)
        if j is not None:
            D[:, j] += dD[:, k]
    p.D = D.astype(np.asarray(p.D).dtype)


def propagate(carriers, others, names, radius=0.6):
    """Carries the change of the tested surfaces (p.attrs['dD']) to the other parts of the item: each vertex takes
    the change of the nearest tested vertex within `radius`; a rigid part takes the mean over its vertices."""
    from mathutils.kdtree import KDTree
    cv = np.concatenate([p.v for p in carriers])
    cd = np.concatenate([p.attrs["dD"] for p in carriers])
    if not np.abs(cd).max(initial=0) > 0:
        return 0
    kd = KDTree(len(cv))
    for i, x in enumerate(cv.tolist()):
        kd.insert(x, i)
    kd.balance()
    moved = 0
    for p in others:
        if p.D is None:
            continue
        d = np.zeros((len(p.v), len(names), 3))
        hit = np.zeros(len(p.v), dtype=bool)
        for i, x in enumerate(p.v.tolist()):
            co, j, dist = kd.find(x)
            if j is not None and dist <= radius:
                d[i] = cd[j]
                hit[i] = True
        if not hit.any():
            continue
        if np.ptp(np.asarray(p.D), axis=0).max(initial=0) < 1e-7 and len(p.v) > 1:
            d[:] = d[hit].mean(0)
        apply_delta(p, d, names)
        moved += 1
    return moved


def is_rigid(p):
    """A part whose vertices all share one set of weights and slider data moves as a whole."""
    if p.D is None or len(p.v) < 2:
        return False
    return bool(np.ptp(np.asarray(p.D), axis=0).max(initial=0) < 1e-7 and
                np.ptp(np.asarray(p.w), axis=0).max(initial=0) < 1e-7)
