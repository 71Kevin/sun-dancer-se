"""(round 10) Where the cups poke through the halter straps / sun clasps (runs inside Blender):
  set MK_BODY=3ba and MK_REF=ref_3ba for the CBBE 3BA projects, then
  blender -b --factory-startup --python tools/dev/clasp_check.py -- <work> <out_data> <report_dir> [sample filter]
The "Straps vs cups" test of tools/clip_corpus.py, sample by sample: for every poking cup vertex, its rest position,
its depth, and the nearest strap vertex at rest with its distance and height over the cup (to tell the clasp's disc
from the strap and the cup's face from its rim)."""
import os
import re
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import clip_test as C  # noqa: E402
import mk_fit  # noqa: E402
import mk_preset  # noqa: E402
import pickle  # noqa: E402

BODY = os.environ.get("MK_BODY", "ube")
SKIN = ("3BA", "3BA_Vagina", "3BA_Anus") if BODY == "3ba" else ("BaseShape",)
argv = sys.argv[sys.argv.index("--") + 1:]
FILTER = argv[3] if len(argv) > 3 else ""


def main():
    ref = pickle.load(open(os.path.join(C.WORK, C.REF_NAME, "body.pkl"), "rb"))
    body = mk_fit.Body(ref, shape_names=SKIN)
    if BODY == "3ba":
        C.SD = os.path.join(C.DATA, "CalienteTools", "BodySlide", "ShapeData", "Sun Dancer 3BA")
    feet = mk_fit.Body(pickle.load(open(os.path.join(C.WORK, C.REF_NAME, "feet.pkl"), "rb")), shape_names=("Feet",))
    attrs = list(body.slider_attrs) + [a for a in feet.slider_attrs if a["name"] not in body.slider_names]
    real, synth, ends = mk_preset.fit_samples(attrs, C.WORK, set_filter="CBBE" if BODY == "3ba" else "UBE")
    real = [("%s @%s" % (n, k % 3 * 50) if k < len(real) - len(mk_preset.extra_samples(C.WORK)) else n, v)
            for k, (n, v) in enumerate(real)]
    w = C.load_project("Wrap")
    skins = [w[n] for n in ("Wrap", "WrapBand") if n in w]
    straps = w["WrapStraps"]
    sv0, st0 = C.merge([(s.v, s.t) for s in skins])
    idx = C.candidates(sv0, st0, straps.v, straps.t)
    rest_n = C.mk_geom.vertex_normals(sv0, st0)
    print("covered cup verts: %d" % len(idx))
    if os.environ.get("MK_CHECK_VERT"):
        # one cup vertex (the nearest to the given rest position), covered or not: its signed distance to the strap
        # surface in every filtered sample (to compare builds whose covered sets differ)
        import mk_blend
        q = np.array([float(x) for x in os.environ["MK_CHECK_VERT"].split(",")])
        i = int(np.argmin(np.linalg.norm(sv0 - q, axis=1)))
        print("vertex %d at rest %s" % (i, np.round(sv0[i], 3)))
        for set_name, samples in (("presets", real), ("mixed", synth), ("ends", ends)):
            for pname, vals in samples:
                if FILTER and not re.search(FILTER, pname):
                    continue
                sv, _ = C.merge([(s.morphed(vals), s.t) for s in skins])
                gv = straps.morphed(vals)
                loc, nrm, face, dist = mk_blend.nearest(mk_blend.bvh(gv, straps.t), sv[i][None])
                print("  %-8s %-30s signed %.3f (nearest %.3f)" % (set_name, pname, float(((sv[i] - loc[0]) *
                                                                                          nrm[0]).sum()), dist[0]))
        return
    for set_name, samples in (("presets", real), ("mixed", synth), ("ends", ends)):
        for pname, vals in samples:
            if FILTER and not re.search(FILTER, pname):
                continue
            sv, st = C.merge([(s.morphed(vals), s.t) for s in skins])
            gv = straps.morphed(vals)
            n, dmax, which = C.pokes(sv, st, idx, gv, straps.t, rest_n=rest_n)
            if len(which):
                # signed distance of each poked vertex to the strap surface as morphed (+ = in front of the strap's
                # face: visible through it; the nearest point on an edge = beside the strap, not through it)
                import mk_blend
                tree = mk_blend.bvh(gv, straps.t)
                loc, nrm, face, dist = mk_blend.nearest(tree, sv[which])
                sgn = ((sv[which] - loc) * nrm).sum(1)
                for i, l, s, dd, f in zip(which, loc, sgn, dist, face):
                    tri = gv[straps.t[f]]
                    bc = np.linalg.lstsq(np.stack([tri[0] - tri[2], tri[1] - tri[2]], 1), l - tri[2], rcond=None)[0]
                    inner = min(bc[0], bc[1], 1 - bc.sum())
                    print("   v%d: nearest strap face %d (verts %s) at %.3f, signed %.3f, inside the face %.2f "
                          "(0 = on its edge)" % (i, f, straps.t[f].tolist(), dd, s, inner))
            for i in which:
                d = np.linalg.norm(straps.v - sv0[i], axis=1)
                j = int(np.argmin(d))
                h = float(((straps.v[j] - sv0[i]) * rest_n[i]).sum())
                # the strap vertices within 0.7 of the poked vertex at rest: how many, their spread (disc ~0.56 wide)
                near = straps.v[d < 0.7]
                print("%-8s %-34s cup v%-6d rest %s | nearest strap v%d at %.3f (height %.3f) | %d strap verts within "
                      "0.7 | morphed: cup %s strap %s"
                      % (set_name, pname, i, np.round(sv0[i], 2), j, d[j], h, len(near), np.round(sv[i], 2),
                         np.round(gv[j], 2)))


main()
