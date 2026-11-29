"""(round 8) Do the Sandals' soles move with the sole of the foot under every slider? (runs inside Blender)
  blender -b --factory-startup --python tools/dev/sole_sliders.py -- <work> <out_data> <report_dir>
Reads the built Sandals project (ShapeData NIF + OSD), and for every vertex of the soles' top faces finds the skin of
the foot straight above it at rest; per slider it compares the two displacements (full slider) and lists the largest
gap opened (the sole moving down from the skin) and the largest overlap (the skin moving into the sole), with the
number of vertices over 0.1. Also the same at the player's preset (main_preset of tools/presets.local.json)."""
import json
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
argv = sys.argv[sys.argv.index("--") + 1:]
WORK, DATA, OUT = argv[0], argv[1], argv[2]
sys.argv = [sys.argv[0], "--", WORK, DATA, OUT]
import clip_test as ct  # noqa: E402
import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import mk_preset  # noqa: E402
import mk_testpresets  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    sh = ct.load_project("Sandals")
    feet, s = sh["Feet"], sh["Sandals"]
    e = mk_geom.unique_edges(s.t)
    lab = mk_geom.components(len(s.v), e[:, 0], e[:, 1])
    zmin = feet.v[:, 2].min()
    sole = np.isin(lab, [k for k in np.unique(lab) if s.v[lab == k, 2].max() < zmin + 1.2 and s.v[lab == k, 2].min() < zmin - 0.1 and (lab == k).sum() > 50])
    n = mk_geom.vertex_normals(s.v, s.t)
    top = np.nonzero(sole & (n[:, 2] > 0.7))[0]
    tree = mk_blend.bvh(feet.v, feet.t)
    o = s.v[top] - np.array([0, 0, 0.05])
    loc, _, face, dist = mk_blend.raycast(tree, o, np.tile([0, 0, 1.0], (len(top), 1)), 1.0)
    ok = np.isfinite(dist)
    top, loc, face = top[ok], loc[ok], face[ok]
    tri = feet.t[face]
    bc = mk_blend.barycentric(loc, feet.v[tri[:, 0]], feet.v[tri[:, 1]], feet.v[tri[:, 2]])
    rest = loc[:, 2] - s.v[top, 2]
    print("sole top vertices under the foot: %d | rest gap median %.3f max %.3f" % (len(top), np.median(rest), rest.max()))

    def dense(shape, name, idx_needed):
        out = np.zeros((len(shape.v), 3))
        if name in shape.diffs:
            i, d = shape.diffs[name]
            out[i] = d
        return out
    names = sorted(set(feet.diffs) | set(s.diffs))
    rows = []
    for nm in names:
        df = dense(feet, nm, None)
        ds = dense(s, nm, None)
        skin = np.einsum("nk,nkd->nd", bc, df[tri])[:, 2]
        gap = (skin - ds[top, 2])          # > 0: the skin rose from the sole / the sole sank
        if np.abs(gap).max() < 0.02:
            continue
        rows.append({"slider": nm, "gap_max": round(float(gap.max()), 3), "overlap_max": round(float(-gap.min()), 3),
                     "over_0.1": int((np.abs(gap) > 0.1).sum())})
    rows.sort(key=lambda r: -max(r["gap_max"], r["overlap_max"]))
    for r in rows[:25]:
        print("  %-34s gap %.3f  overlap %.3f  (>0.1: %d)" % (r["slider"], r["gap_max"], r["overlap_max"], r["over_0.1"]))
    presets = pickle.load(open(os.path.join(WORK, "ref", "presets.pkl"), "rb"))
    body = mk_fit.Body(pickle.load(open(os.path.join(WORK, "ref", "feet.pkl"), "rb")), shape_names=("Feet",))
    res = {"sliders": rows}
    for pname in [mk_testpresets.MAIN_PRESET] + [p for p in mk_testpresets.TEST_PRESETS if p != mk_testpresets.MAIN_PRESET]:
        if pname not in presets:
            continue
        vals = mk_preset.slider_values(list(body.slider_attrs), presets[pname], 1.0)
        fv = feet.morphed(vals)
        sv = s.morphed(vals)
        skin = np.einsum("nk,nkd->nd", bc, fv[tri])[:, 2]
        g = skin - sv[top, 2]
        res[pname] = {"median": round(float(np.median(g)), 3), "p95": round(float(np.percentile(g, 95)), 3),
                      "max": round(float(g.max()), 3), "min": round(float(g.min()), 3)}
        print("preset %-40s gap median %.3f p95 %.3f max %.3f min %.3f" % (mk_testpresets.label(pname), *res[pname].values()))
    json.dump(res, open(os.path.join(OUT, "sole_sliders.json"), "w"), indent=1)


main()
