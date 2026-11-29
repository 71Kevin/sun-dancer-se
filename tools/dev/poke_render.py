"""Renders where a built garment lets the skin through, for the worst body samples of the corpus test.

  blender -b --factory-startup --python tools/dev/poke_render.py -- <work> <out_data> <png_prefix> <project> [n]

Reads the ShapeData of <project> (as BodySlide does), runs the corpus test of tools/clip_corpus.py for its
"<project> vs body" test, and for the n samples with the deepest pokes renders the body and the garment at that
sample, the poking skin vertices marked red, from the side the skin pokes out (a close view), and prints where they
are (rest position, depth, skin normal at rest and in the sample)."""
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
argv = sys.argv[sys.argv.index("--") + 1:]
sys.argv = sys.argv[:sys.argv.index("--") + 1] + [argv[0], argv[1], os.path.dirname(argv[2]) or "."]
import bpy  # noqa: E402

import clip_test as C  # noqa: E402
import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import mk_preset  # noqa: E402

PREFIX, PROJECT = argv[2], argv[3]
COUNT = int(argv[4]) if len(argv) > 4 else 4


def main():
    body = mk_fit.Body(pickle.load(open(os.path.join(C.WORK, C.REF_NAME, "body.pkl"), "rb")))
    real, synth, ends = mk_preset.fit_samples(list(body.slider_attrs), C.WORK)
    full = C.skin_from_body(body, None)[0]
    pr = C.load_project(PROJECT)
    gs = [s for n, s in pr.items() if not n.endswith("Lining") and not n.startswith("EV_")]
    gv0, gt0 = C.merge([(g.v, g.t) for g in gs])
    idx = C.candidates(full.v, full.t, gv0, gt0)
    n_rest = mk_geom.vertex_normals(full.v, full.t)
    rows = []
    for name, vals in real + synth + ends:
        sv = full.morphed(vals)
        gv, gt = C.merge([(g.morphed(vals), g.t) for g in gs])
        k, dmax, which = C.pokes(sv, full.t, idx, gv, gt, rest_n=n_rest)
        if k:
            rows.append((dmax, name, vals, which))
    rows.sort(key=lambda r: -r[0])
    print("samples with pokes: %d" % len(rows))
    for dmax, name, vals, which in rows[:COUNT]:
        sv = full.morphed(vals)
        ns = mk_geom.vertex_normals(sv, full.t)
        print("%-40s depth %.2f, %d verts" % (name[:40], dmax, len(which)))
        for i in which[:6]:
            print("   rest %s n_rest %s n_now %s moved %.2f" % (np.round(full.v[i], 2).tolist(),
                                                              np.round(n_rest[i], 2).tolist(),
                                                              np.round(ns[i], 2).tolist(),
                                                              np.linalg.norm(sv[i] - full.v[i])))
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob)
        sk = mk_blend.mesh_object("body", sv, full.t)
        sk.color = (0.78, 0.62, 0.53, 1)
        for g in gs:
            ob = mk_blend.mesh_object(g.name, g.morphed(vals), g.t)
            ob.color = (0.93, 0.91, 0.86, 1) if "Gold" not in g.name else (0.85, 0.62, 0.2, 1)
        for i in which:
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.08, location=tuple(sv[i]))
            bpy.context.active_object.color = (1, 0, 0, 1)
        c = sv[which].mean(0)
        d = -mk_geom.normalize(ns[which].mean(0))
        mk_blend.setup_render(900, color_type="OBJECT")
        safe = "".join(ch if ch.isalnum() else "_" for ch in name)[:28]
        for tag, dd, scale in (("near", d, 9.0), ("front", np.array([0, -1.0, 0]), 26.0),
                               ("below", mk_geom.normalize(np.array([0.0, -0.35, 0.94])), 20.0)):
            cam = mk_blend.camera(c if tag == "near" else np.array([0, 0, 66.0]), dd, scale)
            bpy.context.scene.render.filepath = "%s_%s_%s.png" % (PREFIX, safe, tag)
            bpy.ops.render.render(write_still=True)
            bpy.data.objects.remove(cam)


main()
