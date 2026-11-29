"""Clipping test over every installed body preset (runs inside Blender for the ray casts).

  blender -b --factory-startup --python tools/clip_corpus.py -- <work> <out_data> <report_dir> [--sliders]

The static tests of tools/clip_test.py (same surfaces, same poke rule: a covered skin vertex that ends up more than
0.05 outside the garment), on three sets of bodies (mk_preset.fit_samples): every installed UBE preset at weights 0,
0.5 and 1 plus the extra samples; mixes of those presets; each slider alone at the ends of the range the presets use.
--sliders also lists, per test, the sliders that poke on their own. Writes <report_dir>/clip_corpus.json."""
import json
import os
import pickle
import re
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import clip_test as C  # noqa: E402  (reads argv: <work> <data> <out>)
import mk_fit  # noqa: E402
import mk_preset  # noqa: E402


# (1.1) MK_BODY=3ba: the CBBE 3BA projects (ShapeData "Sun Dancer 3BA", the body in three shapes, CBBE presets)
BODY = os.environ.get("MK_BODY", "ube")
SKIN = ("3BA", "3BA_Vagina", "3BA_Anus") if BODY == "3ba" else ("BaseShape",)


def tests_for(projects, full_body):
    out = []
    w = projects.get("Wrap")
    if w:
        # (round 10) the gold underbust band is a shape of its own (WrapBand); it counts wherever the Wrap did
        out.append(("Wrap vs skin", [w[n] for n in SKIN if n in w], [s for n, s in w.items()
                                                                       if n in ("Wrap", "WrapGold", "WrapStraps",
                                                                                "WrapBand")]))
        cupsband = [w[n] for n in ("Wrap", "WrapBand") if n in w]
    for stem in ("Loincloth", "LoinclothNoBriefs", "Briefs", "Bracelets", "Armlets", "Veils", "Collar", "Navel",
                 "SheerWrap", "SheerLoincloth", "SheerLoinclothNoBriefs", "SheerBriefs"):
        pr = projects.get(stem)
        if pr:
            gs = [s for n, s in pr.items() if not n.endswith("Lining") and not n.startswith("EV_") and n not in SKIN]
            out.append(("%s vs body" % stem, [full_body[0]], gs))
    sp = projects.get("Sandals")
    if sp:
        out.append(("Sandals vs body+feet", [full_body[0], sp["Feet"]],
                    [s for n, s in sp.items() if n in ("Sandals", "SandalsGold")]))
    lo = projects.get("Loincloth")
    if lo:
        # (round 9) the gold belt is a shape of its own
        out.append(("Loincloth vs briefs", [lo["Briefs"]], [lo[n] for n in ("Loincloth", "LoinclothBelt") if n in lo]))
    if w and projects.get("Collar"):
        out.append(("Collar vs halter", [w[n] for n in ("Wrap", "WrapStraps", "WrapBand") if n in w],
                    [projects["Collar"]["CollarGold"]]))
    if w:
        out.append(("Fringe vs cups", cupsband, [w["WrapGold"]]))
    # (round 9) the gold halter straps sewn onto the cups' top corners stay in front of them (opaque and sheer cups)
    if w and "WrapStraps" in w:
        out.append(("Straps vs cups", cupsband, [w["WrapStraps"]]))
    sw = projects.get("SheerWrap")
    if sw and "WrapStraps" in sw and "WrapSheer" in sw:
        out.append(("Sheer straps vs cups", [sw["WrapSheer"]], [sw["WrapStraps"]]))
    return out


def run(tests, sets):
    res = {}
    for name, skins, garments in tests:
        sv0, st0 = C.merge([(s.v, s.t) for s in skins])
        gv0, gt0 = C.merge([(g.v, g.t) for g in garments])
        idx = C.candidates(sv0, st0, gv0, gt0, parallel=(name == "Loincloth vs briefs"))
        rest_n = C.mk_geom.vertex_normals(sv0, st0)
        row = {"covered": int(len(idx))}
        for set_name, samples in sets.items():
            bad, worst, presets, verts = 0, 0.0, set(), 0
            worst_name = ""
            C.TURNED[0] = 0
            for pname, vals in samples:
                sv, st = C.merge([(s.morphed(vals), s.t) for s in skins])
                gv, gt = C.merge([(g.morphed(vals), g.t) for g in garments])
                n, dmax, _ = C.pokes(sv, st, idx, gv, gt, rest_n=rest_n)
                if n:
                    bad += 1
                    verts += n
                    if dmax > worst:
                        worst, worst_name = dmax, pname
                    presets.add(re.sub(r" @\d+$", "", pname))
            row[set_name] = {"samples": len(samples), "with_pokes": bad, "presets": len(presets),
                             "poked_verts": verts, "worst": round(worst, 3), "worst_sample": worst_name,
                             "turned_over_skin_verts": C.TURNED[0]}
        res[name] = row
        C.log("%-24s %s" % (name, " | ".join("%s %d/%d (%d presets) worst %.2f [turned %d]" % (
            k, v["with_pokes"], v["samples"], v["presets"], v["worst"], v["turned_over_skin_verts"])
            for k, v in row.items() if k != "covered")))
    return res


def main():
    os.makedirs(C.OUT, exist_ok=True)
    ref = pickle.load(open(os.path.join(C.WORK, C.REF_NAME, "body.pkl"), "rb"))
    body = mk_fit.Body(ref, shape_names=SKIN)
    if BODY == "3ba":
        C.SD = os.path.join(C.DATA, "CalienteTools", "BodySlide", "ShapeData", "Sun Dancer 3BA")
    feet = mk_fit.Body(pickle.load(open(os.path.join(C.WORK, C.REF_NAME, "feet.pkl"), "rb")), shape_names=("Feet",))
    attrs = list(body.slider_attrs) + [a for a in feet.slider_attrs if a["name"] not in body.slider_names]
    real, synth, ends = mk_preset.fit_samples(attrs, C.WORK, set_filter="CBBE" if BODY == "3ba" else "UBE")
    # presets as named in their files (weights 0/50/100 kept apart)
    real = [("%s @%s" % (n, k % 3 * 50) if k < len(real) - len(mk_preset.extra_samples(C.WORK)) else n, v)
            for k, (n, v) in enumerate(real)]
    full_body = C.skin_from_body(body, feet)
    stems = [s for s in ("Wrap", "Loincloth", "LoinclothNoBriefs", "Briefs", "Sandals", "Bracelets", "Armlets",
                         "Veils", "Collar", "Navel", "SheerWrap", "SheerLoincloth", "SheerLoinclothNoBriefs",
                         "SheerBriefs") if os.path.exists(os.path.join(C.SD, s + ".nif"))]
    projects = {s: C.load_project(s) for s in stems}
    tests = tests_for(projects, full_body)
    out = {"static": run(tests, {"presets": real, "mixed": synth, "slider_ends": ends})}
    if "--sliders" in sys.argv:
        per = {}
        for name, skins, garments in tests:
            sv0, st0 = C.merge([(s.v, s.t) for s in skins])
            gv0, gt0 = C.merge([(g.v, g.t) for g in garments])
            idx = C.candidates(sv0, st0, gv0, gt0, parallel=(name == "Loincloth vs briefs"))
            rows = []
            for pname, vals in ends:
                sv, st = C.merge([(s.morphed(vals), s.t) for s in skins])
                gv, gt = C.merge([(g.morphed(vals), g.t) for g in garments])
                k, dmax, _ = C.pokes(sv, st, idx, gv, gt)
                if k:
                    rows.append((round(dmax, 3), k, pname))
            rows.sort(reverse=True)
            per[name] = rows
            if rows:
                C.log("  %s: %s" % (name, "; ".join("%s -> %d (%.2f)" % (p, k, d) for d, k, p in rows[:8])))
        out["sliders"] = per
    json.dump(out, open(os.path.join(C.OUT, "clip_corpus.json"), "w"), indent=1)
    C.log("report written")


main()
