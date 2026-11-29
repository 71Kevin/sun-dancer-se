"""(round 8) How the Sandals' soles stay under the feet in animation poses (runs inside Blender):
  blender -b --factory-startup --python tools/dev/sole_fit.py -- <work> <old_out_data> <report_dir>

Builds the Sandals with the current code (piece_sandals) and reads a previous build's BodySlide project
(<old_out_data>\\CalienteTools\\BodySlide\\ShapeData\\Sun Dancer\\Sandals.nif), poses both with their feet in the
player's Gulan0 idles, walk and run and the base game's walk, run, sprint and sneak (linear blend skinning,
clip_test.Poser), and measures under the parts of the sole of the foot that rest on the sole (heel, ball, toe pads:
skin facing down within 0.15 of the sole's top at rest) the gap from the skin down to the sole's top along the skin's
normal: median, 95th percentile and largest per pose (negative: the skin inside the slab). In game the round-7 soles
left the foot floating over them (a flat fan from one centre vertex to the rim)."""
import glob
import json
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
argv = sys.argv[sys.argv.index("--") + 1:]
WORK, OLD, OUT = argv[0], argv[1], argv[2]
sys.argv = [sys.argv[0], "--", WORK, OLD, OUT]
import clip_test as ct  # noqa: E402
import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402

MODS = os.environ.get("MK_MODS", r"C:\Modding\TrueNorth\mods")
OAR = r"meshes\actors\character\animations\OpenAnimationReplacer"


def animations():
    base = os.path.join(WORK, "refs", "anims")
    out = [(os.path.join(base, a + ".hkx"), a, [(k + 0.5) / n for k in range(n)])
           for a, n in (("mt_walkforward", 6), ("mt_runforward", 4), ("mt_sprintforward", 3), ("sneak_idle", 2))]
    idles = sorted(glob.glob(os.path.join(MODS, "[[]NoDelete[]] Gulan0 - Idles (OAR, static poses)", OAR, "**",
                                          "*.hkx"), recursive=True))
    out += [(p, "gulan0 " + os.path.basename(p)[:-4], (0.5,)) for p in idles]
    walks = sorted(glob.glob(os.path.join(MODS, "[[]NoDelete[]] Gulan0 - Movement (OAR - base and alternatives)",
                                          OAR, "**", "mt_walkforward.hkx"), recursive=True))
    if walks:
        out.append((walks[0], "gulan0 walk", (0.125, 0.375, 0.625, 0.875)))
    run = os.path.join(MODS, "[NoDelete] Gulan0 - Female Movement (CATA)", OAR, "CATA", "Light Armor", "female",
                       "mt_runforward.hkx")
    if os.path.exists(run):
        out.append((run, "gulan0 run (CATA)", (0.125, 0.375, 0.625, 0.875)))
    return [a for a in out if os.path.exists(a[0])]


def components(t, n):
    e = mk_geom.unique_edges(t)
    return mk_geom.components(n, e[:, 0], e[:, 1])


def sdta_offset(path):
    """The high-heels lift (SDTA "NPC" pos z) written in a NIF."""
    import re
    m = re.search(rb'"name":"NPC","pos":\[0,0,([0-9.]+)\]', open(path, "rb").read())
    return float(m.group(1)) if m else 0.0


def old_version():
    shapes = ct.load_project("Sandals")
    feet = shapes["Feet"]
    s = shapes["Sandals"]
    lab = components(s.t, len(s.v))
    zmin = feet.v[:, 2].min()
    soles = [k for k in np.unique(lab) if s.v[lab == k, 2].max() < zmin + 0.5 and (lab == k).sum() > 50]
    keep = np.isin(lab[s.t[:, 0]], soles)
    hh = sdta_offset(os.path.join(ct.SD, "Sandals.nif"))
    return (feet.v, feet.t, feet.bones, feet.w), (s.v, s.t[keep], s.bones, s.w), hh


def new_version():
    import piece_sandals
    body = mk_fit.Body(pickle.load(open(os.path.join(WORK, "ref", "body.pkl"), "rb")))
    proxy = pickle.load(open(os.path.join(WORK, "proxy.pkl"), "rb"))
    proxy.tree = mk_blend.bvh(proxy.v, proxy.t)
    res = piece_sandals.build(body, proxy)
    soles = [p for p in res["parts"] if p.name.startswith("sole")]
    off = np.cumsum([0] + [len(p.v) for p in soles[:-1]])
    v = np.concatenate([p.v for p in soles])
    t = np.concatenate([p.t + o for p, o in zip(soles, off)])
    w = np.concatenate([p.w for p in soles])
    feet = res["ref_body"]
    sdta = res["extras"]["Sandals"][0][1]
    hh = float(sdta.split("[0,0,")[1].split("]")[0])
    return (feet.v, feet.t, list(feet.bones), feet.w), (v, t, list(soles[0].bones), w), hh


def gaps(fv, ft, sv, st, sel, reach=0.3):
    """Skin to sole's top along the skin's (downward) normal, for the skin vertices sel: rays start `reach` inside the
    foot, so a skin point sunk into the slab gives a negative gap."""
    n = mk_geom.vertex_normals(fv, ft)[sel]
    o = fv[sel] - n * reach
    tree = mk_blend.bvh(sv, st)
    loc, _, _, dist = mk_blend.raycast(tree, o, n, 3.0)
    return dist - reach


def measure(name, feet, sole, hh, poser, poses):
    """Gaps under the sole of the foot, and the ground: per pose the sandal's lowest point with the high-heels lift
    against the bare foot's lowest point (> 0: the shod character stands higher than the barefoot one, floats;
    < 0: the sole sinks into the ground)."""
    fv, ft, fb, fw = feet
    sv, st, sb, sw = sole
    n = mk_geom.vertex_normals(fv, ft)
    zmin = fv[:, 2].min()
    down = (n[:, 2] < -0.6) & (fv[:, 2] < zmin + 0.7)
    g0 = np.full(len(fv), np.nan)
    g0[down] = gaps(fv, ft, sv, st, down)
    contact = down & np.isfinite(g0) & (g0 < 0.15) & (g0 > -0.2)
    toes = contact & (fv[:, 1] > 4.6)
    rep = {"rest": {"contact_vertices": int(contact.sum()), "toe_vertices": int(toes.sum()),
                    "plantar_vertices": int(down.sum()),
                    "plantar_gap_median": float(np.nanmedian(g0[down]))}}
    worst, grounds = [], []
    for path, tag, fr in poses:
        for f in fr:
            pw = poser.pose(path, f)
            pf = poser.skin(fv, fb, fw, pw)
            ps = poser.skin(sv, sb, sw, pw)
            g = gaps(pf, ft, ps, st, contact)
            ok = np.isfinite(g)
            lost = int((~ok).sum())
            g = g[ok]
            ground = float(ps[:, 2].min() + hh - pf[:, 2].min())
            # per foot (rest side): the foot standing lowest is the one that carries the weight
            per = []
            for sgn in (-1, 1):
                fm, sm = np.sign(fv[:, 0]) == sgn, np.sign(sv[:, 0]) == sgn
                per.append((float(pf[fm, 2].min()), float(ps[sm, 2].min() + hh)))
            low = min(per, key=lambda x: x[0])
            ground_support = low[1] - low[0]
            if os.environ.get("SOLE_FIT_DEBUG"):
                print("      feet L bare %.3f shod %.3f | R bare %.3f shod %.3f" % (*per[0], *per[1]), flush=True)
            r = {"median": round(float(np.median(g)), 3), "p95": round(float(np.percentile(g, 95)), 3),
                 "max": round(float(g.max()), 3), "min": round(float(g.min()), 3), "no_sole_below": lost,
                 "ground_vs_barefoot": round(ground, 3), "support_foot_vs_barefoot": round(ground_support, 3)}
            rep["%s %.3f" % (tag, f)] = r
            worst.append(r["p95"])
            grounds.append(ground)
            print("%-6s %-34s %.2f  median %.3f  p95 %.3f  max %.3f  min %.3f  sem sola: %d  chao: %+.3f"
                  % (name, tag[:34], f, r["median"], r["p95"], r["max"], r["min"], lost, ground), flush=True)
    rep["summary"] = {"p95_max": round(float(max(worst)), 3), "p95_mean": round(float(np.mean(worst)), 3),
                      "high_heels": hh, "ground_min": round(min(grounds), 3), "ground_max": round(max(grounds), 3)}
    print("SUMMARY %s: contact %d (toes %d) of %d plantar | p95 max %.3f mean %.3f | lift %.2f, ground vs barefoot "
          "%+.3f..%+.3f" % (name, contact.sum(), toes.sum(), down.sum(), max(worst), np.mean(worst), hh, min(grounds),
                            max(grounds)), flush=True)
    return rep


def main():
    os.makedirs(OUT, exist_ok=True)
    poser = ct.Poser(os.path.join(WORK, "refs", "anims", "skeleton_female.hkx"))
    poses = animations()
    out = {"old": measure("old", *old_version(), poser, poses), "new": measure("new", *new_version(), poser, poses)}
    json.dump(out, open(os.path.join(OUT, "sole_fit.json"), "w"), indent=1)
    print("written", os.path.join(OUT, "sole_fit.json"), flush=True)


main()
