"""Builds the Sun Dancer meshes, BodySlide projects, ground models and the texture manifest (runs in Blender).

  blender --background --factory-startup --python tools/build_meshes.py -- <work> <out> [piece,piece,...]

<work> holds the reference data (tools/extract_refs.py) and the caches; <out>\\data receives the mod files and
<out>\\meshes_report.json the bounds, slider counts and collision data the plugin generator reads."""
import json
import os
import pickle
import sys
import time

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))

import mk_atlas  # noqa: E402
import mk_blend  # noqa: E402
import mk_bs  # noqa: E402
import mk_export  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import mk_preset  # noqa: E402
import mk_rigid as rigid  # noqa: E402
import piece_wrap  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
WORK = argv[0]
OUT = argv[1]
ONLY = argv[2].split(",") if len(argv) > 2 and argv[2] else None
# reference data folder in <work>: "ref" (the installed body sets, add-ons included) or "ref_ube" (UBE's own sets, for
# the public packages: build.ps1 -Public)
REF_NAME = os.environ.get("MK_REF", "ref")
REF = os.path.join(WORK, REF_NAME)
VANILLA = os.path.join(WORK, "refs", "vanilla", "meshes")
MESH_REL = "!UBE\\Tinesh\\SunDancer"
MESH_DIR = os.path.join(OUT, "data", "meshes", "!UBE", "Tinesh", "SunDancer")
BS_DIR = os.path.join(OUT, "data", "CalienteTools", "BodySlide")
SHAPEDATA = os.path.join(BS_DIR, "ShapeData", "Sun Dancer")
ATLAS = 8192
GROUP = "Sun Dancer"
GND_TEMPLATE = os.path.join(VANILLA, "armor", "studded", "male", "body_go.nif")

# key, display stem, file name, partition (slot), BodySlide project (body-following pieces)
ITEMS = [
    ("wrap", "Wrap", "wrap", 32, True),
    ("loincloth", "Loincloth", "loincloth", 52, True),       # with the briefs (the original look)
    ("loinclothnobriefs", "LoinclothNoBriefs", "loinclothnobriefs", 52, True),
    ("briefs", "Briefs", "briefs", 52, True),
    ("sandals", "Sandals", "sandals", 37, True),
    ("bracelets", "Bracelets", "bracelets", 34, True),
    ("armlets", "Armlets", "armlets", 58, True),
    ("veils", "Veils", "veils", 59, True),
    ("collar", "Collar", "collar", 45, True),
    ("circlet", "Circlet", "circlet", 42, False),
    ("navel", "Navel", "navel", 49, True),
    # 1.1: sheer versions (copies of the items above after fitting; make_sheer)
    ("sheerwrap", "SheerWrap", "sheerwrap", 32, True),
    ("sheerloincloth", "SheerLoincloth", "sheerloincloth", 52, True),
    ("sheerloinclothnobriefs", "SheerLoinclothNoBriefs", "sheerloinclothnobriefs", 52, True),
    ("sheerbriefs", "SheerBriefs", "sheerbriefs", 52, True),
    # 1.1 (round 8): the Golden Sandals, a copy of the Sandals after fitting with gilded straps and sole (make_golden)
    ("goldsandals", "GoldenSandals", "goldsandals", 37, True),
]
SHEER = {"sheerwrap": "wrap", "sheerloincloth": "loincloth", "sheerloinclothnobriefs": "loinclothnobriefs",
         "sheerbriefs": "briefs"}
GOLDEN = {"goldsandals": "sandals"}
# the Golden Sandals' materials: the leather straps polished gold (the studs' own), the sole brushed gold
GOLDEN_ISLANDS = {"patch:strap": "patch:gold", "patch:leather": "patch:gold", "patch:sole": "patch:goldworn"}
# items not built by piece_<key>.build: (module, function)
BUILDERS = {"loincloth": ("piece_loincloth", "build_with_briefs"), "loinclothnobriefs": ("piece_loincloth", "build")}
# BodySlide project names that differ from "Sun Dancer - <stem>"
TITLES = {"LoinclothNoBriefs": "Loincloth without Briefs", "SheerWrap": "Sheer Wrap",
          "SheerLoincloth": "Sheer Loincloth", "SheerLoinclothNoBriefs": "Sheer Loincloth without Briefs",
          "SheerBriefs": "Sheer Briefs", "GoldenSandals": "Golden Sandals"}
SMP_KEY = "HDT Skinned Mesh Physics Object"
t0 = time.time()


def log(msg):
    print("[%6.1fs] %s" % (time.time() - t0, msg), flush=True)


def shader_for(group):
    mats = {p.mat for p in group}
    if "collision" in mats:
        return "invisible"
    if any(getattr(p, "sheer", False) for p in group):
        return "sheer"
    if "chiffon" in mats:
        return "chiffon"
    if mats & {"gold", "gem", "steel"} and not mats & {"linen", "leather", "lining", "edge"}:
        return "gold"
    return "cloth"


def group_by_shape(parts):
    order = []
    for p in parts:
        if p.shape not in order:
            order.append(p.shape)
    return [(name, [p for p in parts if p.shape == name]) for name in order]


def lay_down(v):
    r = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    p = v @ r.T
    c = 0.5 * (p.min(0) + p.max(0))
    return p, r, c


def write_gnd(path, parts, mass, root_name):
    """Ground model: the item laid on its back, static shapes and a convex collision (template: vanilla body_go)."""
    from io_scene_nifly.pyn.pynifly import NifFile
    base = NifFile(GND_TEMPLATE)
    keep = [p for p in parts if p.mat != "collision"]
    allv = np.concatenate([p.v for p in keep])
    _, r, _ = lay_down(allv)
    lv = allv @ r.T
    c = 0.5 * (lv.min(0) + lv.max(0))
    zmin = lv[:, 2].min()
    nif = NifFile()
    nif.initialize("SKYRIMSE", path, root_type="BSFadeNode", root_name=root_name)
    root = nif.root
    rigid.copy_root_extra_data(base.root, nif, root)
    groups = []
    for name, group in group_by_shape(keep):
        data = mk_export.merge_parts(group)
        p = data["v"] @ r.T
        p[:, 0] -= c[0]
        p[:, 1] -= c[1]
        p[:, 2] -= zmin
        key = shader_for(group)
        groups.append((name, {"v": p, "t": data["t"], "uv": data["uv"], "n": data["n"] @ r.T}, key,
                       mk_export.CHIFFON_ALPHA if key in ("chiffon", "sheer") else None))
    mk_export.static_shapes(nif, groups, parent=root)
    pts = np.concatenate([g[1]["v"] for g in groups])
    cal = rigid.inertia_calibration(base.root.collision_object.body)
    info = rigid.add_convex_collision(root, pts, base.root.collision_object, mass, cal, 48)
    nif.save()
    return {"collision": info, "bounds": rigid.bounds(pts)}


def hemisphere(count, seed=7):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(count * 3, 3))
    d = d[d[:, 2] > 0.15][:count]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def compute_ao(parts, occluders, rays=14, reach=1.8):
    from mathutils import Vector
    vs, ts = [], []
    off = 0
    for v, t in occluders:
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    tree = mk_blend.bvh(np.concatenate(vs), np.concatenate(ts))
    dirs = hemisphere(rays)
    for p in parts:
        n = p.normals if getattr(p, "normals", None) is not None else mk_geom.vertex_normals(p.v, p.t)
        a = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        tx = mk_geom.normalize(np.cross(n, a))
        ty = np.cross(n, tx)
        occ = np.zeros(len(p.v))
        for d in dirs:
            w = tx * d[0] + ty * d[1] + n * d[2]
            o = p.v + n * 0.03
            for i in range(len(o)):
                h = tree.ray_cast(Vector(o[i]), Vector(w[i]), reach)
                if h[0] is not None:
                    occ[i] += (1.0 - h[3] / reach) ** 0.5
        p.attrs["ao"] = 1.0 - occ / len(dirs)


def compute_worn_ao(built, skin_v, skin_t):
    """Ambient occlusion baked into the atlas, each part shaded only by what is always worn with it: its own item,
    the items of the other slots and the skin (the sheer veils shade nothing). Items of one slot replace each other
    (the Loincloth with Briefs, the Loincloth without Briefs and the Briefs, slot 52), and a part shared by several
    items is shaded only by what they all have: the briefs by the briefs, not by the loincloth's panels and belt.
    Shaded by every item at once, the Briefs worn alone showed the back panel's edges and the belt as brown smudges
    on the seat (round 6)."""
    slot = {key: partition for key, _, _, partition, _ in ITEMS}

    def shades(p):
        return p.mat not in ("collision", "chiffon") and not p.island.startswith("patch:")
    worn_with = {k: {id(q) for kk, ps in built.items() if kk == k or slot[kk] != slot[k] for q in ps if shades(q)}
                 for k in built}
    owners, every = {}, {}
    for key, parts in built.items():
        for p in parts:
            every[id(p)] = p
            owners.setdefault(id(p), set()).add(key)
    groups = {}
    for pid, keys in owners.items():
        p = every[pid]
        if p.mat == "collision" or p.island.startswith("patch:"):
            continue
        occ = frozenset.intersection(*(frozenset(worn_with[k]) for k in keys))
        groups.setdefault(occ, []).append(p)
    for occ, parts in groups.items():
        compute_ao(parts, [(every[i].v, every[i].t) for i in sorted(occ)] + [(skin_v, skin_t)])
    log("ambient occlusion: %d occluder sets (%s)" % (len(groups), ", ".join(
        "%d parts / %d occluders" % (len(ps), len(o)) for o, ps in groups.items())))


def manifest_entry(p):
    return {"name": p.name, "mat": p.mat, "island": p.island, "v": p.v.astype(np.float32), "t": p.t.astype(np.int32),
            "uv": p.uv_px.astype(np.float32),
            "n": (p.normals if getattr(p, "normals", None) is not None
                  else mk_geom.vertex_normals(p.v, p.t)).astype(np.float32),
            "attrs": {k: np.asarray(a, dtype=np.float32) for k, a in p.attrs.items()
                      if np.asarray(a).ndim == 1 and len(a) == len(p.v)}}


PULSE = [(0.0, 1.0), (0.6, 0.86), (1.3, 0.97), (2.0, 0.8), (2.7, 0.95), (3.4, 1.0)]
SCYTHE_STEM = "EclipseScythe"
# the scythes: one mesh, one atlas layout, a texture set each (make_textures.py "scythe" / "sunscythe" /
# "goldsunscythe"); (stem, file, root, glow colour). (round 10) the Golden Sun Scythe: the Sun Scythe in gold, with
# the Sun Scythe's white-gold glow
SCYTHES = [("EclipseScythe", "scythe.nif", "EclipseScythe", (1.0, 0.72, 0.3)),
           ("SunScythe", "sunscythe.nif", "SunScythe", (1.0, 0.93, 0.74)),
           ("GoldenSunScythe", "goldsunscythe.nif", "GoldenSunScythe", (1.0, 0.93, 0.74))]
SCYTHE_KEYS = {"EclipseScythe": "scythe", "SunScythe": "sunscythe", "GoldenSunScythe": "goldsunscythe"}


def scythe_shader(group, stem=SCYTHE_STEM, glow=(1.0, 0.72, 0.3)):
    mats = {p.mat for p in group}
    if "ember" in mats:
        sh, tex = mk_export.shader("glow", stem)
        return dict(sh, Emissive_Color=[glow[0], glow[1], glow[2], 1.0]), tex
    if mats & {"gold"}:
        return mk_export.shader("gold", stem)
    if stem == "GoldenSunScythe" and mats & {"steel", "wood", "leather"}:
        # (round 10) the blade, the haft and its grips in gold: the gold shader (the disc keeps the sunstone's below)
        return mk_export.shader("gold", stem)
    if mats & {"steel", "obsidian"}:
        if stem in ("SunScythe", "GoldenSunScythe"):
            # white enamel: a softer, broader highlight than the blackened steel, the silver edge still bright
            sh, tex = mk_export.shader("steel", stem)
            return dict(sh, Glossiness=64.0, Spec_Str=1.4, Spec_Color=[1.0, 0.98, 0.95]), tex
        return mk_export.shader("steel", stem)
    return mk_export.shader("cloth", stem)


def write_weapon(path, parts, template, collision_template, root_name, mass, stem=SCYTHE_STEM,
                 glow=(1.0, 0.72, 0.3)):
    from io_scene_nifly.pyn.pynifly import NifFile
    base = NifFile(template)
    coll = NifFile(collision_template)
    bsx = [int(ed.properties.integerData) for ed in base.root.extra_data() if ed.blockname == "BSXFlags"][0]
    nif = NifFile()
    nif.initialize("SKYRIMSE", path, root_type="BSFadeNode", root_name=root_name)
    root = nif.root
    rigid.copy_root_extra_data(base.root, nif, root, bsx_flags=bsx | 1)
    groups = []
    for name, group in group_by_shape(parts):
        data = mk_export.merge_parts(group)
        groups.append((name, {"v": data["v"], "t": data["t"], "uv": data["uv"], "n": data["n"]},
                       scythe_shader(group, stem, glow), None))
    shapes = mk_export.static_shapes(nif, groups, parent=root)
    glowing = [s for s, g in zip(shapes, groups) if g[2][0]["Shader_Type"] == 2]
    if glowing:
        rigid.add_emissive_loop(nif, glowing[0], [(t, (glow[0] * f, glow[1] * f, glow[2] * f)) for t, f in PULSE])
    pts = np.concatenate([g[1]["v"] for g in groups])
    cal = rigid.inertia_calibration(coll.root.collision_object.body)
    info = rigid.add_convex_collision(root, pts, coll.root.collision_object, mass, cal, 48)
    nif.save()
    return {"collision": info, "bounds": rigid.bounds(pts)}


def build_scythe(report):
    import piece_scythe
    parts = piece_scythe.build(log=log)["parts"]
    layout = mk_atlas.pack(parts, ATLAS)
    mk_atlas.apply(parts, layout)
    steel = os.path.join(VANILLA, "weapons", "steel")
    for stem, fname, root_name, glow in SCYTHES:
        key = SCYTHE_KEYS[stem]
        report["items"][key] = write_weapon(os.path.join(MESH_DIR, "..", "..", "..", "Tinesh", "SunDancer", fname),
                                            parts, os.path.join(steel, "steelbattleaxe.nif"),
                                            os.path.join(steel, "1stpersonsteelwaraxe.nif"), root_name, 10.0,
                                            stem, glow)
    compute_ao([p for p in parts if not p.island.startswith("patch:")], [(p.v, p.t) for p in parts])
    manifest = {"size": ATLAS, "layout": layout, "parts": [manifest_entry(p) for p in parts], "stem": SCYTHE_STEM}
    with open(os.path.join(WORK, "texture_manifest_scythe.pkl"), "wb") as f:
        pickle.dump(manifest, f)
    log("scythe exported, atlas %.1f px/unit" % layout["scale"])


ARM_KEYS = ("upperarm", "forearm", "hand", "finger")


def write_first_person(bdata, bsh, globals_, limit=0.5):
    """First-person model of the Wrap: only the arms of its UBE skin (triangles whose three vertices are weighted at
    least `limit` to arm bones), as _0 and _1 for the weight slider. The garment itself is never in view."""
    bones = bdata["bones"]
    arm = np.array([any(k in b.lower() for k in ARM_KEYS) and "clavicle" not in b.lower() for b in bones])
    score = (bdata["w"][:, arm]).sum(1)
    keep = (score[bdata["t"]] >= limit).all(1)
    t = bdata["t"][keep]
    used = np.unique(t)
    remap = -np.ones(len(bdata["v"]), dtype=np.int64)
    remap[used] = np.arange(len(used))
    data = {k: bdata[k][used] for k in ("v", "uv", "n", "w")}
    data.update(t=remap[t], bones=bones, sliders=[], D=np.zeros((len(used), 0, 3), dtype=np.float32))
    ns = mk_export.NifSet("Wrap1st", "wrap_1st", 32, globals_)
    ns.add_shape("BaseShape", data, shader=bsh["shader"], textures=bsh["textures"])
    for suffix in ("_0", "_1"):
        ns.write_single(os.path.join(MESH_DIR, "wrap_1st%s.nif" % suffix))
    log("first-person arms: %d triangles" % len(t))


def load_body():
    import piece_wrap
    ref = pickle.load(open(os.path.join(REF, "body.pkl"), "rb"))
    body = mk_fit.Body(ref)
    path = os.path.join(WORK, "proxy.pkl" if REF_NAME == "ref" else "proxy_%s.pkl" % REF_NAME)
    if os.path.exists(path):
        proxy = pickle.load(open(path, "rb"))
        proxy.tree = mk_blend.bvh(proxy.v, proxy.t)
    else:
        proxy = piece_wrap.make_proxy(body)
        tree, proxy.tree = proxy.tree, None
        pickle.dump(proxy, open(path, "wb"))
        proxy.tree = tree
    return ref, body, proxy


def bone_globals(skel, *bodies):
    g = dict(skel)
    for b in bodies:
        for j, name in enumerate(b.bones):
            g[name] = np.linalg.inv(b.s2b[j])
    return g


def addon_sliders():
    """Sliders of an add-on to the UBE slider sets (body, feet, hands): in an add-on set the UBE sliders keep their data
    in UBE's own .osd, while the add-on's sliders take theirs from the add-on's .osd, named after the set. Their data
    belong to the add-on's author, so the public packages leave them out (MK_PUBLIC=1, build.ps1 -Public)."""
    out = set()
    for key in ("body", "feet", "hands"):
        ref = pickle.load(open(os.path.join(REF, key + ".pkl"), "rb"))
        own = ref["set"] + ".osd"
        files = [{d[2].split("\\")[0] for d in data} for _, data in ref["sliders"]]
        if not any(f and own not in f for f in files):
            continue        # a plain UBE set, no add-on
        out |= {attrs["name"] for (attrs, _), f in zip(ref["sliders"], files) if own in f}
    return out


# the body sliders a garment over the crotch may follow (as an envelope, piece_briefs): the briefs and the loincloths
FIT_INTIMATE = ("Labia", "Vagina", "Clit", "Anal", "Anus", "Pussy", "Penis", "Innie", "Cutepuffyness", "Nyl2")
FIT_ORDER = [("briefs", True), ("loincloth", True), ("loinclothnobriefs", True), ("wrap", False), ("navel", False),
             ("sandals", False), ("bracelets", False), ("armlets", False), ("veils", False), ("collar", False)]


def tested(parts):
    """The surfaces the clipping test looks at (tools/clip_test.py): no linings, colliders or physics bodies."""
    return [p for p in parts if p.mat != "collision" and not p.shape.endswith("Lining") and not p.shape.startswith("EV_")]


def fit_items(built, extra, body, samples):
    """Sample-based fitting of every item to the body samples (installed presets, mixes, slider ends; mk_conform),
    after the per-slider fitting each piece does. Returns a report per test."""
    import mk_conform as MC
    report = {}
    hidden = MC.hidden_mask(body.v, body.tree, MC.pelvis_region(body.v))
    log("fitting: %d skin verts hidden in folds and cavities (not tested)" % hidden.sum())
    body_skin = MC.Skin(body.v, body.t, body.D, body.slider_names, hidden)
    done = set()

    def nog(n):
        return any(k in n for k in mk_export.NO_GARMENT)

    def allowed_for(names, intimate):
        return [not nog(n) or (intimate and any(k in n for k in FIT_INTIMATE)) for n in names]

    def prepare(parts):
        # 1.0 dropped the NO_GARMENT sliders from the garments at export (merge_parts); they are zeroed here instead and
        # kept, so the fitting can use them where the skin needs it (the briefs' envelope is already in place)
        for p in parts:
            if p.D is None or p.shape.startswith("EV_PhysBody") or getattr(p, "keep_all_sliders", False):
                continue
            cols = [j for j, n in enumerate(p.sliders) if nog(n)]
            D = np.array(p.D, dtype=np.float64)
            D[:, cols] = 0.0
            p.D = D.astype(np.float32)
            p.keep_all_sliders = True

    def run(label, carriers, others, skins, intimate, parallel=False):
        names = list(carriers[0].sliders)
        carriers = [p for p in carriers if list(p.sliders) == names]
        rep = MC.conform_garment(carriers, skins, samples, names, allowed_for(names, intimate),
                                 rigid=[MC.is_rigid(p) for p in carriers], parallel=parallel, log=log, label=label)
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

    for key, intimate in FIT_ORDER:
        if key not in built:
            continue
        parts = [p for p in built[key] if id(p) not in done]
        if not parts:
            continue
        prepare(parts)
        carriers = tested(parts)
        others = [p for p in parts if p not in carriers and not p.shape.startswith("EV_PhysBody")]
        if key == "wrap":
            tri = body.inv[body.orig_t["BaseShape"]][extra["wrap"]["keep_tris"]]
            skin = MC.Skin(body.v, tri, extra["wrap"]["D_conf"], body.slider_names)
            run("Wrap vs skin", carriers, others, [skin], False)
            gold = [p for p in carriers if p.shape == "WrapGold"]
            # (round 10: the gold band is a shape of its own; with the cups as before, the medallion and clasp on it)
            cups = [p for p in carriers if p.shape in ("Wrap", piece_wrap.BAND_SHAPE)]
            run("Fringe vs cups", gold, [], [skin_of(cups)], False)
            # (round 9) the straps follow the cups as fitted, and stay in front of them
            piece_wrap.attach_halter(parts)
            straps = piece_wrap.strap_carriers(carriers)     # (round 10: the sun clasps are sewn on, not fitted)
            if straps:
                run("Straps vs cups", straps, [], [skin_of(cups)], False)
                piece_wrap.sync_clasp_beads(parts)      # (round 10) the clasps' beads move with their discs
        elif key == "sandals":
            feet = extra["sandals"]["ref_body"]
            run("Sandals vs body+feet", carriers, others,
                [body_skin, MC.Skin(feet.v, feet.t, feet.D, feet.slider_names)], False)
        else:
            run("%s vs body" % key, carriers, others, [body_skin], intimate)
            if key in ("loincloth", "loinclothnobriefs") and "briefs" in built:
                briefs = [p for p in built["briefs"] if p.shape == "Briefs"]
                run("Loincloth vs briefs", carriers, others, [skin_of(briefs)], intimate, parallel=True)
        done |= {id(p) for p in parts}
    return report


SHEER_SHAPES = {"Wrap": "WrapSheer", "Briefs": "BriefsSheer"}


def make_golden(built, extra, layout):
    """(1.1, round 8) The Golden Sandals: a copy of the Sandals after fitting and the atlas (same geometry, weights,
    slider data, feet and high-heels offset), in which the leather straps are polished gold and the sole brushed gold:
    their parts move to the atlas's uniform gold squares (patch:gold, patch:goldworn) and take the gold material, so
    their shape is drawn with the gold shader. The gold studs, rings and coins stay as they are; the Sandals are not
    changed. A separate item in the same slot."""
    import copy
    for key, src in GOLDEN.items():
        if src not in built:
            continue
        parts = copy.deepcopy(built[src])
        moved = []
        for p in parts:
            target = GOLDEN_ISLANDS.get(p.island)
            if target is None:
                continue
            if target not in layout["islands"]:
                target = "patch:gold"
            p.island = target
            p.mat = "gold"
            moved.append(p)
        mk_atlas.apply(moved, layout)
        built[key] = parts
        extra[key] = dict(extra[src])
        log("%s: %d parts (%d gilded)" % (key, len(parts), len(moved)))


def make_sheer(built, extra, body):
    """(1.1) The sheer items: copies of the Wrap, the two Loincloths and the Briefs (after fitting and the atlas, so
    they keep the fitted data and the same texture islands) in which the linen is a single translucent sheet: its
    lining and rims are left out, the outer layer goes into shapes of its own (one per panel, so the engine sorts the
    layers of blended cloth object by object) drawn double-sided with alpha blending (the veils' material; the atlas
    alpha holds the weave's opacity, opaque on the embroidered bands and hems; opaque shapes ignore it). Leather,
    gold and trims stay as they are; the briefs keep their lined gusset. The originals are not changed."""
    import copy
    import mk_parts
    groups = [("sheerwrap",), ("sheerloincloth", "sheerloinclothnobriefs", "sheerbriefs")]
    for keys in groups:
        keys = [k for k in keys if SHEER[k] in built]
        if not keys:
            continue
        src = copy.deepcopy({k: built[SHEER[k]] for k in keys})    # shared parts stay shared among the copies
        seen = {}
        for k in keys:
            parts = src[k]
            linen = [p.name for p in parts if p.mat == "linen"]
            out = []
            for p in parts:
                if id(p) in seen:
                    out.append(seen[id(p)])
                    continue
                q = p
                base = p.name[:-3] if p.name.endswith("_in") else (p.name[:-4] if p.name.endswith("_rim") else None)
                if base is not None and p.mat in ("lining", "edge") and any(n.startswith(base) for n in linen):
                    if p.name == "briefs_in":
                        # the gusset stays lined (opaque) under the sheer briefs
                        cen = p.v[p.t].mean(1)
                        keep = (np.abs(cen[:, 0]) < 2.6) & (cen[:, 2] < 66.6)
                        attrs = {a: x for a, x in p.attrs.items() if isinstance(x, np.ndarray) and len(x) == len(p.v)}
                        q = mk_parts.sub_part(p.name, p.shape, p.v, p.t, getattr(p, "uv", None), p.island, p.mat,
                                              p.w, p.D, keep, attrs)
                        for a in ("bones", "sliders", "uv_final", "keep_all_sliders"):
                            if hasattr(p, a):
                                val = getattr(p, a)
                                setattr(q, a, val[np.unique(p.t[keep])] if a == "uv_final" else val)
                    else:
                        seen[id(p)] = None
                        continue
                elif p.mat == "linen":
                    q.sheer = True
                    if q.shape.startswith("Loincloth"):
                        q.shape = "LoinclothSheerFront" if "front" in q.name else "LoinclothSheerBack"
                    else:
                        q.shape = SHEER_SHAPES.get(q.shape, q.shape + "Sheer")
                seen[id(p)] = q
                out.append(q)
            built[k] = [p for p in out if p is not None]
            extra[k] = dict(extra[SHEER[k]])
            log("%s: %d parts (%d sheer)" % (k, len(built[k]), sum(getattr(p, "sheer", False) for p in built[k])))


def nipple_envelope(parts, body, names):
    """The sheer cups follow the nipple and areola sliders as a wide envelope (out along the cup's normals, spread
    far over the cup, never in): fitted sample by sample they took the nipples' shapes as crumples."""
    cols = [k for k, n in enumerate(names) if any(s in n for s in ("Nipple", "Areola"))]
    for p in parts:
        if not getattr(p, "sheer", False) or not len(p.t):
            continue
        n = mk_geom.normalize(mk_geom.smooth(mk_geom.vertex_normals(p.v, p.t),
                                             mk_geom.neighbor_pairs(p.t, len(p.v)), 6, 0.5))
        _, _, loc, _, _ = body.project(p.v)
        n = n * np.where(((p.v - loc) * n).sum(1) < 0, -1.0, 1.0)[:, None]
        Di = mk_fit.garment_conform(p.v, np.zeros_like(np.asarray(p.D, dtype=np.float64)), body, slack_margin=0.45,
                                    normals=n, smooth_tris=p.t, smooth_iters=160, min_cos=0.65)
        D = np.array(p.D, dtype=np.float64)
        D[:, cols] = Di[:, cols]
        p.D = D.astype(np.float32)


def fit_sheer_wrap(built, body, samples):
    """The Sheer Wrap over the whole body: the cups follow the nipple and areola sliders as an envelope
    (nipple_envelope), then the whole item is fitted sample by sample to the full body, since nothing under the sheer
    cups can be pulled in."""
    import mk_conform as MC
    hidden = MC.hidden_mask(body.v, body.tree, MC.pelvis_region(body.v))
    skin = MC.Skin(body.v, body.t, body.D, body.slider_names, hidden)
    parts = built["sheerwrap"]
    carriers = tested(parts)
    others = [p for p in parts if p not in carriers]
    names = list(carriers[0].sliders)
    carriers = [p for p in carriers if list(p.sliders) == names]
    nipple_envelope(carriers, body, names)
    # then fitted with the nipple sliders too: the envelope does most of it, the fitting only the rest, spread wide
    # (fitted alone, the cups took the nipples' shapes as crumples)
    allowed = [not any(k in n for k in mk_export.NO_GARMENT) or any(k in n for k in ("Nipple", "Areola"))
               for n in names]
    rep = MC.conform_garment(carriers, [skin], samples, names, allowed, rigid=[MC.is_rigid(p) for p in carriers],
                             log=log, label="Sheer Wrap vs body", spread=40)
    rep["propagated_parts"] = MC.propagate(carriers, others, names)
    out = {"Sheer Wrap vs body": rep}
    # (round 9) the straps sewn to the sheer cups as these were fitted (single sheets, no rim), in front of them
    piece_wrap.attach_halter(parts)
    straps = piece_wrap.strap_carriers(carriers)     # (round 10: the sun clasps are sewn on, not fitted)
    cups = [p for p in carriers if p.shape == "WrapSheer"]
    if straps and cups:
        out["Sheer straps vs cups"] = MC.conform_garment(straps, [parts_skin(cups)], samples, names, allowed,
                                                         rigid=[MC.is_rigid(p) for p in straps], log=log,
                                                         label="Sheer straps vs cups")
        piece_wrap.sync_clasp_beads(parts)      # (round 10) the clasps' beads move with their discs
    for p in carriers + others:
        p.keep_all_sliders = True
    return out


def parts_skin(parts):
    """Garment parts welded into one surface (with their slider data) for fitting other parts over them."""
    import mk_conform as MC
    gv = np.concatenate([p.v for p in parts])
    off = np.cumsum([0] + [len(p.v) for p in parts[:-1]])
    gt = np.concatenate([p.t + o for p, o in zip(parts, off)])
    names = list(parts[0].sliders)
    gD = np.concatenate(MC.columns(parts, names))
    wv, wt, first, _ = mk_fit.welded(gv, gt)
    return MC.Skin(wv, wt, gD[first], names)


def main():
    import importlib
    os.makedirs(OUT, exist_ok=True)
    if os.environ.get("MK_PUBLIC") == "1":
        mk_export.EXCLUDE_SLIDERS = addon_sliders()
        log("public build: %d add-on sliders left out of the BodySlide data" % len(mk_export.EXCLUDE_SLIDERS))
    if ONLY == ["scythe"]:
        os.makedirs(os.path.join(OUT, "data", "meshes", "Tinesh", "SunDancer"), exist_ok=True)
        report = {"items": {}}
        build_scythe(report)
        merge_report(report)
        return
    ref, body, proxy = load_body()
    skel = pickle.load(open(os.path.join(REF, "skeleton.pkl"), "rb"))
    feet_ref = pickle.load(open(os.path.join(REF, "feet.pkl"), "rb"))
    attrs = list(body.slider_attrs) + [a for a, _ in feet_ref["sliders"]
                                       if a["name"] not in body.slider_names and a.get("uv") != "true"]
    real, synth, ends = mk_preset.fit_samples(attrs, WORK)
    corpus = real + synth + ends
    log("references, %d body samples (%d from presets, %d mixed, %d slider ends)"
        % (len(corpus), len(real), len(synth), len(ends)))
    built, extra = {}, {}
    cache_parts = os.environ.get("MK_PARTS_CACHE")      # development: the pieces before fitting, built once
    if cache_parts and os.path.exists(cache_parts):
        built, extra = pickle.load(open(cache_parts, "rb"))
        log("pieces from %s" % cache_parts)
    for key, stem, out_name, partition, _ in ITEMS:
        if (ONLY and key not in ONLY) or key in built or key in SHEER or key in GOLDEN:
            continue
        module, func = BUILDERS.get(key, ("piece_" + key, "build"))
        fn = getattr(importlib.import_module(module), func)
        res = fn(body, proxy, log, corpus=corpus) if key == "wrap" else fn(body, proxy, log)
        built[key] = res["parts"]
        extra[key] = res
        log("%s built" % key)
    if cache_parts and not os.path.exists(cache_parts):
        with open(cache_parts, "wb") as f:
            pickle.dump((built, {k: {kk: vv for kk, vv in r.items() if kk != "proxy"} for k, r in extra.items()}), f)
    fit = {}
    if os.environ.get("MK_NOFIT") != "1":
        fit = fit_items(built, extra, body, [vals for _, vals in corpus])
        with open(os.path.join(OUT, "fit_report.json"), "w", encoding="utf-8") as f:
            json.dump(fit, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    every = [p for parts in built.values() for p in parts]
    layout = mk_atlas.pack(every, ATLAS)
    mk_atlas.apply(every, layout)
    log("atlas %.1f px/unit, %d islands" % (layout["scale"], len(layout["islands"])))
    originals = dict(built)
    if not ONLY or any(k in ONLY for k in SHEER):
        make_sheer(built, extra, body)
        if os.environ.get("MK_NOFIT") != "1" and "sheerwrap" in built:
            fit.update(fit_sheer_wrap(built, body, [vals for _, vals in corpus]))
            with open(os.path.join(OUT, "fit_report.json"), "w", encoding="utf-8") as f:
                json.dump(fit, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if not ONLY or any(k in ONLY for k in GOLDEN):
        make_golden(built, extra, layout)
    if os.environ.get("MK_SAVE_PARTS"):
        # (1.1) the finished UBE pieces (fitted, with their atlas uvs): tools/build_3ba.py converts them to CBBE 3BA
        with open(os.environ["MK_SAVE_PARTS"], "wb") as f:
            pickle.dump((built, {k: {kk: vv for kk, vv in r.items() if kk not in ("proxy", "ref_body")}
                                 for k, r in extra.items()}, layout), f)
        log("pieces saved for the 3BA conversion")
    others = [extra[k]["ref_body"] for k in extra if extra[k].get("ref_body") is not None]
    globals_ = bone_globals(skel, body, *others)
    for res in extra.values():
        if res.get("fx"):
            globals_.update(res["fx"]["globals"])     # physics bones (cloth chains) and their skeleton chain
    os.makedirs(MESH_DIR, exist_ok=True)
    os.makedirs(SHAPEDATA, exist_ok=True)
    report = {"atlas": {"size": ATLAS, "px_per_unit": layout["scale"]}, "items": {}}
    sets, names = [], []
    for key, stem, out_name, partition, bodyslide in ITEMS:
        if key not in built:
            continue
        res = extra[key]
        ns = mk_export.NifSet(stem, out_name, partition, globals_)
        if res.get("fx"):
            # SMP: the chain bones as nodes under the pelvis, the system file named on the root
            ns.nodes = [(n, parent, globals_[n]) for n, parent in res["fx"]["hierarchy"]]
            ns.root_extras.append((SMP_KEY, "meshes\\%s\\%s.xml" % (MESH_REL, out_name)))
            with open(os.path.join(MESH_DIR, out_name + ".xml"), "w", encoding="utf-8", newline="\r\n") as f:
                f.write(res["fx"]["xml"])
        slider_attrs = list(body.slider_attrs)
        if key == "sheerwrap":
            # under the sheer cups the whole body, as UBE made it (nothing trimmed, nothing pulled in)
            bdata, bsh = mk_export.body_shape_data(ref, body, np.ones(len(ref["shapes"]["BaseShape"]["t"]), bool))
            ns.add_shape("BaseShape", bdata, shader=bsh["shader"], textures=bsh["textures"], keep_all=True,
                         partition=32)
            slider_attrs += list(body.uv_attrs)
        if key == "wrap":
            bdata, bsh = mk_export.body_shape_data(ref, body, res["keep_tris"], D_weld=res["D_conf"],
                                                   changed=res["under"])
            # all of the kept skin in partition 32: the UBE body puts the pubic area up to the lower belly in
            # partition 53, which the game hides whenever another item uses slot 53 (the player's chest piercings
            # do: the strip of belly between the briefs and z 73.5 vanished and showed the background)
            ns.add_shape("BaseShape", bdata, shader=bsh["shader"], textures=bsh["textures"], keep_all=True,
                         partition=32)
            slider_attrs += list(body.uv_attrs)
        if key == "wrap":
            write_first_person(bdata, bsh, globals_)
        if res.get("skin"):
            sdata, ssh, sattrs = res["skin"]
            ns.add_shape(sdata["name"], sdata, shader=ssh["shader"], textures=ssh["textures"], keep_all=True)
            have = {a["name"] for a in slider_attrs}
            slider_attrs += [a for a in sattrs if a["name"] not in have]
        for name, group in group_by_shape(built[key]):
            bones = res.get("bones", body.bones)
            data = mk_export.merge_parts(group, bones)
            data["w"], data["D"] = mk_fit.weld_attributes(data["v"], [data["w"], data["D"]])
            ns.add_shape(name, data, shader_for(group), extras=res.get("extras", {}).get(name, ()))
        if bodyslide:
            ns.write_shapedata(SHAPEDATA)
            ns.write_meshes(MESH_DIR, "%s\\%s.tri" % (MESH_REL, out_name), slider_attrs)
            title = "Sun Dancer - %s" % TITLES.get(stem, stem)
            sets.append(ns.slider_set(title, GROUP, "meshes\\" + MESH_REL, slider_attrs))
            names.append(title)
        else:
            ns.write_single(os.path.join(MESH_DIR, "%s.nif" % out_name))
        allv = np.concatenate([s["data"]["v"] for s in ns.shapes if s["name"] not in ("BaseShape", "Feet")])
        report["items"][key] = {"shapes": {s["name"]: [len(s["data"]["v"]), len(s["data"]["t"])] for s in ns.shapes},
                                "sliders": {s["name"]: len(s["diffs"]) for s in ns.shapes},
                                "bounds": rigid.bounds(allv)}
        heavy = ("wrap", "loincloth", "loinclothnobriefs", "sheerwrap", "sheerloincloth", "sheerloinclothnobriefs")
        report["items"][key]["gnd"] = write_gnd(os.path.join(MESH_DIR, "%s_gnd.nif" % out_name), built[key],
                                                1.5 if key in heavy else 1.0, "SunDancer%sGnd" % stem)
        log("%s exported" % key)
    if sets:
        mk_bs.write_osp(os.path.join(BS_DIR, "SliderSets", "Sun Dancer.osp"), sets)
        mk_bs.write_groups(os.path.join(BS_DIR, "SliderGroups", "Sun Dancer.xml"),
                           {GROUP: names, "UBE": names, "UBE Outfits": names})
    # the skin as worn: with the Wrap, only its trimmed skin (the full body's nipples and vulva would darken the
    # cups and briefs from inside)
    skin_t = body.t if "wrap" not in extra else body.inv[body.orig_t["BaseShape"]][extra["wrap"]["keep_tris"]]
    compute_worn_ao(originals, body.v, skin_t)
    log("ambient occlusion")
    motifs = {}
    for p in every:
        motifs.update(getattr(p, "motifs", None) or {})
    manifest = {"size": ATLAS, "layout": layout, "parts": [manifest_entry(p) for p in every], "stem": mk_export.STEM,
                "motifs": motifs}
    with open(os.path.join(WORK, "texture_manifest.pkl"), "wb") as f:
        pickle.dump(manifest, f)
    if not ONLY or "scythe" in ONLY:
        os.makedirs(os.path.join(OUT, "data", "meshes", "Tinesh", "SunDancer"), exist_ok=True)
        build_scythe(report)
    merge_report(report)
    log("done")


def merge_report(report):
    path = os.path.join(OUT, "meshes_report.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"items": {}}
    old.setdefault("items", {}).update(report["items"])
    for k, v in report.items():
        if k != "items":
            old[k] = v
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
