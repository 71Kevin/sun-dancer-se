import os
import re

import numpy as np

MODS = os.environ.get("MK_MODS", r"C:\Modding\TrueNorth\mods")
# slider sets of custom non-human race bodies (their own base shape and skin): their presets are no bodies the outfit
# is worn on, and their extreme values skewed the fit's mixes and slider ends (round 8: the Mal0 race preset made the
# briefs' sample fit diverge)
EXCLUDE_SETS = ("mal0",)


def read_preset(path, name=None):
    s = open(path, encoding="utf-8-sig", errors="replace").read()
    presets = re.findall(r'<Preset name="([^"]+)"[^>]*>(.*?)</Preset>', s, re.S)
    for pname, body in presets:
        if name is None or pname == name:
            vals = {}
            for m in re.finditer(r'<SetSlider name="([^"]+)" size="(small|big)" value="(-?[0-9.]+)"', body):
                name = m.group(1).replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")
                vals.setdefault(name, {})[m.group(2)] = float(m.group(3)) / 100.0
            return pname, vals
    raise KeyError(name)


def slider_values(slider_attrs, preset_vals, weight=1.0):
    out = {}
    for a in slider_attrs:
        n = a["name"]
        small = float(a.get("small", 0)) / 100.0
        big = float(a.get("big", 0)) / 100.0
        pv = preset_vals.get(n, {})
        small = pv.get("small", small)
        big = pv.get("big", big)
        val = small + (big - small) * weight
        if a.get("invert") == "true":
            val = 1.0 - val
        if a.get("uv") == "true":
            continue
        out[n] = val
    return out


def corpus(slider_attrs, mods_dir=MODS, weights=(0.0, 1.0), set_filter="UBE"):
    """Every BodySlide preset in the mods folder whose slider set name contains set_filter, at the given weights.
    Duplicate preset names (the same preset installed by several mods) are read once."""
    out = []
    seen = set()
    for root, dirs, files in os.walk(mods_dir):
        if os.path.basename(root).lower() != "sliderpresets":
            continue
        for fn in sorted(files):
            if not fn.lower().endswith(".xml"):
                continue
            path = os.path.join(root, fn)
            s = open(path, encoding="utf-8-sig", errors="replace").read()
            for pname, attrs in re.findall(r'<Preset name="([^"]+)"([^>]*)>', s):
                m = re.search(r'set="([^"]*)"', attrs)
                if set_filter and (not m or set_filter.lower() not in m.group(1).lower()):
                    continue
                if m and any(x in m.group(1).lower() for x in EXCLUDE_SETS):
                    continue
                if pname in seen:
                    continue
                seen.add(pname)
                _, vals = read_preset(path, pname)
                for wgt in weights:
                    out.append((pname, slider_values(slider_attrs, vals, wgt)))
    return out


def extra_samples(work):
    """Extra body samples for the fitting and the tests: <work>/extra_samples.json, a list of {"name": ..., "values":
    {slider: value}} (e.g. a character's in-game body: BodySlide base preset plus its RaceMenu/OBody morphs). The
    cache folder is not versioned, so personal bodies stay out of the repository."""
    import json
    path = os.path.join(work, "extra_samples.json")
    if not os.path.exists(path):
        return []
    return [(e["name"], {k: float(v) for k, v in e["values"].items()}) for e in json.load(open(path, encoding="utf-8"))]


def synthetic(real, count=150, seed=23, mix=0.3):
    """Bodies mixed from the real presets: each starts from one sample and takes every slider's value from another
    random sample with probability `mix` (the combinations stay within what presets do, but were not all made)."""
    rng = np.random.default_rng(seed)
    names = sorted({n for _, v in real for n in v})
    out = []
    for k in range(count):
        base = dict(real[rng.integers(len(real))][1])
        for n in names:
            if rng.random() < mix:
                base[n] = real[rng.integers(len(real))][1].get(n, 0.0)
        out.append(("synthetic %03d" % k, base))
    return out


def extremes(real, min_abs=0.05):
    """Each slider alone at the ends of the range the presets use."""
    names = sorted({n for _, v in real for n in v})
    out = []
    for n in names:
        vals = [v.get(n, 0.0) for _, v in real]
        for x in sorted({min(vals), max(vals)}):
            if abs(x) >= min_abs:
                out.append(("%s %+.2f" % (n, x), {n: x}))
    return out


def fit_samples(slider_attrs, work, mods_dir=MODS, set_filter="UBE"):
    """The bodies a garment is fitted and tested on: (real, synthetic, extremes), each a list of (name, values).
    real: every installed preset at weights 0, 0.5 and 1 plus the extra samples (extra_samples)."""
    real = corpus(slider_attrs, mods_dir, weights=(0.0, 0.5, 1.0), set_filter=set_filter) + extra_samples(work)
    return real, synthetic(real), extremes(real)


def apply(v, D, sliders, values):
    out = np.array(v, dtype=np.float64)
    for j, n in enumerate(sliders):
        if n in values and values[n] != 0:
            out += D[:, j] * values[n]
    return out
