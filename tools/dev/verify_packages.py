"""Checks the release packages: archive integrity, layout (1.0: one folder; 1.1: FOMOD with "00 Core" for CBBE 3BA and
"01 UBE"), identical plugin/meshes/BodySlide data across the resolutions, DDS sizes per resolution, PBR add-on
contents, BodySlide data (UBE's own sliders all there, no add-on sliders, the 3BA projects), FOMOD files, and no
personal data in any text or plugin file.

  python tools\\dev\\verify_packages.py [version] [dist folder] [resolutions, e.g. 2K,4K,8K]"""
import hashlib
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEVENZIP = os.environ.get("MK_7Z", r"C:\Modding\_tools\7z\7z.exe")
VERSION = sys.argv[1] if len(sys.argv) > 1 else "1.1"
DIST = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "dist")
SIZES = {"2K": 2048, "4K": 4096, "8K": 8192}
if len(sys.argv) > 3:
    SIZES = {k: v for k, v in SIZES.items() if k in sys.argv[3].split(",")}
# the sliders of the add-on to the UBE slider sets, when it is installed: none may reach a package
ADDON = os.path.join(os.environ.get("MK_MODS", r"C:\Modding\TrueNorth\mods"), r"[NoDelete] UBE 2.0 - Necoco Body v2 (Discord)",
                     r"CalienteTools\Bodyslide\SliderSets")
# UBE's own sliders that the 1.0 packages lost (their data overridden by that add-on): all must be there in 1.1
UBE_OWN = ("FitnessDetails_2.0", "Hip_narrow", "Skinny2.0")
# text that must never be in a package: local paths, the add-on, and the personal test presets' names
# (tools/presets.local.json, not tracked)
PRIVATE = [b"C:\\Users", b"C:\\Modding", b"Necoco"]
try:
    sys.path.insert(0, os.path.join(ROOT, "tools", "lib"))
    import mk_testpresets
    PRIVATE += sorted({n.split(" - ")[0].encode("utf-8") for n in mk_testpresets.TEST_PRESETS if " - " in n})
except Exception:
    pass
problems = []


def bad(msg):
    problems.append(msg)
    print("PROBLEM:", msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dds_size(path):
    with open(path, "rb") as f:
        head = f.read(148)
    h, w = struct.unpack_from("<II", head, 12)
    mips = struct.unpack_from("<I", head, 28)[0]
    return w, h, mips


def addon_slider_names():
    """The add-on's own sliders: those of its slider sets that UBE's sets do not have. (UBE sliders whose data the
    add-on overrides are UBE's, and belong in the packages with UBE's data: 1.0 left them out by taking every slider
    with add-on data for an add-on slider.)"""
    names = set()
    if not os.path.isdir(ADDON):
        return names
    from xml.etree import ElementTree as ET
    for f in os.listdir(ADDON):
        for s in ET.parse(os.path.join(ADDON, f)).getroot().iter("Slider"):
            if any("Necoco" in (d.text or "") for d in s.iter("Data")):
                names.add(s.get("name"))
    ube = os.path.join(os.path.dirname(os.path.dirname(ADDON)), "..", "..", "[NoDelete] UBE 2.0 - Ultimate Body Enhancer",
                       "CalienteTools", "BodySlide", "SliderSets")
    ube = os.path.normpath(ube)
    if os.path.isdir(ube):
        for f in os.listdir(ube):
            if f.startswith("UBE SE 2.0 Release") and f.endswith(".osp"):
                names -= {s.get("name") for s in ET.parse(os.path.join(ube, f)).getroot().iter("Slider")}
    return names


def osp_sliders(path):
    osp = open(path, encoding="utf-8").read()
    return {s.replace("&gt;", ">").replace("&lt;", "<").replace("&amp;", "&")
            for s in re.findall(r'<Slider name="([^"]+)"', osp)}


def check_private(root, name):
    for d, _, fs in os.walk(root):
        for f in fs:
            if not f.lower().endswith((".xml", ".osp", ".json", ".esp", ".txt", ".ini", ".tri", ".nif")):
                continue
            data = open(os.path.join(d, f), "rb").read()
            for word in PRIVATE:
                if word in data:
                    bad("%s: %r in %s" % (name, word.decode(), os.path.relpath(os.path.join(d, f), root)))


def main():
    tmp = tempfile.mkdtemp(prefix="sd_pkg_")
    shared = {}
    addon = addon_slider_names()
    # (1.1: .zip by default; .7z with build.ps1 -Format 7z and in 1.0)
    names = [f for f in os.listdir(DIST) if f.endswith((".zip", ".7z")) and os.path.isfile(os.path.join(DIST, f))]
    for res, px in SIZES.items():
        mains = [f for f in names if f.startswith("Sun Dancer - ") and "PBR" not in f and "(%s)" % res in f
                 and os.path.splitext(f)[0].endswith(" - " + VERSION)]
        if len(mains) != 1:
            bad("%s: main packages %s" % (res, mains))
            continue
        ext = os.path.splitext(mains[0])[1]
        for name in (mains[0], "Sun Dancer - PBR for PG Patcher (%s) - %s%s" % (res, VERSION, ext)):
            arc = os.path.join(DIST, name)
            if not os.path.exists(arc):
                bad("missing " + name)
                continue
            t = subprocess.run([SEVENZIP, "t", arc], capture_output=True, text=True)
            if "Everything is Ok" not in t.stdout:
                bad("7z t failed: " + name)
            out = os.path.join(tmp, ("pbr" if "PBR" in name else "main") + res)
            subprocess.run([SEVENZIP, "x", "-y", "-o" + out, arc], capture_output=True, check=True)
            files = [os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs]
            tops = sorted({f.split(os.sep)[0] for f in files})
            check_private(out, name)
            if "PBR" in name:
                if tops != ["PBRNifPatcher", "textures"]:
                    bad("%s: top level %s" % (name, tops))
                for stem, want in (("SunDancer", px), ("SunDancer_rmaos", px // 2)):
                    w, h, _ = dds_size(os.path.join(out, "textures", "pbr", "Tinesh", "SunDancer", stem + ".dds"))
                    if (w, h) != (want, want):
                        bad("%s: %s is %dx%d" % (name, stem, w, h))
                for stem in ("EclipseScythe", "SunScythe", "GoldenSunScythe"):     # (round 10: + the golden one)
                    if not os.path.exists(os.path.join(out, "textures", "pbr", "Tinesh", "SunDancer", stem + ".dds")):
                        bad("%s: no PBR %s" % (name, stem))
                print("%-52s ok: %d files, %.1f MB" % (name, len(files), os.path.getsize(arc) / 2 ** 20))
                continue
            fomod = tops == ["00 Core", "01 UBE", "fomod"]
            if not fomod and tops != ["CalienteTools", "[Tinesh] Sun Dancer.esp", "meshes", "textures"]:
                bad("%s: top level %s" % (name, tops))
            core = os.path.join(out, "00 Core") if fomod else out
            ube = os.path.join(out, "01 UBE") if fomod else out
            need = [os.path.join(core, "[Tinesh] Sun Dancer.esp"),
                    os.path.join(core, "meshes", "Tinesh", "SunDancer", "sunscythe.nif"),
                    os.path.join(core, "textures", "Tinesh", "SunDancer", "SunScythe.dds"),
                    os.path.join(core, "meshes", "Tinesh", "SunDancer", "goldsunscythe.nif"),
                    os.path.join(core, "textures", "Tinesh", "SunDancer", "GoldenSunScythe.dds")]
            if fomod:
                need += [os.path.join(out, "fomod", "info.xml"), os.path.join(out, "fomod", "ModuleConfig.xml"),
                         os.path.join(ube, "[Tinesh] Sun Dancer UBE patch.esp"),
                         os.path.join(core, "CalienteTools", "BodySlide", "SliderSets", "Sun Dancer 3BA.osp")]
            for p in need:
                if not os.path.exists(p):
                    bad("%s: missing %s" % (name, os.path.relpath(p, out)))
            for f in files:
                if not re.search(r"textures\\Tinesh\\SunDancer\\[^\\]+\.dds$", f):
                    shared.setdefault(f, {})[res] = sha(os.path.join(out, f))
            tex = os.path.join(core, "textures", "Tinesh", "SunDancer")
            for stem, want in (("SunDancer", px), ("SunDancer_n", px), ("SunDancer_m", px // 4)):
                w, h, mips = dds_size(os.path.join(tex, stem + ".dds"))
                if (w, h) != (want, want) or mips != int(round(math.log2(max(w, h)))) + 1:
                    bad("%s: %s is %dx%d with %d mips" % (name, stem, w, h, mips))
            ube_osp = os.path.join(ube, "CalienteTools", "BodySlide", "SliderSets", "Sun Dancer.osp")
            sl = osp_sliders(ube_osp)
            if sl & addon:
                bad("%s: add-on sliders in the UBE BodySlide data: %s" % (name, sorted(sl & addon)[:10]))
            missing = [s for s in UBE_OWN if s not in sl]
            if missing:
                bad("%s: UBE sliders missing: %s" % (name, missing))
            n3 = len(osp_sliders(os.path.join(core, "CalienteTools", "BodySlide", "SliderSets", "Sun Dancer 3BA.osp"))) \
                if fomod else 0
            projects = len(re.findall(r"<SliderSet ", open(ube_osp, encoding="utf-8").read()))
            print("%-52s ok: %d files, UBE %d projects / %d sliders, 3BA %d sliders, atlas %d px, %.1f MB"
                  % (name, len(files), projects, len(sl), n3, px, os.path.getsize(arc) / 2 ** 20))
    differ = [f for f, h in shared.items() if len(set(h.values())) != 1 or len(h) != len(SIZES)]
    print("files shared by the outfit packages: %d, identical in all: %d" % (len(shared), len(shared) - len(differ)))
    for f in differ[:10]:
        bad("differs between resolutions: " + f)
    print("PROBLEMS", len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
