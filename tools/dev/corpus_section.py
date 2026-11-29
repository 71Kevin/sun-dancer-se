"""Markdown tables of tools/clip_corpus.py reports, for docs/QA.md (through qa_report.py's extra sections):

  python tools/dev/corpus_section.py <out.json> "<title>=<clip_corpus.json>" ["<title>=<clip_corpus.json>" ...]

Each report becomes a section: per test, the samples (installed presets at weights 0/50/100, mixes of presets,
single sliders at their extremes) in which skin comes through, the presets involved, the deepest poke and the skin
points left out because the skin itself turned over there."""
import json
import sys

out = {}
for arg in sys.argv[2:]:
    title, path = arg.split("=", 1)
    rep = json.load(open(path, encoding="utf-8"))["static"]
    lines = ["A poke is a covered skin vertex that ends up more than 0.05 outside the garment (rays along the skin's "
             "normal, as in the tables above); skin hidden inside the body's own folds and cavities is not tested, and "
             "skin that turns over (its normal more than ~73 degrees from rest, the vulva's inner folds under the "
             "strongest presets) is counted apart. Cells: samples with pokes / samples (presets involved), deepest "
             "poke.", "",
             "| Test | covered verts | installed presets (0/50/100) | mixes of presets | single sliders at their ends "
             "| turned-over skin points |", "|---|---|---|---|---|---|"]
    for name, row in rep.items():
        cells = []
        turned = 0
        for key in ("presets", "mixed", "slider_ends"):
            r = row[key]
            turned += r.get("turned_over_skin_verts", 0)
            cells.append("0 / %d" % r["samples"] if not r["with_pokes"] else
                         "%d / %d (%d), %.2f" % (r["with_pokes"], r["samples"], r["presets"], r["worst"]))
        lines.append("| %s | %d | %s | %d |" % (name, row["covered"], " | ".join(cells), turned))
    out[title] = lines
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
print("written", sys.argv[1], list(out))
