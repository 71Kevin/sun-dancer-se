"""Puts rendered cells together in a grid with captions: python tools/dev/grid.py <spec.json>
spec: {"out": png, "rows": [[[cell_png, caption], ...], ...]}; the cells are deleted afterwards."""
import json
import os
import sys

import cv2
import numpy as np

spec = json.load(open(sys.argv[1]))
rows = []
for row in spec["rows"]:
    cells = []
    for path, caption in row:
        img = cv2.imread(path)
        cv2.putText(img, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        cells.append(img)
        os.remove(path)
    rows.append(np.hstack(cells))
width = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
cv2.imwrite(spec["out"], np.vstack(rows))
os.remove(sys.argv[1])
print("wrote", spec["out"])
