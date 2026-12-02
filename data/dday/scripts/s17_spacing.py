import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
OUT = Path(__file__).parent
if __name__ == "__main__":
    deps = json.loads((OUT / "dday_depots.json").read_text())["leveldesign_3v3_v01.scenario"]
    P = np.array([[d["x"], d["y"]] for d in deps]) / 260
    dd, _ = cKDTree(P).query(P, k=2)
    nn = dd[:, 1]
    print("D-Day 3v3 depots:", len(P), "nearest neighbour (m): min %.0f median %.0f max %.0f" % (nn.min(), np.median(nn), nn.max()))
    print(sorted(np.round(nn).astype(int)))
