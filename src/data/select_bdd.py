import csv
import random
import zipfile
from collections import Counter
from pathlib import Path
import ijson  

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = PROJECT_ROOT / "BDD100k.zip"
OUT = PROJECT_ROOT / "dataset" / "bdd_selected"
LABELS_JSON = "bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json"

TOTAL = 1000
VAL_FRAC = 0.10
QUOTA = {"motor": None, "bike": None, "foggy": None, "bus": 150}   
SEED = 42
WEATHER = {"rainy", "snowy", "foggy"}
CLASS_MAP = {"person": 0, "bike": 1, "car": 2, "motor": 3, "bus": 5, "truck": 7}
DROP_RIDER = True   
W, H = 1280, 720    


def load_candidates():
    cands = []
    with zipfile.ZipFile(ZIP_PATH) as z, z.open(LABELS_JSON) as f:
        for e in ijson.items(f, "item"):
            a = e["attributes"]
            if a["weather"] not in WEATHER:
                continue
            boxes = []
            for l in e.get("labels", []):
                c = l["category"]
                if "box2d" not in l:
                    continue
                if c == "rider":
                    if DROP_RIDER:
                        continue
                    c = "person"
                if c not in CLASS_MAP:
                    continue
                b = l["box2d"]
                x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
                x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
                y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                boxes.append((CLASS_MAP[c], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
            if boxes:
                cands.append({"name": e["name"], "weather": a["weather"],
                              "time": a["timeofday"], "boxes": boxes})
    return cands


def select(cands):
    rng = random.Random(SEED)
    rng.shuffle(cands)
    has = lambda c, cid: any(b[0] == cid for b in c["boxes"])
    groups = [
        ("motor", lambda c: has(c, 3)),
        ("bike", lambda c: has(c, 1)),
        ("foggy", lambda c: c["weather"] == "foggy"),
        ("bus", lambda c: has(c, 5)),
    ]
    chosen, names = [], set()
    for g, cond in groups:
        pool = [c for c in cands if c["name"] not in names and cond(c)]
        take = pool if QUOTA[g] is None else pool[:QUOTA[g]]
        take = take[:TOTAL - len(chosen)]
        for c in take:
            c["group"] = g
        chosen += take
        names |= {c["name"] for c in take}
    rest = [c for c in cands if c["name"] not in names]
    for c in rest[:TOTAL - len(chosen)]:
        c["group"] = "other"
        chosen.append(c)
    return chosen


def main():
    cands = load_candidates()
    print(f"candidati (rainy/snowy/foggy, cu cel putin o caseta): {len(cands)}")
    chosen = select(cands)

    rng = random.Random(SEED)
    rng.shuffle(chosen)
    n_val = round(len(chosen) * VAL_FRAC)
    for i, c in enumerate(chosen):
        c["split"] = "val" if i < n_val else "train"

    with zipfile.ZipFile(ZIP_PATH) as z:
        index = {}
        for n in z.namelist():
            if "/images/100k/" in n and n.lower().endswith(".jpg"):
                index.setdefault(Path(n).name, n)
        missing = 0
        for split in ("train", "val"):
            (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for c in chosen:
            src = index.get(c["name"])
            if src is None:
                missing += 1
                c["split"] = None
                continue
            stem = "bdd_" + Path(c["name"]).stem
            (OUT / "images" / c["split"] / f"{stem}.jpg").write_bytes(z.read(src))
            (OUT / "labels" / c["split"] / f"{stem}.txt").write_text(
                "".join(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n" for b in c["boxes"]))
    chosen = [c for c in chosen if c["split"]]

    with open(OUT / "selection.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "split", "weather", "timeofday", "group", "n_boxes"])
        for c in chosen:
            wr.writerow(["bdd_" + c["name"], c["split"], c["weather"], c["time"], c["group"], len(c["boxes"])])

    print(f"selectate: {len(chosen)}  (lipsa din zip: {missing})")
    for split in ("train", "val"):
        sel = [c for c in chosen if c["split"] == split]
        inst = Counter(b[0] for c in sel for b in c["boxes"])
        print(f"  {split}: {len(sel)} imagini | instante " +
              " ".join(f"{k}:{inst[v]}" for k, v in CLASS_MAP.items()))
    print("  vreme:", dict(Counter(c["weather"] for c in chosen)),
          "| zi/noapte:", dict(Counter("night" if c["time"] == "night" else "day" for c in chosen)),
          "| grupuri:", dict(Counter(c["group"] for c in chosen)))


if __name__ == "__main__":
    main()
