import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))  
from src.preprocess import enhance  

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("Preprocessor")

load_dotenv(PROJECT_ROOT / ".env")
DATASET_DIR = (PROJECT_ROOT / os.getenv("DATASET_DIR", "./dataset")).resolve()

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

SOURCES = {
    "dawn": {"src": DATASET_DIR / "raw", "dst": DATASET_DIR / "preprocessed",
             "splits": ["train", "val", "test"]},
    "bdd": {"src": DATASET_DIR / "bdd_selected", "dst": DATASET_DIR / "bdd_selected_preprocessed",
            "splits": ["train", "val"]},
}

MERGE_INTO = {"src": DATASET_DIR / "raw", "dst": DATASET_DIR / "preprocessed"}


def preprocess_split(src_dir: Path, dst_dir: Path, split: str, overwrite=False, limit=None):
    src_img_dir, src_lbl_dir = src_dir / "images" / split, src_dir / "labels" / split
    dst_img_dir, dst_lbl_dir = dst_dir / "images" / split, dst_dir / "labels" / split
    if not src_img_dir.exists():
        logger.warning("Lipseste %s, sar peste split-ul %s", src_img_dir, split)
        return
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(f for f in src_img_dir.iterdir() if f.suffix.lower() in VALID_IMAGE_EXTS)
    if limit:
        files = files[:limit]
    logger.info("%s / %s: %d imagini", src_dir.name, split, len(files))

    ok = skipped = failed = 0
    t0 = time.time()
    for i, img_path in enumerate(files, 1):
        out_img = dst_img_dir / img_path.name
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        try:
            if out_img.exists() and not overwrite:
                skipped += 1
            else:
                with Image.open(img_path) as im:
                    enhance(im.convert("RGB")).save(out_img)
                ok += 1
            if lbl_path.exists():
                shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
        except Exception as e:
            failed += 1
            logger.warning("Eroare la %s: %s", img_path.name, e)
        if i % 25 == 0 or i == len(files):
            el = time.time() - t0
            eta = el / max(ok, 1) * (len(files) - i) if ok else 0
            logger.info("  %d/%d (procesate %d, sarite %d, erori %d) | ~%.0f min ramase",
                        i, len(files), ok, skipped, failed, eta / 60)
    logger.info("%s / %s gata: %d procesate, %d sarite, %d erori", src_dir.name, split, ok, skipped, failed)


def merge(name: str, cfg: dict):
    for kind in ("src", "dst"):
        for split in cfg["splits"]:
            for sub in ("images", "labels"):
                a = cfg[kind] / sub / split
                b = MERGE_INTO[kind] / sub / split
                if not a.exists():
                    logger.warning("Lipseste %s", a)
                    continue
                b.mkdir(parents=True, exist_ok=True)
                n = 0
                for f in a.iterdir():
                    if f.is_file():
                        shutil.copy2(f, b / f.name)
                        n += 1
                logger.info("merge %s: %d fisiere %s -> %s", name, n, a, b)


def main():
    ap = argparse.ArgumentParser(description="Preprocesare meteo pentru DAWN / BDD")
    ap.add_argument("--source", choices=[*SOURCES, "all"], default="all")
    ap.add_argument("--splits", nargs="+", help="implicit: toate split-urile sursei")
    ap.add_argument("--overwrite", action="store_true", help="reproceseaza si imaginile existente")
    ap.add_argument("--limit", type=int, help="maxim N imagini pe split (pentru test)")
    ap.add_argument("--merge", action="store_true",
                    help="dupa procesare, copiaza sursa externa (ex. bdd) in dataset/raw si dataset/preprocessed")
    args = ap.parse_args()

    names = list(SOURCES) if args.source == "all" else [args.source]
    for name in names:
        cfg = SOURCES[name]
        for split in args.splits or cfg["splits"]:
            if split not in cfg["splits"]:
                logger.warning("%s nu are split-ul %s, sar peste", name, split)
                continue
            preprocess_split(cfg["src"], cfg["dst"], split, args.overwrite, args.limit)
        if args.merge and name != "dawn":
            if args.limit:
                logger.warning("--merge ignorat impreuna cu --limit (set incomplet)")
            else:
                merge(name, cfg)


if __name__ == "__main__":
    main()
