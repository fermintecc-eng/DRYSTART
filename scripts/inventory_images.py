"""Inventory only real files, without copying or displaying face images."""
import argparse
import csv
import hashlib
import re
from pathlib import Path


def inventory(root):
    from PIL import Image
    root = Path(root).resolve()
    fields = ("relative_path", "bank", "subject_local", "kind", "mode", "pose", "sample",
              "width", "height", "image_mode", "bytes", "sha256", "aligned", "error")
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        row = dict.fromkeys(fields, "")
        rel = path.relative_to(root)
        row.update(relative_path=rel.as_posix(), bytes=path.stat().st_size,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   subject_local=path.parent.name, aligned=(path.parent/"_sface_alineado_v1").is_file())
        row["bank"] = "rgb_demo" if "registrados_rgb_demo" in rel.parts else "l515" if "registrados" in rel.parts else "unknown"
        match = re.fullmatch(r"(color|ir)_([\w-]+)-(\d+)\.(jpg|png)", path.name, re.I)
        row["kind"] = "template" if match else "preview" if path.name == "_foto.jpg" else "legacy_or_other"
        if match:
            row.update(mode=match[1], pose=match[2], sample=match[3])
        try:
            with Image.open(path) as im:
                im.load()
                row.update(width=im.width, height=im.height, image_mode=im.mode)
                if row["aligned"] and row["kind"] == "template" and im.size != (112, 112):
                    row["error"] = "aligned_template_not_112x112"
        except Exception as e:
            row["error"] = type(e).__name__
        rows.append(row)
    return fields, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/manifests/inventario.csv"))
    args = p.parse_args()
    if not args.root.is_dir():
        p.error("La carpeta de imágenes no existe. Copia primero tus registros privados.")
    fields, rows = inventory(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} imágenes reales; {sum(bool(x['error']) for x in rows)} con observaciones. {args.out}")
