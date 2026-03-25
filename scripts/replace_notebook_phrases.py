import argparse
import json
import sys
from pathlib import Path


def _walk(obj, fn):
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        changed = False
        out = []
        for it in obj:
            new_it = _walk(it, fn)
            if new_it is not it:
                changed = True
            out.append(new_it)
        return out if changed else obj
    if isinstance(obj, dict):
        changed = False
        out = {}
        for k, v in obj.items():
            new_v = _walk(v, fn)
            if new_v is not v:
                changed = True
            out[k] = new_v
        return out if changed else obj
    return obj


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Replace phrases in a .ipynb notebook (sources; optionally outputs)."
    )
    ap.add_argument("notebook", help="Path to .ipynb")
    ap.add_argument("map", help="Path to JSON map: {replacements:[{old,new},...]} ")
    ap.add_argument(
        "--include-outputs",
        action="store_true",
        help="Also apply replacements to cell outputs (default: sources only)",
    )
    args = ap.parse_args(argv[1:])

    nb_path = Path(args.notebook)
    map_path = Path(args.map)

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    mp = json.loads(map_path.read_text(encoding="utf-8"))
    replacements = mp.get("replacements", [])

    if not isinstance(replacements, list) or not replacements:
        print("No replacements found in map file.")
        return 2

    pairs: list[tuple[str, str]] = []
    for r in replacements:
        if not isinstance(r, dict):
            continue
        old = r.get("old")
        new = r.get("new")
        if isinstance(old, str) and isinstance(new, str) and old:
            pairs.append((old, new))

    if not pairs:
        print("No valid replacements found in map file.")
        return 2

    count = 0

    def repl(s: str) -> str:
        nonlocal count
        out = s
        for old, new in pairs:
            if old in out:
                out = out.replace(old, new)
        if out != s:
            count += 1
        return out

    def apply_to_cell(cell: dict) -> None:
        if "source" in cell:
            cell["source"] = _walk(cell["source"], repl)
        if args.include_outputs and "outputs" in cell:
            cell["outputs"] = _walk(cell["outputs"], repl)

    for cell in nb.get("cells", []):
        if not isinstance(cell, dict):
            continue
        apply_to_cell(cell)

    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    print(f"updated_strings={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
