import argparse
import json
import os
import re
import sys
from pathlib import Path


# Match common local absolute paths inside notebook sources/outputs.
# - Drive paths: E:\... or E:/...
# - UNC paths: \\server\share\...
# We stop at quotes/newlines/tabs to avoid over-capturing surrounding code.
DRIVE_OR_UNC_RE = re.compile(
    r"(?i)(?:[A-Z]:\\[^\n\r\t\"\']+|[A-Z]:/[^\n\r\t\"\']+|\\\\[^\\/\s]+\\[^\n\r\t\"\']+)"
)


def _iter_string_paths(text: str):
    for m in DRIVE_OR_UNC_RE.finditer(text):
        yield m.start(), m.end(), m.group(0)


def _sanitize_string(s: str, repo_root: Path, notebook_dir: Path) -> str:
    # Normalize both separator styles for prefix matching.
    repo_root_win = str(repo_root)
    repo_root_fwd = repo_root_win.replace("\\", "/")

    def replace_one(match: re.Match) -> str:
        raw = match.group(0)

        # Prefer rewriting paths that live under the repository root.
        # If a notebook hard-coded an older absolute root (e.g. a parent folder),
        # try mapping common top-level repo folders into the current repo root.
        raw_norm = raw.replace("/", "\\")
        if raw_norm.lower().startswith(repo_root_win.lower()):
            abs_path = Path(raw_norm)
            try:
                rel = os.path.relpath(str(abs_path), str(notebook_dir))
            except Exception:
                return raw
            return rel

        # Map older absolute roots by anchoring on common top-level folders.
        raw_norm_low = raw_norm.lower()
        for anchor in ("\\data\\", "\\main\\", "\\core\\", "\\scripts\\"):
            pos = raw_norm_low.find(anchor)
            if pos == -1:
                continue
            # Drop the leading backslash so Path() treats it as relative.
            suffix = raw_norm[pos + 1 :]
            mapped = repo_root / Path(suffix)
            try:
                rel = os.path.relpath(str(mapped), str(notebook_dir))
            except Exception:
                continue
            return rel

        return raw

    return DRIVE_OR_UNC_RE.sub(replace_one, s)


def _walk_and_rewrite(obj, rewrite_fn):
    if isinstance(obj, str):
        return rewrite_fn(obj)
    if isinstance(obj, list):
        changed = False
        out = []
        for it in obj:
            new_it = _walk_and_rewrite(it, rewrite_fn)
            if new_it is not it:
                changed = True
            out.append(new_it)
        return out if changed else obj
    if isinstance(obj, dict):
        changed = False
        out = {}
        for k, v in obj.items():
            new_v = _walk_and_rewrite(v, rewrite_fn)
            if new_v is not v:
                changed = True
            out[k] = new_v
        return out if changed else obj
    return obj


def scan_notebook(nb: dict) -> list[dict]:
    hits = []

    def collect_paths(obj, acc: list[str]):
        if isinstance(obj, str):
            for _, _, g in _iter_string_paths(obj):
                acc.append(g)
        elif isinstance(obj, list):
            for it in obj:
                collect_paths(it, acc)
        elif isinstance(obj, dict):
            for v in obj.values():
                collect_paths(v, acc)

    for i, cell in enumerate(nb.get("cells", []), start=1):
        acc: list[str] = []
        collect_paths(cell.get("source", []), acc)
        collect_paths(cell.get("outputs", []), acc)
        if not acc:
            continue

        uniq = []
        seen = set()
        for x in acc:
            if x in seen:
                continue
            seen.add(x)
            uniq.append(x)

        hits.append(
            {
                "cell": i,
                "cell_type": cell.get("cell_type"),
                "matches": len(acc),
                "samples": uniq[:5],
            }
        )

    return hits


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Sanitize absolute local paths in a .ipynb to repo-relative pseudo paths."
    )
    ap.add_argument("notebook", help="Path to .ipynb")
    ap.add_argument(
        "--repo-root",
        default=str(Path.cwd()),
        help="Repository root (default: current working directory)",
    )
    ap.add_argument(
        "--apply",
        action="store_true",
        help="Apply replacements to both sources and outputs and write back",
    )
    args = ap.parse_args(argv[1:])

    nb_path = Path(args.notebook)
    repo_root = Path(args.repo_root).resolve()
    notebook_dir = nb_path.resolve().parent

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    hits_before = scan_notebook(nb)

    if not args.apply:
        print(f"cells={len(nb.get('cells', []))}")
        print(f"cells_with_path_hits={len(hits_before)}")
        for h in hits_before:
            print(
                f"- cell {h['cell']} ({h['cell_type']}): matches={h['matches']}; samples={h['samples']}"
            )
        return 0

    def rewrite_fn(s: str) -> str:
        return _sanitize_string(s, repo_root=repo_root, notebook_dir=notebook_dir)

    nb2 = _walk_and_rewrite(nb, rewrite_fn)
    nb_path.write_text(
        json.dumps(nb2, ensure_ascii=False, indent=4) + "\n", encoding="utf-8"
    )

    nb_after = json.loads(nb_path.read_text(encoding="utf-8"))
    hits_after = scan_notebook(nb_after)

    print("applied=ok")
    print(f"cells_with_path_hits_before={len(hits_before)}")
    print(f"cells_with_path_hits_after={len(hits_after)}")
    if hits_after:
        for h in hits_after:
            print(
                f"- cell {h['cell']} ({h['cell_type']}): matches={h['matches']}; samples={h['samples']}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
