import argparse
import json
import re
import sys
from pathlib import Path


CN_RE = re.compile(r"[\u4e00-\u9fff]")

# Drive paths: E:\... or E:/...
# UNC paths: \\server\share\...
PATH_RE = re.compile(
    r"(?i)(?:[A-Z]:\\[^\n\r\t\"\']+|[A-Z]:/[^\n\r\t\"\']+|\\\\[^\\/\s]+\\[^\n\r\t\"\']+)"
)


def _has_pat(obj, pat: re.Pattern) -> bool:
    if isinstance(obj, str):
        return bool(pat.search(obj))
    if isinstance(obj, list):
        return any(_has_pat(x, pat) for x in obj)
    if isinstance(obj, dict):
        return any(_has_pat(v, pat) for v in obj.values())
    return False


def _sample_lines_from_source(source: list, pat: re.Pattern, k: int = 3) -> list[str]:
    out: list[str] = []
    for line in source:
        if not isinstance(line, str):
            continue
        if pat.search(line):
            out.append(line.strip())
            if len(out) >= k:
                break
    return out


def _sample_strings_from_outputs(outputs, pat: re.Pattern, k: int = 3) -> list[str]:
    # Try to pull representative strings from outputs without dumping huge blobs.
    samples: list[str] = []

    def walk(x):
        if len(samples) >= k:
            return
        if isinstance(x, str):
            if pat.search(x):
                s = x.strip().replace("\n", " ")
                if len(s) > 160:
                    s = s[:160] + "..."
                samples.append(s)
            return
        if isinstance(x, list):
            for it in x:
                walk(it)
                if len(samples) >= k:
                    return
            return
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
                if len(samples) >= k:
                    return
            return

    walk(outputs)
    return samples


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Scan a .ipynb for Chinese text and local absolute paths.")
    ap.add_argument("notebook", help="Path to .ipynb")
    args = ap.parse_args(argv[1:])

    nb_path = Path(args.notebook)
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    hits = []
    for idx, cell in enumerate(nb.get("cells", []), start=1):
        source = cell.get("source", [])
        outputs = cell.get("outputs", [])

        cn_src = _has_pat(source, CN_RE)
        cn_out = _has_pat(outputs, CN_RE)
        path_src = _has_pat(source, PATH_RE)
        path_out = _has_pat(outputs, PATH_RE)

        if not (cn_src or cn_out or path_src or path_out):
            continue

        hits.append(
            {
                "cell": idx,
                "cell_type": cell.get("cell_type"),
                "cn_src": cn_src,
                "cn_out": cn_out,
                "path_src": path_src,
                "path_out": path_out,
                "cn_src_samples": _sample_lines_from_source(source, CN_RE),
                "path_src_samples": _sample_lines_from_source(source, PATH_RE),
                "cn_out_samples": _sample_strings_from_outputs(outputs, CN_RE),
                "path_out_samples": _sample_strings_from_outputs(outputs, PATH_RE),
            }
        )

    print(f"cells={len(nb.get('cells', []))}")
    print(f"hits={len(hits)}")
    for h in hits:
        print(
            "- cell {cell} ({cell_type}) cn_src={cn_src} cn_out={cn_out} path_src={path_src} path_out={path_out}".format(
                **h
            )
        )
        if h["cn_src_samples"]:
            print("  cn_src_samples:", h["cn_src_samples"])
        if h["path_src_samples"]:
            print("  path_src_samples:", h["path_src_samples"])
        if h["cn_out_samples"]:
            print("  cn_out_samples:", h["cn_out_samples"])
        if h["path_out_samples"]:
            print("  path_out_samples:", h["path_out_samples"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
