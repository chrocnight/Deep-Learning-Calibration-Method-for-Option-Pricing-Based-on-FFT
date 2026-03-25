import json
import re
import sys
from pathlib import Path


def clear_outputs_and_execution_counts(notebook_path: Path) -> None:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        # Keep the key present but drop any stored content.
        cell["outputs"] = []
        cell["execution_count"] = None

    notebook_path.write_text(
        json.dumps(nb, ensure_ascii=False, indent=4) + "\n", encoding="utf-8"
    )


def scan_text(text: str) -> dict:
    cn_chars = len(re.findall(r"[\u4e00-\u9fff]", text))

    # In .ipynb JSON, backslashes are escaped, so a Windows drive path shows up as e.g. E:\\Users\\...
    drive_escaped = len(re.findall(r"(?i)[A-Z]:\\\\", text))
    drive_forward = len(re.findall(r"(?i)[A-Z]:/", text))

    # Stricter heuristic: drive + common absolute-path roots.
    drive_strict = len(
        re.findall(
            r"(?i)[A-Z]:\\\\(?:Users|pyProjects|Program Files|Windows|Temp|tmp)\\\\",
            text,
        )
    )

    return {
        "cn_chars": cn_chars,
        "drive_escaped": drive_escaped,
        "drive_forward": drive_forward,
        "drive_strict": drive_strict,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: clear_notebook_outputs.py path/to/notebook.ipynb")
        return 2

    notebook_path = Path(argv[1]).resolve()
    if not notebook_path.exists():
        print(f"Not found: {notebook_path}")
        return 2

    clear_outputs_and_execution_counts(notebook_path)
    text = notebook_path.read_text(encoding="utf-8")
    metrics = scan_text(text)

    print("cleared_outputs=ok")
    for k, v in metrics.items():
        print(f"{k}={v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
