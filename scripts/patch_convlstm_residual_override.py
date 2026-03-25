import datetime
import json
import os
from pathlib import Path


NOTEBOOK_PATH = Path("main/convlstm_plots.ipynb")
# NOTE: notebook cell ids can change if the file was rewritten.
# We'll auto-detect the correct code cell if this id does not exist.
TARGET_CELL_ID = "0c06c7bd"  # code cell that loads data/model (auto-detect fallback below)

# User-requested residual run
CHECKPOINT_PATH_OVERRIDE = r"E:\pyProjects\3DTensor-basedDL4OptionPricing\main\training_results\residual_Feb22_024840_best_net"
TRAINING_RESULTS_PATH_OVERRIDE = r"E:\pyProjects\3DTensor-basedDL4OptionPricing\main\training_results\training_results_residual_Feb22_024840.json"
FORCE_LABEL_MODE = "residual"  # set to None to allow JSON to override


def _find_one(lines, contains):
    idx = [i for i, line in enumerate(lines) if contains in line]
    if len(idx) != 1:
        raise RuntimeError(f"Expected exactly 1 match for {contains!r}, got {len(idx)}")
    return idx[0]


def main() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    cell = None
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code" and c.get("id") == TARGET_CELL_ID:
            cell = c
            break

    if cell is None:
        # Fallback: locate the code cell by section marker.
        for c in nb.get("cells", []):
            if c.get("cell_type") != "code":
                continue
            src = c.get("source", [])
            txt = "".join(src) if isinstance(src, list) else str(src)
            if "加载测试集张量与标签" in txt:
                cell = c
                break

    if cell is None:
        raise RuntimeError("Target code cell not found (by id or marker)")

    src = cell.get("source", [])
    lines = src.splitlines() if isinstance(src, str) else list(src)

    # 1) Insert override block after label_mode line (only once).
    if not any("CHECKPOINT_PATH_OVERRIDE" in line for line in lines):
        i = _find_one(lines, "label_mode = getattr(args")
        block = [
            "",
            "",
            "# -------------------- 1.1 手动指定 residual/price 训练结果（可选） --------------------",
            "# 说明：",
            "# - 默认行为：自动选择 main/training_results 下最新的 training_results_*.json，并从中推断 run_tag + label_mode。",
            "# - 如果你要强制加载某一次 residual 结果（例如 residual_Feb22_024840_best_net），在这里填入路径即可。",
            "# - 只要 FORCE_LABEL_MODE 不为 None，就不会再被 training_results_*.json 里的 label_mode 覆盖。",
            "",
            f"CHECKPOINT_PATH_OVERRIDE = r\"{CHECKPOINT_PATH_OVERRIDE}\"",
            f"TRAINING_RESULTS_PATH_OVERRIDE = r\"{TRAINING_RESULTS_PATH_OVERRIDE}\"",
            f"FORCE_LABEL_MODE = {json.dumps(FORCE_LABEL_MODE, ensure_ascii=False)}  # 设为 None 则允许从 training_results JSON 覆盖",
            "",
            "if FORCE_LABEL_MODE is not None:",
            "    label_mode = FORCE_LABEL_MODE",
            "",
        ]
        lines[i + 1 : i + 1] = block

    # 2) Override training_results JSON selection.
    # Replace: latest_results_path = max(result_files_full, key=os.path.getmtime)
    tr_line = "latest_results_path = max(result_files_full, key=os.path.getmtime)"
    if tr_line in lines:
        j = _find_one(lines, tr_line)
        lines[j : j + 1] = [
            "if TRAINING_RESULTS_PATH_OVERRIDE is not None:",
            "    latest_results_path = TRAINING_RESULTS_PATH_OVERRIDE",
            "    if not os.path.exists(latest_results_path):",
            "        raise FileNotFoundError(f\"找不到指定的训练结果 JSON: {latest_results_path}\")",
            "else:",
            tr_line,
        ]

    # 3) Prevent JSON label_mode override if FORCE_LABEL_MODE is set.
    for k in range(len(lines) - 2):
        if (
            "label_mode_json = hyper.get(\"label_mode\", None)" in lines[k]
            and lines[k + 1].strip() == "if label_mode_json is not None:"
            and lines[k + 2].strip() == "label_mode = label_mode_json"
        ):
            lines[k : k + 3] = [
                'label_mode_json = hyper.get("label_mode", None)',
                "if FORCE_LABEL_MODE is None and label_mode_json is not None:",
                "    label_mode = label_mode_json",
            ]
            break

    # 4) Override checkpoint selection.
    cp_start = None
    for idx, line in enumerate(lines):
        if line.strip() == "checkpoint_path = None":
            cp_start = idx
            break

    if cp_start is not None:
        cp_end = None
        for idx in range(cp_start, len(lines)):
            if "print(f\"[Info] 加载模型权重:" in lines[idx]:
                cp_end = idx
                break
        if cp_end is None:
            raise RuntimeError("Could not find checkpoint print line")

        lines[cp_start:cp_end] = [
            "checkpoint_path = None",
            "",
            "if CHECKPOINT_PATH_OVERRIDE is not None:",
            "    checkpoint_path = CHECKPOINT_PATH_OVERRIDE",
            "    if not os.path.exists(checkpoint_path):",
            "        raise FileNotFoundError(f\"找不到指定的 checkpoint: {checkpoint_path}\")",
            "else:",
            "    for cand in checkpoint_candidates:",
            "        if os.path.exists(cand):",
            "            checkpoint_path = cand",
            "            break",
            "    if checkpoint_path is None:",
            "        raise FileNotFoundError(",
            "            \"未能在以下路径中找到 *_best_net 模型文件:\\n\" + \"\\n\".join(checkpoint_candidates)",
            "        )",
            "",
        ]

    cell["source"] = lines

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = NOTEBOOK_PATH.with_suffix(NOTEBOOK_PATH.suffix + f".bak_residual_override_{stamp}")
    os.replace(NOTEBOOK_PATH, backup_path)
    NOTEBOOK_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    print("patched_ok")
    print("backup=", backup_path.as_posix())


if __name__ == "__main__":
    main()
