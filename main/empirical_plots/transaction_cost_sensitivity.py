import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch


# Make imports work whether launched from repo root or from `main/`.
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT))

import strategies_plots as sp  # noqa: E402
from test_metadata_utils import load_test_metadata  # noqa: E402


DATA_DIR = str(REPO_ROOT / "data" / "torch_data")

# Default checkpoints used in the paper notebooks.
CNNRNN_CKPT_PREFIX = str(THIS_DIR / "checkpoints" / "Feb22_045617_cnnrnn")
RES_CONVLSTM_STATE_DICT = str(THIS_DIR / "training_results" / "residual_Feb22_024840_best_net")
RES_CONVLSTM_TRAINING_JSON = str(THIS_DIR / "training_results" / "training_results_residual_Feb22_024840.json")

# Cost sweep: 1/3/5/10bp.
COST_BPS = [1, 3, 5, 10]

# Portfolio/backtest knobs (keep consistent with existing plotting notebooks).
POSITION_FRAC = 0.005
MAX_LOSS_PER_TRADE = 0.02
MAX_GAIN_PER_TRADE = 0.20
INTRA_DAY_COMPOUND = False
TRADING_DAYS_PER_YEAR = 252


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_test_tensors(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.load(os.path.join(DATA_DIR, "test_input.pt"), weights_only=True).float()
    y = torch.load(os.path.join(DATA_DIR, "test_label.pt"), weights_only=True).float().view(-1)
    lewis = torch.load(os.path.join(DATA_DIR, "test_lewisPrice.pt"), weights_only=True).float().view(-1)

    n = int(min(x.shape[0], y.shape[0], lewis.shape[0]))
    x = x[:n].to(device)
    y = y[:n].to(device)
    lewis = lewis[:n].to(device)
    return x, y, lewis


def _predict_cnnrnn_prices(test_input: torch.Tensor, device: torch.device, batch_size: int = 512) -> torch.Tensor:
    """CNNRNN predicts option price directly."""

    ckpt_net_path = CNNRNN_CKPT_PREFIX + "_net"
    if not os.path.exists(ckpt_net_path):
        raise FileNotFoundError(f"Missing CNNRNN checkpoint: {ckpt_net_path}")

    net = torch.load(ckpt_net_path, map_location=device)
    net.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, int(test_input.shape[0]), batch_size):
            xb = test_input[i : i + batch_size]
            out = net(xb).detach().view(-1).to("cpu")
            preds.append(out)

    return torch.cat(preds, dim=0)


def _import_convlstm_and_patch_cpu(device: torch.device):
    """Import ConvLSTM from `core/models_convlstm.ipynb` and patch init_hidden for CPU runs."""

    try:
        import import_ipynb  # type: ignore  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency 'import_ipynb'. Install in this env (venv): pip install import-ipynb"
        ) from exc

    import core.models_convlstm as models_convlstm  # type: ignore

    if not hasattr(models_convlstm, "ConvLSTM"):
        raise AttributeError("core.models_convlstm has no ConvLSTM. Please check core/models_convlstm.ipynb.")

    ConvLSTM = models_convlstm.ConvLSTM
    ConvLSTMCell = getattr(models_convlstm, "ConvLSTMCell", None)

    # Patch `.cuda()` hardcoding in ConvLSTMCell.init_hidden (only needed on CPU).
    if device.type != "cuda" and ConvLSTMCell is not None:
        import torch.nn as nn

        def _init_hidden_device_safe(self, batch_size, hidden, dim):
            if getattr(self, "Wci", None) is None:
                self.Wci = nn.Parameter(torch.zeros(1, hidden, dim, device=device))
                self.Wcf = nn.Parameter(torch.zeros(1, hidden, dim, device=device))
                self.Wco = nn.Parameter(torch.zeros(1, hidden, dim, device=device))
            else:
                assert dim == self.Wci.size()[2], "Input Dim Mismatched!"
            h = torch.zeros(batch_size, hidden, dim, device=device)
            c = torch.zeros(batch_size, hidden, dim, device=device)
            return h, c

        ConvLSTMCell.init_hidden = _init_hidden_device_safe  # type: ignore

    return ConvLSTM


def _predict_residual_convlstm_prices(test_input: torch.Tensor, lewis: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Residual ConvLSTM predicts residual; final price = Lewis + residual."""

    if not os.path.exists(RES_CONVLSTM_STATE_DICT):
        raise FileNotFoundError(f"Missing Residual ConvLSTM checkpoint: {RES_CONVLSTM_STATE_DICT}")

    if not os.path.exists(RES_CONVLSTM_TRAINING_JSON):
        raise FileNotFoundError(f"Missing Residual ConvLSTM training json: {RES_CONVLSTM_TRAINING_JSON}")

    ConvLSTM = _import_convlstm_and_patch_cpu(device)

    meta = json.loads(Path(RES_CONVLSTM_TRAINING_JSON).read_text(encoding="utf-8"))
    hyper = meta.get("hyperparameters", {}) if isinstance(meta, dict) else {}
    required = ["input_channels", "hidden_channels", "kernel_size", "in_dim", "out_dim", "step"]
    missing = [k for k in required if k not in hyper]
    if missing:
        raise KeyError(f"Missing keys in {RES_CONVLSTM_TRAINING_JSON}: {missing}")

    input_channels = int(hyper["input_channels"])
    hidden_channels = [int(x) for x in hyper["hidden_channels"]]
    kernel_size = int(hyper["kernel_size"])
    in_dim = int(hyper["in_dim"])
    out_dim = int(hyper["out_dim"])
    step = int(hyper["step"])

    net = ConvLSTM(
        input_channels=input_channels,
        hidden_channels=hidden_channels,
        kernel_size=kernel_size,
        in_dim=in_dim,
        out_dim=out_dim,
        step=step,
    ).to(device)

    state_dict = torch.load(RES_CONVLSTM_STATE_DICT, map_location=device)
    net.load_state_dict(state_dict)
    net.eval()

    # test_input: (N, C, T, D) -> (N, 1, step, in_dim) where in_dim = C*D
    x_flat_dim = int(test_input.shape[1] * test_input.shape[3])
    if input_channels != 1:
        raise ValueError(f"This script currently expects input_channels=1 for ConvLSTM, got {input_channels}")
    if in_dim != x_flat_dim:
        raise ValueError(f"ConvLSTM in_dim mismatch: checkpoint expects {in_dim}, but data provides {x_flat_dim} (C*D)")
    if step != int(test_input.shape[2]):
        raise ValueError(f"ConvLSTM step mismatch: checkpoint expects {step}, but data provides T={int(test_input.shape[2])}")

    x_reshaped = test_input.reshape(test_input.shape[0], 1, step, in_dim)

    preds = []
    batch_size = 256
    with torch.no_grad():
        for i in range(0, int(x_reshaped.shape[0]), batch_size):
            xb = x_reshaped[i : i + batch_size]
            residual = net(xb).detach().view(-1).to("cpu")
            preds.append(residual)

    residual_pred = torch.cat(preds, dim=0)
    return lewis.detach().to("cpu").view(-1) + residual_pred


def _compute_model_directional_trade_returns(prices: np.ndarray, preds: np.ndarray, dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Directional strategy based on predicted price direction.

    Important: returns are computed WITHOUT transaction costs. Transaction costs
    are applied later as `fee_per_trade` at the portfolio level.
    """

    prices = np.asarray(prices, dtype=float)
    preds = np.asarray(preds, dtype=float)
    dates = np.asarray(dates)

    returns = []
    entry_dates = []

    for i in range(2, len(prices) - 2):
        if not np.isfinite(prices[i]) or prices[i] <= 0:
            continue
        if preds[i + 1] > preds[i]:
            option_entry = prices[i]
            option_exit = prices[i + 2]
            option_pnl = option_exit - option_entry
            returns.append(option_pnl / option_entry)
            entry_dates.append(dates[i])
        elif preds[i + 1] < preds[i]:
            option_entry = prices[i]
            option_exit = prices[i + 2]
            option_pnl = option_entry - option_exit
            returns.append(option_pnl / option_entry)
            entry_dates.append(dates[i])

    return np.asarray(returns, dtype=float), np.asarray(entry_dates)


def _build_returns_by_opt_directional(metadata: pd.DataFrame, true_price: np.ndarray, predicted_price: np.ndarray):
    metadata = metadata.copy()
    metadata["true_price"] = np.asarray(true_price, dtype=float)
    metadata["predicted_price"] = np.asarray(predicted_price, dtype=float)

    returns_by_opt: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for opt_id, group in metadata.groupby("optID", sort=False):
        g = group.sort_values("tradeDate")
        prices = g["true_price"].values
        preds = g["predicted_price"].values
        dates = g["tradeDate"].values

        if len(prices) < 5:
            continue

        ret, ret_dates = _compute_model_directional_trade_returns(prices, preds, dates)
        if ret.size:
            returns_by_opt[str(opt_id)] = (ret, ret_dates)

    return returns_by_opt


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _plot_sharpe_vs_cost(df_cnnrnn: pd.DataFrame, df_res: pd.DataFrame, out_path: Path) -> None:
    import matplotlib

    # Force a non-interactive backend so the script can run headlessly.
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.setdefault("font.sans-serif", ["Microsoft YaHei", "SimHei", "Arial"])
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=160)
    ax.set_facecolor("#f9fafb")
    ax.grid(axis="y", linestyle="--", color="gray", linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)

    ax.plot(df_cnnrnn["cost_bp"], df_cnnrnn["sharpe"], marker="o", linewidth=2.2, label="CNN+RNN")
    ax.plot(df_res["cost_bp"], df_res["sharpe"], marker="o", linewidth=2.2, label="Residual ConvLSTM")

    ax.set_xlabel("Transaction Cost (bp per trade)")
    ax.set_ylabel("Annualized Sharpe (daily returns)")
    ax.set_title("Sharpe Ratio vs Transaction Cost")
    ax.legend(frameon=True, framealpha=0.9, facecolor="white", edgecolor="#e5e7eb")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = _device()
    print(f"[Info] device={device}")

    test_input, test_label_price, test_lewis = _load_test_tensors(device)

    # Metadata is built to align with the tensor sliding-window ordering.
    metadata = load_test_metadata(DATA_DIR)
    metadata["tradeDate"] = pd.to_datetime(metadata["tradeDate"])

    n = int(min(len(metadata), int(test_input.shape[0]), int(test_label_price.shape[0]), int(test_lewis.shape[0])))
    metadata = metadata.iloc[:n].reset_index(drop=True)
    true_price = test_label_price[:n].detach().to("cpu").numpy().reshape(-1)

    # 1) CNNRNN
    print("[Info] Running CNNRNN inference...")
    pred_cnnrnn = _predict_cnnrnn_prices(test_input[:n], device=device).numpy().reshape(-1)

    # 2) Residual ConvLSTM
    print("[Info] Running Residual ConvLSTM inference...")
    pred_res_convlstm = _predict_residual_convlstm_prices(test_input[:n], test_lewis[:n], device=device).numpy().reshape(-1)

    # Build per-trade returns (NO fee inside; fee is applied in cost sweep).
    print("[Info] Building per-trade returns for Model (Directional)...")
    ret_by_opt_cnnrnn = _build_returns_by_opt_directional(metadata, true_price, pred_cnnrnn)
    ret_by_opt_res = _build_returns_by_opt_directional(metadata, true_price, pred_res_convlstm)

    # Cost sweep -> Sharpe.
    df_cnnrnn = sp.compute_sharpe_sensitivity_vs_cost_bp(
        ret_by_opt_cnnrnn,
        position_frac=POSITION_FRAC,
        max_loss_per_trade=MAX_LOSS_PER_TRADE,
        max_gain_per_trade=MAX_GAIN_PER_TRADE,
        cost_bps=COST_BPS,
        trading_days_per_year=TRADING_DAYS_PER_YEAR,
        intra_day_compound=INTRA_DAY_COMPOUND,
    )
    df_cnnrnn.insert(0, "model", "CNNRNN")

    df_res = sp.compute_sharpe_sensitivity_vs_cost_bp(
        ret_by_opt_res,
        position_frac=POSITION_FRAC,
        max_loss_per_trade=MAX_LOSS_PER_TRADE,
        max_gain_per_trade=MAX_GAIN_PER_TRADE,
        cost_bps=COST_BPS,
        trading_days_per_year=TRADING_DAYS_PER_YEAR,
        intra_day_compound=INTRA_DAY_COMPOUND,
    )
    df_res.insert(0, "model", "ResidualConvLSTM")

    out_dir = THIS_DIR / "results"
    fig_dir = THIS_DIR / "figures"

    out_cnnrnn_csv = out_dir / "transaction_cost_sensitivity_CNNRNN_directional.csv"
    out_res_csv = out_dir / "transaction_cost_sensitivity_ResidualConvLSTM_directional.csv"
    out_all_csv = out_dir / "transaction_cost_sensitivity_directional_all.csv"
    out_plot = fig_dir / "sharpe_vs_cost_bp_CNNRNN_vs_ResidualConvLSTM_directional.png"

    out_dir.mkdir(parents=True, exist_ok=True)
    df_cnnrnn.to_csv(out_cnnrnn_csv, index=False)
    df_res.to_csv(out_res_csv, index=False)
    pd.concat([df_cnnrnn, df_res], ignore_index=True).to_csv(out_all_csv, index=False)

    _plot_sharpe_vs_cost(df_cnnrnn, df_res, out_plot)

    print("[OK] Wrote:")
    print(" -", out_cnnrnn_csv)
    print(" -", out_res_csv)
    print(" -", out_all_csv)
    print(" -", out_plot)

    # Minimal console summary.
    print("\n[Sharpe vs Cost (bp)]")
    print(df_cnnrnn[["cost_bp", "sharpe"]].to_string(index=False))
    print(df_res[["cost_bp", "sharpe"]].to_string(index=False))


if __name__ == "__main__":
    main()
