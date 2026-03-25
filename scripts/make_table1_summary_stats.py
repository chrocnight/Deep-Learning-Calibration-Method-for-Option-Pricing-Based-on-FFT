"""Generate Table 1 (summary statistics) LaTeX snippet.

Reads the processed SSE 50 ETF option dataset CSVs under ./data/ and produces a
LaTeX table grouped by moneyness bucket and maturity bucket.

Usage:
  python scripts/make_table1_summary_stats.py

Output:
  Option Pricing/table1_summary_stats.tex
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_PATH_CANONICAL = REPO_ROOT / "tables" / "table1_summary_stats.tex"
OUT_PATH_LEGACY = REPO_ROOT / "Option Pricing" / "table1_summary_stats.tex"


MONEYNESS_BUCKETS = [
    ("Deep OTM", -np.inf, 0.90),
    ("OTM", 0.90, 0.97),
    ("ATM", 0.97, 1.03),
    ("ITM", 1.03, 1.10),
    ("Deep ITM", 1.10, np.inf),
]

MATURITY_BUCKETS = [
    ("Short", -np.inf, 30),
    ("Medium", 30, 90),
    ("Long", 90, np.inf),
]


def _bucketize(value: float, buckets: list[tuple[str, float, float]]) -> str:
    for name, left, right in buckets:
        if left == -np.inf and value <= right:
            return name
        if right == np.inf and value > left:
            return name
        if left < value <= right:
            return name
    # Should never happen; return a safe label.
    return "Unknown"


def _load_csv(path: Path) -> pd.DataFrame:
    # Avoid mixed-type inference warnings (e.g., tradeDate).
    df = pd.read_csv(path, low_memory=False)
    # Some columns contain trailing spaces in headers.
    df.columns = [str(c).strip() for c in df.columns]
    return df


def main() -> None:
    train_path = DATA_DIR / "train_data.csv"
    test_path = DATA_DIR / "test_data.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Expected data/train_data.csv and data/test_data.csv")

    train_df = _load_csv(train_path)
    test_df = _load_csv(test_path)

    df = pd.concat([train_df, test_df], ignore_index=True)

    # De-duplicate overlapping periods between train/test files.
    # optID + tradeDate + time identifies a unique contract-day observation here.
    for col in ("optID", "tradeDate", "time"):
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")
    df = df.drop_duplicates(subset=["optID", "tradeDate", "time"], keep="last")

    # ContractType convention: 0=call, 1=put (based on typical SSE50ETF option encoding).
    required = [
        "contractType",
        "dayToExpire",
        "iv",
        "strikePrice",
        "spotPrice",
        "settlePrice",
        "theoryPrice",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # Define an "ITMness"-style moneyness so the buckets mean the same for calls and puts.
    # Calls: S/K (ITM when >1). Puts: K/S (ITM when >1).
    df["moneyness_bucket_value"] = np.where(
        df["contractType"].astype(float).fillna(0.0) == 0.0,
        df["spotPrice"].astype(float) / df["strikePrice"].astype(float),
        df["strikePrice"].astype(float) / df["spotPrice"].astype(float),
    )

    df["moneyness_bucket"] = df["moneyness_bucket_value"].apply(
        lambda x: _bucketize(float(x), MONEYNESS_BUCKETS)
    )
    df["maturity_bucket"] = df["dayToExpire"].astype(float).apply(
        lambda x: _bucketize(float(x), MATURITY_BUCKETS)
    )

    df["residual"] = df["settlePrice"].astype(float) - df["theoryPrice"].astype(float)

    grouped = (
        df.groupby(["moneyness_bucket", "maturity_bucket"], dropna=False)
        .agg(
            observations=("residual", "size"),
            mean_price=("settlePrice", "mean"),
            mean_iv=("iv", "mean"),
            mean_residual=("residual", "mean"),
        )
        .reset_index()
    )

    # Build a complete grid to ensure all 15 groups appear.
    moneyness_order = [b[0] for b in MONEYNESS_BUCKETS]
    maturity_order = [b[0] for b in MATURITY_BUCKETS]
    full_index = pd.MultiIndex.from_product(
        [moneyness_order, maturity_order], names=["moneyness_bucket", "maturity_bucket"]
    )
    grouped = grouped.set_index(["moneyness_bucket", "maturity_bucket"]).reindex(full_index)
    grouped = grouped.reset_index()

    def fmt_obs(x: float) -> str:
        if pd.isna(x) or int(x) == 0:
            return "0"
        return f"{int(x):,}"

    def fmt_num(x: float, ndigits: int) -> str:
        if pd.isna(x):
            return "--"
        return f"{float(x):.{ndigits}f}"

    # Compose LaTeX rows with multirow for the 5 moneyness buckets.
    maturity_label = {
        "Short": "Short ($<30$)",
        "Medium": "Medium ($30$--$90$)",
        "Long": "Long ($>90$)",
    }

    rows: list[str] = []
    for m in moneyness_order:
        sub = grouped[grouped["moneyness_bucket"] == m]
        for i, mat in enumerate(maturity_order):
            r = sub[sub["maturity_bucket"] == mat].iloc[0]
            m_cell = f"\\multirow{{3}}{{*}}{{{m}}}" if i == 0 else ""
            rows.append(
                " ".join(
                    [
                        f"{m_cell} & {maturity_label[mat]} & {fmt_obs(r['observations'])}"
                        f" & {fmt_num(r['mean_price'], 4)}"
                        f" & {fmt_num(r['mean_iv'], 2)}"
                        f" & {fmt_num(r['mean_residual'], 4)} \\\\"
                    ]
                )
            )
        rows.append("\\addlinespace")

    # Remove the last addlinespace for cleaner output.
    if rows and rows[-1] == "\\addlinespace":
        rows.pop()

    table = f"""% Auto-generated by scripts/make_table1_summary_stats.py
% Do not edit by hand; re-run the script to refresh.

\\begin{{table}}[htbp]
  \\centering
  \\begin{{threeparttable}}
        \\caption{{\\textcolor{{red}}{{\\textbf{{Summary Statistics by Moneyness and Maturity}}}}}}
    \\label{{tab:summary_stats}}
        {{\\color{{red}}
    \\begin{{tabular}}{{llrrrr}}
      \\toprule
      Moneyness & Maturity & Obs. & Mean Price & Mean IV (\\%) & Mean Residual \\\\
      \\midrule
{chr(10).join('      ' + r for r in rows)}
      \\bottomrule
    \\end{{tabular}}
        }}

        {{\\color{{red}}
        \\begin{{tablenotes}}[flushleft]
      \\footnotesize
            \\item \\textit{{Notes:}} 虚实度（Moneyness）定义为：看涨期权取 $S/K$，看跌期权取 $K/S$；分组阈值为 Deep OTM（$\\le 0.90$）、OTM（$0.90$--$0.97$]、ATM（$0.97$--$1.03$]、ITM（$1.03$--$1.10$]、Deep ITM（$>1.10$）。到期时间分组基于 $\\texttt{{dayToExpire}}$：Short（$<30$）、Medium（$30$--$90$）、Long（$>90$）天。残差（Residual）定义为 $P^{{\\mathrm{{mkt}}}}-P^{{\\mathrm{{Lewis}}}}$，在处理后的数据中用 $\\texttt{{settlePrice}}-\\texttt{{theoryPrice}}$ 计算。由于本文使用的处理后 CSV 不包含 bid/ask 报价，无法计算平均买卖价差。
    \\end{{tablenotes}}
        }}
  \\end{{threeparttable}}
\\end{{table}}
"""

    OUT_PATH_CANONICAL.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH_CANONICAL.write_text(table, encoding="utf-8")
    print(f"Wrote: {OUT_PATH_CANONICAL}")

    OUT_PATH_LEGACY.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH_LEGACY.write_text(table, encoding="utf-8")
    print(f"Wrote: {OUT_PATH_LEGACY}")


if __name__ == "__main__":
    main()
