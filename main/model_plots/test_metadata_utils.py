import os
import json
from typing import List

import pandas as pd
import torch


def build_test_metadata_strict(data_dir: str) -> pd.DataFrame:
    """Build metadata strictly following the sliding-window logic in data_process.

    This constructs metadata aligned with test_input.pt / test_label.pt.

    The returned DataFrame contains at least:
    - optID
    - tradeDate (datetime64)
    - contractType (if present in the source CSV)
    - dayToExpire (if present in the source CSV)
    - strikePrice (if present in the source CSV)
    - delta (if present in the source CSV)
    - spotPrice (if present in the source CSV)
    - settlePrice (if present in the source CSV)
    - theoryPrice (if present in the source CSV)
    """

    session_info_path = os.path.join(data_dir, "session_info.json")
    if not os.path.exists(session_info_path):
        raise FileNotFoundError(f"session_info.json not found: {session_info_path}")

    with open(session_info_path, "r", encoding="utf-8") as reader:
        session_info = json.load(reader)

    test_csv = session_info["data_path"]["test"]
    seq_len = session_info.get("seq_len", 10)

    df = pd.read_csv(test_csv)
    if "tradeDate" not in df.columns:
        raise KeyError("Missing 'tradeDate' column in the source test CSV; cannot build time index")

    df["tradeDate"] = pd.to_datetime(df["tradeDate"])

    records = []
    opt_ids = df["optID"].unique()
    for opt_id in opt_ids:
        opt_df = df[df["optID"] == opt_id].reset_index(drop=True)
        n_rows = len(opt_df)
        if n_rows < seq_len:
            continue
        for idx in range(n_rows - seq_len + 1):
            # Consistent with data_process / tensor sliding window: label is the last day of the window.
            label_row = opt_df.iloc[idx + seq_len - 1]
            record = {
                "optID": label_row["optID"],
                "tradeDate": label_row["tradeDate"],
            }
            # These fields are used later for bucketing (moneyness/maturity) and strategy backtests.
            # If missing, skip them to avoid imposing additional hard constraints on the CSV schema.
            for col in [
                "contractType",
                "dayToExpire",
                "strikePrice",
                "delta",
                "spotPrice",
                "settlePrice",
                "theoryPrice",
            ]:
                if col in opt_df.columns:
                    record[col] = label_row[col]
            records.append(record)

    metadata = pd.DataFrame(records)

    # Optional length sanity-check against test_label.pt (kept commented out by default).
    # This avoids extra console noise; uncomment temporarily when debugging alignment issues.
    # test_label_path = os.path.join(data_dir, "test_label.pt")
    # if os.path.exists(test_label_path):
    #     test_label = torch.load(test_label_path, weights_only=True)
    #     num_samples = test_label.shape[0]
    #     if len(metadata) != num_samples:
    #         print(
    #             f"[Warning] strict test metadata samples ({len(metadata)}) != "
    #             f"test_label.pt samples ({num_samples}); will align by the minimum length when used."
    #         )

    return metadata


def build_test_time_index(data_dir: str) -> List[pd.Timestamp]:
    """Build a time index from strict sliding-window metadata (aligned to tensor sample order)."""
    metadata = build_test_metadata_strict(data_dir)
    return metadata["tradeDate"].tolist()


def load_test_metadata(data_dir: str) -> pd.DataFrame:
    """Return strict sliding-window test metadata for use cases that require sample-order alignment."""
    return build_test_metadata_strict(data_dir)
