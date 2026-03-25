Data Description

test_data_trimmed.csv: 13,439 rows

## Torch dataset files

| File | Shape | Description |
|---|---:|---|
| train_input.pt | (N_train, 3, 10, 5) | Training inputs |
| train_label.pt | (N_train,) | Training labels |
| val_input.pt | (N_val, 3, 10, 5) | Validation inputs |
| val_label.pt | (N_val,) | Validation labels |
| test_input.pt | (N_test, 3, 10, 5) | Test inputs |
| test_label.pt | (N_test,) | Test labels |
| scalers.json | - | Normalization parameters |

## Input tensor layout

Input tensor shape: (N, 3, 10, 5)

- N: number of samples
- 3: number of channels
- 10: sequence length (seq_len)
- 5: number of features per time step

### Channel 0 - Base features

| Index | Feature | Description |
|---:|---|---|
| 0 | strikePrice | Strike price |
| 1 | dayToExpire | Days to expiry |
| 2 | iv | Implied volatility |
| 3 | moneyness | Moneyness (spot/strike) |
| 4 | volatility_spread | Volatility spread |

### Channel 1 - Greeks

| Index | Feature | Description |
|---:|---|---|
| 0 | delta | Price sensitivity |
| 1 | gamma | Rate of change of delta |
| 2 | theta | Time decay |
| 3 | vega | Volatility sensitivity |
| 4 | rho | Interest rate sensitivity |

### Channel 2 - Price features

| Index | Feature | Description |
|---:|---|---|
| 0 | pre_settlePrice | Previous settlement price |
| 1 | spotPrice | Underlying spot price |
| 2 | theoryPrice | Theoretical price |
| 3 | time_decay | Time decay factor |
| 4 | delta_gamma_ratio | Risk-balance indicator |

## Label

- Shape: (N,)
- Meaning: the settlePrice of the last row in each sliding window (settlement price on day 10)

## Sample generation

- Sliding window is applied per option ID.
- For each option ID, the number of samples is (len(opt_data) - seq_len).
- Window moves along the time axis with stride = 1.

## Raw CSV ranges

- train_data.csv: 38,611 option rows from 2018/04/16 to 2020/01/21
- test_data.csv: 13,439 option rows from 2019/12/11 to 2020/06/12

## Dataset split

- Period 1 (2018/04/16 ~ 2019/06/30): contains all Train data; split by option ID into Train and Validation with an 80:20 ratio.
- Period 2 (2019/12/01 ~ 2020/06/12): contains Evaluation and Test data; split by option ID into Evaluation and Test with a 50:50 ratio.

Counts:

- Train: 29,008 rows (424 options)
- Validation: 4,088 rows (106 options)
- Evaluation: 10,359 rows (163 options)
- Test: 8,593 rows (163 options)

## How each split is used

1. Train: used to learn option feature patterns.
2. Validation: used to check generalization during training; the training stops automatically when the model stops improving.
3. Evaluation: used to evaluate the model trained above under the current hyperparameter setting.
4. Test: used as the final test to see whether the tuned model predicts prices well on unseen data.
