import os
import uuid
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import math
from scipy.stats import norm
import gc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_DIR  = "C:/Users/samab/OneDrive/Documents/Research"
DATA_FILE = "L3_SPX_2025.csv"
OUTPUT_DIR = "options_pricing_results"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark        = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    print("  CUDA: cudnn.benchmark=True, TF32 matmul enabled")

torch.set_float32_matmul_precision('high')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

gc.collect()
if DEVICE.type == 'cuda':
    torch.cuda.empty_cache()

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

RUN_ID = str(uuid.uuid4())[:8]


def _out_path(stem, ext, output_dir=None):
    """Artifact path stamped with the seed and this run's identifier."""
    d = OUTPUT_DIR if output_dir is None else output_dir
    return os.path.join(d, f"{stem}_seed{SEED}_{RUN_ID}.{ext}")

TRAIN_RATIO = 0.50
VAL_RATIO   = 0.25
TEST_RATIO  = 0.25

CALL_ONLY           = True
MIN_BID             = 0.125
MONEYNESS_LB        = 0.80
MONEYNESS_UB        = 1.20
MIN_TTM_DAYS        = 7
MAX_TTM_DAYS        = 365
MIN_OPEN_INTEREST   = 1
BIDASK_MAX_SPREAD   = None
USE_IV_MID          = True
REALIZED_VOL_WINDOW = 21
ANNUALIZE_SIGMA     = True

N_BASE_FEATURES = 6
N_LAGS          = 9

PRUNE_DURING_TRAINING     = False
PRUNE_AWARE_SELECTION     = True
POST_PRUNE_FINETUNE_EPOCHS   = 30
POST_PRUNE_FINETUNE_LR_SCALE = 0.5
POST_PRUNE_FINETUNE_PATIENCE = 15
POST_TRAINING_PRUNING     = True
PRUNING_THRESHOLD_METHOD  = 'delta_normalized'
PRUNING_RELATIVE_FRACTION = 0.01

TRAINING_OBJECTIVE = 'ck'

_TO_RAW = TRAINING_OBJECTIVE
TRAINING_OBJECTIVE = str(TRAINING_OBJECTIVE).strip().lower().replace('/', '')
_VALID_OBJECTIVES = {'ck', 'log_ck', 'asl', 'ck_vega', 'ck_mono'}
assert TRAINING_OBJECTIVE in _VALID_OBJECTIVES, (
    f"unknown TRAINING_OBJECTIVE {_TO_RAW!r}; expected one of "
    f"{sorted(_VALID_OBJECTIVES)}")

DROP_CONTEMP_IV = True

LAG_FEATURES = ['imp_vol', 'sigma', 'und_ret', 'ba_spread']

DROP_CONTEMP_SPREAD = True

ASL_LAG_TARGET_FEATURE = True

ASL_TARGET_MODE  = 'delta'
MONITOR_EVAL_R2  = True
MONITOR_IN_HP_SEARCH = True
RUN_ONLY   = None
RUN_EXCEPT = None
RW_LAG           = 1

SUBSAMPLE_MODE   = None
SUBSAMPLE_N      = None
SUBSAMPLE_START  = None
SUBSAMPLE_END    = None
assert SUBSAMPLE_MODE != 'daterange' or (SUBSAMPLE_START and SUBSAMPLE_END), \
    "daterange mode needs both SUBSAMPLE_START and SUBSAMPLE_END set"

WEIGHT_CLIP_PERCENTILE = 99
WEIGHT_EPSILON         = 1e-6

COMPUTE_DELTA_HEDGING = True
DELTA_H               = 1e-3
DELTA_HEDGE_MIN_OBS   = 2

COMPUTE_AVERAGE_DERIVATIVES = True
AD_FEATURE_LABELS    = ['S/K', 'TTM', 'sigma', 'imp_vol_lag1']
AD_NW_BANDWIDTH      = None
AD_GRAD_CHUNK_SIZE   = 4096
AD_DENSITY_SPAN_FRAC = 0.02
AD_RIESZ_N_COS       = 8
AD_RIESZ_RIDGE       = 1e-6
AD_RIESZ_CORRECTION  = True
COMPUTE_AD_LAG_PROFILE = True
AD_PROFILE_MAX_LAG     = None
AD_PROFILE_RIESZ_N_COS = 4
AD_MIN_DISTINCT_FRAC   = 0.01
AD_RIESZ_RIDGE_SCALE   = 1e-4

DM_BENCHMARK = 'bs_lagged'
DM_ONE_SIDED = True
DM_ALPHA     = 0.05
DM_HAC_LAG   = None

SHUFFLE_BATCHES = True

def _should_shuffle():
    if SHUFFLE_BATCHES is not None:
        return SHUFFLE_BATCHES
    return False

FULL_BATCH = False

def _effective_batch_size(n_train, requested_bs):
    return n_train if FULL_BATCH else requested_bs

KASN_N_EPOCHS        = 1000
KASN_PATIENCE        = 50
KASN_WEIGHT_DECAY    = 1e-19
KASN_L1_REG_SCALE    = 0.0
KASN_SPLINE_ORDER    = 4 #cubic splines
KASN_GRID_RANGE      = [-0.5, 1.5]
KASN_BASE_ACTIVATION = nn.SiLU

ADAPTIVE_GRID           = False
GLOBAL_BEST_RESTORE     = True
KASN_GRID_PHASE_FRACS   = (0.1, 0.2)
KASN_GRID_PHASE_SCALES  = (0.25, 0.5)
OSLO_N_EVAL             = 2000
KASN_ACTIVE_EDGE_THRESHOLD = 1e-4
KASN_ZETA_DELTA      = 0.4
KASN_DUAL_REG        = True
KASN_DEPTH           = 5

KASN_LR         = None #0.0001
KASN_BATCH_SIZE = None #64
KASN_GAMMA      = None #0.25

KASN_LR_GRID         = [1e-4, 5e-4, 1e-3]
KASN_BATCH_SIZE_GRID = [64, 256, 512]
KASN_GAMMA_GRID      = [0.25, 0.3, 0.3999]

SHARED_PENALTY_GRID = [1e-3, 1e-2, 5e-2, 1e-1, 1]

KASN_GROUP_LASSO_REG_SCALE      = None
KASN_GROUP_LASSO_REG_SCALE_GRID = SHARED_PENALTY_GRID
KASN_WIDTH                      = None #120
C_W_GRID                        = [10, 20, 25]

KASN_TUNING_EPOCHS   = 100
USE_AMP              = True
INFERENCE_CHUNK_SIZE = 8192

LASSO_MAX_ITER          = 10000
LASSO_NONZERO_THRESHOLD = 1e-6

SHARED_LR_GRID         = [1e-4, 5e-4, 1e-3]
SHARED_BATCH_SIZE_GRID = [64, 256, 512]

C_SLFN         = 10
C_N_SLFN       = 25.0
C_OUT_SLFN     = 25.0
M_SMOOTH       = 1
BN_MODE        = "log"
ALPHA_SLFN     = 1.0
SLFN_EPOCHS    = 1000
SLFN_PATIENCE  = 50

SLFN_LR           = None #0.001
SLFN_BATCH_SIZE   = None #512
SLFN_WEIGHT_DECAY = None

SLFN_TUNING_EPOCHS = 100

PPR_R_GRID    = [2, 4, 6, 10]
PPR_FIT_TYPE  = 'spline'
PPR_SPLINE_DF = 3

DNN_HIDDEN_LAYER_SIZES   = [120,120,120,120]
DNN_MAX_EPOCHS           = 1000
DNN_MAX_EPOCHS_NO_CHANGE = 50
DNN_ALPHA_REG            = 0.0
DNN_R_PAR                = 0.2

DNN_LR           = None
DNN_BATCH_SIZE   = None
DNN_WEIGHT_DECAY = None

DNN_TUNING_EPOCHS = 100

GAM_N_SPLINES    = None
GAM_SPLINE_ORDER = 3

RATE_FILE  = "DTB4WK.csv"
TBILL_DAYS = 28
DISC_BASIS = 360
CC_BASIS   = 365
BS_LAG     = 1

MONO_ATM_LO = 0.97
MONO_ATM_HI = 1.03
TTM_SHORT   = 30
TTM_MEDIUM  = 90

PLOT_BACKEND      = 'matplotlib'
PLOTLY_EXPORT_PNG = True

PLOT_IV_SURFACE = True

IV_SURFACE_MONO_BINS         = 30
IV_SURFACE_TTM_BINS          = 30
MIN_IV_SURFACE_OBS_PER_CELL  = 3

def _grid_or_fixed(val, grid, name):
    return f"{val}" if val is not None else f"search {grid} [{name}]"

print("\n" + "="*70)
print("OPTIONS PRICING — KASN CONFIGURATION")
print("="*70)
print(f"  Data file:          {DATA_FILE}")
print(f"  MIN_BID:            {MIN_BID}")
print(f"  Training objective: {TRAINING_OBJECTIVE}  "
      f"(C/K always primary evaluation)")
if TRAINING_OBJECTIVE in ('ck_vega', 'ck_mono'):
    print(f"  Weight clipping:    p{WEIGHT_CLIP_PERCENTILE}  ε={WEIGHT_EPSILON}")
    print(f"  Note: comparison models use unweighted C/K")
if TRAINING_OBJECTIVE == 'asl':
    print(f"  ASL1998: trains on σ_imp → BS-inverts for C/K; IV scale primary")
print(f"  Delta hedging:      {COMPUTE_DELTA_HEDGING}"
      f"  h={DELTA_H}  min_obs={DELTA_HEDGE_MIN_OBS}"
      if COMPUTE_DELTA_HEDGING else
      f"  Delta hedging:      False")
print(f"  Moneyness:          [{MONEYNESS_LB}, {MONEYNESS_UB}]  "
      f"TTM: [{MIN_TTM_DAYS}, {MAX_TTM_DAYS}]d")
def _lagged_features():
    """Base features that enter X in lagged form, validated against the set."""
    base = ['moneyness', 'imp_vol', 'ttm_years', 'sigma',
            'und_ret', 'ba_spread']
    if LAG_FEATURES is None:
        return list(base)
    out = [f for f in base if f in set(LAG_FEATURES)]
    unknown = sorted(set(LAG_FEATURES) - set(base))
    assert not unknown, f"LAG_FEATURES contains unknown names: {unknown}"
    return out


def _drops_contemp_iv():
    """Whether contemporaneous imp_vol is excluded from the design matrix."""
    return (N_LAGS >= 1 and (
        DROP_CONTEMP_IV
        or (TRAINING_OBJECTIVE == 'asl' and ASL_LAG_TARGET_FEATURE)))

def _contemp_excluded():
    """Base features excluded from X in contemporaneous form."""
    out = []
    if _drops_contemp_iv():
        out.append('imp_vol')
    if DROP_CONTEMP_SPREAD and N_LAGS >= 1:
        out.append('ba_spread')
    return out


_d_config = (N_BASE_FEATURES - len(_contemp_excluded())
             + N_LAGS * len(_lagged_features()))
print(f"  N lags:             {N_LAGS}  →  d = {_d_config}")
print(f"  Lagged features:    {_lagged_features()}"
      f"{'  (all)' if LAG_FEATURES is None else ''}")
if _drops_contemp_iv():
    print(f"  Contemp. IV:        EXCLUDED from X "
          f"(bijection of the target given S/K, tau, r); "
          f"IV enters at lags 1..{N_LAGS}")
else:
    print(f"  Contemp. IV:        INCLUDED in X  "
          f"** estimand is degenerate, diagnostic runs only **")
if TRAINING_OBJECTIVE == 'asl':
    print(f"  ASL target mode:    {ASL_TARGET_MODE}"
          f"{'  (y = sigma_t - sigma_t-1; levels recovered for evaluation)'
           if ASL_TARGET_MODE == 'delta' else '  (y = sigma_t)'}")
if SUBSAMPLE_MODE is not None:
    print(f"  Subsample:          {SUBSAMPLE_MODE}  "
          f"{SUBSAMPLE_N if SUBSAMPLE_MODE == 'head' else ''}"
          f"{f'{SUBSAMPLE_START}..{SUBSAMPLE_END}' if SUBSAMPLE_MODE == 'daterange' else ''}")
print(f"  Time split:         {TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}")
print(f"  Shared penalty:     {SHARED_PENALTY_GRID}")
print(f"  KASN gamma:         {_grid_or_fixed(KASN_GAMMA, KASN_GAMMA_GRID, 'KASN_GAMMA_GRID')}")
print(f"  KASN lr:            {_grid_or_fixed(KASN_LR, KASN_LR_GRID, 'KASN_LR_GRID')}")
print(f"  KASN batch_size:    {_grid_or_fixed(KASN_BATCH_SIZE, KASN_BATCH_SIZE_GRID, 'KASN_BATCH_SIZE_GRID')}")
print(f"  KASN gl:            {_grid_or_fixed(KASN_GROUP_LASSO_REG_SCALE, SHARED_PENALTY_GRID, 'SHARED_PENALTY_GRID')}")
print(f"  KASN width:         {_grid_or_fixed(KASN_WIDTH, C_W_GRID, 'C_W_GRID')}")
print(f"  SLFN weight decay:  {_grid_or_fixed(SLFN_WEIGHT_DECAY, SHARED_PENALTY_GRID, 'SHARED_PENALTY_GRID')}")
print(f"  Models:             RUN_ONLY={RUN_ONLY}  RUN_EXCEPT={RUN_EXCEPT}")
print(f"  COMPUTE_AVERAGE_DERIVATIVES={COMPUTE_AVERAGE_DERIVATIVES}")
print(f"  DM test:            benchmark={DM_BENCHMARK}  "
      f"{'one-sided' if DM_ONE_SIDED else 'two-sided'}  α={DM_ALPHA}  "
      f"HAC lag={'auto' if DM_HAC_LAG is None else DM_HAC_LAG}")
print(f"  Plot backend:       {PLOT_BACKEND}  PLOT_IV_SURFACE={PLOT_IV_SURFACE}")
print(f"  USE_AMP={USE_AMP}  PRUNE_DURING={PRUNE_DURING_TRAINING}  "
      f"FULL_BATCH={FULL_BATCH}"
      + ("  (overrides all batch_size settings)" if FULL_BATCH else ""))
if ADAPTIVE_GRID:
    print(f"  Adaptive grid:      ON  scales={KASN_GRID_PHASE_SCALES}  "
          f"fracs={KASN_GRID_PHASE_FRACS}  Oslo n_eval={OSLO_N_EVAL}")
print("="*70 + "\n")

def discount_to_cc(d_pct):
    d = d_pct / 100.0
    price = 1.0 - d * (TBILL_DAYS / DISC_BASIS)
    if price <= 0:
        return np.nan
    return np.log(1.0 / price) * (CC_BASIS / TBILL_DAYS)

def load_rate_data(data_dir, rate_file):
    path = os.path.join(data_dir, rate_file)
    df   = pd.read_csv(path)
    date_col = [c for c in df.columns if 'date' in c.lower()][0]
    rate_col = [c for c in df.columns if c != date_col][0]
    df[date_col] = pd.to_datetime(df[date_col])
    df[rate_col] = pd.to_numeric(df[rate_col], errors='coerce')
    df = df.set_index(date_col).sort_index()
    df['r_cc'] = df[rate_col].apply(
        lambda x: discount_to_cc(x) if pd.notna(x) else np.nan)
    r_series = df['r_cc'].ffill().bfill()
    print(f"  [Rate] Loaded {len(r_series)} dates  "
          f"(r_cc: [{r_series.min():.4f}, {r_series.max():.4f}])")
    return r_series

def load_options_data(data_dir=DATA_DIR, data_file=DATA_FILE):
    os.chdir(data_dir)
    print(f"Loading data from: {os.path.join(data_dir, data_file)}")
    try:
        df = pd.read_csv(data_file, sep=',')
        if df.shape[1] < 5: raise ValueError
    except Exception:
        df = pd.read_csv(data_file, sep=r'\s+', engine='python')

    print(f"  Raw shape: {df.shape}")
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    rename_map = {k: k for k in ['underlying_last', 'strike', 'bid', 'ask',
                                   'impliedvol', 'ivbid', 'ivask', 'expiration',
                                   'quotedate', 'type', 'openinterest', 'volume']}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    df['quotedate']  = _parse_dates(df['quotedate'],  'quotedate')
    df['expiration'] = _parse_dates(df['expiration'], 'expiration')
    df['ttm_days']   = (df['expiration'] - df['quotedate'].dt.normalize()).dt.days
    df['moneyness']  = df['underlying_last'] / df['strike']
    df['mid_price']  = (df['bid'] + df['ask']) / 2.0
    df['y_norm']     = df['mid_price'] / df['strike']
    df['ba_spread']  = (df['ask'] - df['bid']) / df['strike']

    if USE_IV_MID and 'ivbid' in df.columns and 'ivask' in df.columns:
        iv_bid = pd.to_numeric(df['ivbid'], errors='coerce')
        iv_ask = pd.to_numeric(df['ivask'], errors='coerce')
        df['imp_vol'] = np.where(iv_bid.notna() & iv_ask.notna(),
                                 (iv_bid + iv_ask) / 2.0,
                                 pd.to_numeric(df['impliedvol'], errors='coerce'))
    else:
        df['imp_vol'] = pd.to_numeric(df['impliedvol'], errors='coerce')

    daily_px = (df[['quotedate', 'underlying_last']]
                .drop_duplicates('quotedate').sort_values('quotedate').copy())
    daily_px['log_ret'] = np.log(
        daily_px['underlying_last'] / daily_px['underlying_last'].shift(1))
    rs = daily_px['log_ret'].rolling(REALIZED_VOL_WINDOW, min_periods=5).std()
    if ANNUALIZE_SIGMA: rs = rs * np.sqrt(252)
    daily_px['sigma'] = rs
    daily_px['und_ret'] = daily_px['log_ret']
    df = df.merge(daily_px[['quotedate', 'sigma', 'und_ret']],
                  on='quotedate', how='left')

    n_before = len(df)
    if CALL_ONLY:
        df = df[df['type'].str.lower().str.strip() == 'call']
    df = df[df['bid']          >= MIN_BID]
    df = df[df['moneyness']    >= MONEYNESS_LB]
    df = df[df['moneyness']    <= MONEYNESS_UB]
    df = df[df['ttm_days']     >= MIN_TTM_DAYS]
    df = df[df['ttm_days']     <= MAX_TTM_DAYS]
    df = df[df['openinterest'] >= MIN_OPEN_INTEREST]
    if BIDASK_MAX_SPREAD is not None:
        df = df[(df['ask'] - df['bid']) <= BIDASK_MAX_SPREAD]

    key_cols = ['y_norm', 'moneyness', 'imp_vol', 'ttm_days', 'sigma']
    df = df.dropna(subset=key_cols)
    df = df[df['imp_vol'] > 0]
    df = df[df['y_norm']  > 0]
    print(f"  After filtering: {len(df):,} rows (removed {n_before-len(df):,})")

    df = df.sort_values('quotedate').reset_index(drop=True)
    df['ttm_years'] = df['ttm_days'] / 365.0

    base_features    = ['moneyness', 'imp_vol', 'ttm_years', 'sigma',
                        'und_ret', 'ba_spread']
    base_feat_labels = ['S/K', 'imp_vol', 'TTM', 'sigma', 'ret', 'spread']
    assert len(base_features) == N_BASE_FEATURES, \
        f"N_BASE_FEATURES={N_BASE_FEATURES} but {len(base_features)} base features"

    if N_LAGS > 0:
        for lag in range(1, N_LAGS + 1):
            for feat, label in zip(base_features, base_feat_labels):
                col = f'{label}_lag{lag}'
                df[col] = df.groupby(['optionroot'])[feat].shift(lag) \
                    if 'optionroot' in df.columns else df[feat].shift(lag)

    drop_contemp_target = _drops_contemp_iv()
    _excl = set(_contemp_excluded())
    if _excl:
        contemp = [(f, l) for f, l in zip(base_features, base_feat_labels)
                   if f not in _excl]
        print(f"  Contemporaneous imp_vol EXCLUDED from X "
              f"(objective={TRAINING_OBJECTIVE}). It is BS^-1 of the quote "
              f"being predicted, hence a bijection of C/K given (S/K, tau, r). "
              f"IV enters via lags 1..L only.")
    else:
        contemp = list(zip(base_features, base_feat_labels))
    if 'ba_spread' in _excl:
        print("  Contemporaneous ba_spread EXCLUDED from X (same quote as the "
              "target); the spread enters at lags 1..L only.")

    _lag_set = _lagged_features()
    all_feat_cols = [f for f, _ in contemp]
    feature_names = [l for _, l in contemp]
    for lag in range(1, N_LAGS + 1):
        for feat, label in zip(base_features, base_feat_labels):
            if feat not in _lag_set:
                continue
            all_feat_cols.append(f'{label}_lag{lag}')
            feature_names.append(f'{label}_lag{lag}')
    if LAG_FEATURES is not None:
        _skipped = [f for f in base_features if f not in _lag_set]
        print(f"  Lagged in X: {_lag_set}   not lagged: {_skipped} "
              f"(near-collinear with their contemporaneous values)")

    required = sorted(set(all_feat_cols + ['y_norm', 'imp_vol']))
    df = df.dropna(subset=required).reset_index(drop=True)

    assert len(all_feat_cols) == len(feature_names), \
        "feature name/column mismatch"
    if drop_contemp_target:
        assert 'imp_vol' not in all_feat_cols, \
            "target leaked into the design matrix"
        assert 'imp_vol_lag1' in feature_names, \
            "lagged IV regressor missing"
    print(f"  After lags (N_LAGS={N_LAGS}): {len(df):,} obs  d={len(all_feat_cols)}")

    df = apply_subsample(df)
    report_split_windows(df, tag=f'(post-lag, L={N_LAGS}, d={len(all_feat_cols)})')

    X = df[all_feat_cols].values.astype(np.float64)

    if TRAINING_OBJECTIVE == 'log_ck':
        y = np.log(df['y_norm'].values.astype(np.float64))
        print(f"  Y=log(C/K): mean={y.mean():.4f} std={y.std():.4f} "
              f"min={y.min():.4f} max={y.max():.4f}")
        print(f"  C/K range: [{np.exp(y.min()):.6f}, {np.exp(y.max()):.4f}]")
    elif TRAINING_OBJECTIVE == 'asl':
        sigma_level = df['imp_vol'].values.astype(np.float64)
        if ASL_TARGET_MODE == 'delta':
            assert 'imp_vol_lag1' in df.columns, \
                "delta target requires imp_vol_lag1 (set N_LAGS >= 1)"
            anchor = df['imp_vol_lag1'].values.astype(np.float64)
            assert np.isfinite(anchor).all(), "non-finite anchor values"
            df['_asl_anchor'] = anchor
            y = sigma_level - anchor
            print(f"  Y=Δσ_imp = σ_t - σ_(t-1) (ASL1998, delta mode): "
                  f"mean={y.mean():+.5f} std={y.std():.5f} "
                  f"min={y.min():+.4f} max={y.max():+.4f}")
            print(f"  Anchor σ_(t-1): mean={anchor.mean():.4f} "
                  f"min={anchor.min():.4f} max={anchor.max():.4f}")
            print(f"  Levels σ_t recovered as σ_(t-1) + Δσ-hat before all "
                  f"evaluation, so every reported R² stays on the IV level scale")
        else:
            df['_asl_anchor'] = np.nan
            y = sigma_level
            print(f"  Y=σ_imp (ASL1998): mean={y.mean():.4f} std={y.std():.4f} "
                  f"min={y.min():.4f} max={y.max():.4f}")
        print(f"  Primary eval metric: R²_IV (IV scale);  "
              f"secondary: test_r2_ck (via BS inversion)")
    else:
        y = df['y_norm'].values.astype(np.float64)
        print(f"  Y=C/K: mean={y.mean():.4f} std={y.std():.4f} "
              f"min={y.min():.4f} max={y.max():.4f}")

    print(f"  Dates: {df['quotedate'].min().date()} → {df['quotedate'].max().date()}")
    return X, y, df, feature_names

def _split_bounds(n):
    """Row bounds of the chronological blocks, mirroring chronological_split."""
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    return [('train', 0, n_train),
            ('val', n_train, n_train + n_val),
            ('test', n_train + n_val, n)]


def report_split_windows(df, tag=''):
    """Print the calendar window and volatility profile of each block.

    This is the verification that the intended stress period actually lands in
    the test block.  It reports, per block, the row range, the first and last
    quote date, the number of distinct dates and contracts, and the level of
    implied and realized volatility.  An isolated selloff shows up as a test
    block whose mean and max implied volatility sit well above the train and
    validation blocks.

    Parameters
    ----------
    df : post-lag, chronologically sorted panel with a 'quotedate' column.
    tag : label printed in the header.
    """
    n = len(df)
    if n == 0:
        print("  [Window] empty panel, nothing to report")
        return
    assert 'quotedate' in df.columns, "df must carry quotedate"
    if not df['quotedate'].is_monotonic_increasing:
        print("  [Window] WARNING: quotedate is not monotonically increasing, "
              "chronological blocks are not calendar-contiguous")

    print(f"\n{'-'*78}")
    print(f"  CHRONOLOGICAL SPLIT WINDOWS {tag}")
    print(f"  n={n:,}   ratios={TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO}")
    print(f"{'-'*78}")
    print(f"  {'block':6s} {'rows':>15s}  {'from':>10s}  {'to':>10s} "
          f"{'days':>6s} {'contr':>7s} {'IV mean':>8s} {'IV max':>8s} "
          f"{'RV mean':>8s}")
    for name, lo, hi in _split_bounds(n):
        blk = df.iloc[lo:hi]
        if len(blk) == 0:
            print(f"  {name:6s} {'(empty)':>15s}")
            continue
        d0 = blk['quotedate'].min().date()
        d1 = blk['quotedate'].max().date()
        ndates = blk['quotedate'].nunique()
        ncon = (blk['optionroot'].nunique()
                if 'optionroot' in blk.columns else -1)
        iv_m = blk['imp_vol'].mean() if 'imp_vol' in blk.columns else np.nan
        iv_x = blk['imp_vol'].max() if 'imp_vol' in blk.columns else np.nan
        rv_m = blk['sigma'].mean() if 'sigma' in blk.columns else np.nan
        print(f"  {name:6s} {f'{lo:,}-{hi:,}':>15s}  {str(d0):>10s}  "
              f"{str(d1):>10s} {ndates:6d} {ncon:7d} "
              f"{iv_m:8.4f} {iv_x:8.4f} {rv_m:8.4f}")

    _, t_lo, t_hi = _split_bounds(n)[2]
    if t_hi > t_lo and 'imp_vol' in df.columns:
        pre = df.iloc[:t_lo]['imp_vol']
        te = df.iloc[t_lo:t_hi]['imp_vol']
        if len(pre) and len(te):
            print(f"\n  Test-vs-pre-test implied vol ratio: "
                  f"mean {te.mean()/max(pre.mean(),1e-12):.3f}   "
                  f"max {te.max()/max(pre.max(),1e-12):.3f}")
            frac = float((te > pre.max()).mean())
            print(f"  Test observations above the pre-test IV maximum: "
                  f"{frac:6.2%}   <- these saturate the ECDF at rank 1")
    print(f"{'-'*78}\n")


def apply_subsample(df):
    """Restrict the post-lag panel per SUBSAMPLE_MODE.

    'head'      : first SUBSAMPLE_N rows in chronological order.  Reproduces
                  the original volatile-subsample construction, but note that
                  the calendar window it spans shifts with N_LAGS, since deeper
                  lags drop more early rows per contract.
    'daterange' : rows with quotedate in [SUBSAMPLE_START, SUBSAMPLE_END].
                  Lag-depth invariant, so the same calendar window is held
                  fixed across L specifications.
    None        : no restriction.

    Returns the restricted frame with the index reset.
    """
    if SUBSAMPLE_MODE is None:
        return df

    n0 = len(df)
    d0, d1 = df['quotedate'].min().date(), df['quotedate'].max().date()

    if SUBSAMPLE_MODE == 'head':
        assert SUBSAMPLE_N is not None and SUBSAMPLE_N > 0, \
            "SUBSAMPLE_N must be a positive integer for mode 'head'"
        if SUBSAMPLE_N > n0:
            print(f"  [Subsample] WARNING: requested {SUBSAMPLE_N:,} rows but "
                  f"only {n0:,} available, using all")
        out = df.iloc[:min(SUBSAMPLE_N, n0)].copy()
        desc = f"head {SUBSAMPLE_N:,}"

    elif SUBSAMPLE_MODE == 'daterange':
        assert SUBSAMPLE_START is not None and SUBSAMPLE_END is not None, \
            "SUBSAMPLE_START and SUBSAMPLE_END required for mode 'daterange'"
        lo = pd.Timestamp(SUBSAMPLE_START)
        hi = pd.Timestamp(SUBSAMPLE_END)
        assert lo <= hi, "SUBSAMPLE_START must not exceed SUBSAMPLE_END"
        mask = (df['quotedate'] >= lo) & (df['quotedate'] <= hi)
        out = df.loc[mask].copy()
        desc = f"{SUBSAMPLE_START} to {SUBSAMPLE_END}"
        assert len(out) > 0, "date range selects no observations"

    else:
        raise ValueError(f"unknown SUBSAMPLE_MODE: {SUBSAMPLE_MODE!r}")

    out = out.reset_index(drop=True)
    print(f"\n  [Subsample] mode={SUBSAMPLE_MODE}  ({desc})")
    print(f"  [Subsample] {n0:,} -> {len(out):,} obs   "
          f"({d0} .. {d1})  ->  "
          f"({out['quotedate'].min().date()} .. "
          f"{out['quotedate'].max().date()})")
    return out


def chronological_split(X, y, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO):
    n       = len(y)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    X_train, y_train = X[:n_train],              y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],        y[n_train+n_val:]
    print(f"\n  Chronological split: "
          f"Train={len(y_train):,}  Val={len(y_val):,}  Test={len(y_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test

def assign_buckets(df):
    df['mono_bucket'] = pd.Categorical(
        np.select([df['moneyness'] < MONO_ATM_LO,
                   df['moneyness'] <= MONO_ATM_HI],
                  ['OTM', 'ATM'], default='ITM'),
        categories=['OTM', 'ATM', 'ITM'], ordered=True)
    df['ttm_bucket'] = pd.Categorical(
        np.select([df['ttm_days'] <= TTM_SHORT,
                   df['ttm_days'] <= TTM_MEDIUM],
                  ['Short', 'Medium'], default='Long'),
        categories=['Short', 'Medium', 'Long'], ordered=True)
    return df

def back_transform(y_pred):
    if TRAINING_OBJECTIVE == 'log_ck':
        return np.clip(np.exp(y_pred), 1e-8, 10.0)
    return y_pred

_EVAL_MONITOR = None


def set_eval_monitor(X_val=None, y_val=None, X_test=None, y_test=None,
                     anchor_val=None, anchor_test=None, active=True):
    """Register held-out data for the in-training R-squared monitor.

    The monitor is diagnostic only.  It never touches early stopping, best-model
    tracking or hyperparameter selection, all of which continue to use the
    validation loss alone.  Test numbers are printed so the train/val/test
    trajectory can be watched live; they must not be used to choose anything.

    Objective handling is automatic:
      'ck'              y is C/K,            reported as-is
      'log_ck'          y is log(C/K),       reported in training space and
                                             after exp() back-transform
      'asl' + 'level'   y is sigma_t,        reported on the IV level scale
      'asl' + 'delta'   y is sigma_t-sigma_(t-1), reported in delta space and,
                                             using the anchors, on the IV level

    Pass active=False (or call clear_eval_monitor) to silence it, which is what
    hyperparameter selection does so the search output stays readable.
    """
    global _EVAL_MONITOR
    if not active or X_val is None:
        _EVAL_MONITOR = None
        return
    _EVAL_MONITOR = {
        'X_val': np.asarray(X_val), 'y_val': np.asarray(y_val).ravel(),
        'X_test': (None if X_test is None else np.asarray(X_test)),
        'y_test': (None if y_test is None else np.asarray(y_test).ravel()),
        'anchor_val': (None if anchor_val is None
                       else np.asarray(anchor_val, dtype=np.float64).ravel()),
        'anchor_test': (None if anchor_test is None
                        else np.asarray(anchor_test, dtype=np.float64).ravel()),
    }
    spaces = _eval_space_labels()
    print(f"  [Monitor] in-training R² enabled: {spaces[0]}"
          + (f" and {spaces[1]}" if spaces[1] else "")
          + "  (diagnostic only, not used for selection)")


def clear_eval_monitor():
    """Disable the monitor."""
    global _EVAL_MONITOR
    _EVAL_MONITOR = None


def _eval_space_labels():
    """Names of the training space and, when distinct, the evaluation space."""
    if TRAINING_OBJECTIVE == 'asl':
        if ASL_TARGET_MODE == 'delta':
            return ('R²Δ', 'R²σ')
        return ('R²σ', None)
    if TRAINING_OBJECTIVE == 'log_ck':
        return ('R²log', 'R²ck')
    return ('R²ck', None)


def _monitor_predict(model, X_np):
    """Training-space predictions from a KASN or a plain nn.Module."""
    was_training = model.training
    model.eval()
    try:
        if hasattr(model, 'scaler_X') and model.scaler_X is not None:
            out = model.predict(X_np)
        else:
            raise AttributeError("no fitted scaler_X on model")
    finally:
        if was_training:
            model.train()
    return np.asarray(out, dtype=np.float64).ravel()


def _eval_monitor_str(model):
    """One-line val/test R-squared summary, or '' when the monitor is off.

    Any failure is swallowed and reported inline rather than raised, so a
    diagnostic can never abort a training run.
    """
    if _EVAL_MONITOR is None:
        return ''
    m = _EVAL_MONITOR
    lab_tr, lab_ev = _eval_space_labels()
    parts = []
    try:
        for split in ('val', 'test'):
            X, y = m[f'X_{split}'], m[f'y_{split}']
            if X is None or y is None:
                continue
            pred = _monitor_predict(model, X)
            if pred.shape[0] != y.shape[0]:
                continue
            seg = f"{split[0].upper()}:{lab_tr}={r2_score(y, pred):+.4f}"

            if lab_ev is not None:
                if TRAINING_OBJECTIVE == 'asl' and ASL_TARGET_MODE == 'delta':
                    anc = m[f'anchor_{split}']
                    if anc is not None and anc.shape[0] == y.shape[0]:
                        seg += f" {lab_ev}={r2_score(anc + y, anc + pred):+.4f}"
                elif TRAINING_OBJECTIVE == 'log_ck':
                    seg += (f" {lab_ev}="
                            f"{r2_score(back_transform(y), back_transform(pred)):+.4f}")
            parts.append(seg)
    except Exception as exc:
        return f'  [monitor unavailable: {type(exc).__name__}]'
    return ('  ' + '  '.join(parts)) if parts else ''


ALL_MODELS = ('kasn', 'slfn', 'ppr', 'dnn', 'lasso', 'gam', 'rw',
              'bs_realized', 'bs_lagged', 'bs_lagged_iv')


def _as_model_set(v):
    """Normalise a toggle value to a lower-cased set, or None."""
    if v is None:
        return None
    if isinstance(v, str):
        return {v.strip().lower()}
    return {str(x).strip().lower() for x in v}


def enabled_models():
    """Resolve RUN_ONLY / RUN_EXCEPT into the set of models to run.

    The toggles are read lazily from module globals with a None default, so
    this block is self-contained: it still works if pasted alongside a preamble
    that predates the toggles, in which case every model runs.
    """
    only = _as_model_set(globals().get('RUN_ONLY'))
    exc = _as_model_set(globals().get('RUN_EXCEPT')) or set()
    unknown = ((only or set()) | exc) - set(ALL_MODELS)
    assert not unknown, (f"unknown model name(s) {sorted(unknown)}; "
                         f"valid: {list(ALL_MODELS)}")
    out = (set(ALL_MODELS) if only is None else set(only)) - exc
    assert out, "RUN_ONLY/RUN_EXCEPT leave no models to run"
    return out


def model_enabled(name):
    """Whether a given model should be trained in this run."""
    return name in enabled_models()


RUN_PPR          = model_enabled('ppr')
RUN_DNN          = model_enabled('dnn')
RUN_GAM          = model_enabled('gam')
RUN_RW           = model_enabled('rw')
RUN_BS_LAGGED_IV = model_enabled('bs_lagged_iv')


def _parse_dates(s, label=''):
    """Parse a date column without the deprecated infer_datetime_format flag.

    Passing infer_datetime_format=True is deprecated, and when pandas cannot
    infer a single format it falls back to per-element dateutil parsing, which
    on a 2.1M-row file is both slow and the source of the second warning.
    Trying a short list of explicit formats first avoids that path entirely;
    'mixed' is the fallback when the column genuinely holds several layouts.
    """
    s = s.astype(str).str.strip()
    for fmt in ('%m/%d/%Y %H:%M', '%m/%d/%Y %H:%M:%S', '%m/%d/%Y',
                '%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y-%m-%d',
                '%d/%m/%Y %H:%M', '%d/%m/%Y'):
        try:
            out = pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
        print(f"  [dates] {label}: parsed with format {fmt!r}")
        return out
    try:
        out = pd.to_datetime(s, format='mixed', dayfirst=False)
        print(f"  [dates] {label}: no single format matched, used 'mixed'")
        return out
    except (ValueError, TypeError):
        print(f"  [dates] {label}: falling back to default parsing")
        return pd.to_datetime(s)


def compute_sample_weights(df, epsilon=WEIGHT_EPSILON):
    if TRAINING_OBJECTIVE == 'ck_vega':
        sigma = df['imp_vol'].values.astype(np.float64)
        tau   = df['ttm_years'].values.astype(np.float64)
        m     = df['moneyness'].values.astype(np.float64)
        d1 = (np.log(m) + 0.5 * sigma**2 * tau) / (
             sigma * np.sqrt(tau) + epsilon)
        vega_norm = norm.pdf(d1) * np.sqrt(tau)
        raw = 1.0 / (vega_norm + epsilon)

    elif TRAINING_OBJECTIVE == 'ck_mono':
        raw = 1.0 / (df['moneyness'].values.astype(np.float64) + epsilon)

    else:
        raise ValueError(f"compute_sample_weights called with "
                         f"TRAINING_OBJECTIVE={TRAINING_OBJECTIVE}")

    clip_val = np.percentile(raw, WEIGHT_CLIP_PERCENTILE)
    raw      = np.minimum(raw, clip_val)

    weights = raw / (raw.mean() + epsilon)
    return weights.astype(np.float32)

class EmpiricalCDFTransformer:
    def __init__(self):
        self.sorted_values_ = None
        self.n_train_       = None

    def fit(self, X):
        if X.ndim == 1: X = X.reshape(-1, 1)
        self.sorted_values_ = np.sort(X, axis=0)
        self.n_train_       = X.shape[0]
        return self

    def transform(self, X):
        if X.ndim == 1: X = X.reshape(-1, 1)
        n   = self.n_train_
        cdf = np.zeros_like(X, dtype=np.float64)
        for i in range(X.shape[1]):
            cdf[:, i] = np.searchsorted(
                self.sorted_values_[:, i], X[:, i], side='right') / (n + 1.0)
        return np.clip(cdf, 0.0, 1.0)

    def fit_transform(self, X):
        self.fit(X); return self.transform(X)

def _oslo_projection_matrix(G_old, G_new, k=KASN_SPLINE_ORDER,
                              grid_range=KASN_GRID_RANGE,
                              n_eval=OSLO_N_EVAL):
    if G_old == G_new:
        return torch.eye(G_old + k)

    x_eval = torch.linspace(
        grid_range[0] + 1e-4, grid_range[1] - 1e-4, n_eval
    ).unsqueeze(-1)

    with torch.no_grad():
        old_basis_m = BSplineBasis(1, G_old, k, grid_range)
        new_basis_m = BSplineBasis(1, G_new, k, grid_range)
        old_B = old_basis_m.b_splines(x_eval).squeeze(1)
        new_B = new_basis_m.b_splines(x_eval).squeeze(1)

    M = torch.linalg.lstsq(new_B.float(), old_B.float()).solution
    return M.float()

class BSplineBasis(nn.Module):
    def __init__(self, in_features, grid_size=5,
                 spline_order=KASN_SPLINE_ORDER, grid_range=KASN_GRID_RANGE):
        super().__init__()
        self.in_features  = in_features
        self.grid_size    = grid_size
        self.spline_order = spline_order
        self.register_buffer("grid", self._create_grid(grid_range, grid_size))

    def _create_grid(self, grid_range, grid_size):
        h = (grid_range[1] - grid_range[0]) / grid_size
        g = torch.arange(-self.spline_order,
                         grid_size + self.spline_order + 1) * h + grid_range[0]
        return g.expand(self.in_features, -1).contiguous()

    def b_splines(self, x):
        grid  = self.grid
        x     = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left  = (x - grid[:, :-(k+1)]) / (
                grid[:, k:-1] - grid[:, :-(k+1)]).clamp_min(1e-8)
            right = (grid[:, k+1:] - x) / (
                grid[:, k+1:] - grid[:, 1:(-k)]).clamp_min(1e-8)
            bases = left * bases[:, :, :-1] + right * bases[:, :, 1:]
        return bases.contiguous()

    def forward(self, x):
        s = x.shape
        return self.b_splines(x.reshape(-1, self.in_features)).reshape(*s[:-1], -1)

class KASNLayer(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5,
                 spline_order=KASN_SPLINE_ORDER,
                 base_activation=KASN_BASE_ACTIVATION,
                 grid_range=KASN_GRID_RANGE,
                 use_residual=True, delta_n=None):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.use_residual = use_residual and (in_features == out_features)
        self.basis     = BSplineBasis(in_features, grid_size, spline_order, grid_range)
        self.num_basis = grid_size + spline_order
        self.base_weight   = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features, self.num_basis))
        self.w_b             = nn.Parameter(torch.ones(1))
        self.w_s             = nn.Parameter(torch.ones(1))
        self.w_b.requires_grad_(False)
        self.w_s.requires_grad_(False)
        self.base_activation = base_activation()
        self.grid_size       = grid_size
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.uniform_(self.spline_weight, -0.5/self.grid_size, 0.5/self.grid_size)
        with torch.no_grad():
            self.w_b.fill_(0.0); self.w_s.fill_(1.0)

    def set_transition(self, s):
        with torch.no_grad(): self.w_b.fill_(1-s); self.w_s.fill_(s)

    def forward(self, x):
        base_out   = F.linear(self.base_activation(x), self.base_weight)
        spline_out = F.linear(self.basis(x).view(x.size(0), -1),
                              self.spline_weight.view(self.out_features, -1))
        out = self.w_b * base_out + self.w_s * spline_out
        return out + x if self.use_residual else out

    def l1_regularization_loss(self, s=KASN_L1_REG_SCALE):
        return s * torch.sum(torch.abs(self.spline_weight))

    def group_lasso_regularization_loss(self, gl):
        return gl * torch.norm(self.spline_weight, p=2, dim=2).sum()

    def count_active_edges(self, thr=KASN_ACTIVE_EDGE_THRESHOLD):
        with torch.no_grad():
            return int(torch.sum(
                torch.norm(self.spline_weight, p=2, dim=2) > thr).item())

    def count_total_edges(self):
        return self.out_features * self.in_features

    def count_active_activations(self, thr=1e-6):
        with torch.no_grad():
            return int(torch.sum(torch.abs(self.spline_weight) > thr).item())

class KASN(nn.Module):
    def __init__(self, input_dim, n_samples, gamma=None, kasn_width=None,
                 depth=None, zeta_delta=KASN_ZETA_DELTA,
                 prune_during_training=PRUNE_DURING_TRAINING, kart_s=None,
                 dual_reg=KASN_DUAL_REG):
        super().__init__()
        gamma = gamma if gamma is not None else (KASN_GAMMA if KASN_GAMMA is not None
                                                  else KASN_GAMMA_GRID[0])
        self.input_dim             = input_dim
        self.n_samples             = n_samples
        self.gamma                 = gamma
        self.zeta_delta            = zeta_delta
        self.prune_during_training = prune_during_training
        self.kart_s                = kart_s if kart_s is not None else N_BASE_FEATURES
        self.dual_reg              = dual_reg

        self.G = max(5, int(n_samples ** gamma))
        self.L = depth if depth is not None else max(3, int(np.log(n_samples)))
        self.W = kasn_width if kasn_width is not None else \
                 (2 * N_BASE_FEATURES * (1 + N_LAGS) + 1)

        self.delta_n = float('inf') if dual_reg else \
            max(5, np.log(n_samples),
                n_samples ** zeta_delta if zeta_delta is not None else 1)

        if ADAPTIVE_GRID:
            G0 = max(5, int(KASN_GRID_PHASE_SCALES[0] * self.G))
            G1 = max(5, int(KASN_GRID_PHASE_SCALES[1] * self.G))
            _phase_candidates = [G0, G1, self.G]
            _phases = []
            for g in _phase_candidates:
                if not _phases or g > _phases[-1]:
                    _phases.append(g)
            self.G_phases = _phases
        else:
            self.G_phases = [self.G]
        G_init = self.G_phases[0]

        _phases_str = (f"  adaptive phases: {self.G_phases}  "
                       f"transitions at {[int(f*100) for f in KASN_GRID_PHASE_FRACS]}% of epochs"
                       if ADAPTIVE_GRID and len(self.G_phases) > 1
                       else "")
        print(f"KASN: L={self.L}, W={self.W}, G_n={self.G} (init G={G_init}), "
              f"gamma={gamma}, "
              f"Δ_n={'∞ (dual)' if dual_reg else f'{self.delta_n:.2f}'}, "
              f"d={input_dim}")
        if _phases_str:
            print(f"  {_phases_str}")

        self.layers = nn.ModuleList()
        self.layers.append(KASNLayer(input_dim, self.W, grid_size=G_init,
                                     use_residual=False))
        for _ in range(self.L - 2):
            self.layers.append(KASNLayer(self.W, self.W, grid_size=G_init,
                                         use_residual=True))
        self.layers.append(KASNLayer(self.W, 1, grid_size=G_init,
                                     use_residual=False))
        self.scaler_X = EmpiricalCDFTransformer()
        self.scaler_y = StandardScaler()

    def _extend_to_G(self, G_new):
        extended = False
        for layer in self.layers:
            G_old = layer.grid_size
            if G_old == G_new:
                continue
            k   = layer.basis.spline_order
            dev = layer.spline_weight.device

            M = _oslo_projection_matrix(
                G_old, G_new, k, KASN_GRID_RANGE, OSLO_N_EVAL
            ).to(dev)

            with torch.no_grad():
                old_w = layer.spline_weight.data
                new_w = old_w @ M.t()

            layer.basis     = BSplineBasis(
                layer.in_features, G_new, k, KASN_GRID_RANGE).to(dev)
            layer.num_basis = G_new + k
            layer.grid_size = G_new
            layer.spline_weight = nn.Parameter(new_w)
            extended = True

        return extended

    def _rebuild_at_G(self, G_target):
        """Resize every layer's spline basis to G_target without projecting.

        Used only immediately before loading a stored state_dict captured in an
        earlier grid phase: those weights already carry the G_target shape, so
        the allocated values here are placeholders that load_state_dict
        overwrites.  This is what makes cross-phase checkpoint restoration
        possible at all, since _extend_to_G changes spline_weight's shape and a
        phase-1 state_dict cannot otherwise be loaded into a phase-3 model.
        """
        for layer in self.layers:
            if layer.grid_size == G_target:
                continue
            k   = layer.basis.spline_order
            dev = layer.spline_weight.device
            layer.basis = BSplineBasis(layer.in_features, G_target, k,
                                       KASN_GRID_RANGE).to(dev)
            layer.num_basis     = G_target + k
            layer.spline_weight = nn.Parameter(torch.zeros(
                layer.out_features, layer.in_features, G_target + k,
                device=dev))
            layer.grid_size = G_target

    def compute_current_total_l1(self):
        return sum(torch.norm(l.spline_weight, p=2, dim=2).sum().item()
                   for l in self.layers)

    def compute_delta_penalty(self, lam=1.0):
        if self.dual_reg:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        total = sum(torch.sum(torch.abs(l.spline_weight)) for l in self.layers)
        return lam * torch.clamp(total - self.delta_n, min=0.0) ** 2

    def l1_regularization_loss(self, s=KASN_L1_REG_SCALE):
        return sum(l.l1_regularization_loss(s) for l in self.layers)

    def group_lasso_regularization_loss(self, gl):
        return sum(l.group_lasso_regularization_loss(gl) for l in self.layers)

    def compute_lambda_reg(self):
        return np.sqrt(np.log(self.L * self.W**2 + 1e-8) / self.n_samples)

    def final_delta_projection(self):
        total = sum(torch.sum(torch.abs(l.spline_weight)).item()
                    for l in self.layers)
        if self.dual_reg:
            print(f"  Dual reg: implied Δₙ = {total:.6f}")
            self.delta_n = total; return
        if total > self.delta_n:
            scale = self.delta_n / (total + 1e-12)
            with torch.no_grad():
                for l in self.layers: l.spline_weight.data *= scale
            print(f"  Projected ℓ₁={total:.4f} → {self.delta_n:.4f}")
        else:
            print(f"  ℓ₁={total:.4f} ≤ Δₙ={self.delta_n:.4f} (no projection)")

    def set_transition(self, s):
        for l in self.layers: l.set_transition(s)

    def _eff_delta(self):
        return self.compute_current_total_l1() \
            if (self.dual_reg and not np.isfinite(self.delta_n)) else self.delta_n

    def prune_edges(self, method='delta_normalized', val=None):
        if method == 'delta_normalized':
            tot = self.count_total_edges()
            thr = self._eff_delta() / tot if tot > 0 else 0.0
        elif method == 'fixed':
            thr = val or KASN_ACTIVE_EDGE_THRESHOLD
        elif method == 'relative_fraction':
            frac = val or PRUNING_RELATIVE_FRACTION
            with torch.no_grad():
                mx = max(torch.norm(l.spline_weight, p=2, dim=2).max().item()
                         for l in self.layers)
            thr = frac * mx
        else:
            raise ValueError(f"Unknown pruning method: {method}")
        pruned = total = 0
        with torch.no_grad():
            for layer in self.layers:
                en   = torch.norm(layer.spline_weight, p=2, dim=2)
                mask = en <= thr
                layer.spline_weight.data[mask] = 0.0
                pruned += mask.sum().item(); total += en.numel()
        return pruned, total

    def apply_post_training_pruning(self, threshold_method='delta_normalized',
                                    threshold_value=None):
        p, t = self.prune_edges(threshold_method, threshold_value)
        print(f"  Post-training pruning ({threshold_method}): "
              f"{p}/{t} edges zeroed ({p/t*100:.1f}%)")

    def set_prune_mask(self):
        """Freeze the current zero pattern so later training cannot revive it.

        Stored as a plain per-layer attribute rather than a buffer, so it never
        enters state_dict and cannot collide with checkpoint restoration.  The
        mask is boolean over (out_features, in_features), i.e. over edges, which
        is the granularity the group-lasso penalty and the pruning threshold
        both operate at.
        """
        n_masked = n_total = 0
        with torch.no_grad():
            for layer in self.layers:
                m = (torch.norm(layer.spline_weight, p=2, dim=2) == 0)
                layer._prune_mask = m
                n_masked += int(m.sum().item()); n_total += m.numel()
        return n_masked, n_total

    def apply_prune_mask(self):
        """Re-zero masked edges; called after every optimiser step."""
        with torch.no_grad():
            for layer in self.layers:
                m = getattr(layer, '_prune_mask', None)
                if m is not None:
                    layer.spline_weight.data[m] = 0.0

    def clear_prune_mask(self):
        for layer in self.layers:
            if hasattr(layer, '_prune_mask'):
                del layer._prune_mask

    def masked_edge_counts(self):
        """(active, total) implied by the frozen mask, or by exact zeros."""
        act = tot = 0
        with torch.no_grad():
            for layer in self.layers:
                m = getattr(layer, '_prune_mask', None)
                if m is None:
                    m = (torch.norm(layer.spline_weight, p=2, dim=2) == 0)
                act += int((~m).sum().item()); tot += m.numel()
        return act, tot

    def count_active_edges(self, thr=KASN_ACTIVE_EDGE_THRESHOLD):
        return sum(l.count_active_edges(thr) for l in self.layers)

    def count_total_edges(self):
        return sum(l.count_total_edges() for l in self.layers)

    def count_active_edges_delta_normalized(self):
        tot = self.count_total_edges()
        thr = self._eff_delta() / tot if tot > 0 else 0.0
        return self.count_active_edges(thr), thr, tot

    def count_active_edges_relative(self, rel=PRUNING_RELATIVE_FRACTION):
        with torch.no_grad():
            mx = max(torch.norm(l.spline_weight, p=2, dim=2).max().item()
                     for l in self.layers)
        thr = rel * mx
        return self.count_active_edges(thr), thr, mx

    def count_active_edges_delta_over_r(self):
        r_n = sum(l.out_features * l.in_features * l.num_basis for l in self.layers)
        thr = self._eff_delta() / r_n if r_n > 0 else 0.0
        return self.count_active_edges(thr), thr, r_n

    def get_total_potential_activations(self):
        return sum(l.out_features * l.in_features * l.num_basis for l in self.layers)

    def analyze_representation_sparsity_enhanced(self, rel=PRUNING_RELATIVE_FRACTION):
        tot                    = self.count_total_edges()
        ae_fix                 = self.count_active_edges()
        ae_rel, tr_rel, mx     = self.count_active_edges_relative(rel)
        ae_dn,  tr_dn,  _      = self.count_active_edges_delta_normalized()
        ae_dr,  tr_dr, r_n     = self.count_active_edges_delta_over_r()
        kart                   = 2 * self.kart_s + 1
        return {
            'fixed_sparsity':            1 - ae_fix / tot,
            'relative_sparsity':         1 - ae_rel / tot,
            'delta_sparsity':            1 - ae_dn  / tot,
            'delta_over_r_sparsity':     1 - ae_dr  / tot,
            'kart_theoretical_sparsity': 1 - kart   / tot,
            'active_edges_fixed':        ae_fix,
            'active_edges_relative':     ae_rel,
            'active_edges_delta':        ae_dn,
            'active_edges_delta_over_r': ae_dr,
            'threshold_fixed':           KASN_ACTIVE_EDGE_THRESHOLD,
            'threshold_relative':        tr_rel,
            'threshold_delta':           tr_dn,
            'threshold_delta_over_r':    tr_dr,
            'max_edge_norm':             mx,
            'total_potential_edges':     tot,
            'r_n':                       r_n,
            'delta_n':                   self.delta_n,
        }

    def forward(self, x):
        for layer in self.layers: x = layer(x)
        return x

    def fit(self, X_train_np, y_train_np, X_val_np, y_val_np,
            epochs=1000, lr=None, batch_size=None,
            patience=KASN_PATIENCE,
            weight_decay=KASN_WEIGHT_DECAY, l1_reg_scale=KASN_L1_REG_SCALE,
            group_lasso_reg_scale=None,
            sample_weights=None, resume_scalers=False):
        if lr is None:
            lr = KASN_LR if KASN_LR is not None else KASN_LR_GRID[0]
        if batch_size is None:
            batch_size = KASN_BATCH_SIZE if KASN_BATCH_SIZE is not None \
                         else KASN_BATCH_SIZE_GRID[0]
        if y_train_np.ndim == 1: y_train_np = y_train_np.reshape(-1, 1)
        if y_val_np.ndim   == 1: y_val_np   = y_val_np.reshape(-1, 1)

        if not resume_scalers:
            self.scaler_X.fit(X_train_np)
            self.scaler_y.fit(y_train_np)

        X_train_t = torch.tensor(self.scaler_X.transform(X_train_np),
                                 dtype=torch.float32)
        y_train_t = torch.tensor(self.scaler_y.transform(y_train_np),
                                 dtype=torch.float32)
        X_val_t   = torch.tensor(self.scaler_X.transform(X_val_np),
                                 dtype=torch.float32)
        y_val_t   = torch.tensor(self.scaler_y.transform(y_val_np),
                                 dtype=torch.float32)

        pin       = (DEVICE.type == 'cuda')
        bs_actual = _effective_batch_size(len(X_train_t), batch_size)

        if sample_weights is not None:
            w_t = torch.tensor(sample_weights, dtype=torch.float32)
            train_dataset = torch.utils.data.TensorDataset(
                X_train_t, y_train_t, w_t)
        else:
            train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
        train_loader  = torch.utils.data.DataLoader(
            train_dataset, batch_size=bs_actual,
            shuffle=_should_shuffle(), drop_last=True,
            pin_memory=pin, num_workers=4 if pin else 0,
            persistent_workers=pin, prefetch_factor=2 if pin else None,
        )

        self.to(DEVICE)
        X_val_gpu = X_val_t.to(DEVICE, non_blocking=True)
        y_val_gpu = y_val_t.to(DEVICE, non_blocking=True)

        optimizer  = torch.optim.AdamW(self.parameters(), lr=lr,
                                       weight_decay=weight_decay)
        scheduler  = torch.optim.lr_scheduler.StepLR(optimizer,
                                                      step_size=500, gamma=0.5)
        criterion  = nn.MSELoss()
        amp_enabled = USE_AMP and (DEVICE.type == 'cuda')
        scaler_amp  = torch.amp.GradScaler('cuda', enabled=amp_enabled)

        if group_lasso_reg_scale is None:
            group_lasso_reg_scale = KASN_GROUP_LASSO_REG_SCALE or SHARED_PENALTY_GRID[0]

        lambda_reg = self.compute_lambda_reg()

        best_val_loss, best_state, best_epoch = float('inf'), None, 0
        gbest = {'val': float('inf'), 'state': None, 'epoch': 0,
                 'G': self.layers[0].grid_size}
        epochs_no_improve = 0
        train_losses, val_losses = [], []
        epoch_log  = []
        _weighted  = sample_weights is not None

        if ADAPTIVE_GRID and len(self.G_phases) > 1:
            _n_trans = len(self.G_phases) - 1
            _grid_milestones = {
                int(KASN_GRID_PHASE_FRACS[i] * epochs): self.G_phases[i + 1]
                for i in range(min(_n_trans, len(KASN_GRID_PHASE_FRACS)))
                if self.G_phases[i + 1] > self.G_phases[i]
            }
        else:
            _grid_milestones = {}

        for epoch in range(epochs):
            if epoch in _grid_milestones:
                G_old    = self.layers[0].grid_size
                G_target = _grid_milestones[epoch]
                t_ext    = time.time()
                print(f"\n  [AdaptiveGrid] ep {epoch}: G {G_old} → {G_target}  "
                      f"(Oslo projection, n_eval={OSLO_N_EVAL})...")
                self._extend_to_G(G_target)
                print(f"  [AdaptiveGrid] Extension complete in "
                      f"{time.time()-t_ext:.1f}s  "
                      f"new basis_fns/edge={G_target + self.layers[0].basis.spline_order}")
                _phase_idx = sum(1 for e in _grid_milestones if e <= epoch)
                lr_phase   = lr * (0.5 ** _phase_idx)
                print(f"  [AdaptiveGrid] lr → {lr_phase:.2e}  "
                      f"(phase {_phase_idx + 1}/{len(self.G_phases)}, "
                      f"0.5^{_phase_idx} × {lr:.2e})")
                optimizer  = torch.optim.AdamW(self.parameters(), lr=lr_phase,
                                               weight_decay=weight_decay)
                scheduler  = torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=500, gamma=0.5)
                scaler_amp = torch.amp.GradScaler('cuda', enabled=amp_enabled)
                epochs_no_improve = 0
                best_val_loss     = float('inf')
                best_state        = None

            self.train(); self.set_transition(1.0)
            epoch_mse = 0.0

            for batch in train_loader:
                if _weighted:
                    Xb, yb, wb = [t.to(DEVICE, non_blocking=True) for t in batch]
                    wb = wb.unsqueeze(1)
                else:
                    Xb, yb = [t.to(DEVICE, non_blocking=True) for t in batch]
                    wb = None
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                    pred     = self(Xb)
                    if wb is not None:
                        mse_loss = (F.mse_loss(pred, yb, reduction='none') * wb
                                    ).mean()
                    else:
                        mse_loss = criterion(pred, yb)
                    gl_loss  = self.group_lasso_regularization_loss(
                        group_lasso_reg_scale)
                    l1_loss  = self.l1_regularization_loss(l1_reg_scale)
                    total    = mse_loss + lambda_reg * (gl_loss + l1_loss) + \
                               self.compute_delta_penalty()
                scaler_amp.scale(total).backward()
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), 500.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
                self.apply_prune_mask()
                epoch_mse += mse_loss.item() * Xb.size(0)

            scheduler.step()
            avg_mse = epoch_mse / len(X_train_t)
            train_losses.append(avg_mse)

            self.eval()
            with torch.no_grad():
                parts = []
                for i in range(0, X_val_gpu.shape[0], INFERENCE_CHUNK_SIZE):
                    chunk = X_val_gpu[i:i+INFERENCE_CHUNK_SIZE]
                    with torch.amp.autocast(device_type=DEVICE.type,
                                            enabled=amp_enabled):
                        parts.append(self(chunk))
                val_loss = criterion(torch.cat(parts), y_val_gpu).item()
            val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss; best_epoch = epoch
                best_state    = copy.deepcopy(self.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if val_loss < gbest['val']:
                gbest = {'val': val_loss, 'epoch': epoch,
                         'G': self.layers[0].grid_size,
                         'state': copy.deepcopy(self.state_dict())}

            if epoch % 10 == 0 or epoch == epochs - 1:
                ae, _, te = self.count_active_edges_delta_normalized()
                ds = 1 - ae / te if te > 0 else 0.0
                if self.prune_during_training:
                    self.prune_edges('delta_normalized')
                print(f'Epoch {epoch:4d}/{epochs}: '
                      f'Train={avg_mse:.6f}, Val={val_loss:.6f}, '
                      f'BestVal={best_val_loss:.6f} (ep {best_epoch}), '
                      f'ActiveEdges={ae}/{te}, Δ-Sparsity={ds:.4f}, '
                      f'LR={scheduler.get_last_lr()[0]:.6f}'
                      + _eval_monitor_str(self))
                epoch_log.append({
                    'epoch':            epoch,
                    'train_loss':       avg_mse,
                    'train_is_weighted': _weighted,
                    'val_mse':          val_loss,
                    'best_val_mse':     best_val_loss,
                    'best_epoch':       best_epoch,
                    'active_edges':     ae,
                    'total_edges':      te,
                    'delta_sparsity':   round(ds, 6),
                    'lr':               scheduler.get_last_lr()[0],
                    'epochs_no_improve': epochs_no_improve,
                    'early_stopped':    False,
                    'grid_size':        self.layers[0].grid_size,
                })

            _final_phase_reached = (not _grid_milestones or
                                     epoch >= max(_grid_milestones.keys()))

            if (patience is not None
                    and epochs_no_improve >= patience
                    and _final_phase_reached):
                print(f'  Early stopping ep {epoch}')
                break

        if GLOBAL_BEST_RESTORE and gbest['state'] is not None:
            cur_G = self.layers[0].grid_size
            if gbest['G'] != cur_G:
                print(f"  Global best came from grid phase G={gbest['G']} "
                      f"(final phase G={cur_G}); resizing to restore it.")
                self._rebuild_at_G(gbest['G'])
                self.G = gbest['G']
            self.load_state_dict(gbest['state'])
            self.to(DEVICE)
            if best_state is not None and best_val_loss > gbest['val']:
                print(f"  Note: final-phase best was {best_val_loss:.6f} "
                      f"(ep {best_epoch}); global best is "
                      f"{gbest['val']:.6f} (ep {gbest['epoch']}), an "
                      f"improvement of "
                      f"{100*(1 - gbest['val']/max(best_val_loss,1e-30)):.1f}%")
            print(f"  Restored GLOBAL best model from epoch {gbest['epoch']} "
                  f"(val loss: {gbest['val']:.6f} PRE-PRUNING, G={gbest['G']})")
            best_val_loss, best_epoch = gbest['val'], gbest['epoch']
        elif best_state is not None:
            self.load_state_dict(best_state)
            print(f'  Restored best model from epoch {best_epoch} '
                  f'(val loss: {best_val_loss:.6f} PRE-PRUNING)')

        return train_losses, val_losses, best_val_loss, epoch_log

    def predict(self, X_np):
        self.eval(); self.set_transition(1.0); self.to(DEVICE)
        amp_enabled = USE_AMP and (DEVICE.type == 'cuda')
        X_t = torch.tensor(self.scaler_X.transform(X_np), dtype=torch.float32)
        parts = []
        with torch.inference_mode():
            for i in range(0, X_t.shape[0], INFERENCE_CHUNK_SIZE):
                chunk = X_t[i:i+INFERENCE_CHUNK_SIZE].to(DEVICE, non_blocking=True)
                with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                    parts.append(self(chunk).cpu())
        return self.scaler_y.inverse_transform(
            torch.cat(parts).numpy()).flatten()

class SLFN(nn.Module):
    def __init__(self, input_dim, sample_size,
                 m=M_SMOOTH, c_n=C_N_SLFN, C_SLFN=C_SLFN,
                 bn_mode=BN_MODE, alpha=ALPHA_SLFN, C_OUT=C_OUT_SLFN):
        super().__init__()
        self.m = m; self.c_weight = c_n/2; self.c_bias = c_n/2
        d_star   = input_dim + 1
        exponent = 1.0 / (2.0 * (1.0 + alpha / d_star))
        r_n      = int((sample_size / np.log(sample_size)) ** exponent * C_SLFN)
        self.hidden_dim = max(r_n, 1)
        self.B_n        = float(np.log(self.hidden_dim)) * C_OUT \
                          if bn_mode == "log" else C_OUT
        print(f"SLFN: hidden_dim={self.hidden_dim}, B_n={self.B_n:.4f}")
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, 1, bias=False)
        self.activation = nn.Sigmoid()

    def get_constrained_params(self):
        wl = self.fc1.weight.abs().sum(dim=1) + 1e-8
        ba = self.fc1.bias.abs() + 1e-8
        sc = torch.min(torch.clamp(self.c_weight/wl, max=1.0),
                       torch.clamp(self.c_bias/ba,   max=1.0))
        w1 = self.fc1.weight * sc.unsqueeze(1); b1 = self.fc1.bias * sc
        ol = self.fc2.weight.abs().sum() + 1e-8
        w2 = self.fc2.weight * torch.clamp(self.B_n/ol, max=1.0)
        return w1, b1, w2

    def forward(self, x):
        w1, b1, w2 = self.get_constrained_params()
        an = torch.norm(w1, p=2, dim=1).clamp(min=1.0)
        h  = self.activation(F.linear(x, w1, b1)) * torch.pow(an, -self.m)
        return F.linear(h, w2)

class FarrellDNN(nn.Module):
    def __init__(self, input_dim, hidden_layer_sizes=None,
                 alpha_reg=DNN_ALPHA_REG, r_par=DNN_R_PAR):
        super().__init__()
        if hidden_layer_sizes is None:
            hidden_layer_sizes = DNN_HIDDEN_LAYER_SIZES
        self.alpha_reg = alpha_reg; self.r_par = r_par
        sizes  = [input_dim] + hidden_layer_sizes + [1]
        layers = []
        for i in range(len(sizes) - 1):
            lin = nn.Linear(sizes[i], sizes[i+1])
            nn.init.xavier_uniform_(lin.weight); nn.init.zeros_(lin.bias)
            layers.append(lin)
            if i < len(sizes) - 2: layers.append(nn.ReLU())
        self.network  = nn.Sequential(*layers)
        self._linears = [m for m in self.network.modules()
                         if isinstance(m, nn.Linear)]

    def forward(self, x): return self.network(x)

    def l1l2_penalty(self):
        if self.alpha_reg == 0.0:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        l1c = self.alpha_reg * self.r_par
        l2c = self.alpha_reg * (1.0 - self.r_par)
        p   = torch.tensor(0.0, device=next(self.parameters()).device)
        for lin in self._linears:
            p = p + l1c*lin.weight.abs().sum() + l2c*(lin.weight**2).sum()
        return p

    def total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def _amp_epoch(model, X_tr, y_tr, optimizer, criterion, batch_size,
               amp_enabled, extra_loss_fn=None, scaler_amp=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    eff_bs = _effective_batch_size(len(X_tr), batch_size)
    idx = (torch.arange(len(X_tr), device=DEVICE) if eff_bs is None
           else torch.randperm(len(X_tr), device=DEVICE)[:eff_bs])
    Xb, yb = X_tr[idx], y_tr[idx]
    with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
        pred  = model(Xb)
        mse   = criterion(pred, yb)
        total = mse + (extra_loss_fn() if extra_loss_fn else 0.0)
    if scaler_amp is not None:
        scaler_amp.scale(total).backward()
        scaler_amp.step(optimizer); scaler_amp.update()
    else:
        total.backward(); optimizer.step()
    return mse.item()

def _neural_hp_search(ModelClass, model_kwargs,
                      X_tr_t, y_tr_t, X_va_t, y_va_t,
                      base_lr, base_batch_size,
                      tuning_epochs, amp_enabled, label):
    criterion = nn.MSELoss()
    lr_grid   = SHARED_LR_GRID         if base_lr         is None else [base_lr]
    if FULL_BATCH:
        bs_grid = [None]
    else:
        bs_grid = SHARED_BATCH_SIZE_GRID if base_batch_size is None \
                  else [base_batch_size]
    cur_lr = lr_grid[0]; cur_bs = bs_grid[0]; cur_wd = SHARED_PENALTY_GRID[0]

    def _eval(lr_v, bs_v, wd_v):
        cand = ModelClass(**model_kwargs)
        cand.to(DEVICE)
        opt = torch.optim.Adam(cand.parameters(), lr=lr_v, weight_decay=wd_v)
        sc  = torch.amp.GradScaler('cuda', enabled=amp_enabled)
        for _ in range(tuning_epochs):
            extra = cand.l1l2_penalty if hasattr(cand, 'l1l2_penalty') else None
            _amp_epoch(cand, X_tr_t, y_tr_t, opt, criterion,
                       bs_v, amp_enabled, extra_loss_fn=extra, scaler_amp=sc)
        cand.eval()
        with torch.inference_mode():
            with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                vl = criterion(cand(X_va_t), y_va_t).item()
        del cand, opt, sc
        gc.collect()
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()
        return vl

    if len(lr_grid) > 1:
        print(f"  [{label}] lr search: {lr_grid} ({tuning_epochs} ep each)")
        best_vl = float('inf')
        for lr_v in lr_grid:
            vl = _eval(lr_v, cur_bs, cur_wd)
            mk = " ← best" if vl < best_vl else ""
            print(f"    lr={lr_v:.0e}  val={vl:.6f}{mk}")
            if vl < best_vl: best_vl = vl; cur_lr = lr_v
        print(f"  → {label} lr: {cur_lr:.0e}")

    if len(bs_grid) > 1:
        print(f"  [{label}] batch_size search: {bs_grid} ({tuning_epochs} ep each)")
        best_vl = float('inf')
        for bs_v in bs_grid:
            vl = _eval(cur_lr, bs_v, cur_wd)
            mk = " ← best" if vl < best_vl else ""
            print(f"    bs={bs_v}  val={vl:.6f}{mk}")
            if vl < best_vl: best_vl = vl; cur_bs = bs_v
        print(f"  → {label} batch_size: {cur_bs}")

    print(f"  [{label}] weight-decay search: {SHARED_PENALTY_GRID} "
          f"({tuning_epochs} ep each)")
    best_vl = float('inf')
    for wd_v in SHARED_PENALTY_GRID:
        vl = _eval(cur_lr, cur_bs, wd_v)
        mk = " ← best" if vl < best_vl else ""
        print(f"    wd={wd_v:.0e}  val={vl:.6f}{mk}")
        if vl < best_vl: best_vl = vl; cur_wd = wd_v
    print(f"  → {label} weight_decay: {cur_wd:.0e}")
    return cur_wd, cur_lr, cur_bs

def _scaled_val_loss(model, X_val, y_val):
    """Validation MSE in the standardised units that KASN.fit reports.

    fit() evaluates the criterion on scaler_y-transformed targets, so a raw MSE
    from predict() is not comparable to the best-val figure it prints.  Round-
    tripping predictions back through scaler_y puts both on one scale, which is
    what lets pre- and post-pruning losses be compared directly.
    """
    yv = np.asarray(y_val, dtype=np.float64).reshape(-1, 1)
    yv_s = model.scaler_y.transform(yv).ravel()
    pr_s = model.scaler_y.transform(
        np.asarray(model.predict(X_val), dtype=np.float64).reshape(-1, 1)).ravel()
    return float(mean_squared_error(yv_s, pr_s))


def prune_and_finetune(model, X_train, y_train, X_val, y_val,
                       lr, batch_size, group_lasso_reg_scale,
                       sample_weights=None, label='', verbose=True):
    """Prune, freeze the zero pattern, and re-optimise within that support.

    Hard-thresholding a fitted network at the mean edge norm removes edges that
    still carry signal, which is why the post-pruning loss can be many times the
    pre-pruning one.  Freezing the surviving support and continuing to train
    recovers most of that: the estimator becomes the minimiser over one fixed
    support rather than a denser fit with edges knocked out of it.

    Returns (val_pre, val_post, val_ft) in the standardised units fit() uses;
    val_ft equals val_post when fine-tuning is disabled.
    """
    val_pre = _scaled_val_loss(model, X_val, y_val)
    if not POST_TRAINING_PRUNING:
        return val_pre, val_pre, val_pre

    model.apply_post_training_pruning(PRUNING_THRESHOLD_METHOD)
    val_post = _scaled_val_loss(model, X_val, y_val)
    val_ft = val_post

    if POST_PRUNE_FINETUNE_EPOCHS > 0:
        n_masked, n_total = model.set_prune_mask()
        if verbose:
            print(f"  {label}Fine-tuning {POST_PRUNE_FINETUNE_EPOCHS} epochs "
                  f"with {n_masked}/{n_total} edges frozen at zero "
                  f"({100*n_masked/n_total:.1f}%)")
        model.fit(X_train, y_train, X_val, y_val,
                  epochs=POST_PRUNE_FINETUNE_EPOCHS,
                  lr=lr * POST_PRUNE_FINETUNE_LR_SCALE,
                  batch_size=batch_size,
                  patience=POST_PRUNE_FINETUNE_PATIENCE,
                  weight_decay=KASN_WEIGHT_DECAY,
                  l1_reg_scale=KASN_L1_REG_SCALE,
                  group_lasso_reg_scale=group_lasso_reg_scale,
                  sample_weights=sample_weights,
                  resume_scalers=True)
        model.apply_prune_mask()
        val_ft = _scaled_val_loss(model, X_val, y_val)

        act, tot = model.masked_edge_counts()
        assert tot - act == n_masked, (
            f"prune mask not respected: {tot - act} zeroed vs {n_masked} masked")
        if verbose:
            print(f"  {label}val {val_pre:.6f} pre-prune -> {val_post:.6f} "
                  f"pruned -> {val_ft:.6f} fine-tuned   "
                  f"(recovered {100*(val_post - val_ft)/max(val_post - val_pre, 1e-30):.0f}% "
                  f"of the pruning loss)   active {act}/{tot} "
                  f"({100*act/tot:.1f}%)")
    return val_pre, val_post, val_ft


def select_kasn_hyperparams(X_train, y_train, X_val, y_val, n_samples,
                              sample_weights=None):
    t0     = time.time()
    hp_log = []

    gamma_grid = KASN_GAMMA_GRID      if KASN_GAMMA      is None else [KASN_GAMMA]
    lr_grid    = KASN_LR_GRID         if KASN_LR         is None else [KASN_LR]
    if FULL_BATCH:
        bs_grid = [None]
    else:
        bs_grid = KASN_BATCH_SIZE_GRID if KASN_BATCH_SIZE is None \
                  else [KASN_BATCH_SIZE]
    if KASN_GROUP_LASSO_REG_SCALE is not None:
        gl_grid = [KASN_GROUP_LASSO_REG_SCALE]
    elif KASN_DUAL_REG:
        gl_grid = SHARED_PENALTY_GRID
    else:
        gl_grid = KASN_GROUP_LASSO_REG_SCALE_GRID
    log_n  = int(np.floor(np.log(n_samples)))
    cw_grid = C_W_GRID if KASN_WIDTH is None else [None]

    cur_gamma = gamma_grid[0]; cur_lr = lr_grid[0]; cur_bs = bs_grid[0]
    cur_gl    = gl_grid[0]
    cur_w     = KASN_WIDTH if KASN_WIDTH is not None else max(1, C_W_GRID[0]*log_n)

    n_cands = (len(gamma_grid) + len(lr_grid) + len(bs_grid)
               + len(gl_grid)*len(cw_grid))
    print(f"\n{'='*70}")
    print(f"KASN HYPERPARAMETER SELECTION  "
          f"({n_cands} total candidates, {KASN_TUNING_EPOCHS} tuning epochs each)")
    print(f"  Greedy search order: gamma → lr → batch_size → (gl, width)")
    if PRUNE_AWARE_SELECTION and POST_TRAINING_PRUNING:
        _score_lbl = ("PRUNED + FINE-TUNED" if POST_PRUNE_FINETUNE_EPOCHS > 0
                      else "PRUNED")
    else:
        _score_lbl = "unpruned"
    print(f"  Scoring: validation loss of the {_score_lbl} estimator "
          f"(the object that gets reported)")
    print(f"{'='*70}")

    def _run(gamma, lr, bs, gl, width, phase='hp'):
        cand = KASN(input_dim=X_train.shape[1], n_samples=n_samples,
                    gamma=gamma, zeta_delta=KASN_ZETA_DELTA,
                    kasn_width=width, depth=KASN_DEPTH,
                    prune_during_training=False, kart_s=N_BASE_FEATURES,
                    dual_reg=KASN_DUAL_REG)
        _, _, vl_unpruned, _ = cand.fit(X_train, y_train, X_val, y_val,
                               epochs=KASN_TUNING_EPOCHS, lr=lr,
                               batch_size=bs, patience=None,
                               weight_decay=KASN_WEIGHT_DECAY,
                               l1_reg_scale=KASN_L1_REG_SCALE,
                               group_lasso_reg_scale=gl,
                               sample_weights=sample_weights)

        vl, spars, vl_pruned = vl_unpruned, np.nan, np.nan
        if PRUNE_AWARE_SELECTION and POST_TRAINING_PRUNING:
            _, vl_pruned, vl = prune_and_finetune(
                cand, X_train, y_train, X_val, y_val,
                lr=lr, batch_size=bs,
                group_lasso_reg_scale=gl, sample_weights=sample_weights,
                label='      [prune-aware] ')
            _ae, _te = cand.masked_edge_counts()
            spars = 1.0 - _ae / _te if _te else np.nan
            print(f"      [prune-aware] scored on the fine-tuned estimator: "
                  f"{vl:.6f}  ({vl / max(vl_unpruned, 1e-30):.2f}x unpruned)")

        del cand
        gc.collect()
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()
        hp_log.append({'phase': phase, 'gamma': gamma, 'lr': lr, 'bs': bs,
                       'gl': gl, 'width': width,
                       'G_n': max(5, int(n_samples ** gamma)),
                       'val_loss': vl, 'val_loss_unpruned': vl_unpruned,
                       'val_loss_pruned': vl_pruned,
                       'post_prune_sparsity': spars,
                       'finetune_epochs': POST_PRUNE_FINETUNE_EPOCHS,
                       'prune_aware': bool(PRUNE_AWARE_SELECTION
                                           and POST_TRAINING_PRUNING),
                       'is_selected': False})
        return vl

    if len(gamma_grid) > 1:
        print(f"\n  Phase 1/4 — gamma  (G_n = n^gamma, n={n_samples})")
        best_vl = float('inf')
        for g in gamma_grid:
            Gn = max(5, int(n_samples ** g))
            vl = _run(g, cur_lr, cur_bs, cur_gl, cur_w, phase='1_gamma')
            mk = " ← best" if vl < best_vl else ""
            print(f"    gamma={g}  G_n={Gn}  val={vl:.6f}{mk}")
            if vl < best_vl: best_vl = vl; cur_gamma = g
        print(f"  → Selected gamma: {cur_gamma}")
    else:
        print(f"\n  gamma fixed: {cur_gamma}")

    if len(lr_grid) > 1:
        print(f"\n  Phase 2/4 — learning rate")
        best_vl = float('inf')
        for lr in lr_grid:
            vl = _run(cur_gamma, lr, cur_bs, cur_gl, cur_w, phase='2_lr')
            mk = " ← best" if vl < best_vl else ""
            print(f"    lr={lr:.0e}  val={vl:.6f}{mk}")
            if vl < best_vl: best_vl = vl; cur_lr = lr
        print(f"  → Selected lr: {cur_lr:.0e}")
    else:
        print(f"\n  lr fixed: {cur_lr:.0e}")

    if len(bs_grid) > 1:
        print(f"\n  Phase 3/4 — batch size")
        best_vl = float('inf')
        for bs in bs_grid:
            vl = _run(cur_gamma, cur_lr, bs, cur_gl, cur_w, phase='3_bs')
            mk = " ← best" if vl < best_vl else ""
            print(f"    batch_size={bs}  val={vl:.6f}{mk}")
            if vl < best_vl: best_vl = vl; cur_bs = bs
        print(f"  → Selected batch_size: {cur_bs}")
    else:
        print(f"\n  batch_size fixed: {cur_bs}")

    print(f"\n  Phase 4/4 — group-lasso penalty × width (joint search)")
    best_vl = float('inf')
    for gl in gl_grid:
        for cw in cw_grid:
            w   = cur_w if cw is None else max(1, cw * log_n)
            vl  = _run(cur_gamma, cur_lr, cur_bs, gl, w, phase='4_gl_width')
            lbl = f"gl={gl:.0e}, W={w}" + (f" (C_W={cw})" if cw else "")
            mk  = " ← best" if vl < best_vl else ""
            print(f"    {lbl}{mk}   val={vl:.6f}")
            if vl < best_vl: best_vl = vl; cur_gl = gl; cur_w = w

    for entry in hp_log:
        entry['is_selected'] = (
            entry['gamma'] == cur_gamma and abs(entry['lr'] - cur_lr) < 1e-12 and
            entry['bs'] == cur_bs and abs(entry['gl'] - cur_gl) < 1e-12 and
            entry['width'] == cur_w)

    sel_time = time.time() - t0
    print(f"\n  Selected: gamma={cur_gamma}, lr={cur_lr:.0e}, "
          f"bs={cur_bs}, gl={cur_gl:.0e}, W={cur_w}")
    print(f"  Selection time: {sel_time:.1f}s")
    print(f"{'='*70}\n")
    return cur_gl, cur_w, cur_gamma, cur_lr, cur_bs, sel_time, hp_log

def _build_kasn_training_log(hp_log, epoch_log, gamma, lr, bs, gl, width,
                              model, n_train):
    rows = []

    for entry in (hp_log or []):
        row = {'log_type': 'hp_selection'}
        row.update(entry)
        rows.append(row)

    for entry in (epoch_log or []):
        row = {'log_type': 'training_epoch'}
        row.update(entry)
        row['lr_epoch'] = row.pop('lr', np.nan)
        row['selected_gamma'] = gamma
        row['selected_lr']    = lr
        row['selected_bs']    = bs
        row['selected_gl']    = gl
        row['selected_width'] = width
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df_log = pd.DataFrame(rows)
    df_log['n_train']            = n_train
    df_log['training_objective'] = TRAINING_OBJECTIVE
    df_log['kasn_depth']         = KASN_DEPTH
    df_log['kasn_spline_order']  = KASN_SPLINE_ORDER
    df_log['dual_reg']           = KASN_DUAL_REG
    df_log['implied_delta_n']    = model.delta_n if hasattr(model, 'delta_n') \
                                    else np.nan
    df_log['zeta_delta']         = KASN_ZETA_DELTA
    df_log['timestamp']          = time.strftime('%Y-%m-%d %H:%M:%S')
    return df_log

def train_kasn_model(X_train, y_train, X_val, y_val, X_test, y_test,
                     group_lasso_reg_scale=None, kasn_width=KASN_WIDTH,
                     kasn_gamma=None, kasn_lr=None, kasn_batch_size=None,
                     selection_time=0.0,
                     sample_weights=None,
                     hp_log=None):
    kasn_gamma      = kasn_gamma      or KASN_GAMMA      or KASN_GAMMA_GRID[0]
    kasn_lr         = kasn_lr         or KASN_LR         or KASN_LR_GRID[0]
    kasn_batch_size = kasn_batch_size or KASN_BATCH_SIZE  or KASN_BATCH_SIZE_GRID[0]
    _logged_bs = 'full' if FULL_BATCH else kasn_batch_size

    print(f"\n{'='*80}\nTRAINING KASN MODEL\n{'='*80}")
    if sample_weights is not None:
        print(f"  Sample weights: {TRAINING_OBJECTIVE}  "
              f"(mean={sample_weights.mean():.4f}  "
              f"p1={np.percentile(sample_weights,1):.3f}  "
              f"p99={np.percentile(sample_weights,99):.3f})")
    fit_start = time.time()

    model = KASN(input_dim=X_train.shape[1], n_samples=len(y_train),
                 gamma=kasn_gamma, zeta_delta=KASN_ZETA_DELTA,
                 kasn_width=kasn_width, depth=KASN_DEPTH,
                 prune_during_training=PRUNE_DURING_TRAINING,
                 kart_s=N_BASE_FEATURES, dual_reg=KASN_DUAL_REG)
    train_losses, val_losses, _best_val_fit, epoch_log = model.fit(
        X_train, y_train, X_val, y_val,
        epochs=KASN_N_EPOCHS, lr=kasn_lr, batch_size=kasn_batch_size,
        patience=KASN_PATIENCE, weight_decay=KASN_WEIGHT_DECAY,
        l1_reg_scale=KASN_L1_REG_SCALE,
        group_lasso_reg_scale=group_lasso_reg_scale,
        sample_weights=sample_weights)

    val_pre, val_post, val_ft = prune_and_finetune(
        model, X_train, y_train, X_val, y_val,
        lr=kasn_lr, batch_size=kasn_batch_size,
        group_lasso_reg_scale=group_lasso_reg_scale,
        sample_weights=sample_weights, label='')
    if POST_TRAINING_PRUNING:
        _ratio = val_ft / max(val_pre, 1e-30)
        print(f"  Validation loss (standardised): {val_pre:.6f} pre-prune "
              f"-> {val_post:.6f} pruned -> {val_ft:.6f} final  "
              f"({_ratio:.2f}x pre-prune)")
        if _ratio > 2.0:
            print(f"  ** WARNING: the reported estimator is {_ratio:.1f}x worse "
                  f"on validation than the unpruned fit. All metrics below "
                  f"describe the pruned (and fine-tuned) model. Consider a "
                  f"larger gl, more POST_PRUNE_FINETUNE_EPOCHS, or a smaller "
                  f"gamma so edge norms are less concentrated.")
    model.final_delta_projection()

    y_train_pred = model.predict(X_train)
    y_val_pred   = model.predict(X_val)
    y_test_pred  = model.predict(X_test)

    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2  = r2_score(y_train, y_train_pred)
    val_mse   = mean_squared_error(y_val,   y_val_pred)
    val_r2    = r2_score(y_val,   y_val_pred)
    test_mse  = mean_squared_error(y_test,  y_test_pred)
    test_r2   = r2_score(y_test,  y_test_pred)

    sa           = model.analyze_representation_sparsity_enhanced()
    active_edges = model.count_active_edges()
    total_edges  = model.count_total_edges()
    fit_time     = time.time() - fit_start

    print(f"\nKASN Results (training space: {TRAINING_OBJECTIVE}):")
    print(f"  Train MSE={train_mse:.8f}  R²={train_r2:.6f}")
    print(f"  Val   MSE={val_mse:.8f}  R²={val_r2:.6f}")
    print(f"  Test  MSE={test_mse:.8f}  R²={test_r2:.6f}")
    print(f"  Active Edges: {active_edges}/{total_edges} "
          f"({active_edges/total_edges*100:.1f}%)")
    print(f"  gamma={kasn_gamma}  lr={kasn_lr:.0e}  "
          f"bs={_logged_bs}  gl={group_lasso_reg_scale:.0e}  W={kasn_width}")
    _ma, _mt = model.masked_edge_counts()
    print(f"  Val loss (std): {val_pre:.6f} pre-prune -> {val_post:.6f} pruned "
          f"-> {val_ft:.6f} fine-tuned   [fit() reported {_best_val_fit:.6f}]")
    print(f"  Frozen support: {_ma}/{_mt} edges active ({100*_ma/_mt:.1f}%)  "
          f"finetune_epochs={POST_PRUNE_FINETUNE_EPOCHS}")
    print(f"  Fit:{fit_time:.1f}s  Sel:{selection_time:.1f}s  "
          f"Total:{fit_time+selection_time:.1f}s")
    if KASN_DUAL_REG:
        print(f"  Implied Δₙ={model.delta_n:.4f}  "
              f"[cf. n^{KASN_ZETA_DELTA}={len(y_train)**KASN_ZETA_DELTA:.1f}]")

    training_log = _build_kasn_training_log(
        hp_log, epoch_log,
        kasn_gamma, kasn_lr, kasn_batch_size,
        group_lasso_reg_scale, kasn_width,
        model, len(y_train))

    return {
        'model': model,
        'y_train_pred': y_train_pred, 'y_val_pred': y_val_pred,
        'y_test_pred':  y_test_pred,
        'train_mse': train_mse, 'train_r2': train_r2,
        'val_mse':   val_mse,   'val_r2':   val_r2,
        'test_mse':  test_mse,  'test_r2':  test_r2,
        'active_edges': active_edges, 'total_edges': total_edges,
        'sparsity_analysis': sa,
        'selected_group_lasso_reg_scale': group_lasso_reg_scale,
        'selected_kasn_width':  kasn_width,
        'selected_kasn_gamma':  kasn_gamma,
        'selected_kasn_lr':     kasn_lr,
        'selected_kasn_bs':     kasn_batch_size,
        'fit_time': fit_time, 'selection_time': selection_time,
        'runtime': fit_time + selection_time,
        'train_losses': train_losses, 'val_losses': val_losses,
        'val_loss_pre_prune': val_pre, 'val_loss_post_prune': val_post,
        'val_loss_finetuned': val_ft,
        'masked_active_edges': model.masked_edge_counts()[0],
        'training_log': training_log,
    }

def _train_neural_generic(model_obj, label,
                           X_train, y_train, X_val, y_val, X_test, y_test,
                           epochs, patience, best_lr, best_bs, best_wd,
                           sel_time, amp_enabled, scaler_X, scaler_y,
                           extra_loss_fn=None):
    X_train_s = scaler_X.fit_transform(X_train).astype(np.float32)
    X_val_s   = scaler_X.transform(X_val).astype(np.float32)
    X_test_s  = scaler_X.transform(X_test).astype(np.float32)
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten().astype(np.float32)
    y_val_s   = scaler_y.transform(y_val.reshape(-1, 1)).flatten().astype(np.float32)

    X_tr_t = torch.tensor(X_train_s, device=DEVICE)
    y_tr_t = torch.tensor(y_train_s, device=DEVICE).reshape(-1, 1)
    X_va_t = torch.tensor(X_val_s,   device=DEVICE)
    y_va_t = torch.tensor(y_val_s,   device=DEVICE).reshape(-1, 1)
    X_te_t = torch.tensor(X_test_s,  device=DEVICE)

    model_obj.to(DEVICE)
    optimizer  = torch.optim.Adam(model_obj.parameters(), lr=best_lr,
                                   weight_decay=best_wd)
    scaler_amp = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    criterion  = nn.MSELoss()

    best_val_loss, best_state, best_epoch = float('inf'), None, 0
    patience_counter = 0
    train_losses, val_losses = [], []
    fit_start = time.time()

    for epoch in range(epochs):
        _amp_epoch(model_obj, X_tr_t, y_tr_t, optimizer, criterion,
                   best_bs, amp_enabled,
                   extra_loss_fn=(lambda: extra_loss_fn()) if extra_loss_fn else None,
                   scaler_amp=scaler_amp)
        model_obj.eval()
        with torch.inference_mode():
            with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
                train_losses.append(criterion(model_obj(X_tr_t), y_tr_t).item())
                val_loss = criterion(model_obj(X_va_t), y_va_t).item()
        val_losses.append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss; best_epoch = epoch
            best_state    = copy.deepcopy(model_obj.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if patience and patience_counter >= patience:
            print(f'  {label} early stopping ep {epoch} '
                  f'(best {best_epoch}, val {best_val_loss:.6f})')
            break

    if best_state: model_obj.load_state_dict(best_state)
    print(f'  {label} restored best model from epoch {best_epoch}')

    model_obj.eval()
    with torch.inference_mode():
        with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
            y_train_pred = scaler_y.inverse_transform(
                model_obj(X_tr_t).cpu().numpy()).flatten()
            y_val_pred   = scaler_y.inverse_transform(
                model_obj(X_va_t).cpu().numpy()).flatten()
            y_test_pred  = scaler_y.inverse_transform(
                model_obj(X_te_t).cpu().numpy()).flatten()

    fit_time  = time.time() - fit_start
    return (y_train_pred, y_val_pred, y_test_pred,
            train_losses, val_losses, fit_time)

def train_slfn_model(X_train, y_train, X_val, y_val, X_test, y_test):
    print(f"\n{'='*80}")
    print("TRAINING SLFN MODEL  (Chen & White 1999 + val-set lr/bs/wd search)")
    print(f"{'='*80}")

    amp_enabled = USE_AMP and (DEVICE.type == 'cuda')
    scaler_X = EmpiricalCDFTransformer(); scaler_y = StandardScaler()

    X_train_s = scaler_X.fit_transform(X_train).astype(np.float32)
    X_val_s   = scaler_X.transform(X_val).astype(np.float32)
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten().astype(np.float32)
    y_val_s   = scaler_y.transform(y_val.reshape(-1, 1)).flatten().astype(np.float32)

    X_tr_t = torch.tensor(X_train_s, device=DEVICE)
    y_tr_t = torch.tensor(y_train_s, device=DEVICE).reshape(-1, 1)
    X_va_t = torch.tensor(X_val_s,   device=DEVICE)
    y_va_t = torch.tensor(y_val_s,   device=DEVICE).reshape(-1, 1)

    sel_start = time.time()
    if any(v is None for v in [SLFN_WEIGHT_DECAY, SLFN_LR, SLFN_BATCH_SIZE]):
        best_wd, best_lr, best_bs = _neural_hp_search(
            SLFN, {'input_dim': X_train.shape[1], 'sample_size': len(y_train)},
            X_tr_t, y_tr_t, X_va_t, y_va_t,
            base_lr=SLFN_LR, base_batch_size=SLFN_BATCH_SIZE,
            tuning_epochs=SLFN_TUNING_EPOCHS, amp_enabled=amp_enabled, label="SLFN")
    else:
        best_wd, best_lr, best_bs = SLFN_WEIGHT_DECAY, SLFN_LR, SLFN_BATCH_SIZE
        print(f"  Fixed SLFN: lr={best_lr:.0e}  bs={best_bs}  wd={best_wd:.0e}")
    sel_time = time.time() - sel_start

    model = SLFN(input_dim=X_train.shape[1], sample_size=len(y_train))
    (y_train_pred, y_val_pred, y_test_pred,
     train_losses, val_losses, fit_time) = _train_neural_generic(
        model, 'SLFN', X_train, y_train, X_val, y_val, X_test, y_test,
        SLFN_EPOCHS, SLFN_PATIENCE, best_lr, best_bs, best_wd,
        sel_time, amp_enabled, scaler_X, scaler_y)

    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2  = r2_score(y_train, y_train_pred)
    val_mse   = mean_squared_error(y_val,   y_val_pred)
    val_r2    = r2_score(y_val,   y_val_pred)
    test_mse  = mean_squared_error(y_test,  y_test_pred)
    test_r2   = r2_score(y_test,  y_test_pred)
    print(f"\nSLFN: Train R²={train_r2:.4f} | Test R²={test_r2:.4f} | "
          f"lr={best_lr:.0e}  bs={best_bs}  wd={best_wd:.0e}  "
          f"Fit:{fit_time:.1f}s  Sel:{sel_time:.1f}s")
    return {
        'model': model, 'scaler_X': scaler_X, 'scaler_y': scaler_y,
        'y_train_pred': y_train_pred, 'y_val_pred': y_val_pred,
        'y_test_pred':  y_test_pred,
        'train_mse': train_mse, 'train_r2': train_r2,
        'val_mse':   val_mse,   'val_r2':   val_r2,
        'test_mse':  test_mse,  'test_r2':  test_r2,
        'active_units': model.hidden_dim, 'hidden_dim': model.hidden_dim,
        'selected_weight_decay': best_wd, 'selected_lr': best_lr,
        'selected_batch_size':   best_bs,
        'fit_time': fit_time, 'selection_time': sel_time,
        'runtime': sel_time + fit_time,
        'train_losses': train_losses, 'val_losses': val_losses,
    }

def train_dnn_model(X_train, y_train, X_val, y_val, X_test, y_test):
    if not RUN_DNN:
        print("  [DNN] Skipped (RUN_DNN=False)"); return None

    print(f"\n{'='*80}")
    print("TRAINING FARRELL DNN  (Farrell, Liang & Misra 2021)")
    print(f"{'='*80}")

    amp_enabled = USE_AMP and (DEVICE.type == 'cuda')
    scaler_X = EmpiricalCDFTransformer(); scaler_y = StandardScaler()

    X_train_s = scaler_X.fit_transform(X_train).astype(np.float32)
    X_val_s   = scaler_X.transform(X_val).astype(np.float32)
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten().astype(np.float32)
    y_val_s   = scaler_y.transform(y_val.reshape(-1, 1)).flatten().astype(np.float32)

    X_tr_t = torch.tensor(X_train_s, device=DEVICE)
    y_tr_t = torch.tensor(y_train_s, device=DEVICE).reshape(-1, 1)
    X_va_t = torch.tensor(X_val_s,   device=DEVICE)
    y_va_t = torch.tensor(y_val_s,   device=DEVICE).reshape(-1, 1)

    sel_start = time.time()
    if any(v is None for v in [DNN_WEIGHT_DECAY, DNN_LR, DNN_BATCH_SIZE]):
        best_wd, best_lr, best_bs = _neural_hp_search(
            FarrellDNN, {'input_dim': X_train.shape[1]},
            X_tr_t, y_tr_t, X_va_t, y_va_t,
            base_lr=DNN_LR, base_batch_size=DNN_BATCH_SIZE,
            tuning_epochs=DNN_TUNING_EPOCHS, amp_enabled=amp_enabled, label="DNN")
    else:
        best_wd, best_lr, best_bs = DNN_WEIGHT_DECAY, DNN_LR, DNN_BATCH_SIZE
        print(f"  Fixed DNN: lr={best_lr:.0e}  bs={best_bs}  wd={best_wd:.0e}")
    sel_time = time.time() - sel_start

    model = FarrellDNN(input_dim=X_train.shape[1])
    print(f"  Total trainable parameters: {model.total_params():,}")
    (y_train_pred, y_val_pred, y_test_pred,
     train_losses, val_losses, fit_time) = _train_neural_generic(
        model, 'DNN', X_train, y_train, X_val, y_val, X_test, y_test,
        DNN_MAX_EPOCHS, DNN_MAX_EPOCHS_NO_CHANGE,
        best_lr, best_bs, best_wd,
        sel_time, amp_enabled, scaler_X, scaler_y,
        extra_loss_fn=model.l1l2_penalty)

    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2  = r2_score(y_train, y_train_pred)
    val_mse   = mean_squared_error(y_val,   y_val_pred)
    val_r2    = r2_score(y_val,   y_val_pred)
    test_mse  = mean_squared_error(y_test,  y_test_pred)
    test_r2   = r2_score(y_test,  y_test_pred)
    print(f"\nDNN: Train R²={train_r2:.4f} | Test R²={test_r2:.4f} | "
          f"Fit:{fit_time:.1f}s  Sel:{sel_time:.1f}s")
    return {
        'model': model, 'scaler_X': scaler_X, 'scaler_y': scaler_y,
        'y_train_pred': y_train_pred, 'y_val_pred': y_val_pred,
        'y_test_pred':  y_test_pred,
        'train_mse': train_mse, 'train_r2': train_r2,
        'val_mse':   val_mse,   'val_r2':   val_r2,
        'test_mse':  test_mse,  'test_r2':  test_r2,
        'total_params': model.total_params(),
        'selected_weight_decay': best_wd, 'selected_lr': best_lr,
        'selected_batch_size':   best_bs,
        'fit_time': fit_time, 'selection_time': sel_time,
        'runtime': sel_time + fit_time,
        'train_losses': train_losses, 'val_losses': val_losses,
    }

def train_lasso_model(X_train, y_train, X_val, y_val, X_test, y_test):
    print(f"\n{'='*80}\nTRAINING LASSO MODEL  (val-set alpha from shared grid)\n{'='*80}")
    scaler_X = EmpiricalCDFTransformer(); scaler_y = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s   = scaler_X.transform(X_val)
    X_test_s  = scaler_X.transform(X_test)
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_s   = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    n, d = X_train.shape
    print(f"  Alpha grid (shared): {SHARED_PENALTY_GRID}  (d={d}, n={n})")
    sel_start = time.time()
    best_vl, best_alpha, best_model = float('inf'), SHARED_PENALTY_GRID[0], None
    for alpha in SHARED_PENALTY_GRID:
        cand = Lasso(alpha=alpha, max_iter=LASSO_MAX_ITER, random_state=SEED)
        cand.fit(X_train_s, y_train_s)
        vm = mean_squared_error(y_val_s, cand.predict(X_val_s))
        mk = " ← best" if vm < best_vl else ""
        print(f"  alpha={alpha:.0e}  val_mse={vm:.6f}{mk}")
        if vm < best_vl: best_vl = vm; best_alpha = alpha; best_model = cand

    sel_time = time.time() - sel_start
    print(f"  Selected alpha={best_alpha:.0e}")

    def inv(z):
        return scaler_y.inverse_transform(
            best_model.predict(z).reshape(-1, 1)).flatten()

    y_train_pred = inv(X_train_s)
    y_val_pred   = inv(X_val_s)
    y_test_pred  = inv(X_test_s)
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2  = r2_score(y_train, y_train_pred)
    val_mse   = mean_squared_error(y_val,   y_val_pred)
    val_r2    = r2_score(y_val,   y_val_pred)
    test_mse  = mean_squared_error(y_test,  y_test_pred)
    test_r2   = r2_score(y_test,  y_test_pred)
    nonzero   = np.sum(np.abs(best_model.coef_) > LASSO_NONZERO_THRESHOLD)
    fit_time  = 0.0
    print(f"  Nonzero: {nonzero}/{d}  Test R²={test_r2:.4f}  "
          f"Sel:{sel_time:.2f}s")
    return {
        'model': best_model, 'scaler_X': scaler_X, 'scaler_y': scaler_y,
        'y_train_pred': y_train_pred, 'y_val_pred': y_val_pred,
        'y_test_pred':  y_test_pred,
        'train_mse': train_mse, 'train_r2': train_r2,
        'val_mse':   val_mse,   'val_r2':   val_r2,
        'test_mse':  test_mse,  'test_r2':  test_r2,
        'nonzero_coefs': nonzero, 'total_features': d, 'lambda_reg': best_alpha,
        'fit_time': fit_time, 'selection_time': sel_time,
        'runtime': sel_time + fit_time,
    }

def train_gam_model(X_train, y_train, X_val, y_val, X_test, y_test):
    if not RUN_GAM:
        print("  [GAM] Skipped (RUN_GAM=False)"); return None
    try:
        from pygam import LinearGAM, s as gam_s
    except ImportError:
        print("  [GAM] pygam not installed — run: pip install pygam"); return None

    print(f"\n{'='*80}")
    print("TRAINING GAM MODEL  (penalised additive spline sieve; Chen & Shen 1998)")
    print(f"{'='*80}")

    scaler_X = EmpiricalCDFTransformer(); scaler_y = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s   = scaler_X.transform(X_val)
    X_test_s  = scaler_X.transform(X_test)
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_s   = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    n, d = X_train.shape
    eff_gamma = KASN_GAMMA if KASN_GAMMA is not None else KASN_GAMMA_GRID[0]
    n_sp = GAM_N_SPLINES if GAM_N_SPLINES is not None \
           else max(5, int(n ** eff_gamma))
    print(f"  d={d}  n_splines={n_sp}  spline_order={GAM_SPLINE_ORDER}")
    print(f"  Penalty grid (shared): {SHARED_PENALTY_GRID}")

    terms = gam_s(0, n_splines=n_sp, spline_order=GAM_SPLINE_ORDER)
    for j in range(1, d):
        terms = terms + gam_s(j, n_splines=n_sp, spline_order=GAM_SPLINE_ORDER)

    sel_start = time.time()
    best_vl, best_lam, best_model = float('inf'), SHARED_PENALTY_GRID[0], None
    for lam in SHARED_PENALTY_GRID:
        cand = LinearGAM(terms, lam=lam).fit(X_train_s, y_train_s)
        vm   = mean_squared_error(y_val_s, cand.predict(X_val_s))
        mk   = " ← best" if vm < best_vl else ""
        print(f"  lam={lam:.0e}  val_mse={vm:.6f}{mk}")
        if vm < best_vl: best_vl = vm; best_lam = lam; best_model = cand

    sel_time  = time.time() - sel_start
    fit_start = time.time()
    print(f"  Selected lam={best_lam:.0e}")

    def inv(z):
        return scaler_y.inverse_transform(
            best_model.predict(z).reshape(-1, 1)).flatten()

    y_train_pred = inv(X_train_s); y_val_pred = inv(X_val_s)
    y_test_pred  = inv(X_test_s)
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2  = r2_score(y_train, y_train_pred)
    val_mse   = mean_squared_error(y_val,   y_val_pred)
    val_r2    = r2_score(y_val,   y_val_pred)
    test_mse  = mean_squared_error(y_test,  y_test_pred)
    test_r2   = r2_score(y_test,  y_test_pred)
    fit_time  = time.time() - fit_start
    try: edf = int(best_model.statistics_['edof'])
    except Exception: edf = n_sp * d
    print(f"\nGAM: Train R²={train_r2:.4f} | Test R²={test_r2:.4f} | "
          f"EDF={edf}  Sel:{sel_time:.1f}s  Fit:{fit_time:.1f}s")
    return {
        'model': best_model, 'scaler_X': scaler_X, 'scaler_y': scaler_y,
        'y_train_pred': y_train_pred, 'y_val_pred': y_val_pred,
        'y_test_pred':  y_test_pred,
        'train_mse': train_mse, 'train_r2': train_r2,
        'val_mse':   val_mse,   'val_r2':   val_r2,
        'test_mse':  test_mse,  'test_r2':  test_r2,
        'edf': edf, 'n_splines': n_sp, 'selected_lam': best_lam,
        'fit_time': fit_time, 'selection_time': sel_time,
        'runtime': sel_time + fit_time,
    }

def train_ppr_model(X_train, y_train, X_val, y_val, X_test, y_test):
    if not RUN_PPR:
        print("  [PPR] Skipped (RUN_PPR=False)"); return None
    try:
        from skpp import ProjectionPursuitRegressor
    except ImportError:
        print("  [PPR] skpp not installed — run: pip install skpp"); return None

    print(f"\n{'='*80}")
    print("TRAINING PPR MODEL  (Projection Pursuit Regression; Friedman & Stuetzle 1981)")
    print(f"  skpp.ProjectionPursuitRegressor  |  "
          f"fit_type={PPR_FIT_TYPE}  spline_df={PPR_SPLINE_DF}")
    print(f"  r grid: {PPR_R_GRID}  (number of ridge functions)")
    print(f"{'='*80}")

    scaler_X = EmpiricalCDFTransformer(); scaler_y = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s   = scaler_X.transform(X_val)
    X_test_s  = scaler_X.transform(X_test)
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_s   = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    sel_start = time.time()
    best_vl, best_r, best_model = float('inf'), PPR_R_GRID[0], None
    for r in PPR_R_GRID:
        try:
            cand = ProjectionPursuitRegressor(r=r, fit_type=PPR_FIT_TYPE,
                                              degree=PPR_SPLINE_DF)
            cand.fit(X_train_s, y_train_s)
            vm = mean_squared_error(y_val_s, cand.predict(X_val_s))
        except Exception as e:
            print(f"  r={r}  ERROR: {e}"); continue
        mk = " ← best" if vm < best_vl else ""
        print(f"  r={r}  val_mse={vm:.6f}{mk}")
        if vm < best_vl: best_vl = vm; best_r = r; best_model = cand

    if best_model is None:
        print("  [PPR] All candidates failed — skipping"); return None

    sel_time  = time.time() - sel_start
    fit_start = time.time()
    print(f"  Selected r={best_r}")

    def inv(z):
        return scaler_y.inverse_transform(
            best_model.predict(z).reshape(-1, 1)).flatten()

    y_train_pred = inv(X_train_s); y_val_pred = inv(X_val_s)
    y_test_pred  = inv(X_test_s)
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2  = r2_score(y_train, y_train_pred)
    val_mse   = mean_squared_error(y_val,   y_val_pred)
    val_r2    = r2_score(y_val,   y_val_pred)
    test_mse  = mean_squared_error(y_test,  y_test_pred)
    test_r2   = r2_score(y_test,  y_test_pred)
    fit_time  = time.time() - fit_start
    print(f"\nPPR: Train R²={train_r2:.4f} | Test R²={test_r2:.4f} | "
          f"r={best_r}  Sel:{sel_time:.1f}s  Fit:{fit_time:.1f}s")
    return {
        'model': best_model, 'scaler_X': scaler_X, 'scaler_y': scaler_y,
        'y_train_pred': y_train_pred, 'y_val_pred': y_val_pred,
        'y_test_pred':  y_test_pred,
        'train_mse': train_mse, 'train_r2': train_r2,
        'val_mse':   val_mse,   'val_r2':   val_r2,
        'test_mse':  test_mse,  'test_r2':  test_r2,
        'selected_r': best_r, 'n_terms': best_r, 'r_grid': PPR_R_GRID,
        'fit_time': fit_time, 'selection_time': sel_time,
        'runtime': sel_time + fit_time,
    }

def train_rw_model(X_train, y_train, X_val, y_val, X_test, y_test,
                   feature_names, lag=1):
    """Random-walk (no-change) benchmark for the implied volatility surface.

    Predicts sigmahat_t = sigma_{t-lag} by reading the lagged implied
    volatility straight off the raw design matrix, with no fitting, no
    normalization and no tuning.  Implied volatility is close to a unit-root
    process, so this is the standard hard baseline in the IV forecasting
    literature (see Bernales and Guidolin, 2014) and the reference point
    against which any flexible estimator has to justify itself.

    It also serves as a diagnostic.  The random walk is the trivial solution
    the KASN could in principle represent, since sigma_{t-1} is one of its
    inputs, but the ECDF normalization turns the identity map into the
    training quantile function, which does not extrapolate beyond the training
    support.  A large gap in favour of the random walk therefore points at the
    normalization rather than at the difficulty of the task.

    Only defined for TRAINING_OBJECTIVE == 'asl', where the target is the
    implied volatility level and the lagged level is available as a covariate.

    Parameters
    ----------
    X_train, X_val, X_test : raw (untransformed) design matrices.
    y_train, y_val, y_test : targets in original units.
    feature_names : list of str, used to locate the lagged IV column.
    lag : which lag to use as the forecast, default 1.

    Returns
    -------
    Result dict matching the other trainers, or None when unavailable.
    """
    print(f"\n{'='*80}")
    print("TRAINING RANDOM WALK BENCHMARK  (sigmahat_t = sigma_{t-%d})" % lag)
    print(f"{'='*80}")

    if TRAINING_OBJECTIVE != 'asl':
        print(f"  [RW] Skipped: defined for the 'asl' objective only "
              f"(current: {TRAINING_OBJECTIVE})")
        return None

    col = f'imp_vol_lag{lag}'
    if col not in feature_names:
        print(f"  [RW] Skipped: '{col}' not in the feature set "
              f"(N_LAGS={N_LAGS})")
        return None

    t0 = time.time()
    j = feature_names.index(col)
    print(f"  Using feature [{j}] {col}  (raw scale, no ECDF transform)")

    delta_mode = (ASL_TARGET_MODE == 'delta')
    if delta_mode:
        print("  Delta mode: the random walk is the zero-change forecast "
              "(Delta-sigma-hat = 0), which recovers sigma_(t-1) in levels")

    preds = {}
    for name, Xs, ys in (('train', X_train, y_train),
                         ('val', X_val, y_val),
                         ('test', X_test, y_test)):
        p = (np.zeros(Xs.shape[0], dtype=np.float64) if delta_mode
             else np.asarray(Xs[:, j], dtype=np.float64))
        assert p.shape[0] == len(ys), f"{name}: prediction/target length mismatch"
        finite = np.isfinite(p)
        if delta_mode: finite = np.ones_like(p, dtype=bool)
        if not finite.all():
            med = np.nanmedian(p[finite]) if finite.any() else float(np.mean(ys))
            print(f"  [RW] {name}: {(~finite).sum():,} non-finite lag values "
                  f"replaced with the median")
            p = np.where(finite, p, med)
        preds[name] = p

    out = {'model': None, 'scaler_X': None, 'scaler_y': None,
           'y_train_pred': preds['train'], 'y_val_pred': preds['val'],
           'y_test_pred': preds['test'],
           'fit_time': time.time() - t0, 'selection_time': 0.0,
           'active_params': 1, 'total_capacity': 1}

    for name, ys in (('train', y_train), ('val', y_val), ('test', y_test)):
        out[f'{name}_mse'] = float(mean_squared_error(ys, preds[name]))
        out[f'{name}_r2'] = float(r2_score(ys, preds[name]))
    out['runtime'] = out['fit_time']

    print(f"\nRW: Train R²={out['train_r2']:.4f} | Val R²={out['val_r2']:.4f} "
          f"| Test R²={out['test_r2']:.4f} | Fit:{out['fit_time']:.2f}s")
    print(f"  Test MSE (IV scale) = {out['test_mse']:.8f}")

    const = float(np.mean(y_train))
    const_mse = float(mean_squared_error(y_test, np.full_like(y_test, const)))
    print(f"  Reference: train-mean predictor MSE = {const_mse:.8f}  "
          f"(R² = {1.0 - const_mse / np.var(y_test):.4f})")
    print(f"  RW beats the train-mean predictor by a factor of "
          f"{const_mse / max(out['test_mse'], 1e-300):.1f}x on the test block")

    return out


def bs_call_price(S, K, r, sigma, T):
    valid = (S > 0) & (K > 0) & (sigma > 0) & (T > 0)
    C     = np.full_like(S, np.nan, dtype=np.float64)
    Sv, Kv, rv, sv, Tv = S[valid], K[valid], r[valid], sigma[valid], T[valid]
    d1 = (np.log(Sv/Kv) + (rv + 0.5*sv**2)*Tv) / (sv*np.sqrt(Tv))
    d2 = d1 - sv*np.sqrt(Tv)
    C[valid] = Sv*norm.cdf(d1) - Kv*np.exp(-rv*Tv)*norm.cdf(d2)
    return C

def _bs_predict_block(df_blk, sigma_col, r_series):
    """Black-Scholes C/K predictions for one chronological block."""
    dft = _merge_rates(df_blk.copy().reset_index(drop=True), r_series)
    sig = (dft[sigma_col].values if sigma_col in dft.columns
           else dft['sigma'].shift(1).ffill().bfill().values)
    bs_p = bs_call_price(dft['underlying_last'].values, dft['strike'].values,
                         dft['r_cc'].values, sig, dft['ttm_years'].values)
    ratio = bs_p / dft['strike'].values
    return np.where(np.isfinite(ratio), ratio, 0.0), float(dft['r_cc'].mean())


def _run_bs(df_test, y_test_ck, sigma_col, label,
            df_train=None, y_train_ck=None, df_val=None, y_val_ck=None):
    """Evaluate a Black-Scholes benchmark on every block that is supplied.

    The parametric benchmarks carry no estimated parameters, so their train and
    validation numbers are not in-sample fits in the usual sense.  They are
    reported anyway because with a C/K target every column of the comparison
    table should be filled by the same rule, and because the train/validation
    figures show how much of the apparent difficulty of a block is a property of
    the block rather than of the estimator.
    """
    t0       = time.time()
    r_series = load_rate_data(DATA_DIR, RATE_FILE)

    out = {'model': None, 'y_train_pred': None, 'y_val_pred': None,
           'train_mse': np.nan, 'train_r2': np.nan,
           'val_mse': np.nan, 'val_r2': np.nan,
           'selection_time': 0.0, 'active_params': 1, 'total_capacity': 1}

    for nm, dfb, ytrue in (('train', df_train, y_train_ck),
                           ('val', df_val, y_val_ck),
                           ('test', df_test, y_test_ck)):
        if dfb is None or ytrue is None:
            continue
        pred, r_mean = _bs_predict_block(dfb, sigma_col, r_series)
        out[f'y_{nm}_pred'] = pred
        out[f'{nm}_mse'] = float(mean_squared_error(ytrue, pred))
        out[f'{nm}_r2'] = float(r2_score(ytrue, pred))
        out[f'{nm}_r_cc_mean'] = r_mean

    runtime = time.time() - t0
    out['fit_time'] = runtime; out['runtime'] = runtime
    print(f"\n{label}: test MSE={out['test_mse']:.8f}  "
          f"R²={out['test_r2']:.6f}"
          + (f"  |  val R²={out['val_r2']:.6f}"
             if np.isfinite(out['val_r2']) else "")
          + (f"  train R²={out['train_r2']:.6f}"
             if np.isfinite(out['train_r2']) else "")
          + f"  ({runtime:.2f}s)")
    return out

def train_bs_realized_model(*args, df_test=None, y_test_ck=None, **kw):
    print(f"\n{'='*80}\nBLACK-SCHOLES BENCHMARK (21-day realised vol)\n{'='*80}")
    return _run_bs(df_test, y_test_ck, 'sigma', "BS (realised vol)", **kw)

def train_bs_lagged_model(*args, df_test=None, y_test_ck=None, lag=BS_LAG, **kw):
    print(f"\n{'='*80}\nBLACK-SCHOLES BENCHMARK (lagged vol, lag={lag})\n{'='*80}")
    return _run_bs(df_test, y_test_ck, f'sigma_lag{lag}',
                   f"BS (lagged vol lag={lag})", **kw)

def train_bs_lagged_iv_model(*args, df_test=None, y_test_ck=None,
                            lag=1, **kw):
    """Black-Scholes priced at the previous quote's implied volatility.

    This is the sticky-strike no-change forecast of the surface, and the C/K
    analogue of the random walk benchmark: it asserts that today's smile equals
    yesterday's at the same strike.  Implied volatility is highly persistent, so
    this is a far harder bar than Black-Scholes at lagged *realized* volatility,
    and it is the natural reference once contemporaneous IV is excluded and the
    exercise becomes genuine one-step-ahead surface forecasting.
    """
    col = f'imp_vol_lag{lag}'
    print(f"\n{'='*80}\nBLACK-SCHOLES BENCHMARK "
          f"(lagged implied vol, lag={lag})\n{'='*80}")
    if df_test is None or col not in df_test.columns:
        print(f"  [BS-IV] Skipped: '{col}' not available in the test frame "
              f"(N_LAGS={N_LAGS})")
        return None
    return _run_bs(df_test, y_test_ck, col, f"BS (lagged IV lag={lag})", **kw)


def sigma_pred_to_ck(sigma_pred, df_subset):
    r_series = load_rate_data(DATA_DIR, RATE_FILE)
    dft = df_subset.copy().reset_index(drop=True)
    dft['_date'] = dft['quotedate'].dt.normalize()
    r_df = r_series.rename('r_cc').reset_index()
    r_df.columns = ['_date', 'r_cc']
    dft = dft.merge(r_df, on='_date', how='left').drop(columns='_date')
    dft['r_cc'] = dft['r_cc'].ffill().bfill()
    bs_p = bs_call_price(dft['underlying_last'].values, dft['strike'].values,
                         dft['r_cc'].values, sigma_pred, dft['ttm_years'].values)
    ck   = bs_p / dft['strike'].values
    return np.where(np.isfinite(ck), ck, np.nan)

def _sigma_to_ck_fast(sigma_pred, df_with_r):
    bs_p = bs_call_price(df_with_r['underlying_last'].values,
                         df_with_r['strike'].values,
                         df_with_r['r_cc'].values,
                         sigma_pred,
                         df_with_r['ttm_years'].values)
    ck   = bs_p / df_with_r['strike'].values
    return np.where(np.isfinite(ck), ck, np.nan)

def _merge_rates(df, r_series):
    dft = df.copy()
    dft['_date'] = dft['quotedate'].dt.normalize()
    r_df = r_series.rename('r_cc').reset_index()
    r_df.columns = ['_date', 'r_cc']
    dft = dft.merge(r_df, on='_date', how='left').drop(columns='_date')
    dft['r_cc'] = dft['r_cc'].ffill().bfill()
    return dft

def compute_bs_delta(df_r, sigma_col):
    S   = df_r['underlying_last'].values.astype(np.float64)
    K   = df_r['strike'].values.astype(np.float64)
    r   = df_r['r_cc'].values.astype(np.float64)
    sig = df_r[sigma_col].values.astype(np.float64) \
          if sigma_col in df_r.columns else df_r['sigma'].values.astype(np.float64)
    tau = df_r['ttm_years'].values.astype(np.float64)

    valid = (sig > 0) & (tau > 0) & (S > 0) & (K > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        d1 = np.where(
            valid,
            (np.log(np.where(S/K > 0, S/K, 1.0))
             + (r + 0.5 * sig**2) * tau)
            / (sig * np.sqrt(np.where(tau > 0, tau, 1.0))),
            0.5)
    return np.clip(np.where(valid, norm.cdf(d1), 0.5), 0.0, 1.0)

def _ck_predict(res, X_np):
    model    = res['model']
    scaler_X = res.get('scaler_X')
    scaler_y = res.get('scaler_y')
    amp_en   = USE_AMP and DEVICE.type == 'cuda'

    if hasattr(model, 'scaler_X'):
        raw = model.predict(X_np)

    elif isinstance(model, nn.Module):
        X_s = scaler_X.transform(X_np).astype(np.float32)
        model.eval()
        parts = []
        with torch.inference_mode():
            for start_i in range(0, len(X_s), INFERENCE_CHUNK_SIZE):
                chunk = torch.tensor(
                    X_s[start_i:start_i + INFERENCE_CHUNK_SIZE],
                    dtype=torch.float32, device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_en):
                    parts.append(model(chunk).cpu().numpy())
        raw = scaler_y.inverse_transform(
            np.concatenate(parts, axis=0)).flatten()

    else:
        X_s = scaler_X.transform(X_np)
        raw = scaler_y.inverse_transform(
            model.predict(X_s).reshape(-1, 1)).flatten()

    if TRAINING_OBJECTIVE == 'asl':
        return raw
    return back_transform(raw)

def compute_model_delta(res, X_test, df_test_r, delta_h=DELTA_H, anchor=None):
    """Sticky-strike total delta by central difference on moneyness.

    Under ASL delta mode the network outputs a change in implied volatility,
    so the anchor sigma_(t-1) is added back before the Black-Scholes map is
    applied. Passing anchor=None in delta mode is treated as an error rather
    than silently pricing at a near-zero volatility.
    """
    X_up   = X_test.copy(); X_up[:, 0]   += delta_h
    X_down = X_test.copy(); X_down[:, 0] -= delta_h

    if TRAINING_OBJECTIVE == 'asl':
        sig_up   = _ck_predict(res, X_up)
        sig_down = _ck_predict(res, X_down)
        if ASL_TARGET_MODE == 'delta':
            assert anchor is not None, \
                "delta mode requires the sigma_(t-1) anchor for hedging"
            anchor = np.asarray(anchor, dtype=np.float64)
            assert anchor.shape[0] == X_test.shape[0], "anchor length mismatch"
            sig_up   = anchor + sig_up
            sig_down = anchor + sig_down
        df_up    = df_test_r.copy()
        df_down  = df_test_r.copy()
        df_up['underlying_last']   = df_test_r['strike'].values * X_up[:, 0]
        df_down['underlying_last'] = df_test_r['strike'].values * X_down[:, 0]
        ck_up   = _sigma_to_ck_fast(sig_up,   df_up)
        ck_down = _sigma_to_ck_fast(sig_down, df_down)
        delta = (ck_up - ck_down) / (2.0 * delta_h)
    else:
        ck_up   = _ck_predict(res, X_up)
        ck_down = _ck_predict(res, X_down)
        delta   = (ck_up - ck_down) / (2.0 * delta_h)

    return np.clip(delta, 0.0, 1.0)

def _hedge_one_contract(grp, delta_seq):
    n = len(grp)
    if n < DELTA_HEDGE_MIN_OBS:
        return np.nan

    grp = grp.reset_index(drop=True)

    S0  = float(grp.loc[0, 'underlying_last'])
    C0  = float(grp.loc[0, 'mid_price'])
    d0  = float(delta_seq[0])
    V_S = S0 * d0
    V_C = -C0
    V_B = -(V_S + V_C)

    r_bar  = float(grp['r_cc'].mean())
    d_prev = d0

    for k in range(1, n):
        dt_k  = (grp.loc[k, 'quotedate'] -
                 grp.loc[k-1, 'quotedate']).days / 365.0
        r_k   = float(grp.loc[k-1, 'r_cc'])
        S_k   = float(grp.loc[k, 'underlying_last'])
        d_k   = float(delta_seq[k])
        V_B   = V_B * np.exp(r_k * dt_k) - S_k * (d_k - d_prev)
        V_S   = S_k * d_k
        d_prev = d_k

    last = grp.iloc[-1]
    T_total = (last['quotedate'] - grp.loc[0, 'quotedate']).days / 365.0

    if last['quotedate'].date() >= last['expiration'].date():
        S_T = float(last['underlying_last'])
        K   = float(last['strike'])
        V_C = -max(S_T - K, 0.0)
    else:
        V_C = -float(last['mid_price'])

    V_terminal = V_S + V_B + V_C
    eps = (np.exp(-r_bar * T_total) * abs(V_terminal)
           if T_total > 0 else abs(V_terminal))
    return float(eps)

def run_delta_hedging(all_results, df_test, X_test,
                      output_dir=OUTPUT_DIR, anchor=None):
    if 'optionroot' not in df_test.columns:
        print("\n  [DH] 'optionroot' not in test set — "
              "delta-hedging requires within-contract daily observations.")
        return None

    n_contracts = df_test['optionroot'].nunique()
    if n_contracts < 10:
        print(f"\n  [DH] Only {n_contracts} unique contracts — skipping.")
        return None

    print(f"\n{'='*80}")
    print("DELTA-HEDGING EVALUATION  (Garcia & Gençay 2000)")
    print(f"  Finite-difference Δ: h={DELTA_H}  "
          f"min_obs={DELTA_HEDGE_MIN_OBS}")
    print(f"  Test set: {len(df_test):,} obs  "
          f"{n_contracts:,} unique contracts")
    print(f"{'='*80}")

    r_series = load_rate_data(DATA_DIR, RATE_FILE)
    dft = _merge_rates(df_test.copy().reset_index(drop=True), r_series)
    dft['_pos'] = np.arange(len(dft))

    BS_METHODS = {'bs_realized', 'bs_lagged', 'bs_lagged_iv'}

    all_deltas = {}
    for method, res in all_results.items():
        if res is None: continue
        if method == 'bs_realized':
            all_deltas[method] = compute_bs_delta(dft, 'sigma')
            print(f"  Δ [{method.upper():<15}]: Φ(d₁) analytical  "
                  f"mean={all_deltas[method].mean():.4f}")
        elif method == 'bs_lagged':
            sc = f'sigma_lag{BS_LAG}' if f'sigma_lag{BS_LAG}' in dft.columns \
                 else 'sigma'
            all_deltas[method] = compute_bs_delta(dft, sc)
            print(f"  Δ [{method.upper():<15}]: Φ(d₁) analytical  "
                  f"mean={all_deltas[method].mean():.4f}")
        elif method == 'bs_lagged_iv':
            sc = 'imp_vol_lag1' if 'imp_vol_lag1' in dft.columns else 'sigma'
            all_deltas[method] = compute_bs_delta(dft, sc)
            print(f"  Δ [{method.upper():<15}]: Φ(d₁) analytical  "
                  f"mean={all_deltas[method].mean():.4f}")
        elif res.get('model') is not None:
            print(f"  Δ [{method.upper():<15}]: finite diff  ", end='', flush=True)
            delta = compute_model_delta(res, X_test, dft, anchor=anchor)
            all_deltas[method] = delta
            print(f"mean={delta.mean():.4f}  "
                  f"p5={np.percentile(delta,5):.3f}  "
                  f"p95={np.percentile(delta,95):.3f}")

    if not all_deltas:
        print("  [DH] No deltas computed — skipping."); return None

    _drows = []
    for method, arr in all_deltas.items():
        a = np.asarray(arr, dtype=np.float64)
        _drows.append({
            'method': method,
            'delta_source': ('analytic_phi_d1' if method in BS_METHODS
                             else 'finite_difference'),
            'delta_h': (np.nan if method in BS_METHODS else DELTA_H),
            'n_obs': a.size, 'delta_mean': a.mean(), 'delta_std': a.std(),
            'delta_p5': np.percentile(a, 5), 'delta_p25': np.percentile(a, 25),
            'delta_p50': np.percentile(a, 50), 'delta_p75': np.percentile(a, 75),
            'delta_p95': np.percentile(a, 95),
            'frac_at_zero': float((a <= 0.0).mean()),
            'frac_at_one': float((a >= 1.0).mean()),
            'seed': SEED, 'run_id': RUN_ID})
    _dsum = pd.DataFrame(_drows).sort_values('method')
    _dpath = _out_path('delta_summary', 'csv', output_dir)
    _dsum.to_csv(_dpath, index=False)
    print(f"\n  Delta summary saved: {_dpath}")
    _bs_ref = _dsum[_dsum.method == 'bs_lagged']
    if len(_bs_ref) and 'kasn' in all_deltas:
        _k = float(_dsum[_dsum.method == 'kasn'].delta_mean.iloc[0])
        _b = float(_bs_ref.delta_mean.iloc[0])
        print(f"  Mean delta: KASN {_k:.4f} vs analytical Black-Scholes "
              f"{_b:.4f}  (difference {_k - _b:+.4f})")

    _dobs = pd.DataFrame({m: np.asarray(a, dtype=np.float64)
                          for m, a in all_deltas.items()})
    for _c in ('optionroot', 'quotedate', 'moneyness', 'ttm_days',
               'mono_bucket', 'ttm_bucket'):
        if _c in dft.columns:
            _dobs[_c] = dft[_c].values
    _dobs.to_csv(_out_path('delta_by_observation', 'csv', output_dir),
                 index=False)

    print(f"\n  Evolving replicating portfolios "
          f"({n_contracts:,} contracts × {len(all_deltas)} models)...")
    rows_list = []

    for root, grp in dft.groupby('optionroot'):
        grp_s     = grp.sort_values('quotedate').reset_index(drop=True)
        pos_idx   = grp_s['_pos'].values
        mono_b    = str(grp_s.iloc[0]['mono_bucket'])
        ttm_b     = str(grp_s.iloc[0]['ttm_bucket'])
        n_obs     = len(grp_s)

        for method, delta_arr in all_deltas.items():
            delta_seq = delta_arr[pos_idx]
            eps = _hedge_one_contract(grp_s, delta_seq)
            if np.isfinite(eps):
                rows_list.append({'method': method, 'optionroot': root,
                                  'n_obs': n_obs, 'hedging_error': eps,
                                  'mono_bucket': mono_b,
                                  'ttm_bucket':  ttm_b})

    if not rows_list:
        print("  [DH] No valid contracts — skipping."); return None

    hedge_df = pd.DataFrame(rows_list)
    _print_hedging_summary(hedge_df)
    return hedge_df

def _print_hedging_summary(hedge_df):
    n_c = hedge_df['optionroot'].nunique()
    print(f"\n{'='*80}")
    print(f"DELTA-HEDGING SUMMARY  (n_contracts={n_c:,})")
    print(f"{'='*80}")
    print(f"  Metric: mean absolute discounted tracking error  ε̄ = "
          f"E[e^(-r̄T)|V(T)|]")
    print(f"  %-better: fraction of contracts with ε_model < ε_BS_lagged\n")

    bs_sub = hedge_df[hedge_df['method'] == 'bs_lagged']
    has_bs = len(bs_sub) > 0

    methods = sorted(hedge_df['method'].unique(),
                     key=lambda m: hedge_df[hedge_df['method'] == m
                                            ]['hedging_error'].mean())

    print(f"  {'Method':<15} {'Mean ε̄':>12} {'Std ε':>12} "
          f"{'%-better-BS':>13} {'N contracts':>13}")
    print("  " + "─"*68)

    for method in methods:
        sub = hedge_df[hedge_df['method'] == method]
        me  = sub['hedging_error'].mean()
        sd  = sub['hedging_error'].std()
        n   = sub['optionroot'].nunique()

        if has_bs and method != 'bs_lagged':
            mrg = sub.merge(
                bs_sub[['optionroot', 'hedging_error']],
                on='optionroot', suffixes=('', '_bs'))
            pct = (mrg['hedging_error'] < mrg['hedging_error_bs']
                   ).mean() * 100 if len(mrg) else np.nan
            pct_s = f"{pct:.1f}%" if np.isfinite(pct) else "—"
        else:
            pct_s = "—"

        print(f"  {method.upper():<15} {me:>12.6f} {sd:>12.6f} "
              f"{pct_s:>13} {n:>13,}")

    for dim, col, buckets in [
            ("BY MONEYNESS", 'mono_bucket', ['OTM', 'ATM', 'ITM']),
            ("BY MATURITY",  'ttm_bucket',  ['Short', 'Medium', 'Long'])]:
        print(f"\n  {'─'*68}")
        print(f"  {dim}")
        print(f"  {'─'*68}")
        hdr = f"  {'Bucket':<10}"
        for m in methods: hdr += f"  {m.upper()[:12]:>12}"
        print(hdr)
        for b in buckets:
            row_s = f"  {b:<10}"
            for m in methods:
                sub_m = hedge_df[(hedge_df['method'] == m) &
                                 (hedge_df[col] == b)]
                val = sub_m['hedging_error'].mean() if len(sub_m) else np.nan
                row_s += f"  {val:>12.6f}" if np.isfinite(val) else f"  {'n<1':>12}"
            print(row_s)

    print(f"\n{'='*80}")

def hedge_crosstab(hedge_df,
                   candidate='kasn',
                   benchmark='bs_lagged',
                   mono_order=None,
                   ttm_order=None):
    if mono_order is None:
        mono_order = ['OTM', 'ATM', 'ITM']
    if ttm_order is None:
        ttm_order  = ['Short', 'Medium', 'Long']

    available = hedge_df['method'].unique().tolist()
    if candidate not in available:
        print(f"  [hedge_crosstab] '{candidate}' not in hedge_df "
              f"(available: {available}). Skipping.")
        return None, None
    if benchmark not in available:
        print(f"  [hedge_crosstab] '{benchmark}' not in hedge_df. Skipping.")
        return None, None

    cand_df  = hedge_df[hedge_df['method'] == candidate].copy()
    bench_df = hedge_df[hedge_df['method'] == benchmark].copy()

    merged = cand_df.merge(
        bench_df[['optionroot', 'hedging_error',
                  'mono_bucket', 'ttm_bucket']],
        on='optionroot',
        suffixes=(f'_{candidate}', f'_{benchmark}'))

    col_c = f'hedging_error_{candidate}'
    col_b = f'hedging_error_{benchmark}'

    def _mean_grid(col):
        grid = {}
        for mono in mono_order:
            row = {}
            for ttm in ttm_order:
                sub = merged[(merged[f'mono_bucket_{candidate}'] == mono) &
                             (merged[f'ttm_bucket_{candidate}']  == ttm)]
                row[ttm] = sub[col].mean() if len(sub) > 0 else float('nan')
            grid[mono] = row
        return pd.DataFrame(grid, index=ttm_order).T

    mean_cand  = _mean_grid(col_c)
    mean_bench = _mean_grid(col_b)
    ratio_grid = mean_cand / mean_bench

    mean_cand.columns  = pd.MultiIndex.from_product([[candidate], ttm_order])
    mean_bench.columns = pd.MultiIndex.from_product([[benchmark], ttm_order])
    ratio_grid.columns = pd.MultiIndex.from_product([['ratio'],   ttm_order])
    mean_df = pd.concat([mean_cand, mean_bench, ratio_grid], axis=1)

    merged['cand_wins'] = merged[col_c] < merged[col_b]
    pct_df = pd.DataFrame(index=mono_order, columns=ttm_order, dtype=float)
    n_df   = pd.DataFrame(index=mono_order, columns=ttm_order, dtype=int)
    for mono in mono_order:
        for ttm in ttm_order:
            sub = merged[(merged[f'mono_bucket_{candidate}'] == mono) &
                         (merged[f'ttm_bucket_{candidate}']  == ttm)]
            if len(sub) > 0:
                pct_df.loc[mono, ttm] = sub['cand_wins'].mean() * 100
                n_df.loc[mono, ttm]   = len(sub)
            else:
                pct_df.loc[mono, ttm] = float('nan')
                n_df.loc[mono, ttm]   = 0

    col_w = 11
    def _hdr(label, ncols):
        return f"{label:^{col_w * ncols}}"
    sep = "  " + "─" * (10 + col_w * len(ttm_order) * 3 + 6)

    print(f"\n{'='*80}")
    print(f"DELTA-HEDGING CROSS-TAB  "
          f"({candidate.upper()} vs {benchmark.upper()})")
    print(f"{'='*80}")
    print(f"\n  Table 1: Mean absolute hedging error ε̄  "
          f"(ratio = {candidate.upper()}/{benchmark.upper()}; "
          f"<1 → {candidate.upper()} better)")

    hdr1 = f"  {'':10}"
    hdr1 += _hdr(candidate.upper(), len(ttm_order))
    hdr1 += "  "
    hdr1 += _hdr(benchmark.upper(), len(ttm_order))
    hdr1 += "  "
    hdr1 += _hdr('Ratio', len(ttm_order))
    print(hdr1)

    hdr2 = f"  {'':10}"
    for _ in range(3):
        for ttm in ttm_order:
            hdr2 += f"{ttm:>{col_w}}"
        hdr2 += "  "
    print(hdr2)
    print(sep)

    for mono in mono_order:
        row_s = f"  {mono:<10}"
        for col in [col_c, col_b]:
            for ttm in ttm_order:
                sub = merged[(merged[f'mono_bucket_{candidate}'] == mono) &
                             (merged[f'ttm_bucket_{candidate}']  == ttm)]
                val = sub[col].mean() if len(sub) > 0 else float('nan')
                row_s += (f"{val:>{col_w}.6f}" if not pd.isna(val)
                          else f"{'n/a':>{col_w}}")
            row_s += "  "
        for ttm in ttm_order:
            r_val = (mean_df.loc[mono, ('ratio', ttm)]
                     if ('ratio', ttm) in mean_df.columns else float('nan'))
            row_s += (f"{r_val:>{col_w}.4f}" if not pd.isna(r_val)
                      else f"{'n/a':>{col_w}}")
        print(row_s)

    print(sep)
    row_s = f"  {'All':10}"
    for col in [col_c, col_b]:
        for ttm in ttm_order:
            sub = merged[merged[f'ttm_bucket_{candidate}'] == ttm]
            val = sub[col].mean() if len(sub) > 0 else float('nan')
            row_s += (f"{val:>{col_w}.6f}" if not pd.isna(val)
                      else f"{'n/a':>{col_w}}")
        row_s += "  "
    for ttm in ttm_order:
        sub = merged[merged[f'ttm_bucket_{candidate}'] == ttm]
        if len(sub) > 0:
            r_val = sub[col_c].mean() / sub[col_b].mean()
            row_s += f"{r_val:>{col_w}.4f}"
        else:
            row_s += f"{'n/a':>{col_w}}"
    print(row_s)

    print(f"\n  Table 2: % contracts where {candidate.upper()} < "
          f"{benchmark.upper()}  (contract-level win rate)")
    print(f"  {'':10}" +
          "".join(f"{ttm:>{col_w}}" for ttm in ttm_order) +
          f"  {'n_contracts':>12}")
    print("  " + "─" * (10 + col_w * len(ttm_order) + 14))

    for mono in mono_order:
        row_s = f"  {mono:<10}"
        n_total = 0
        for ttm in ttm_order:
            val = pct_df.loc[mono, ttm]
            n   = int(n_df.loc[mono, ttm])
            n_total += n
            row_s += (f"{val:>{col_w}.1f}%" if not pd.isna(val)
                      else f"{'n/a':>{col_w}}")
        row_s += f"  {n_total:>12,}"
        print(row_s)

    print("  " + "─" * (10 + col_w * len(ttm_order) + 14))
    row_s = f"  {'All':<10}"
    for ttm in ttm_order:
        sub = merged[merged[f'ttm_bucket_{candidate}'] == ttm]
        pct = sub['cand_wins'].mean() * 100 if len(sub) > 0 else float('nan')
        row_s += (f"{pct:>{col_w}.1f}%" if not pd.isna(pct)
                  else f"{'n/a':>{col_w}}")
    row_s += f"  {len(merged):>12,}"
    print(row_s)

    overall_pct = merged['cand_wins'].mean() * 100
    n_better    = merged['cand_wins'].sum()
    print(f"\n  Overall: {candidate.upper()} beats {benchmark.upper()} "
          f"in {n_better:,}/{len(merged):,} contracts "
          f"({overall_pct:.1f}%)")
    print(f"{'='*80}\n")
    return mean_df, pct_df

def _newey_west_variance(psi, bandwidth=None):
    n = len(psi)
    if bandwidth is None:
        bandwidth = int(np.floor(n ** (1.0 / 3.0)))
    psi_c   = psi - psi.mean()
    gamma_0 = np.mean(psi_c ** 2)
    var     = gamma_0
    for j in range(1, bandwidth + 1):
        w       = 1.0 - j / (bandwidth + 1.0)
        gamma_j = np.mean(psi_c[j:] * psi_c[:-j])
        var    += 2.0 * w * gamma_j
    return max(var, 0.0) / n

def diebold_mariano_test(y_true_ck, y_pred_bench_ck, y_pred_cand_ck,
                         one_sided=DM_ONE_SIDED, alpha=DM_ALPHA,
                         hac_lag=DM_HAC_LAG):
    e_bench = y_true_ck - y_pred_bench_ck
    e_cand  = y_true_ck - y_pred_cand_ck
    d       = e_bench**2 - e_cand**2
    n       = len(d); d_bar = np.mean(d)
    h       = hac_lag if hac_lag is not None else int(n ** (1.0 / 3.0))
    gamma_0 = np.mean((d - d_bar) ** 2)
    nw_sum  = sum(
        2.0 * (1.0 - k / (h + 1.0)) * np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        for k in range(1, h + 1))
    var_d   = (gamma_0 + nw_sum) / n
    se_d    = np.sqrt(max(var_d, 1e-30))
    dm_stat = d_bar / se_d
    p_value = (1.0 - norm.cdf(dm_stat) if one_sided
               else 2.0 * (1.0 - norm.cdf(abs(dm_stat))))
    return {'dm_stat': dm_stat, 'p_value': p_value, 'reject': p_value < alpha,
            'mean_d': d_bar, 'se_d': se_d, 'hac_lag': h, 'n_test': n}

def run_dm_tests(all_results, y_test_ck, get_ck_pred):
    if DM_BENCHMARK not in all_results or all_results[DM_BENCHMARK] is None:
        print(f"  [DM] Benchmark '{DM_BENCHMARK}' not available — skipping")
        return {}
    bench_pred = get_ck_pred(DM_BENCHMARK, all_results[DM_BENCHMARK])
    if bench_pred is None:
        return {}

    valid_base = np.isfinite(y_test_ck) & np.isfinite(bench_pred)
    side_label = "one-sided" if DM_ONE_SIDED else "two-sided"
    print(f"\n{'='*80}")
    print(f"DIEBOLD-MARIANO TESTS  (benchmark={DM_BENCHMARK.upper()}, "
          f"{side_label}, α={DM_ALPHA}, space: C/K)")
    print(f"{'='*80}")
    print(f"  H0: equal predictive accuracy (squared-error loss in C/K space)")
    if DM_ONE_SIDED:
        print(f"  H1: candidate has strictly lower loss than "
              f"{DM_BENCHMARK.upper()}")
    else:
        print(f"  H1: predictive accuracy differs from {DM_BENCHMARK.upper()}")
    print(f"  HAC: Newey-West Bartlett kernel, "
          f"lag={'auto floor(n^1/3)' if DM_HAC_LAG is None else DM_HAC_LAG}")
    print(f"  Theory: Chen & Shen (1998) Thm 2, K.1(b) beta-mixing\n")
    print(f"  {'Candidate':<15} {'DM stat':>10} {'p-value':>10} "
          f"{'Reject':>8} {'mean(d)':>14} {'SE(d)':>14} {'HAC lag':>8}")
    print("  " + "-"*85)

    dm_results = {}
    for method, res in all_results.items():
        if method == DM_BENCHMARK or res is None: continue
        cand_pred = get_ck_pred(method, res)
        if cand_pred is None: continue
        valid_m = valid_base & np.isfinite(cand_pred)
        if valid_m.sum() < 10:
            print(f"  {method.upper():<15}  [skipped — n<10]"); continue
        dm = diebold_mariano_test(y_test_ck[valid_m],
                                  bench_pred[valid_m], cand_pred[valid_m])
        dm_results[method] = dm
        star = " *" if dm['reject'] else ""
        print(f"  {method.upper():<15} {dm['dm_stat']:>10.4f} "
              f"{dm['p_value']:>10.4f} "
              f"{'YES' if dm['reject'] else 'no':>8}{star} "
              f"{dm['mean_d']:>14.8f} {dm['se_d']:>14.8f} {dm['hac_lag']:>8}")

    print()
    if any(v['reject'] for v in dm_results.values()):
        print(f"  * Significant at α={DM_ALPHA}.")
    else:
        print(f"  No rejections at α={DM_ALPHA}.")
    print(f"{'='*80}")
    return dm_results

def _resolve_ad_indices(feature_names, labels=None):
    """Map AD feature labels to column positions, tolerating absent labels.

    Positional indices are unsafe once the contemporaneous target column is
    dropped, so AD features are always resolved by name.

    Returns
    -------
    (indices, labels) : lists of equal length, in the order requested.
    """
    labels = list(AD_FEATURE_LABELS if labels is None else labels)
    idx, missing = [], []
    for lab in labels:
        if lab in feature_names:
            idx.append(feature_names.index(lab))
        else:
            missing.append(lab)
    if missing:
        print(f"  [AD] WARNING: labels absent from feature set, skipped: {missing}")
    return idx, [feature_names[i] for i in idx]


def _density_admissible(train_col, min_frac=None):
    """Whether a covariate has enough distinct values to admit a density weight.

    The density-weighted average derivative requires a continuously distributed
    covariate: w_j = f_j o F_j^{-1} is undefined when the marginal has atoms.
    Daily series repeated across contracts, such as realised volatility or the
    underlying return, take only as many distinct values as there are trading
    days in the block.  In an 11-day training window that is roughly 11 values
    spread over thousands of rows, so the spacing estimator divides by a zero
    gap and the weights become meaningless rather than merely noisy.  Reporting
    NaN for these columns is the honest outcome: the estimand is not identified.
    """
    if min_frac is None:
        min_frac = AD_MIN_DISTINCT_FRAC
    v = np.asarray(train_col, dtype=np.float64)
    n_dist = int(np.unique(v).size)
    return bool(n_dist >= max(20, min_frac * v.size)), n_dist


def _ridge_for(G):
    """Ridge scaled to the Gram, so conditioning does not depend on p or on
    how many near-collinear blocks the sieve happens to contain."""
    p = G.shape[0]
    return max(AD_RIESZ_RIDGE, AD_RIESZ_RIDGE_SCALE * float(np.trace(G)) / p)


def _rank_weight_grid(train_col, n_grid=1024, span_frac=None):
    """Tabulate w(r) = f(F^-1(r)) and w'(r) on a grid of ranks r in (0,1).

    The weight is generated by the ECDF normalization rather than chosen: since
    the normalized input is r_t = F(x_t), we have w(r_t) = f(x_t), the marginal
    density of the covariate on its original scale.  The density is estimated
    from quantile spacings of the training column, reusing the same sorted
    values the EmpiricalCDFTransformer is built from.

    Parameters
    ----------
    train_col : (n_tr,) raw values of one covariate from the training split.
    n_grid : number of rank grid points.
    span_frac : half-width of the spacing window as a fraction of n_tr.

    Returns
    -------
    (r_grid, w_grid, dw_dr_grid) : each of length n_grid.
    """
    if span_frac is None:
        span_frac = AD_DENSITY_SPAN_FRAC
    v = np.sort(np.asarray(train_col, dtype=np.float64))
    n = v.size
    assert n > 2, "need at least three training values for a density estimate"
    h = max(1, int(round(span_frac * n)))
    i = np.arange(n)
    lo = np.clip(i - h, 0, n - 1)
    hi = np.clip(i + h, 0, n - 1)
    dv = v[hi] - v[lo]
    dp = (hi - lo) / (n + 1.0)
    dens = np.where(dv > 0.0, dp / np.maximum(dv, 1e-300), 0.0)

    r_grid = (np.arange(n_grid) + 0.5) / n_grid
    q_grid = np.quantile(v, r_grid)
    w_grid = np.interp(q_grid, v, dens)
    dw_dr = np.gradient(w_grid, r_grid)
    return r_grid, w_grid, dw_dr


def _cos_basis(Xt, cols, K):
    """Additive trigonometric sieve: intercept plus sqrt(2) cos(k pi x) terms.

    Orthonormal with respect to the uniform marginals induced by the ECDF
    normalization, which keeps the Gram matrix well conditioned.
    """
    n = Xt.shape[0]
    k = np.arange(1, K + 1)[None, :]
    blocks = [np.ones((n, 1))]
    for c in cols:
        blocks.append(np.sqrt(2.0) * np.cos(k * np.pi * Xt[:, c][:, None]))
    return np.hstack(blocks)


def _cos_basis_deriv(Xt, cols, K, j):
    """Partial derivative of _cos_basis with respect to normalized input j."""
    n = Xt.shape[0]
    k = np.arange(1, K + 1)[None, :]
    blocks = [np.zeros((n, 1))]
    for c in cols:
        if c == j:
            blocks.append(-np.sqrt(2.0) * k * np.pi
                          * np.sin(k * np.pi * Xt[:, c][:, None]))
        else:
            blocks.append(np.zeros((n, K)))
    return np.hstack(blocks)


def _fit_riesz_alpha(Xt_fit, cols, K, j, w_fit, ridge=None):
    """Fit the Riesz representer of h -> E[w_j d_j h] over the cosine sieve.

    Minimizing E[v^2] - 2 E[w_j d_j v] over v = b'alpha has the closed-form
    solution alpha = (B'B/n + ridge I)^-1 mean(w_j * dB), which avoids
    estimating the joint score d_j log p entirely.
    """
    B = _cos_basis(Xt_fit, cols, K)
    dB = _cos_basis_deriv(Xt_fit, cols, K, j)
    G = B.T @ B / B.shape[0]
    if ridge is None:
        ridge = _ridge_for(G)
    m = (w_fit[:, None] * dB).mean(axis=0)
    return np.linalg.solve(G + ridge * np.eye(G.shape[0]), m)


def compute_average_derivatives(kasn_model, X_test_np, feature_names,
                                X_train_np=None, y_test=None, y_test_pred=None,
                                feature_labels=None, nw_bandwidth=None):
    """Density-weighted average derivative with the first-stage correction.

    Estimand (Example 2 / Proposition 2 of the KASN paper):

        mu_j = E[ w_j(Xtil_{t,j}) * d_j theta_0(Xtil_t) ],  w_j = f_j o F_j^-1

    Influence sequence:

        psi_t = w_j d_j thetahat - mu_j + U_t v_j*(Xtil_t)
        v_j*  = -( w_j'(xtil_j) + w_j(xtil_j) d_j log p(xtil) )

    v_j* is not formed from a density estimate.  It is fitted directly as the
    Riesz representer of h -> E[w_j d_j h] over a trigonometric sieve.  The
    sieve is additive across the AD features, so dependence among normalized
    inputs is captured only to the extent it is spanned by that basis; the
    printed moment gap is the diagnostic for whether it is adequate.

    Parameters
    ----------
    kasn_model : trained KASN carrying scaler_X (ECDF) and scaler_y.
    X_test_np : (n_te, d) raw test covariates.
    feature_names : list of str of length d.
    X_train_np : (n_tr, d) raw training covariates, used for the weight and to
        fit the representer out of sample.  Falls back to X_test_np, in which
        case the correction is in-sample and mildly anticonservative.
    y_test, y_test_pred : (n_te,) target and fitted values in original units,
        used to form U_t.  If either is None the correction is skipped.
    feature_labels : override for AD_FEATURE_LABELS.
    nw_bandwidth : Newey-West bandwidth, default floor(n_te^(1/3)).

    Returns
    -------
    dict keyed by column index with mu_hat, se_hat, se_naive, ci bounds, psi,
    w, riesz_gap and nw_bw.
    """
    feat_idx, feat_lab = _resolve_ad_indices(feature_names, feature_labels)
    if not feat_idx:
        print("  [AD] No resolvable AD features, skipping.")
        return {}

    print(f"\n{'='*80}")
    print("AVERAGE DERIVATIVE ESTIMATION  (KASN plug-in, density-weighted)")
    print(f"  Target: {TRAINING_OBJECTIVE}  |  Features: {feat_lab}")
    print(f"  n_te = {len(X_test_np):,}  |  "
          f"NW bandwidth: {nw_bandwidth or 'floor(n^1/3)'}")
    print(f"  Riesz correction: {AD_RIESZ_CORRECTION}  "
          f"(K={AD_RIESZ_N_COS} per feature)")
    if TRAINING_OBJECTIVE == 'log_ck':
        print("  Note: derivatives are w.r.t. log(C/K).  Multiply by "
              "exp(fhat(x)) for C/K-scale sensitivities.")
    print(f"{'='*80}")

    kasn_model.eval(); kasn_model.set_transition(1.0); kasn_model.to(DEVICE)
    amp_enabled = USE_AMP and (DEVICE.type == 'cuda')
    X_scaled = kasn_model.scaler_X.transform(X_test_np).astype(np.float32)
    n_te, d = X_scaled.shape
    assert len(feature_names) == d, "feature_names length does not match X"

    chunk_size = AD_GRAD_CHUNK_SIZE
    print(f"  Gradient chunk size: {chunk_size}  "
          f"({int(np.ceil(n_te / chunk_size))} chunks)")

    grad_scaled_list = []
    for start in range(0, n_te, chunk_size):
        end = min(start + chunk_size, n_te)
        X_chunk = torch.tensor(X_scaled[start:end], dtype=torch.float32,
                               requires_grad=True, device=DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
            y_chunk = kasn_model(X_chunk)
        y_chunk.sum().backward()
        grad_scaled_list.append(X_chunk.grad.detach().cpu().numpy())
        del X_chunk, y_chunk
        gc.collect()
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()

    y_std = float(kasn_model.scaler_y.scale_[0])
    grad = np.concatenate(grad_scaled_list, axis=0) * y_std
    Xt_te = X_scaled.astype(np.float64)

    if X_train_np is None:
        print("  [AD] WARNING: X_train_np not supplied, using the test sample "
              "for the weight and representer (in-sample correction).")
        X_raw_fit = np.asarray(X_test_np, dtype=np.float64)
    else:
        X_raw_fit = np.asarray(X_train_np, dtype=np.float64)
    Xt_fit = kasn_model.scaler_X.transform(X_raw_fit).astype(np.float64)

    resid, theta_hat = None, None
    if AD_RIESZ_CORRECTION and y_test is not None and y_test_pred is not None:
        theta_hat = np.asarray(y_test_pred, dtype=np.float64).ravel()
        resid = np.asarray(y_test, dtype=np.float64).ravel() - theta_hat
        assert resid.size == n_te, "residual length does not match test sample"
    elif AD_RIESZ_CORRECTION:
        print("  [AD] WARNING: y_test/y_test_pred not supplied, reporting naive "
              "standard errors without the first-stage correction.")

    nw_bw = nw_bandwidth if nw_bandwidth is not None else \
            int(np.floor(n_te ** (1.0 / 3.0)))
    print(f"  Newey-West bandwidth: {nw_bw}")

    results = {}
    for j, lab in zip(feat_idx, feat_lab):
        ok, n_dist = _density_admissible(X_raw_fit[:, j])
        if not ok:
            print(f"\n  Feature [{j}] {lab}")
            print(f"    SKIPPED: only {n_dist} distinct training values, so the "
                  f"marginal has atoms and w_j = f_j o F_j^-1 is undefined. "
                  f"The average derivative is not identified for this covariate.")
            results[j] = {'feature': lab, 'mu_hat': np.nan, 'se_hat': np.nan,
                          'se_naive': np.nan, 'ci_lower': np.nan,
                          'ci_upper': np.nan, 'psi': np.zeros(n_te),
                          'w': np.zeros(n_te), 'riesz_gap': np.nan,
                          'nw_bw': nw_bw, 'n_distinct': n_dist,
                          'admissible': False}
            continue
        r_grid, w_grid, _ = _rank_weight_grid(X_raw_fit[:, j])
        w_te = np.interp(Xt_te[:, j], r_grid, w_grid)
        w_fit = np.interp(Xt_fit[:, j], r_grid, w_grid)

        psi_j = w_te * grad[:, j]
        mu_hat = float(psi_j.mean())

        riesz_gap = np.nan
        v_te = np.zeros(n_te, dtype=np.float64)
        if resid is not None:
            alpha = _fit_riesz_alpha(Xt_fit, feat_idx, AD_RIESZ_N_COS, j, w_fit)
            v_te = _cos_basis(Xt_te, feat_idx, AD_RIESZ_N_COS) @ alpha
            lhs = float(np.mean(v_te * theta_hat))
            riesz_gap = abs(lhs - mu_hat) / max(abs(mu_hat), 1e-12)

        psi_full = psi_j - mu_hat
        if resid is not None:
            psi_full = psi_full + resid * v_te

        se_naive = float(np.sqrt(max(_newey_west_variance(psi_j, nw_bw), 0.0)))
        se_hat = float(np.sqrt(max(_newey_west_variance(psi_full, nw_bw), 0.0)))
        ci_lo, ci_hi = mu_hat - 1.96 * se_hat, mu_hat + 1.96 * se_hat

        results[j] = {'feature': lab, 'mu_hat': mu_hat, 'se_hat': se_hat,
                      'se_naive': se_naive, 'ci_lower': ci_lo,
                      'ci_upper': ci_hi, 'psi': psi_full, 'w': w_te,
                      'riesz_gap': riesz_gap, 'nw_bw': nw_bw,
                      'n_distinct': n_dist, 'admissible': True}

        print(f"\n  Feature [{j}] {lab}")
        print(f"    mu_hat = {mu_hat:+.6f}   (weighted, original covariate scale)")
        print(f"    SE     = {se_hat:.6f}   (HAC, with first-stage correction)")
        print(f"    SE     = {se_naive:.6f}   (HAC, naive plug-in)")
        print(f"    95% CI : [{ci_lo:+.6f}, {ci_hi:+.6f}]")
        if np.isfinite(riesz_gap):
            print(f"    mean w = {w_te.mean():.4f}   "
                  f"Riesz moment gap = {riesz_gap:.4f}")
        else:
            print(f"    mean w = {w_te.mean():.4f}")

    print(f"\n{'='*80}\nAVERAGE DERIVATIVE ESTIMATION — COMPLETE\n{'='*80}\n")
    return results


def _lag_profile_targets(feature_names):
    """Group lagged columns by family: {'imp_vol': [(lag, col_index), ...]}.

    Only families actually present in the design matrix are returned, and the
    lags within each family are sorted, so the profile plots read left to right
    as increasing distance into the past.
    """
    import re
    fam = {}
    pat = re.compile(r'^(.*)_lag(\d+)$')
    for j, name in enumerate(feature_names):
        m = pat.match(name)
        if not m:
            continue
        base, lag = m.group(1), int(m.group(2))
        if AD_PROFILE_MAX_LAG is not None and lag > AD_PROFILE_MAX_LAG:
            continue
        fam.setdefault(base, []).append((lag, j))
    for k in fam:
        fam[k].sort()
    return fam


def compute_lag_derivative_profile(kasn_model, X_test_np, feature_names,
                                   X_train_np=None, y_test=None,
                                   y_test_pred=None, nw_bandwidth=None,
                                   output_dir=OUTPUT_DIR):
    """Density-weighted average derivative at every lag, with a profile plot.

    This is the same estimand and the same influence sequence as
    compute_average_derivatives, evaluated at each lagged column rather than at
    a hand-picked subset.  Reading the resulting profile across lags shows how
    the estimated marginal effect of a covariate decays with distance into the
    past, which is the empirical counterpart of the lag structure the sieve is
    allowed to exploit.

    Two efficiency differences from the headline routine, both invisible in the
    estimates.  The network gradient is computed once for all columns, as
    before.  The Riesz representer reuses a single Gram factorisation across
    columns, because the basis B does not depend on which column's derivative
    is being represented; only the moment vector does, and that vector is
    nonzero solely in the block belonging to that column.

    Returns
    -------
    (profile, path) : profile is {family: DataFrame(lag, mu_hat, se_hat,
    se_naive, ci_lower, ci_upper)}; path is the saved PNG or None.
    """
    fam = _lag_profile_targets(feature_names)
    if not fam:
        print("  [AD-profile] No lagged columns in the design matrix, skipping.")
        return {}, None

    n_cols_total = sum(len(v) for v in fam.values())
    print(f"\n{'='*80}")
    print("AVERAGE DERIVATIVE PROFILE ACROSS LAGS")
    print(f"  Families: {sorted(fam)}   columns: {n_cols_total}")
    print(f"  Sieve for the representer: K={AD_PROFILE_RIESZ_N_COS} per column")
    print(f"{'='*80}")

    kasn_model.eval(); kasn_model.set_transition(1.0); kasn_model.to(DEVICE)
    amp_enabled = USE_AMP and (DEVICE.type == 'cuda')
    X_scaled = kasn_model.scaler_X.transform(X_test_np).astype(np.float32)
    n_te = X_scaled.shape[0]

    grads = []
    for start in range(0, n_te, AD_GRAD_CHUNK_SIZE):
        end = min(start + AD_GRAD_CHUNK_SIZE, n_te)
        Xc = torch.tensor(X_scaled[start:end], dtype=torch.float32,
                          requires_grad=True, device=DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_enabled):
            yc = kasn_model(Xc)
        yc.sum().backward()
        grads.append(Xc.grad.detach().cpu().numpy())
        del Xc, yc
        gc.collect()
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()
    grad = np.concatenate(grads, axis=0) * float(kasn_model.scaler_y.scale_[0])
    Xt_te = X_scaled.astype(np.float64)

    X_raw_fit = (np.asarray(X_test_np, dtype=np.float64) if X_train_np is None
                 else np.asarray(X_train_np, dtype=np.float64))
    Xt_fit = kasn_model.scaler_X.transform(X_raw_fit).astype(np.float64)

    resid = theta_hat = None
    if AD_RIESZ_CORRECTION and y_test is not None and y_test_pred is not None:
        theta_hat = np.asarray(y_test_pred, dtype=np.float64).ravel()
        resid = np.asarray(y_test, dtype=np.float64).ravel() - theta_hat

    admis, n_dist_map = {}, {}
    for base, entries in fam.items():
        for lag, j in entries:
            ok, nd = _density_admissible(X_raw_fit[:, j])
            admis[j], n_dist_map[j] = ok, nd
    dropped = {b: [l for l, j in e if not admis[j]] for b, e in fam.items()}
    for b, lags in dropped.items():
        if lags:
            j0 = fam[b][0][1]
            print(f"  [AD-profile] {b}: {len(lags)}/{len(fam[b])} lags dropped "
                  f"({n_dist_map[j0]} distinct training values, marginal has "
                  f"atoms so w_j is undefined)")
    fam = {b: [(l, j) for (l, j) in e if admis[j]] for b, e in fam.items()}
    fam = {b: e for b, e in fam.items() if e}
    if not fam:
        print("  [AD-profile] No admissible lagged columns remain, skipping.")
        return {}, None

    cols = [j for v in fam.values() for (_, j) in v]
    K    = AD_PROFILE_RIESZ_N_COS
    Ginv = None
    if resid is not None:
        B = _cos_basis(Xt_fit, cols, K)
        G = B.T @ B / B.shape[0]
        ridge = _ridge_for(G)
        Gr = G + ridge * np.eye(G.shape[0])
        cond = float(np.linalg.cond(Gr))
        print(f"  Representer sieve: p={G.shape[0]}  ridge={ridge:.3e}  "
              f"cond(G+rI)={cond:.3e}"
              + ("   [ill-conditioned: SEs unreliable]" if cond > 1e8 else ""))
        Ginv = np.linalg.inv(Gr)
        B_te = _cos_basis(Xt_te, cols, K)
        col_pos = {j: i for i, j in enumerate(cols)}
        kk = np.arange(1, K + 1)[None, :]

    nw_bw = (nw_bandwidth if nw_bandwidth is not None
             else int(np.floor(n_te ** (1.0 / 3.0))))

    profile = {}
    for base, entries in sorted(fam.items()):
        rows = []
        for lag, j in entries:
            r_grid, w_grid, _ = _rank_weight_grid(X_raw_fit[:, j])
            w_te   = np.interp(Xt_te[:, j],  r_grid, w_grid)
            psi_j  = w_te * grad[:, j]
            mu_hat = float(psi_j.mean())

            v_te = np.zeros(n_te, dtype=np.float64)
            if resid is not None:
                w_fit = np.interp(Xt_fit[:, j], r_grid, w_grid)
                dB_blk = (-np.sqrt(2.0) * kk * np.pi
                          * np.sin(kk * np.pi * Xt_fit[:, j][:, None]))
                m = np.zeros(Ginv.shape[0])
                s = 1 + col_pos[j] * K
                m[s:s + K] = (w_fit[:, None] * dB_blk).mean(axis=0)
                v_te = B_te @ (Ginv @ m)

            psi_full = psi_j - mu_hat
            if resid is not None:
                psi_full = psi_full + resid * v_te
            se_naive = float(np.sqrt(max(
                _newey_west_variance(psi_j, nw_bw), 0.0)))
            se_hat = float(np.sqrt(max(
                _newey_west_variance(psi_full, nw_bw), 0.0)))
            rows.append({'lag': lag, 'feature': feature_names[j],
                         'mu_hat': mu_hat, 'se_hat': se_hat,
                         'se_naive': se_naive,
                         'n_distinct': n_dist_map[j],
                         'ci_lower': mu_hat - 1.96 * se_hat,
                         'ci_upper': mu_hat + 1.96 * se_hat})
        dfp = pd.DataFrame(rows).sort_values('lag').reset_index(drop=True)
        profile[base] = dfp
        sig = int((np.sign(dfp['ci_lower']) == np.sign(dfp['ci_upper'])).sum())
        print(f"  {base:10s}  lags 1-{dfp['lag'].max():<3d}  "
              f"|mu| max={dfp['mu_hat'].abs().max():.6f} at lag "
              f"{int(dfp.loc[dfp['mu_hat'].abs().idxmax(), 'lag'])}   "
              f"{sig}/{len(dfp)} lags exclude zero")

    csv_path = _out_path('average_derivatives_by_lag', 'csv', output_dir)
    pd.concat([d.assign(family=k) for k, d in profile.items()],
              ignore_index=True).to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    png_path = _plot_lag_profile(profile, output_dir)
    print(f"{'='*80}\n")
    return profile, png_path


def _plot_lag_profile(profile, output_dir=OUTPUT_DIR):
    """One panel per lagged family: mu-hat against lag with a 95% CI band."""
    fams = sorted(profile)
    if not fams:
        return None
    ncol = min(2, len(fams))
    nrow = int(np.ceil(len(fams) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7 * ncol, 4.0 * nrow),
                             squeeze=False)
    for ax, base in zip(axes.ravel(), fams):
        d = profile[base]
        ax.axhline(0.0, color='black', lw=1, alpha=0.6)
        ax.fill_between(d['lag'], d['ci_lower'], d['ci_upper'],
                        alpha=0.25, color='#1f77b4', label='95% CI')
        ax.plot(d['lag'], d['mu_hat'], marker='o', ms=3.5, lw=1.6,
                color='#1f77b4', label=r'$\hat{\mu}$')
        ax.set_title(f'{base}: average derivative by lag',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('lag (trading days)')
        ax.set_ylabel(r'$\hat{\mu}_{j}$  (original covariate scale)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[len(fams):]:
        ax.axis('off')
    fig.suptitle('Density-weighted average derivative across lags '
                 '(HAC CI, first-stage corrected)',
                 fontsize=12, fontweight='bold', y=1.005)
    plt.tight_layout()
    path = _out_path('ad_lag_profile', 'png', output_dir)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def compute_stratified_metrics(df_test, y_true_ck, y_pred_ck, model_name,
                               y_pred_bench=None):
    """Print and return the stratified metrics and the cross-tab.

    Returns (rows, cells): 'rows' holds one record per bucket, 'cells' one
    record per moneyness-by-maturity cell, so everything that reaches the
    console is also recoverable from disk without re-fitting.
    """
    _rows, _cells = [], []
    tdf = df_test.copy()
    tdf['y_true'] = y_true_ck
    tdf['y_pred'] = y_pred_ck
    if y_pred_bench is not None:
        tdf['y_bench'] = y_pred_bench

    def _m(sub):
        yt, yp = sub['y_true'].values, sub['y_pred'].values
        valid  = np.isfinite(yt) & np.isfinite(yp)
        if valid.sum() < 2:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        yt, yp = yt[valid], yp[valid]
        mse = mean_squared_error(yt, yp)
        return (mse, np.sqrt(mse), np.mean(np.abs(yt-yp)),
                r2_score(yt, yp), np.mean(np.abs((yt-yp)/yt))*100)

    print(f"\n{'='*70}\nSTRATIFIED METRICS — {model_name}  (C/K space)\n{'='*70}")
    for title, buckets, col in [
            ("BY MONEYNESS BUCKET", ['OTM','ATM','ITM'], 'mono_bucket'),
            ("BY MATURITY BUCKET",  ['Short','Medium','Long'], 'ttm_bucket')]:
        print(f"\n{'─'*70}\n{title}\n{'─'*70}")
        for b in buckets:
            sub = tdf[tdf[col] == b]
            if not len(sub): continue
            mse, rmse, mae, r2, mape = _m(sub)
            if not np.isfinite(mse):
                print(f"  {b:<6} n={len(sub):>8,}  (no valid predictions)")
                continue
            print(f"  {b:<6} n={len(sub):>8,}  MSE={mse:.8f}  RMSE={rmse:.6f}  "
                  f"MAE={mae:.6f}  R²={r2:.6f}  MAPE={mape:.2f}%")
            _rows.append({'method': model_name, 'dimension': col, 'bucket': b,
                          'n': len(sub), 'mse': mse, 'rmse': rmse, 'mae': mae,
                          'r2': r2, 'mape': mape})

    if y_pred_bench is not None:
        print(f"\n{'─'*70}")
        print(f"CROSS-TAB: RMSE ratio  (model / BS_lagged; <1 → model better)")
        print(f"{'─'*70}")
        print(f"{'':>10}" + "".join(f"{'Short':>12}{'Medium':>12}{'Long':>12}"))
        for mono in ['OTM', 'ATM', 'ITM']:
            row = f"{mono:<10}"
            for ttm in ['Short', 'Medium', 'Long']:
                mask = (tdf['mono_bucket'] == mono) & (tdf['ttm_bucket'] == ttm)
                cell = tdf[mask]
                if len(cell) < 2:
                    row += f"{'n<2':>12}"; continue
                vm = np.isfinite(cell['y_true'].values) & np.isfinite(cell['y_pred'].values)
                vb = np.isfinite(cell['y_true'].values) & np.isfinite(cell['y_bench'].values)
                if vm.sum() < 2 or vb.sum() < 2:
                    row += f"{'n<2':>12}"; continue
                rmse_m = np.sqrt(mean_squared_error(cell['y_true'].values[vm],
                                                    cell['y_pred'].values[vm]))
                rmse_b = np.sqrt(mean_squared_error(cell['y_true'].values[vb],
                                                    cell['y_bench'].values[vb]))
                ratio  = rmse_m / rmse_b if rmse_b > 0 else np.nan
                row   += f"{ratio:>12.4f}" if np.isfinite(ratio) else f"{'n/a':>12}"
                _cells.append({'method': model_name, 'mono_bucket': mono,
                               'ttm_bucket': ttm, 'n': len(cell),
                               'rmse_model': rmse_m, 'rmse_benchmark': rmse_b,
                               'rmse_ratio': ratio,
                               'r2_model': r2_score(cell['y_true'].values[vm],
                                                    cell['y_pred'].values[vm])})
            print(row)
    else:
        print(f"\n{'─'*70}\nCROSS-TAB: Test R²  (moneyness × maturity) — C/K\n{'─'*70}")
        print(f"{'':>10}" + "".join(f"{'Short':>12}{'Medium':>12}{'Long':>12}"))
        for mono in ['OTM', 'ATM', 'ITM']:
            row = f"{mono:<10}"
            for ttm in ['Short', 'Medium', 'Long']:
                cell  = tdf[(tdf['mono_bucket']==mono) & (tdf['ttm_bucket']==ttm)]
                valid = np.isfinite(cell['y_true'].values) & np.isfinite(cell['y_pred'].values)
                if valid.sum() > 1:
                    _r2c = r2_score(cell['y_true'].values[valid],
                                    cell['y_pred'].values[valid])
                    row += f"{_r2c:>12.4f}"
                    _cells.append({'method': model_name, 'mono_bucket': mono,
                                   'ttm_bucket': ttm, 'n': len(cell),
                                   'rmse_model': np.nan,
                                   'rmse_benchmark': np.nan,
                                   'rmse_ratio': np.nan, 'r2_model': _r2c})
                else:
                    row += f"{'n<2':>12}"
            print(row)
    return _rows, _cells

def _fill_nan_nn(grid, row_centers, col_centers):
    if not np.any(np.isnan(grid)): return grid
    R, C       = np.meshgrid(row_centers, col_centers, indexing='ij')
    known_mask = np.isfinite(grid)
    if not np.any(known_mask): return grid
    try:
        from scipy.interpolate import griddata
        pts    = np.column_stack([R[known_mask], C[known_mask]])
        vals   = grid[known_mask]
        all_pt = np.column_stack([R.ravel(), C.ravel()])
        return griddata(pts, vals, all_pt, method='nearest').reshape(grid.shape)
    except ImportError:
        import pandas as _pd
        df = _pd.DataFrame(grid)
        df = df.ffill(axis=0).bfill(axis=0).ffill(axis=1).bfill(axis=1)
        return df.values

def plot_iv_surface(df_test, kasn_result=None, output_dir=OUTPUT_DIR):
    import warnings; warnings.filterwarnings('ignore')
    n_te = len(df_test)

    auto_bins = max(3, int(np.sqrt(n_te / max(1, MIN_IV_SURFACE_OBS_PER_CELL))))
    n_mono    = min(IV_SURFACE_MONO_BINS, auto_bins)
    n_ttm     = min(IV_SURFACE_TTM_BINS,  auto_bins)

    show_kasn = (kasn_result is not None
                 and kasn_result.get('y_test_pred') is not None
                 and TRAINING_OBJECTIVE == 'asl')

    print(f"\n{'='*70}")
    print(f"GENERATING IMPLIED VOLATILITY SURFACE  (backend={PLOT_BACKEND})")
    print(f"  n_te={n_te:,}  grid={n_mono}×{n_ttm}"
          + (f"  [market + KASN estimated]" if show_kasn else "  [market only]"))
    print(f"{'='*70}")

    mono_edges   = np.linspace(df_test['moneyness'].min(),
                               df_test['moneyness'].max(), n_mono + 1)
    ttm_edges    = np.linspace(df_test['ttm_days'].min(),
                               df_test['ttm_days'].max(),  n_ttm + 1)
    mono_centers = 0.5 * (mono_edges[:-1] + mono_edges[1:])
    ttm_centers  = 0.5 * (ttm_edges[:-1]  + ttm_edges[1:])
    mono_idx     = np.clip(np.digitize(df_test['moneyness'].values,
                                       mono_edges) - 1, 0, n_mono-1)
    ttm_idx      = np.clip(np.digitize(df_test['ttm_days'].values,
                                       ttm_edges)  - 1, 0, n_ttm-1)

    def _make_grid(values):
        grid = np.full((n_mono, n_ttm), np.nan)
        for i in range(n_mono):
            for j in range(n_ttm):
                mask = (mono_idx == i) & (ttm_idx == j)
                if mask.sum() > 0:
                    grid[i, j] = np.median(values[mask])
        return _fill_nan_nn(grid, mono_centers, ttm_centers)

    market_grid = _make_grid(df_test['imp_vol'].values)

    kasn_grid = None
    if show_kasn:
        preds = kasn_result['y_test_pred']
        kasn_grid = _make_grid(preds)

    filled = np.sum(np.isfinite(market_grid))
    print(f"  Market grid: {filled}/{n_mono*n_ttm} cells filled "
          f"({filled/(n_mono*n_ttm)*100:.0f}%)")
    if kasn_grid is not None:
        filled_k = np.sum(np.isfinite(kasn_grid))
        print(f"  KASN grid:  {filled_k}/{n_mono*n_ttm} cells filled "
              f"({filled_k/(n_mono*n_ttm)*100:.0f}%)")

    MONO, TTM = np.meshgrid(mono_centers, ttm_centers, indexing='ij')

    if PLOT_BACKEND == 'plotly':
        _iv_surface_plotly(MONO, TTM, market_grid, kasn_grid,
                           mono_centers, ttm_centers, output_dir)
    else:
        _iv_surface_mpl(MONO, TTM, market_grid, kasn_grid, output_dir)

def _iv_surface_mpl(MONO, TTM, market_grid, kasn_grid, output_dir):
    from mpl_toolkits.mplot3d import Axes3D
    n_panels = 2 if kasn_grid is not None else 1
    fig      = plt.figure(figsize=(7 * n_panels + 3, 7))

    vmin = np.nanmin(market_grid)
    vmax = np.nanmax(market_grid)
    if kasn_grid is not None:
        vmin = min(vmin, np.nanmin(kasn_grid))
        vmax = max(vmax, np.nanmax(kasn_grid))

    def _surf(ax, Z, title, cmap):
        if not np.any(np.isfinite(Z)):
            ax.set_title(f'{title}\n(no data)'); return
        surf = ax.plot_surface(MONO, TTM, Z, cmap=cmap,
                               vmin=vmin, vmax=vmax,
                               alpha=0.85, linewidth=0, antialiased=True)
        ax.set_xlabel('S/K',     labelpad=8, fontsize=9)
        ax.set_ylabel('TTM (d)', labelpad=8, fontsize=9)
        ax.set_zlabel('σ_imp',   labelpad=8, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_zlim(max(0, vmin - 0.005), vmax + 0.005)
        fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.1, label='σ_imp')

    ax1 = fig.add_subplot(1, n_panels, 1, projection='3d')
    _surf(ax1, market_grid, 'Market IV Surface', 'viridis')

    if kasn_grid is not None:
        ax2 = fig.add_subplot(1, n_panels, 2, projection='3d')
        _surf(ax2, kasn_grid, 'KASN Estimated IV Surface', 'plasma')

    fig.suptitle('Implied Volatility Surface — SPX Options (Test Set)',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = _out_path('iv_surface', 'png', output_dir)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")

def _iv_surface_plotly(MONO, TTM, market_grid, kasn_grid,
                        mono_centers, ttm_centers, output_dir):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("  [plotly] Not installed — falling back to matplotlib")
        _iv_surface_mpl(MONO, TTM, market_grid, kasn_grid, output_dir)
        return

    n_cols   = 2 if kasn_grid is not None else 1
    titles   = ['Market IV Surface']
    if kasn_grid is not None:
        titles.append('KASN Estimated IV Surface')

    vmin = float(np.nanmin(market_grid))
    vmax = float(np.nanmax(market_grid))
    if kasn_grid is not None:
        vmin = min(vmin, float(np.nanmin(kasn_grid)))
        vmax = max(vmax, float(np.nanmax(kasn_grid)))
    cmin, cmax = vmin, vmax

    fig = make_subplots(
        rows=1, cols=n_cols,
        specs=[[{'type': 'surface'}] * n_cols],
        subplot_titles=titles,
        horizontal_spacing=0.05)

    axis_cfg = dict(backgroundcolor='rgb(245,245,245)',
                    gridcolor='white', showbackground=True)
    scene    = dict(xaxis=dict(title='S/K',     **axis_cfg),
                    yaxis=dict(title='TTM (d)',  **axis_cfg),
                    zaxis=dict(title='σ_imp',    **axis_cfg))

    common = dict(
        x=mono_centers, y=ttm_centers,
        cmin=cmin, cmax=cmax,
        showscale=True,
        contours=dict(z=dict(show=True, usecolormap=True,
                              highlightcolor='white', project_z=True)))

    fig.add_trace(
        go.Surface(z=market_grid.T, colorscale='Viridis', name='Market',
                   colorbar=dict(x=0.44 if n_cols == 2 else 0.9,
                                 len=0.75, title='σ_imp'),
                   **common),
        row=1, col=1)

    if kasn_grid is not None:
        fig.add_trace(
            go.Surface(z=kasn_grid.T, colorscale='Plasma', name='KASN',
                       colorbar=dict(x=1.00, len=0.75, title='σ_imp'),
                       **common),
            row=1, col=2)

    layout = dict(
        title='Implied Volatility Surface — SPX Options (Test Set)',
        scene=scene,
        template='plotly_white',
        margin=dict(l=0, r=0, t=60, b=0),
        height=600)
    if n_cols == 2:
        layout['scene2'] = scene
    fig.update_layout(**layout)

    html_path = _out_path('iv_surface', 'html', output_dir)
    fig.write_html(html_path)
    print(f"  Saved: {html_path}")

    if PLOTLY_EXPORT_PNG:
        try:
            png_path = html_path.replace('.html', '.png')
            fig.write_image(png_path, scale=2)
            print(f"  Saved: {png_path}")
        except Exception as e:
            print(f"  [plotly PNG] kaleido not available — {e}")

def generate_comparison_plots(results_ck, df_test, y_test_ck,
                               output_dir=OUTPUT_DIR):
    if 'kasn' not in results_ck or 'bs_lagged' not in results_ck:
        print("  Skipping plots: KASN or BS_lagged not available"); return

    yk = results_ck['kasn']['y_test_pred']
    yb = results_ck['bs_lagged']['y_test_pred']
    print("\n" + "="*70 + "\nGENERATING COMPARISON PLOTS  (C/K space)\n" + "="*70)

    plot_df = df_test.copy()
    plot_df['y_true'] = y_test_ck; plot_df['yk'] = yk; plot_df['yb'] = yb

    if PLOT_BACKEND == 'plotly':
        _comparison_plots_plotly(plot_df, y_test_ck, yk, yb, df_test, output_dir)
    else:
        _comparison_plots_mpl(plot_df, y_test_ck, yk, yb, df_test, output_dir)

def _comparison_plots_mpl(plot_df, y_test_ck, yk, yb, df_test, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    fig.suptitle('C/K vs. Moneyness S/K', fontsize=14, fontweight='bold')
    for idx, mat in enumerate(['Short', 'Medium', 'Long']):
        ax  = axes[idx]
        sub = plot_df[plot_df['ttm_bucket'] == mat].sort_values('moneyness')
        if not len(sub): ax.set_title(f'{mat} (no data)'); continue
        ax.scatter(sub['moneyness'], sub['y_true'], alpha=0.3, s=8,
                   color='black', label='Market')
        ax.plot(sub['moneyness'], sub['yk'], lw=2, color='#d62728', label='KASN')
        ax.plot(sub['moneyness'], sub['yb'], lw=2, color='#1f77b4',
                ls='--', label='BS (lagged)')
        r2k = r2_score(sub['y_true'], sub['yk'])
        r2b = r2_score(sub['y_true'], sub['yb'])
        ax.text(0.05, 0.95, f'R² KASN={r2k:.4f}\nR² BS={r2b:.4f}',
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(boxstyle='round', fc='white', alpha=0.7))
        ax.set_xlabel('S/K'); ax.set_title(f'{mat} (n={len(sub):,})')
        if idx == 0: ax.set_ylabel('C/K')
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p1 = _out_path('smile_by_maturity', 'png', output_dir)
    fig.savefig(p1, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"  Saved: {p1}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (yp, lbl, col) in zip(axes, [
            (yk, 'KASN', '#d62728'), (yb, 'BS (lagged)', '#1f77b4')]):
        resid = yp - y_test_ck
        ax.axhline(0, color='black', lw=1, alpha=0.5)
        ax.scatter(df_test['moneyness'], resid, alpha=0.3, s=8, c=col)
        ax.axhline(resid.mean(), color=col, ls='--', lw=1.5,
                   label=f'Mean={resid.mean():.5f}')
        ax.set_xlabel('S/K'); ax.set_ylabel('Pred − True (C/K)')
        ax.set_title(f'{lbl} Residuals'); ax.legend(); ax.grid(True, alpha=0.3)
    fig.suptitle('Residuals vs. Moneyness (C/K space)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    p2 = _out_path('residuals', 'png', output_dir)
    fig.savefig(p2, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"  Saved: {p2}")

def _comparison_plots_plotly(plot_df, y_test_ck, yk, yb, df_test, output_dir):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("  [plotly] Not installed — falling back to matplotlib")
        _comparison_plots_mpl(plot_df, y_test_ck, yk, yb, df_test, output_dir)
        return

    mats = ['Short', 'Medium', 'Long']
    fig1 = make_subplots(rows=1, cols=3,
                         subplot_titles=[f'{m} maturity' for m in mats],
                         shared_yaxes=True)
    for idx, mat in enumerate(mats, start=1):
        sub = plot_df[plot_df['ttm_bucket'] == mat].sort_values('moneyness')
        if not len(sub): continue
        r2k = r2_score(sub['y_true'], sub['yk'])
        r2b = r2_score(sub['y_true'], sub['yb'])
        fig1.add_trace(go.Scattergl(x=sub['moneyness'], y=sub['y_true'],
                       mode='markers', marker=dict(size=3, color='black', opacity=0.3),
                       name='Market', showlegend=(idx==1)), row=1, col=idx)
        fig1.add_trace(go.Scatter(x=sub['moneyness'], y=sub['yk'], mode='lines',
                       line=dict(color='#d62728', width=2),
                       name=f'KASN (R²={r2k:.3f})', showlegend=(idx==1)),
                       row=1, col=idx)
        fig1.add_trace(go.Scatter(x=sub['moneyness'], y=sub['yb'], mode='lines',
                       line=dict(color='#1f77b4', width=2, dash='dash'),
                       name=f'BS lagged (R²={r2b:.3f})', showlegend=(idx==1)),
                       row=1, col=idx)
    fig1.update_layout(title='C/K vs. Moneyness (by maturity)',
                       template='plotly_white', height=450,
                       legend=dict(orientation='h', yanchor='bottom', y=1.02))
    fig1.update_xaxes(title_text='S/K')
    fig1.update_yaxes(title_text='C/K', col=1)
    p1 = _out_path('smile_by_maturity', 'html', output_dir)
    fig1.write_html(p1); print(f"  Saved: {p1}")
    if PLOTLY_EXPORT_PNG:
        try: fig1.write_image(p1.replace('.html','.png'), scale=2)
        except Exception: pass

    fig2 = make_subplots(rows=1, cols=2,
                         subplot_titles=['KASN Residuals', 'BS (lagged) Residuals'])
    for ci, (yp, lbl, clr) in enumerate(
            [(yk, 'KASN', '#d62728'), (yb, 'BS (lagged)', '#1f77b4')], start=1):
        resid = yp - y_test_ck
        fig2.add_trace(go.Scattergl(x=df_test['moneyness'], y=resid,
                       mode='markers', marker=dict(size=3, color=clr, opacity=0.4),
                       name=lbl, showlegend=False), row=1, col=ci)
        fig2.add_hline(y=0, line_dash='solid', line_color='black',
                       line_width=1, row=1, col=ci)
        fig2.add_hline(y=resid.mean(), line_dash='dash', line_color=clr,
                       annotation_text=f'Mean={resid.mean():.5f}',
                       annotation_position='top right', row=1, col=ci)
    fig2.update_layout(title='Residuals vs. Moneyness (C/K)',
                       template='plotly_white', height=450)
    fig2.update_xaxes(title_text='S/K')
    fig2.update_yaxes(title_text='Pred − True (C/K)', col=1)
    p2 = _out_path('residuals', 'html', output_dir)
    fig2.write_html(p2); print(f"  Saved: {p2}")
    if PLOTLY_EXPORT_PNG:
        try: fig2.write_image(p2.replace('.html','.png'), scale=2)
        except Exception: pass

def options_pricing_analysis():
    t0 = time.time()
    print(f"\n{'='*80}\nOPTIONS PRICING ANALYSIS\n{'='*80}")

    _en = sorted(enabled_models())
    _off = sorted(set(ALL_MODELS) - set(_en))
    print(f"  Models enabled: {_en}")
    if _off:
        print(f"  Models disabled: {_off}   "
              f"(RUN_ONLY={globals().get('RUN_ONLY')}, "
              f"RUN_EXCEPT={globals().get('RUN_EXCEPT')})")

    X, y, df, feature_names = load_options_data()
    n, d = X.shape
    print(f"\nFinal dataset: n={n:,} obs, d={d} features")

    X_train, X_val, X_test, y_train, y_val, y_test = chronological_split(X, y)
    df_b    = assign_buckets(df)
    n_train = len(y_train); n_val = len(y_val)
    df_test = df_b.iloc[n_train+n_val:].copy().reset_index(drop=True)

    y_test_ck = df_test['y_norm'].values
    df_train_b = df_b.iloc[:n_train].copy().reset_index(drop=True)
    df_val_b   = df_b.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
    y_train_ck = df_train_b['y_norm'].values
    y_val_ck   = df_val_b['y_norm'].values

    asl_delta = (TRAINING_OBJECTIVE == 'asl' and ASL_TARGET_MODE == 'delta')
    if asl_delta:
        _anc = df_b['_asl_anchor'].values.astype(np.float64)
        anchors = {'train': _anc[:n_train],
                   'val':   _anc[n_train:n_train + n_val],
                   'test':  _anc[n_train + n_val:]}
        levels  = {'train': anchors['train'] + y_train,
                   'val':   anchors['val']   + y_val,
                   'test':  anchors['test']  + y_test}
        assert len(anchors['test']) == len(y_test), "anchor/target misalignment"
        assert np.allclose(levels['test'],
                           df_test['imp_vol'].values), \
            "recovered test levels do not reproduce imp_vol"
        print(f"  ASL delta mode: anchors aligned, level recovery verified "
              f"(test sigma range [{levels['test'].min():.4f}, "
              f"{levels['test'].max():.4f}])")
    else:
        anchors = levels = None

    print(f"Test set: {len(df_test):,} rows  |  "
          f"C/K range: [{y_test_ck.min():.6f}, {y_test_ck.max():.4f}]")

    if MONITOR_EVAL_R2:
        set_eval_monitor(X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test,
                         anchor_val=(anchors['val'] if asl_delta else None),
                         anchor_test=(anchors['test'] if asl_delta else None),
                         active=True)

    all_results = {}

    if RUN_RW:
        rw_res = train_rw_model(X_train, y_train, X_val, y_val,
                                X_test, y_test, feature_names, lag=RW_LAG)
        if rw_res is not None: all_results['rw'] = rw_res
    else:
        print(f"\n{'='*80}\nRANDOM WALK — SKIPPED (RUN_RW=False)\n{'='*80}")

    kasn_weights_train = None
    if TRAINING_OBJECTIVE in ('ck_vega', 'ck_mono'):
        df_b_r   = df_b.reset_index(drop=True)
        df_tr    = df_b_r.iloc[:n_train].reset_index(drop=True)
        kasn_weights_train = compute_sample_weights(df_tr)
        print(f"\n  KASN sample weights ({TRAINING_OBJECTIVE}):")
        print(f"    n_train={n_train:,}  "
              f"mean={kasn_weights_train.mean():.4f}  "
              f"std={kasn_weights_train.std():.4f}  "
              f"p1={np.percentile(kasn_weights_train,1):.3f}  "
              f"p99={np.percentile(kasn_weights_train,99):.3f}")

    needs_selection = model_enabled('kasn') and any(v is None for v in [
        KASN_GROUP_LASSO_REG_SCALE, KASN_WIDTH,
        KASN_GAMMA, KASN_LR, KASN_BATCH_SIZE])
    if model_enabled('kasn') and not needs_selection:
        print(f"\n  [HP] every KASN hyperparameter is pinned "
              f"(gamma={KASN_GAMMA}, lr={KASN_LR}, bs={KASN_BATCH_SIZE}, "
              f"gl={KASN_GROUP_LASSO_REG_SCALE}, W={KASN_WIDTH}); "
              f"skipping selection and fitting directly.")

    hp_log = []
    if needs_selection:
        _mon_saved = _EVAL_MONITOR
        if not MONITOR_IN_HP_SEARCH:
            clear_eval_monitor()
        try:
            sel_gl, sel_w, sel_gamma, sel_lr, sel_bs, sel_t, hp_log = \
                select_kasn_hyperparams(X_train, y_train, X_val, y_val,
                                        n_samples=n_train,
                                        sample_weights=kasn_weights_train)
        finally:
            globals()['_EVAL_MONITOR'] = _mon_saved
    else:
        sel_gl, sel_w, sel_gamma = (KASN_GROUP_LASSO_REG_SCALE,
                                     KASN_WIDTH, KASN_GAMMA)
        sel_lr, sel_bs, sel_t    = KASN_LR, KASN_BATCH_SIZE, 0.0

    if model_enabled('kasn'):
        all_results['kasn'] = train_kasn_model(
            X_train, y_train, X_val, y_val, X_test, y_test,
            group_lasso_reg_scale=sel_gl, kasn_width=sel_w,
            kasn_gamma=sel_gamma, kasn_lr=sel_lr, kasn_batch_size=sel_bs,
            selection_time=sel_t,
            sample_weights=kasn_weights_train,
            hp_log=hp_log)
    else:
        print(f"\n{'='*80}\nKASN \u2014 SKIPPED (not in enabled models)\n{'='*80}")

    gc.collect()
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()

    if model_enabled('slfn'):
        all_results['slfn'] = train_slfn_model(
            X_train, y_train, X_val, y_val, X_test, y_test)
    else:
        print(f"\n{'='*80}\nSLFN \u2014 SKIPPED (not in enabled models)\n{'='*80}")

    gc.collect()
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()

    if RUN_PPR:
        ppr_res = train_ppr_model(X_train, y_train, X_val, y_val, X_test, y_test)
        if ppr_res is not None: all_results['ppr'] = ppr_res
    else:
        print(f"\n{'='*80}\nPPR — SKIPPED (RUN_PPR=False)\n{'='*80}")

    if RUN_DNN:
        gc.collect()
        if DEVICE.type == 'cuda': torch.cuda.empty_cache()
        dnn_res = train_dnn_model(X_train, y_train, X_val, y_val, X_test, y_test)
        if dnn_res is not None: all_results['dnn'] = dnn_res
    else:
        print(f"\n{'='*80}\nFARRELL DNN — SKIPPED (RUN_DNN=False)\n{'='*80}")

    if model_enabled('lasso'):
        all_results['lasso'] = train_lasso_model(
            X_train, y_train, X_val, y_val, X_test, y_test)
    else:
        print(f"\n{'='*80}\nLASSO \u2014 SKIPPED (not in enabled models)\n{'='*80}")

    if RUN_GAM:
        gam_res = train_gam_model(X_train, y_train, X_val, y_val, X_test, y_test)
        if gam_res is not None: all_results['gam'] = gam_res
    else:
        print(f"\n{'='*80}\nGAM — SKIPPED (RUN_GAM=False)\n{'='*80}")

    _bs_blocks = dict(df_train=df_train_b, y_train_ck=y_train_ck,
                      df_val=df_val_b, y_val_ck=y_val_ck)
    if model_enabled('bs_realized'):
        all_results['bs_realized'] = train_bs_realized_model(
            df_test=df_test, y_test_ck=y_test_ck, **_bs_blocks)
    if model_enabled('bs_lagged'):
        all_results['bs_lagged'] = train_bs_lagged_model(
            df_test=df_test, y_test_ck=y_test_ck, **_bs_blocks)

    if RUN_BS_LAGGED_IV:
        _bs_iv = train_bs_lagged_iv_model(df_test=df_test,
                                          y_test_ck=y_test_ck, lag=1,
                                          **_bs_blocks)
        if _bs_iv is not None:
            all_results['bs_lagged_iv'] = _bs_iv

    BS_METHODS = {'bs_realized', 'bs_lagged', 'bs_lagged_iv'}

    if asl_delta:
        print(f"\n{'='*80}")
        print("ASL DELTA MODE: RECOVERING LEVELS  sigma-hat_t = sigma_(t-1) "
              "+ Delta-sigma-hat_t")
        print(f"{'='*80}")
        print(f"  {'method':12s} {'R2 (delta space)':>18s} "
              f"{'R2 (IV level)':>15s}")
        for method, res in all_results.items():
            if res is None or method in BS_METHODS: continue
            for split in ('train', 'val', 'test'):
                key = f'y_{split}_pred'
                if res.get(key) is None: continue
                pred_delta = np.asarray(res[key], dtype=np.float64)
                res[f'{key}_train_space'] = pred_delta
                res[f'{split}_mse_delta'] = res.get(f'{split}_mse')
                res[f'{split}_r2_delta']  = res.get(f'{split}_r2')
                pred_level = anchors[split] + pred_delta
                res[key] = pred_level
                res[f'{split}_mse'] = float(mean_squared_error(
                    levels[split], pred_level))
                res[f'{split}_r2'] = float(r2_score(
                    levels[split], pred_level))
            print(f"  {method:12s} {res.get('test_r2_delta', float('nan')):18.4f} "
                  f"{res.get('test_r2', float('nan')):15.4f}")
        print("  Note: all downstream metrics, DM tests, C/K conversion and "
              "hedging now use recovered levels.")

    if TRAINING_OBJECTIVE == 'asl':
        _r_series_asl = load_rate_data(DATA_DIR, RATE_FILE)
        df_test_r_asl = _merge_rates(df_test.copy().reset_index(drop=True),
                                     _r_series_asl)
        print(f"\n{'='*80}")
        print("ASL1998: CONVERTING σ_imp PREDICTIONS → C/K VIA BLACK-SCHOLES")
        print(f"{'='*80}")
        for method, res in all_results.items():
            if method in BS_METHODS or res is None: continue
            print(f"  Converting {method.upper()}...", end=' ', flush=True)
            ck_te = _sigma_to_ck_fast(res['y_test_pred'], df_test_r_asl)
            res['y_test_pred_ck'] = ck_te
            valid  = np.isfinite(ck_te) & np.isfinite(y_test_ck)
            if valid.sum() > 1:
                res['test_mse_ck'] = mean_squared_error(
                    y_test_ck[valid], ck_te[valid])
                res['test_r2_ck']  = r2_score(
                    y_test_ck[valid], ck_te[valid])
                print(f"R²_CK={res['test_r2_ck']:.4f}  "
                      f"(R²_IV={res['test_r2']:.4f})")
            else:
                print("(no valid BS-inverted values)")

        def _get_ck_pred(method, res):
            if method in BS_METHODS: return res['y_test_pred']
            return res.get('y_test_pred_ck')

        y_eval = y_test_ck

    else:
        def _get_ck_pred(method, res):
            if method in BS_METHODS:
                return res['y_test_pred']
            return back_transform(res['y_test_pred'])

        y_eval = y_test

        for method, res in all_results.items():
            if method in BS_METHODS or res is None: continue
            ck_pred = _get_ck_pred(method, res)
            valid   = np.isfinite(ck_pred) & np.isfinite(y_test_ck)
            if valid.sum() > 1:
                res['test_mse_ck'] = mean_squared_error(
                    y_test_ck[valid], ck_pred[valid])
                res['test_r2_ck']  = r2_score(
                    y_test_ck[valid], ck_pred[valid])

    print(f"\n{'='*80}\nCOMPARISON  "
          f"(training space: {TRAINING_OBJECTIVE})\n{'='*80}")
    if TRAINING_OBJECTIVE == 'asl':
        print("  (MSE/R² in σ_imp space for statistical models; "
              "C/K space for BS benchmarks)")
    print(f"{'Method':<15} {'Train MSE':<14} {'Train R²':<12} "
          f"{'Val MSE':<14} {'Val R²':<12} {'Test MSE':<14} {'Test R²':<10}")
    print("-"*100)
    for m, r in all_results.items():
        if r is None: continue
        print(f"{m.upper():<15} {r['train_mse']:<14.8f} {r['train_r2']:<12.6f} "
              f"{r['val_mse']:<14.8f} {r['val_r2']:<12.6f} "
              f"{r['test_mse']:<14.8f} {r['test_r2']:<10.6f}")

    print(f"\n{'='*80}\nCOMPARISON  (C/K evaluation space)\n{'='*80}")
    if TRAINING_OBJECTIVE == 'asl':
        print("  Note: BS inversion compresses differences — IV metrics above "
              "are more informative.")
    print(f"{'Method':<15} {'Test MSE_CK':<16} {'Test R²_CK':<12}")
    print("-"*44)
    for m, r in all_results.items():
        if r is None: continue
        if m in BS_METHODS:
            te_mse, te_r2 = r['test_mse'], r['test_r2']
        else:
            te_mse = r.get('test_mse_ck', np.nan)
            te_r2  = r.get('test_r2_ck',  np.nan)
        print(f"{m.upper():<15} {te_mse:<16.8f} {te_r2:<12.6f}")

    print(f"\n{'Method':<15} {'Active Params':<25} "
          f"{'Fit (s)':>10} {'Sel (s)':>10} {'Total (s)':>10}")
    print("-"*75)
    for method, res in all_results.items():
        if res is None: continue
        ft = res.get('fit_time', np.nan); st = res.get('selection_time', 0.0)
        if method == 'kasn':
            a, t = res['active_edges'], res['total_edges']
            cap  = f"{a}/{t} ({a/t*100:.1f}%)"
        elif method == 'slfn':
            a, t = res['active_units'], res['hidden_dim']
            cap  = f"{a}/{t} ({a/t*100:.1f}%)"
        elif method == 'dnn':
            cap = f"{res['total_params']} params"
        elif method == 'lasso':
            a, t = res['nonzero_coefs'], res['total_features']
            cap  = f"{a}/{t} ({a/t*100:.1f}%)"
        elif method == 'gam':
            cap = f"EDF={res.get('edf','?')}"
        elif method == 'ppr':
            cap = f"r={res.get('selected_r','?')} terms"
        else:
            cap = "1 (vol)"
        print(f"{method.upper():<15} {cap:<25} {ft:>10.2f} {st:>10.2f} {ft+st:>10.2f}")

    _bench_pred_for_ratio = (all_results['bs_lagged']['y_test_pred']
                             if all_results.get('bs_lagged') is not None
                             else None)
    _strat_rows, _strat_cells = [], []
    for method, res in all_results.items():
        if res is None: continue
        ck_pred = _get_ck_pred(method, res)
        if ck_pred is not None:
            bench = (_bench_pred_for_ratio
                     if method not in {'bs_lagged'} else None)
            _r, _c = compute_stratified_metrics(df_test, y_test_ck, ck_pred,
                                                method.upper(),
                                                y_pred_bench=bench)
            _strat_rows += _r; _strat_cells += _c
    if _strat_rows:
        pd.DataFrame(_strat_rows).assign(seed=SEED, run_id=RUN_ID).to_csv(
            _out_path('stratified_metrics', 'csv'), index=False)
        print(f"\n  Stratified metrics saved: "
              f"{_out_path('stratified_metrics', 'csv')}")
    if _strat_cells:
        pd.DataFrame(_strat_cells).assign(seed=SEED, run_id=RUN_ID).to_csv(
            _out_path('crosstab_rmse', 'csv'), index=False)
        print(f"  Cross-tabs saved: {_out_path('crosstab_rmse', 'csv')}")

    _pred = pd.DataFrame({'y_true_ck': y_test_ck})
    for _c in ('optionroot', 'quotedate', 'moneyness', 'ttm_days', 'strike',
               'underlying_last', 'imp_vol', 'mono_bucket', 'ttm_bucket'):
        if _c in df_test.columns:
            _pred[_c] = df_test[_c].values
    for method, res in all_results.items():
        if res is None: continue
        _p = _get_ck_pred(method, res)
        if _p is not None and len(_p) == len(_pred):
            _pred[f'pred_{method}'] = np.asarray(_p, dtype=np.float64)
    _pred.to_csv(_out_path('test_predictions', 'csv'), index=False)
    print(f"  Test predictions saved: {_out_path('test_predictions', 'csv')}")

    results_ck = {m: {'y_test_pred': _get_ck_pred(m, r)}
                  for m, r in all_results.items() if r is not None}
    generate_comparison_plots(results_ck, df_test, y_test_ck, OUTPUT_DIR)

    if PLOT_IV_SURFACE:
        _kasn_for_iv = (all_results.get('kasn')
                        if TRAINING_OBJECTIVE == 'asl' else None)
        plot_iv_surface(df_test,
                       kasn_result=_kasn_for_iv,
                       output_dir=OUTPUT_DIR)

    dm_results = run_dm_tests(all_results, y_test_ck, _get_ck_pred)
    if dm_results:
        pd.DataFrame([dict(method=m, benchmark=DM_BENCHMARK, **v)
                      for m, v in dm_results.items()]).assign(
            one_sided=DM_ONE_SIDED, alpha=DM_ALPHA,
            seed=SEED, run_id=RUN_ID).to_csv(
            _out_path('dm_tests', 'csv'), index=False)
        print(f"  DM tests saved: {_out_path('dm_tests', 'csv')}")
    for method, dm in dm_results.items():
        if all_results.get(method) is not None:
            all_results[method].update({
                'dm_stat': dm['dm_stat'], 'dm_pvalue': dm['p_value'],
                'dm_reject': dm['reject'], 'dm_hac_lag': dm['hac_lag'],
                'dm_mean_d': dm['mean_d'], 'dm_se_d': dm['se_d']})

    ad_results = None
    if COMPUTE_AVERAGE_DERIVATIVES and 'kasn' in all_results:
        _kasn_res  = all_results['kasn']
        ad_results = compute_average_derivatives(
            _kasn_res['model'], X_test, feature_names,
            X_train_np=X_train, y_test=y_test,
            y_test_pred=_kasn_res.get('y_test_pred_train_space',
                                      _kasn_res.get('y_test_pred')),
            feature_labels=AD_FEATURE_LABELS,
            nw_bandwidth=AD_NW_BANDWIDTH)
    elif COMPUTE_AVERAGE_DERIVATIVES:
        print("  [AD] Skipped: KASN model not available in results")

    ad_lag_profile = None
    if COMPUTE_AD_LAG_PROFILE and 'kasn' in all_results:
        _kr = all_results['kasn']
        ad_lag_profile, _ = compute_lag_derivative_profile(
            _kr['model'], X_test, feature_names,
            X_train_np=X_train, y_test=y_test,
            y_test_pred=_kr.get('y_test_pred_train_space',
                                _kr.get('y_test_pred')),
            nw_bandwidth=AD_NW_BANDWIDTH, output_dir=OUTPUT_DIR)

    hedge_df = None
    if COMPUTE_DELTA_HEDGING:
        hedge_df = run_delta_hedging(
            all_results, df_test, X_test, output_dir=OUTPUT_DIR,
            anchor=(anchors['test'] if asl_delta else None))

    print(f"\nTotal runtime: {time.time()-t0:.2f}s")
    return all_results, df, feature_names, ad_results, dm_results, hedge_df

if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    d_total = _d_config
    print("=== OPTIONS PRICING — KASN + BENCHMARKS ===")
    print(f"d={d_total}  KASN depth={KASN_DEPTH}  OBJECTIVE={TRAINING_OBJECTIVE}")
    print(f"Models: RUN_ONLY={RUN_ONLY}  RUN_EXCEPT={RUN_EXCEPT}")
    print(f"Shared penalty grid: {SHARED_PENALTY_GRID}  Seed: {SEED}")

    results, df_full, feat_names, ad_res, dm_res, hedge_df = \
        options_pricing_analysis()

    all_rows = []
    d_total  = len(feat_names)
    BS_METHODS = {'bs_realized', 'bs_lagged', 'bs_lagged_iv'}

    for method, res in results.items():
        if res is None: continue
        if method in BS_METHODS:
            te_mse_ck, te_r2_ck = res['test_mse'], res['test_r2']
        else:
            te_mse_ck = res.get('test_mse_ck', np.nan)
            te_r2_ck  = res.get('test_r2_ck',  np.nan)

        row = {
            'method': method, 'seed': SEED,
            'target_variable': TRAINING_OBJECTIVE,
            'train_mse': res['train_mse'], 'train_r2': res['train_r2'],
            'val_mse':   res['val_mse'],   'val_r2':   res['val_r2'],
            'test_mse':  res['test_mse'],  'test_r2':  res['test_r2'],
            'test_mse_ck': te_mse_ck, 'test_r2_ck': te_r2_ck,
            'dm_benchmark': DM_BENCHMARK,
            'dm_stat':    res.get('dm_stat',    np.nan),
            'dm_pvalue':  res.get('dm_pvalue',  np.nan),
            'dm_reject':  res.get('dm_reject',  np.nan),
            'dm_hac_lag': res.get('dm_hac_lag', np.nan),
            'dm_mean_d':  res.get('dm_mean_d',  np.nan),
            'dm_se_d':    res.get('dm_se_d',    np.nan),
            'dm_one_sided': DM_ONE_SIDED, 'dm_alpha': DM_ALPHA,
            'fit_time':       res.get('fit_time', np.nan),
            'selection_time': res.get('selection_time', np.nan),
            'runtime':        res.get('runtime', np.nan),
            'n_obs': len(df_full), 'n_lags': N_LAGS, 'd_total': d_total,
            'moneyness_lb': MONEYNESS_LB, 'moneyness_ub': MONEYNESS_UB,
            'min_ttm_days': MIN_TTM_DAYS, 'max_ttm_days': MAX_TTM_DAYS,
            'min_bid': MIN_BID, 'rv_window': REALIZED_VOL_WINDOW,
            'train_ratio': TRAIN_RATIO, 'val_ratio': VAL_RATIO,
            'use_amp': USE_AMP, 'run_ppr': RUN_PPR,
            'run_dnn': RUN_DNN, 'run_gam': RUN_GAM,
            'shared_penalty_grid': str(SHARED_PENALTY_GRID),
            'run_id':    RUN_ID,
            'train_r_cc_mean': res.get('train_r_cc_mean', np.nan),
            'val_r_cc_mean':   res.get('val_r_cc_mean',   np.nan),
            'test_r_cc_mean':  res.get('test_r_cc_mean',  np.nan),
            'val_loss_pre_prune':  res.get('val_loss_pre_prune',  np.nan),
            'val_loss_post_prune': res.get('val_loss_post_prune', np.nan),
            'val_loss_finetuned':  res.get('val_loss_finetuned',  np.nan),
            'masked_active_edges': res.get('masked_active_edges', np.nan),
            'finetune_epochs': POST_PRUNE_FINETUNE_EPOCHS,
            'prune_aware_selection': PRUNE_AWARE_SELECTION,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        }

        if method == 'kasn':
            row.update({
                'active_params':  res['active_edges'],
                'total_capacity': res['total_edges'],
                'kasn_width':     res['selected_kasn_width'],
                'kasn_depth':     KASN_DEPTH,
                'gl_scale':       res['selected_group_lasso_reg_scale'],
                'zeta_delta':     KASN_ZETA_DELTA,
                'dual_reg':       KASN_DUAL_REG,
                'implied_delta_n': res['model'].delta_n if KASN_DUAL_REG else np.nan,
                'prune_during':   PRUNE_DURING_TRAINING,
                'selected_gamma': res.get('selected_kasn_gamma', np.nan),
                'selected_lr':    res.get('selected_kasn_lr',    np.nan),
                'selected_bs':    res.get('selected_kasn_bs',    np.nan),
            })
            if 'sparsity_analysis' in res:
                sa = res['sparsity_analysis']
                row.update({k: sa.get(k, np.nan) for k in [
                    'delta_sparsity', 'delta_over_r_sparsity', 'relative_sparsity',
                    'kart_theoretical_sparsity', 'active_edges_delta',
                    'threshold_delta', 'delta_n']})
        elif method == 'slfn':
            row.update({'active_params': res['active_units'],
                        'total_capacity': res['hidden_dim'], 'slfn_c': C_SLFN,
                        'selected_weight_decay': res.get('selected_weight_decay', np.nan),
                        'selected_lr': res.get('selected_lr', np.nan),
                        'selected_bs': res.get('selected_batch_size', np.nan)})
        elif method == 'ppr':
            row.update({'active_params': res.get('n_terms', np.nan),
                        'total_capacity': max(PPR_R_GRID),
                        'ppr_selected_r': res.get('selected_r', np.nan),
                        'ppr_fit_type': PPR_FIT_TYPE, 'ppr_spline_df': PPR_SPLINE_DF})
        elif method == 'dnn':
            row.update({'active_params': res['total_params'],
                        'total_capacity': res['total_params'],
                        'dnn_layers': str(DNN_HIDDEN_LAYER_SIZES),
                        'dnn_patience': DNN_MAX_EPOCHS_NO_CHANGE,
                        'selected_weight_decay': res.get('selected_weight_decay', np.nan),
                        'selected_lr': res.get('selected_lr', np.nan),
                        'selected_bs': res.get('selected_batch_size', np.nan)})
        elif method == 'lasso':
            row.update({'active_params': res['nonzero_coefs'],
                        'total_capacity': res['total_features'],
                        'lasso_lambda': res.get('lambda_reg', np.nan)})
        elif method == 'gam':
            row.update({'active_params': res.get('edf', np.nan),
                        'total_capacity': (res.get('n_splines', np.nan) * d_total
                                           if 'n_splines' in res else np.nan),
                        'gam_lam': res.get('selected_lam', np.nan),
                        'gam_n_splines': res.get('n_splines', np.nan)})
        elif method in BS_METHODS:
            row.update({'active_params': 1, 'total_capacity': 1})

        all_rows.append(row)

    if ad_res is not None:
        ad_rows = [{'feature_index': j, 'feature_name': info['feature'],
                    'target': TRAINING_OBJECTIVE, 'mu_hat': info['mu_hat'],
                    'se_hat': info['se_hat'],
                    'se_naive': info.get('se_naive', np.nan),
                    'ci_lower_95': info['ci_lower'],
                    'ci_upper_95': info['ci_upper'], 'nw_bandwidth': info['nw_bw'],
                    'riesz_gap': info.get('riesz_gap', np.nan),
                    'n_distinct': info.get('n_distinct', np.nan),
                    'admissible': info.get('admissible', np.nan),
                    'n_te': len(info['psi']), 'seed': SEED, 'run_id': RUN_ID,
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')}
                   for j, info in ad_res.items()]
        pd.DataFrame(ad_rows).to_csv(
            _out_path('average_derivatives', 'csv'), index=False)
        print(f"\nAverage derivative results saved.")

    run_id = RUN_ID
    kasn_res = results.get('kasn')
    if kasn_res is not None:
        tlog = kasn_res.get('training_log')
        if tlog is not None and len(tlog) > 0:
            tlog = tlog.copy()
            tlog['run_id'] = run_id
            log_path = _out_path('kasn_training_log', 'csv')
            tlog.to_csv(log_path, index=False)
            n_hp  = (tlog['log_type'] == 'hp_selection').sum()
            n_ep  = (tlog['log_type'] == 'training_epoch').sum()
            print(f"\nKASN training log saved: {log_path}")
            print(f"  {n_hp} HP-selection rows  |  {n_ep} epoch rows")

    results_df = pd.DataFrame(all_rows)
    out_path   = _out_path('options_results', 'csv')
    results_df.to_csv(out_path, index=False)
    print(f"\nResults saved to: {out_path}")

    if hedge_df is not None and len(hedge_df) > 0:
        hedge_df['run_id']             = run_id
        hedge_df['training_objective'] = TRAINING_OBJECTIVE
        hedge_df['timestamp']          = time.strftime('%Y-%m-%d %H:%M:%S')
        hedge_path = _out_path('delta_hedging', 'csv')
        hedge_df.to_csv(hedge_path, index=False)
        n_c = hedge_df['optionroot'].nunique()
        n_m = hedge_df['method'].nunique()
        print(f"\nDelta-hedging results saved: {hedge_path}")
        print(f"  {n_c:,} contracts × {n_m} models = {len(hedge_df):,} rows")

    if hedge_df is not None and len(hedge_df) > 0:
        _hmean, _hpct = hedge_crosstab(hedge_df)
        if _hmean is not None:
            _flat = _hmean.copy()
            _flat.columns = ['_'.join(map(str, c)) for c in _flat.columns]
            _flat = _flat.reset_index().rename(columns={'index': 'mono_bucket'})
            _flat.assign(seed=SEED, run_id=RUN_ID).to_csv(
                _out_path('hedging_crosstab_mean', 'csv'), index=False)
            _hpct.reset_index().rename(
                columns={'index': 'mono_bucket'}).assign(
                seed=SEED, run_id=RUN_ID).to_csv(
                _out_path('hedging_crosstab_winrate', 'csv'), index=False)
            print(f"  Hedging cross-tabs saved: "
                  f"{_out_path('hedging_crosstab_mean', 'csv')}")

        _hrows = []
        _bench = hedge_df[hedge_df.method == 'bs_lagged'][
            ['optionroot', 'hedging_error']]
        for _m in sorted(hedge_df.method.unique()):
            _s = hedge_df[hedge_df.method == _m]
            _rec = {'method': _m, 'mean_error': _s.hedging_error.mean(),
                    'std_error': _s.hedging_error.std(),
                    'median_error': _s.hedging_error.median(),
                    'n_contracts': _s.optionroot.nunique()}
            if len(_bench):
                _mg = _s.merge(_bench, on='optionroot', suffixes=('', '_bs'))
                _rec['win_rate_vs_bs_lagged'] = float(
                    (_mg.hedging_error < _mg.hedging_error_bs).mean())
                _rec['ratio_vs_bs_lagged'] = (
                    _s.hedging_error.mean()
                    / max(_bench.hedging_error.mean(), 1e-30))
            _hrows.append(_rec)
        pd.DataFrame(_hrows).assign(seed=SEED, run_id=RUN_ID).to_csv(
            _out_path('hedging_summary', 'csv'), index=False)
        print(f"  Hedging summary saved: {_out_path('hedging_summary', 'csv')}")

    print(f"\n{'='*80}\nFINAL SUMMARY\n{'='*80}")
    cols = ['method', 'test_mse', 'test_r2', 'test_mse_ck', 'test_r2_ck',
            'active_params', 'dm_stat', 'dm_pvalue', 'dm_reject',
            'fit_time', 'selection_time', 'runtime']
    print(results_df[[c for c in cols
                      if c in results_df.columns]].to_string(index=False))
