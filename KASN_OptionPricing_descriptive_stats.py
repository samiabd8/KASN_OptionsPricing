import os
import numpy as np
import pandas as pd


DATA_DIR  = "C:/Users/samab/OneDrive/Documents/Research"
DATA_FILE = "L3_SPX_2025.csv"

CALL_ONLY         = True
MIN_BID           = 0.125
MONEYNESS_LB      = 0.80
MONEYNESS_UB      = 1.20
MIN_TTM_DAYS      = 7
MAX_TTM_DAYS      = 365
MIN_OPEN_INTEREST = 1
BIDASK_MAX_SPREAD = None
USE_IV_MID        = True
REALIZED_VOL_WINDOW = 21
ANNUALIZE_SIGMA     = True

MONO_ATM_LO = 0.97
MONO_ATM_HI = 1.03

TTM_SHORT  = 30
TTM_MEDIUM = 90

OUTPUT_DIR  = "options_pricing_results"
OUTPUT_FILE = "descriptive_statistics.csv"


def _parse_dates(s, label=''):
    """Parse a date column without the deprecated infer_datetime_format flag."""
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


def load_filtered_data():
    os.chdir(DATA_DIR)
    print(f"Loading: {os.path.join(DATA_DIR, DATA_FILE)}")

    try:
        df = pd.read_csv(DATA_FILE, sep=',')
        if df.shape[1] < 5:
            raise ValueError
    except Exception:
        df = pd.read_csv(DATA_FILE, sep=r'\s+', engine='python')

    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    rename_map = {
        'underlying_last': 'underlying_last', 'strike': 'strike',
        'bid': 'bid', 'ask': 'ask', 'impliedvol': 'impliedvol',
        'ivbid': 'ivbid', 'ivask': 'ivask', 'volume': 'volume',
        'expiration': 'expiration', 'quotedate': 'quotedate',
        'type': 'type', 'openinterest': 'openinterest',
    }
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
        df['imp_vol'] = np.where(
            iv_bid.notna() & iv_ask.notna(),
            (iv_bid + iv_ask) / 2.0,
            pd.to_numeric(df['impliedvol'], errors='coerce')
        )
    else:
        df['imp_vol'] = pd.to_numeric(df['impliedvol'], errors='coerce')

    daily_px = (
        df[['quotedate', 'underlying_last']]
        .drop_duplicates(subset='quotedate')
        .sort_values('quotedate').copy()
    )
    daily_px['log_ret'] = np.log(
        daily_px['underlying_last'] / daily_px['underlying_last'].shift(1)
    )
    rolling_std = daily_px['log_ret'].rolling(REALIZED_VOL_WINDOW, min_periods=5).std()
    if ANNUALIZE_SIGMA:
        rolling_std = rolling_std * np.sqrt(252)
    daily_px['sigma'] = rolling_std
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
    df = df.dropna(subset=['y_norm', 'moneyness', 'imp_vol', 'ttm_days', 'sigma'])
    df = df[df['imp_vol'] > 0]
    df = df[df['y_norm']  > 0]

    df = df.sort_values('quotedate').reset_index(drop=True)
    df['ttm_years'] = df['ttm_days'] / 365.0

    print(f"  Observations after filtering: {len(df):,}  "
          f"(removed {n_before - len(df):,})")
    print(f"  Date range: {df['quotedate'].min().date()} → "
          f"{df['quotedate'].max().date()}")
    return df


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


STATS_VARS = {
    'C/K':        'y_norm',
    'S/K':        'moneyness',
    'Imp. Vol':   'imp_vol',
    'TTM (days)': 'ttm_days',
    'Volume':     'volume',
    'Realized Vol': 'sigma',
    'Log Return':   'und_ret',
    'Spread/K':     'ba_spread',
}

STAT_FUNCS = {
    'N':    'count',
    'Mean': 'mean',
    'Std':  'std',
    'Min':  'min',
    'p25':  lambda x: x.quantile(0.25),
    'Med':  'median',
    'p75':  lambda x: x.quantile(0.75),
    'Max':  'max',
}


def compute_stats(data: pd.DataFrame, label: str) -> pd.DataFrame:
    """Return a single-group stats block labelled with `label`."""
    rows = []
    for var_label, col in STATS_VARS.items():
        if col not in data.columns:
            continue
        series = data[col].dropna()
        row = {'Stratification': label, 'Variable': var_label}
        for stat_name, func in STAT_FUNCS.items():
            if func == 'count':
                row[stat_name] = len(series)
            elif callable(func):
                row[stat_name] = func(series)
            else:
                row[stat_name] = getattr(series, func)()
        rows.append(row)
    return pd.DataFrame(rows)


def build_full_table(df: pd.DataFrame) -> pd.DataFrame:
    blocks = []

    blocks.append(compute_stats(df, 'Full sample'))

    for bucket in df['mono_bucket'].cat.categories:
        sub = df[df['mono_bucket'] == bucket]
        n_pct = len(sub) / len(df) * 100
        label = f"Moneyness: {bucket}  "
        label += f"(S/K < {MONO_ATM_LO})" if bucket == 'OTM' \
            else (f"({MONO_ATM_LO} ≤ S/K ≤ {MONO_ATM_HI})" if bucket == 'ATM'
                  else f"(S/K > {MONO_ATM_HI})")
        label += f"  [{n_pct:.1f}%]"
        blocks.append(compute_stats(sub, label))

    ttm_bounds = {
        'Short':  f'TTM ≤ {TTM_SHORT}d',
        'Medium': f'{TTM_SHORT}d < TTM ≤ {TTM_MEDIUM}d',
        'Long':   f'TTM > {TTM_MEDIUM}d',
    }
    for bucket in df['ttm_bucket'].cat.categories:
        sub = df[df['ttm_bucket'] == bucket]
        n_pct = len(sub) / len(df) * 100
        label = f"Maturity: {bucket}  ({ttm_bounds[bucket]})  [{n_pct:.1f}%]"
        blocks.append(compute_stats(sub, label))

    return pd.concat(blocks, ignore_index=True)


def _fmt(val, var_label, stat):
    """Context-aware formatting for the printed table."""
    if stat == 'N':
        return f"{int(val):>10,}"
    if var_label == 'Volume':
        return f"{val:>10,.0f}"
    if var_label == 'TTM (days)':
        return f"{val:>10.1f}"
    return f"{val:>10.4f}"


def print_table(table: pd.DataFrame):
    stat_cols = [c for c in table.columns if c not in ('Stratification', 'Variable')]
    strat_groups = table['Stratification'].unique()

    for strat in strat_groups:
        print(f"\n{'─'*80}")
        print(f"  {strat}")
        print(f"{'─'*80}")
        block = table[table['Stratification'] == strat]

        header = f"  {'Variable':<14}" + "".join(f"{s:>10}" for s in stat_cols)
        print(header)
        print(f"  {'':<14}" + "─" * (10 * len(stat_cols)))
        for _, row in block.iterrows():
            line = f"  {row['Variable']:<14}"
            line += "".join(
                _fmt(row[s], row['Variable'], s) for s in stat_cols
            )
            print(line)


if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_filtered_data()
    df = assign_buckets(df)

    print(f"\n{'='*60}")
    print("BUCKET COMPOSITION")
    print(f"{'='*60}")
    print(f"\n  Moneyness  (OTM: S/K < {MONO_ATM_LO} | "
          f"ATM: [{MONO_ATM_LO}, {MONO_ATM_HI}] | "
          f"ITM: S/K > {MONO_ATM_HI})")
    mono_counts = df['mono_bucket'].value_counts().sort_index()
    for bucket, count in mono_counts.items():
        print(f"    {bucket:<8}: {count:>8,}  ({count/len(df)*100:.1f}%)")

    print(f"\n  Maturity   (Short: ≤{TTM_SHORT}d | "
          f"Medium: {TTM_SHORT}–{TTM_MEDIUM}d | Long: >{TTM_MEDIUM}d)")
    ttm_counts = df['ttm_bucket'].value_counts().sort_index()
    for bucket, count in ttm_counts.items():
        print(f"    {bucket:<8}: {count:>8,}  ({count/len(df)*100:.1f}%)")

    print(f"\n  Observations per cell (moneyness × maturity):")
    cross = pd.crosstab(df['mono_bucket'], df['ttm_bucket'],
                        margins=True, margins_name='Total')
    print(cross.to_string())

    print(f"\n{'='*80}")
    print("DESCRIPTIVE STATISTICS")
    print(f"{'='*80}")
    table = build_full_table(df)
    print_table(table)

    out_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    table.to_csv(out_path, index=False, float_format='%.6f')
    print(f"\n\nTable saved to: {out_path}")
