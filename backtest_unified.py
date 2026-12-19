"""
Unified Backtesting Module (No API Calls)

Uses ONLY data from the pickle file - no external API calls needed.
Calculates returns from quarterly price data already in cdx_df.

Usage:
  Standalone: python backtest_unified.py --loadfname <pickle> --buy_years 2019,2020,2021
  From pipeline: import backtest_unified; backtest_unified.run_all(dmdic)

NOT THE LIVE SCORER.  This harness scores on STAGE-1 BoScore only; it does NOT
run the deployed two-stage AggScore filter (Stage-1 BoScore -> Stage-2 AggScore
with the mu weights, carve/dedup).  Its beat-rate / return numbers therefore
measure a DIFFERENT, cruder strategy and MUST NOT be read as validating the
shipped filter.  The faithful offline reproduction of the deployed scorer is
baseline_tools/stage2_pit.reproduce_pit_top (which shares Stage-2 formulas with
production via stage2_metrics.py).
"""

import pandas as pd
import numpy as np
import argparse
import sys
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

import configuration as cf
import utils as utils
import calcScore as csf

try:
    import backtest_outputs as bt_out
    HAS_OUTPUT_MODULE = True
except ImportError:
    HAS_OUTPUT_MODULE = False


def _slice_available(bm, cdx, D):
    """(bm, cdx) as they stood at D under the PUBLICATION-date rule: a statement row is
    usable only once it was filed.  Delegates to baseline_tools/stage2_pit.slice_available,
    the one rule every backtest slice goes through (delta review D-5, 2026-12-19); a raw
    `date <= D` cut admits the quarter ending at D months before it was filed.  BoMetric
    rows take their cdx row's availability; a BoMetric row with no cdx row is dropped.
    Imported lazily -- stage2_pit pulls in postBoRank."""
    import os
    bt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_tools")
    if bt_dir not in sys.path:
        sys.path.append(bt_dir)          # appended: root modules keep precedence
    import stage2_pit
    return stage2_pit.slice_available(bm, cdx, D)


def _get_price_from_cdx(cdx_df, symbol, target_date):
    """
    Get price for a symbol nearest to target_date from cdx_df.
    Uses quarterly data - finds the nearest quarter on or before target_date.
    """
    df = cdx_df[cdx_df['source'] == symbol].copy()
    if df.empty:
        return np.nan
    
    df = df.sort_values('date')
    
    # Find nearest date on or before target
    earlier = df[df['date'] <= target_date]
    if not earlier.empty:
        price = earlier.iloc[-1]['price']
        if price is not None and price > 0:
            return float(price)
    
    # Fallback: earliest after target
    later = df[df['date'] > target_date]
    if not later.empty:
        price = later.iloc[0]['price']
        if price is not None and price > 0:
            return float(price)
    
    return np.nan


def _get_dividend_yield_from_cdx(cdx_df, symbol, start_date, end_date):
    """
    Get average annual dividend yield for a symbol over a period.
    Returns cumulative dividend return estimate.
    """
    df = cdx_df[cdx_df['source'] == symbol].copy()
    if df.empty or 'dividendYield' not in df.columns:
        return 0.0
    
    df = df.sort_values('date')
    
    # Filter to period
    period_data = df[(df['date'] > start_date) & (df['date'] <= end_date)]
    if period_data.empty:
        return 0.0
    
    # Get average quarterly dividend yield
    avg_quarterly_yield = period_data['dividendYield'].mean()
    if pd.isna(avg_quarterly_yield):
        return 0.0
    
    # Number of quarters in period
    n_quarters = len(period_data)
    
    # Cumulative dividend return (simple approximation)
    cumulative_div_return = avg_quarterly_yield * n_quarters
    
    return float(cumulative_div_return)


def _get_top_symbols_fast(bm_filtered, cdx_filtered, dmdic, topn, verbose=False):
    """
    Get top N symbols using BoScore only (NO API calls).
    
    This uses calcScore.simpleScore_fromDict to compute BoScore from local data only,
    avoiding the postBoScoreRanking step which makes API calls.
    
    Returns DataFrame with BoScore AND the underlying BoMetric values for correlation analysis.
    """
    import io
    
    # Calculate averages for filtered data
    meandic = csf.getAves2(bm_filtered)
    bmav = meandic['BoMetric_ave']
    bmda = meandic['BoMetric_dateAve']
    
    n = dmdic.get('nrScorePeriods', 8)
    
    # Suppress tqdm output during score calculation
    if not verbose:
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
    
    try:
        # Calculate BoScore (local computation, NO API calls)
        BoScore_df = csf.simpleScore_fromDict(bm_filtered, bmav, bmda, n)
    finally:
        if not verbose:
            sys.stdout = old_stdout
    
    if BoScore_df.empty:
        return pd.DataFrame()
    
    # Sort by score and return top N
    BoScore_df = BoScore_df.sort_values('score', ascending=False).head(topn)
    
    # Merge with most recent BoMetric values for each symbol (for correlation analysis)
    top_symbols = BoScore_df['source'].tolist()
    
    # Get most recent metric values for each top symbol
    metric_rows = []
    for symbol in top_symbols:
        sym_data = bm_filtered[bm_filtered['source'] == symbol].sort_values('date')
        if not sym_data.empty:
            metric_rows.append(sym_data.iloc[-1])
    
    if metric_rows:
        metrics_df = pd.DataFrame(metric_rows)
        # Merge BoScore with metrics
        result_df = BoScore_df.merge(metrics_df, on='source', how='left')
        return result_df
    
    return BoScore_df


def run_scenario(dmdic, buy_year, eval_years, topn, verbose=True):
    """
    Run a single backtest scenario using only pickle data.
    
    Returns dict with metrics, returns, and analysis.
    """
    BoMetric_df = dmdic['BoMetric_df']
    cdx_df = dmdic['cdx_df']
    
    buy_date = pd.Timestamp(f"{buy_year}-12-31")
    eval_date = pd.Timestamp(f"{buy_year + eval_years}-12-31")
    
    # Filter to point-in-time for ranking: only statements PUBLIC at buy date
    bm_filtered, cdx_filtered = _slice_available(BoMetric_df, cdx_df, buy_date)
    
    if bm_filtered.empty:
        return None
    
    # Get rankings using only point-in-time data
    postRank = _get_top_symbols_fast(bm_filtered, cdx_filtered, dmdic, topn)
    if postRank.empty:
        return None
    
    symbols = postRank['source'].tolist()
    
    # Calculate returns using price data from cdx_df (NO API CALLS)
    returns_data = []
    has_dividend_data = 'dividendYield' in cdx_df.columns
    
    for symbol in symbols:
        buy_price = _get_price_from_cdx(cdx_df, symbol, buy_date)
        if pd.isna(buy_price) or buy_price <= 0:
            continue
        
        eval_price = _get_price_from_cdx(cdx_df, symbol, eval_date)
        
        row = {
            'symbol': symbol,
            'buy_price': buy_price,
            'eval_price': eval_price if not pd.isna(eval_price) else np.nan,
        }
        
        if not pd.isna(eval_price) and eval_price > 0:
            # Price return
            price_return = (eval_price - buy_price) / buy_price
            
            # Add dividend return if available
            if has_dividend_data:
                div_return = _get_dividend_yield_from_cdx(cdx_df, symbol, buy_date, eval_date)
                row['price_return'] = price_return
                row['div_return'] = div_return
                row['total_return'] = price_return + div_return
            else:
                row['total_return'] = price_return
        else:
            row['total_return'] = np.nan
        
        # Also get most recent price for current return
        latest_date = cdx_df['date'].max()
        current_price = _get_price_from_cdx(cdx_df, symbol, latest_date)
        if not pd.isna(current_price) and current_price > 0:
            row['current_price'] = current_price
            current_price_return = (current_price - buy_price) / buy_price
            if has_dividend_data:
                current_div_return = _get_dividend_yield_from_cdx(cdx_df, symbol, buy_date, latest_date)
                row['current_return'] = current_price_return + current_div_return
            else:
                row['current_return'] = current_price_return
        
        returns_data.append(row)
    
    if not returns_data:
        return None
    
    returns_df = pd.DataFrame(returns_data)
    
    # Merge with postRank metrics
    analysis_df = postRank.merge(returns_df, left_on='source', right_on='symbol', how='inner')
    
    # Calculate correlations between metrics and returns
    id_cols = ['source', 'date', 'symbol', 'name', 'Unnamed', 'index']
    metric_cols = [c for c in postRank.columns 
                   if postRank[c].dtype in ['float64', 'int64', 'float32', 'int32']
                   and not any(id_str in c for id_str in id_cols)]
    
    correlations = []
    for col in metric_cols:
        if col in analysis_df.columns:
            valid = analysis_df[[col, 'total_return']].dropna()
            if len(valid) >= 5:
                corr = valid.corr().iloc[0, 1]
                correlations.append({'metric': col, 'correlation': corr})
    
    corr_df = pd.DataFrame(correlations)
    if not corr_df.empty:
        corr_df['abs_corr'] = corr_df['correlation'].abs()
        corr_df = corr_df.sort_values('abs_corr', ascending=False)
    
    # Summary stats
    valid_returns = analysis_df['total_return'].dropna()
    
    return {
        'buy_year': buy_year,
        'eval_years': eval_years,
        'n_stocks': len(analysis_df),
        'n_with_returns': len(valid_returns),
        'mean_return': valid_returns.mean() if len(valid_returns) > 0 else np.nan,
        'median_return': valid_returns.median() if len(valid_returns) > 0 else np.nan,
        'std_return': valid_returns.std() if len(valid_returns) > 0 else np.nan,
        'min_return': valid_returns.min() if len(valid_returns) > 0 else np.nan,
        'max_return': valid_returns.max() if len(valid_returns) > 0 else np.nan,
        'positive_pct': (valid_returns > 0).mean() * 100 if len(valid_returns) > 0 else np.nan,
        'analysis_df': analysis_df,
        'correlations': corr_df,
        'symbols': symbols
    }


def run_ols_metrics_vs_returns(dmdic, topn=100, min_stocks=500, verbose=True):
    """
    Run OLS regression: BoMetric values → total returns
    
    Uses a historical buy year (3 years before max data) to ensure
    we have enough time for meaningful returns.
    Uses ALL stocks with valid returns (not just top-ranked).
    
    Parameters:
    -----------
    dmdic : dict
        Data dictionary with BoMetric_df, cdx_df
    topn : int
        Not used (kept for API compatibility)
    min_stocks : int
        Minimum number of stocks required (default: 500)
    verbose : bool
        Print progress
        
    Returns:
    --------
    dict with OLS results, coefficients, and significant predictors
    """
    BoMetric_df = dmdic['BoMetric_df'].copy()
    cdx_df = dmdic['cdx_df'].copy()
    
    BoMetric_df['date'] = pd.to_datetime(BoMetric_df['date'])
    cdx_df['date'] = pd.to_datetime(cdx_df['date'])
    
    min_date = cdx_df['date'].min()
    max_date = cdx_df['date'].max()
    
    # Use 3 years before max_date as buy year for meaningful return horizon
    buy_year = max_date.year - 3
    if buy_year < min_date.year + 1:
        buy_year = min_date.year + 1
    
    max_year = max_date.year
    eval_years = max_year - buy_year
    
    if eval_years < 1:
        if verbose:
            print(f"Insufficient time span for evaluation (buy={buy_year}, max={max_year})")
        return None
    
    buy_date = pd.Timestamp(f"{buy_year}-12-31")
    eval_date = max_date
    
    # Filter to point-in-time for BoMetric (publication date, from the cdx filing fields)
    bm_filtered, _ = _slice_available(BoMetric_df, cdx_df, buy_date)
    
    # Get unique symbols that have BoMetric data at buy date
    symbols = bm_filtered['source'].unique().tolist()
    
    if verbose:
        print(f"Buy date: {buy_date.date()}")
        print(f"Eval date: {eval_date.date()} (~{eval_years} years)")
        print(f"Stocks with BoMetric data at buy date: {len(symbols)}")
    
    if len(symbols) < min_stocks:
        if verbose:
            print(f"Warning: Only {len(symbols)} stocks available (< {min_stocks} min_stocks)")
    
    # Get BoMetric values for ALL stocks at buy time
    # Use the most recent data point for each stock before buy_date
    metric_rows = []
    for symbol in symbols:
        sym_data = bm_filtered[bm_filtered['source'] == symbol].sort_values('date')
        if not sym_data.empty:
            latest = sym_data.iloc[-1].to_dict()
            metric_rows.append(latest)
    
    if not metric_rows:
        if verbose:
            print("No metric data found")
        return None
    
    metrics_df = pd.DataFrame(metric_rows)
    
    # Calculate returns for ALL stocks
    has_dividend_data = 'dividendYield' in cdx_df.columns
    returns_data = []
    
    for symbol in symbols:
        buy_price = _get_price_from_cdx(cdx_df, symbol, buy_date)
        if pd.isna(buy_price) or buy_price <= 0:
            continue
        
        eval_price = _get_price_from_cdx(cdx_df, symbol, eval_date)
        if pd.isna(eval_price) or eval_price <= 0:
            continue
        
        price_return = (eval_price - buy_price) / buy_price
        
        if has_dividend_data:
            div_return = _get_dividend_yield_from_cdx(cdx_df, symbol, buy_date, eval_date)
            total_return = price_return + div_return
        else:
            total_return = price_return
        
        returns_data.append({'source': symbol, 'total_return': total_return})
    
    if not returns_data:
        if verbose:
            print("No return data calculated")
        return None
    
    returns_df = pd.DataFrame(returns_data)
    
    # Merge metrics with returns
    analysis_df = metrics_df.merge(returns_df, on='source', how='inner')
    
    if verbose:
        print(f"Stocks with valid returns: {len(analysis_df)}")
        if len(analysis_df) > 0:
            print(f"Mean return: {analysis_df['total_return'].mean()*100:.1f}%")
            print(f"Median return: {analysis_df['total_return'].median()*100:.1f}%")
    
    # Calculate BoScore for each stock so we can use it for cohort analysis
    # Use the same scoring function as in _get_top_symbols_fast
    try:
        # Get averages (same as in _get_top_symbols_fast)
        meandic = csf.getAves2(bm_filtered)
        bmav = meandic['BoMetric_ave']
        bmda = meandic['BoMetric_dateAve']
        
        # Suppress verbose output during BoScore calculation
        import sys
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        try:
            # Calculate BoScore for all stocks (same function used in main ranking)
            BoScore_df = csf.simpleScore_fromDict(bm_filtered, bmav, bmda, n=8)
        finally:
            sys.stdout = old_stdout
        
        if not BoScore_df.empty:
            # Merge BoScore into analysis_df
            analysis_df = analysis_df.merge(BoScore_df[['source', 'score']], on='source', how='left')
            analysis_df = analysis_df.rename(columns={'score': 'BoScore'})
            
            if verbose:
                non_nan = analysis_df['BoScore'].notna().sum()
                print(f"BoScore calculated for {non_nan} stocks")
                print(f"BoScore range: {analysis_df['BoScore'].min():.2f} to {analysis_df['BoScore'].max():.2f}")
    except Exception as e:
        if verbose:
            print(f"Could not calculate BoScore: {e}")
            import traceback
            traceback.print_exc()
    
    # Identify numeric metric columns (exclude identifiers)
    exclude_cols = ['source', 'date', 'total_return', 'price_return', 'div_return']
    metric_cols = [c for c in analysis_df.columns 
                   if c not in exclude_cols 
                   and analysis_df[c].dtype in ['float64', 'int64', 'float32', 'int32']]
    
    # Filter to columns with enough non-NaN values (>= 50%) and no inf
    valid_metrics = []
    for col in metric_cols:
        col_data = analysis_df[col].replace([np.inf, -np.inf], np.nan)
        non_nan_pct = col_data.notna().mean()
        if non_nan_pct >= 0.5:
            valid_metrics.append(col)
            analysis_df[col] = col_data  # Replace inf with nan
    
    if verbose:
        print(f"Valid metrics (>=50% non-NaN, no inf): {len(valid_metrics)}")
    
    if len(valid_metrics) == 0:
        if verbose:
            print("No valid metrics for regression")
        return None
    
    # Simple correlations
    correlations = []
    for col in valid_metrics:
        valid = analysis_df[[col, 'total_return']].dropna()
        if len(valid) >= 5:
            corr = valid.corr().iloc[0, 1]
            if not np.isnan(corr):
                correlations.append({'metric': col, 'correlation': corr, 'n': len(valid)})
    
    corr_df = pd.DataFrame(correlations)
    if not corr_df.empty:
        corr_df['abs_corr'] = corr_df['correlation'].abs()
        corr_df = corr_df.sort_values('abs_corr', ascending=False)
    
    # Try OLS regression with proper missing data handling
    ols_results = None
    
    try:
        from sklearn.linear_model import Ridge
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        
        # Prepare data
        X = analysis_df[valid_metrics].copy()
        y = analysis_df['total_return'].copy()
        
        # Add time trend (days since earliest observation in dataset)
        if 'date' in analysis_df.columns:
            dates = pd.to_datetime(analysis_df['date'])
            min_date_obs = dates.min()
            X['time_trend'] = (dates - min_date_obs).dt.days
            valid_metrics_with_time = valid_metrics + ['time_trend']
        else:
            valid_metrics_with_time = valid_metrics
        
        # Only require valid y (returns) and finite
        valid_y_mask = y.notna() & np.isfinite(y)
        X = X[valid_y_mask]
        y = y[valid_y_mask]
        
        # Winsorize extreme returns (cap at +/- 500%)
        y = y.clip(-5, 5)
        
        if len(y) < 20:
            if verbose:
                print(f"\nInsufficient samples for OLS ({len(y)} < 20)")
        else:
            # Impute missing X values with median
            imputer = SimpleImputer(strategy='median')
            X_imputed = imputer.fit_transform(X)
            
            # Standardize
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_imputed)
            
            # Use Ridge regression (regularized) to handle multicollinearity
            model = Ridge(alpha=1.0)
            model.fit(X_scaled, y)
            r_squared = model.score(X_scaled, y)
            
            # Get coefficients
            coef_metrics = valid_metrics_with_time if 'time_trend' in X.columns else valid_metrics
            coef_df = pd.DataFrame({
                'metric': coef_metrics,
                'coefficient': model.coef_,
                'abs_coef': np.abs(model.coef_)
            }).sort_values('abs_coef', ascending=False)
            
            ols_results = {
                'r_squared': r_squared,
                'coefficients': coef_df,
                'n_samples': len(y),
                'intercept': model.intercept_
            }
            
            if verbose:
                print(f"\nRidge Regression (n={len(y)}, returns winsorized to +/-500%):")
                print(f"R-squared: {r_squared:.4f}")
                print(f"\nTop 15 coefficients (standardized):")
                print(coef_df.head(15).to_string(index=False))
                
                # Highlight strongest predictors
                top_positive = coef_df[coef_df['coefficient'] > 0].head(5)
                top_negative = coef_df[coef_df['coefficient'] < 0].head(5)
                
                print(f"\nInterpretation:")
                if not top_positive.empty:
                    print(f"  Higher values HELPED returns:")
                    for _, row in top_positive.iterrows():
                        print(f"    {row['metric']}: +{row['coefficient']:.4f}")
                if not top_negative.empty:
                    print(f"  Higher values HURT returns:")
                    for _, row in top_negative.iterrows():
                        print(f"    {row['metric']}: {row['coefficient']:.4f}")
    
    except ImportError:
        if verbose:
            print("\nsklearn not available, showing correlations only:")
            if not corr_df.empty:
                print(corr_df.head(10).to_string(index=False))
    except Exception as e:
        if verbose:
            print(f"\nRegression failed: {e}")
            import traceback
            traceback.print_exc()
    
    return {
        'buy_year': buy_year,
        'eval_years': eval_years,
        'n_stocks': len(analysis_df),
        'correlations': corr_df,
        'ols_results': ols_results,
        'analysis_df': analysis_df
    }


def run_postrank_ols(dmdic, verbose=True):
    """
    Run OLS on postRank-style metrics vs historical returns.
    
    IMPORTANT: The current postRank represents TODAY's picks - we can't backtest
    those because we don't have future returns. Instead, this function:
    1. Uses historical data (buy_year) to get metrics at that time
    2. Measures actual returns from buy_year to the latest data
    3. Runs OLS to see which metrics predicted returns
    
    This tells us which postRank metrics WOULD HAVE predicted returns historically.
    """
    import glob
    
    # Load postRank to get the metric columns we want to analyze
    postrank_files = glob.glob('postRank_*.pickle')
    if postrank_files:
        postrank_files.sort(reverse=True)
        latest_file = postrank_files[0]
        if verbose:
            print(f"Reference postRank: {latest_file}")
        try:
            postrank_data = pd.read_pickle(latest_file)
            postRank = postrank_data.get('postRank', pd.DataFrame())
            if verbose:
                print(f"PostRank metrics available: {list(postRank.columns)}")
        except Exception:
            postRank = pd.DataFrame()
    else:
        postRank = pd.DataFrame()
        if verbose:
            print("No postRank pickle found - using BoMetric columns only")
    
    # Use the BoMetric data for historical analysis
    BoMetric_df = dmdic['BoMetric_df'].copy()
    cdx_df = dmdic['cdx_df'].copy()
    
    BoMetric_df['date'] = pd.to_datetime(BoMetric_df['date'])
    cdx_df['date'] = pd.to_datetime(cdx_df['date'])
    
    # Find a good historical buy year with sufficient data
    min_date = cdx_df['date'].min()
    max_date = cdx_df['date'].max()
    
    if verbose:
        print(f"Data range: {min_date.date()} to {max_date.date()}")
    
    # Use ~3 years before max_date as buy year for meaningful returns
    buy_year = max_date.year - 3
    if buy_year < min_date.year + 1:
        buy_year = min_date.year + 1
    
    buy_date = pd.Timestamp(f"{buy_year}-12-31")
    eval_date = max_date
    
    if verbose:
        print(f"Historical analysis: Buy {buy_date.date()}, Eval {eval_date.date()} (~{max_date.year - buy_year} years)")
    
    # Filter to point-in-time (publication date, from the cdx filing fields)
    bm_filtered, _ = _slice_available(BoMetric_df, cdx_df, buy_date)
    
    # Get ALL unique symbols available at buy date
    symbols = bm_filtered['source'].unique().tolist()
    
    if verbose:
        print(f"Stocks available at buy date: {len(symbols)}")
    
    # Get metrics for all stocks at buy time (most recent before buy_date)
    metric_rows = []
    for symbol in symbols:
        sym_data = bm_filtered[bm_filtered['source'] == symbol].sort_values('date')
        if not sym_data.empty:
            latest = sym_data.iloc[-1].to_dict()
            metric_rows.append(latest)
    
    if not metric_rows:
        if verbose:
            print("No metric data found")
        return None
    
    metrics_df = pd.DataFrame(metric_rows)
    
    # Calculate returns for all stocks
    has_dividend_data = 'dividendYield' in cdx_df.columns
    returns_data = []
    
    for symbol in symbols:
        buy_price = _get_price_from_cdx(cdx_df, symbol, buy_date)
        if pd.isna(buy_price) or buy_price <= 0:
            continue
        
        eval_price = _get_price_from_cdx(cdx_df, symbol, eval_date)
        if pd.isna(eval_price) or eval_price <= 0:
            continue
        
        price_return = (eval_price - buy_price) / buy_price
        
        if has_dividend_data:
            div_return = _get_dividend_yield_from_cdx(cdx_df, symbol, buy_date, eval_date)
            total_return = price_return + div_return
        else:
            total_return = price_return
        
        returns_data.append({'source': symbol, 'total_return': total_return})
    
    if not returns_data:
        if verbose:
            print("No return data calculated")
        return None
    
    returns_df = pd.DataFrame(returns_data)
    
    # Merge metrics with returns
    analysis_df = metrics_df.merge(returns_df, on='source', how='inner')
    
    if verbose:
        print(f"Stocks with valid returns: {len(analysis_df)}")
        if len(analysis_df) > 0:
            print(f"Mean return: {analysis_df['total_return'].mean()*100:.1f}%")
            print(f"Median return: {analysis_df['total_return'].median()*100:.1f}%")
    
    if len(analysis_df) < 20:
        if verbose:
            print(f"Insufficient samples for OLS ({len(analysis_df)} < 20)")
        return None
    
    # Identify metric columns (exclude identifiers)
    exclude_cols = ['source', 'date', 'total_return', 'price_return', 'div_return']
    metric_cols = [c for c in analysis_df.columns 
                   if c not in exclude_cols 
                   and analysis_df[c].dtype in ['float64', 'int64', 'float32', 'int32']]
    
    # Remove columns with inf values or >50% NaN
    valid_metrics = []
    for col in metric_cols:
        col_data = analysis_df[col].replace([np.inf, -np.inf], np.nan)
        if col_data.notna().mean() >= 0.5:
            valid_metrics.append(col)
            analysis_df[col] = col_data  # Replace inf with nan for these cols
    
    if verbose:
        print(f"Valid metrics for OLS: {len(valid_metrics)}")
    
    if len(valid_metrics) == 0:
        if verbose:
            print("No valid metrics for regression")
        return None
    
    # Run Ridge regression
    try:
        from sklearn.linear_model import Ridge
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        
        X = analysis_df[valid_metrics].copy()
        y = analysis_df['total_return'].copy()
        
        # Only require valid y (returns)
        valid_mask = y.notna() & np.isfinite(y)
        X = X[valid_mask]
        y = y[valid_mask]
        
        # Winsorize extreme returns (cap at +/- 500%)
        y = y.clip(-5, 5)
        
        if len(y) < 20:
            if verbose:
                print(f"Insufficient samples after filtering ({len(y)} < 20)")
            return None
        
        # Impute missing X values with median
        imputer = SimpleImputer(strategy='median')
        X_imputed = imputer.fit_transform(X)
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
        
        # Use Ridge regression (regularized) to handle multicollinearity
        model = Ridge(alpha=1.0)
        model.fit(X_scaled, y)
        r_squared = model.score(X_scaled, y)
        
        coef_df = pd.DataFrame({
            'metric': valid_metrics,
            'coefficient': model.coef_,
            'abs_coef': np.abs(model.coef_)
        }).sort_values('abs_coef', ascending=False)
        
        if verbose:
            print(f"\nRidge Regression (n={len(y)}, returns winsorized +/-500%):")
            print(f"R-squared: {r_squared:.4f}")
            print(f"\nTop 15 coefficients (standardized):")
            print(coef_df.head(15).to_string(index=False))
            
            # Highlight strongest predictors
            top_pos = coef_df[coef_df['coefficient'] > 0].head(5)
            top_neg = coef_df[coef_df['coefficient'] < 0].head(5)
            
            print(f"\nInterpretation:")
            if not top_pos.empty:
                print("  Higher values HELPED returns:")
                for _, r in top_pos.iterrows():
                    print(f"    {r['metric']}: +{r['coefficient']:.4f}")
            if not top_neg.empty:
                print("  Higher values HURT returns:")
                for _, r in top_neg.iterrows():
                    print(f"    {r['metric']}: {r['coefficient']:.4f}")
        
        return {
            'r_squared': r_squared,
            'coefficients': coef_df,
            'n_samples': len(y),
            'buy_year': buy_year,
            'eval_date': eval_date,
            'analysis_df': analysis_df
        }
        
    except Exception as e:
        if verbose:
            print(f"Regression failed: {e}")
            import traceback
            traceback.print_exc()
        return None


def run_top100_postrank_ols(dmdic, verbose=True):
    """
    Run OLS specifically on the TOP 100 postRank stocks using their postRank metrics.
    
    This loads the saved postRank pickle (which contains ~100 stocks with metrics like
    Altman-Z, Piotroski, CycleHeat, moatScore, etc.) and regresses those metrics
    against historical returns for those same stocks.
    
    This tells us: "Among our top picks, which postRank metrics correlate with returns?"
    """
    import glob
    
    # Load postRank pickle
    postrank_files = glob.glob('postRank_*.pickle')
    if not postrank_files:
        if verbose:
            print("No postRank pickle files found. Run the main pipeline first.")
        return None
    
    postrank_files.sort(reverse=True)
    latest_file = postrank_files[0]
    
    if verbose:
        print(f"Loading: {latest_file}")
    
    try:
        postrank_data = pd.read_pickle(latest_file)
    except Exception as e:
        if verbose:
            print(f"Error loading {latest_file}: {e}")
        return None
    
    postRank = postrank_data.get('postRank', pd.DataFrame())
    postrank_cdx = postrank_data.get('cdx_df', dmdic.get('cdx_df', pd.DataFrame()))
    date_created = postrank_data.get('date_created', 'unknown')
    
    if postRank.empty:
        if verbose:
            print("PostRank DataFrame is empty")
        return None
    
    if verbose:
        print(f"PostRank created: {date_created}")
        print(f"Top stocks in postRank: {len(postRank)}")
    
    # Use cdx_df from dmdic (has full history) for price data
    cdx_df = dmdic.get('cdx_df', postrank_cdx).copy()
    cdx_df['date'] = pd.to_datetime(cdx_df['date'])
    
    max_date = cdx_df['date'].max()
    
    # For historical returns: use 3 years before max_date as buy date
    buy_year = max_date.year - 3
    buy_date = pd.Timestamp(f"{buy_year}-12-31")
    eval_date = max_date
    
    if verbose:
        print(f"Return period: {buy_date.date()} to {eval_date.date()} (~3 years)")
    
    # Get symbols from postRank (top 100)
    symbols = postRank['source'].tolist()
    
    # Calculate historical returns for these specific stocks
    has_dividend_data = 'dividendYield' in cdx_df.columns
    returns_data = []
    
    for symbol in symbols:
        buy_price = _get_price_from_cdx(cdx_df, symbol, buy_date)
        eval_price = _get_price_from_cdx(cdx_df, symbol, eval_date)
        
        if pd.isna(buy_price) or buy_price <= 0 or pd.isna(eval_price) or eval_price <= 0:
            continue
        
        price_return = (eval_price - buy_price) / buy_price
        
        if has_dividend_data:
            div_return = _get_dividend_yield_from_cdx(cdx_df, symbol, buy_date, eval_date)
            total_return = price_return + div_return
        else:
            total_return = price_return
        
        returns_data.append({'source': symbol, 'total_return': total_return})
    
    if not returns_data:
        if verbose:
            print("No return data available for postRank stocks")
        return None
    
    returns_df = pd.DataFrame(returns_data)
    
    # Merge postRank metrics with returns
    analysis_df = postRank.merge(returns_df, on='source', how='inner')
    
    if verbose:
        print(f"Stocks with valid returns: {len(analysis_df)}")
        if len(analysis_df) > 0:
            print(f"Mean return: {analysis_df['total_return'].mean()*100:.1f}%")
            print(f"Median return: {analysis_df['total_return'].median()*100:.1f}%")
    
    # Get postRank metric columns (the ones we care about)
    # These are the normalized metrics used in ranking
    #  DERIVED, NOT LISTED (2026-08-06).  This was a hand-written transcription of the Stage-2
    #  key set, and the next line drops anything not present in the frame -- so a metric added
    #  to the vector and forgotten here was SILENTLY EXCLUDED from the attribution regression.
    #  No error, no empty column, just a regressor missing from the report: the failure mode
    #  that nothing catches.  `interestCoverage` (w = 0.060) and `navPerShareGrowth` were both
    #  in that state.  Reading `sw.METRIC_KEYS` makes the list impossible to drift.
    #  `moatScore` is appended because it is NOT a Stage-2 scored metric -- it is merged into
    #  postRank after getAggScore (Sbocker.py) -- so it is not in the canon and must be named.
    import scoringWeights as sw
    postrank_metrics = list(sw.METRIC_KEYS) + ['moatScore']

    # Filter to metrics that exist in the data
    available_metrics = [m for m in postrank_metrics if m in analysis_df.columns]

    # UN-WEIGHT BEFORE REGRESSING (fix, 2026-07-29).  These columns come from postRank and are
    # `z x weight`, not the metric.  For the FIT that is harmless -- scaling a regressor by a
    # positive constant only rescales its coefficient -- but the REPORTED coefficient then has
    # the sign of `z x w`, so any NEGATIVE-weight metric is reported with its sign INVERTED.
    # `CycleHeat` (w = -0.080) is the live case: a genuinely protective late-cycle signal would
    # have been printed as harmful, and vice versa.  Dividing by the weight puts every
    # regressor back on the metric's own z-scale with the metric's own sign, so a coefficient
    # can be read as "effect of being one sigma better on THIS metric".  w = 0 columns are
    # dropped: they carry no contribution to divide out and are not part of the score.
    # ONE shared helper, called by the FIT side here and by the RE-RANK side in
    # backtest_outputs.compute_ols_weighted_ranking.  They MUST use the same basis: the
    # coefficients fitted here are applied there, and `standardize(z x w) == sign(w) *
    # standardize(z)`, so un-weighting on only one side inverts every negative-weight metric's
    # contribution (CycleHeat).  Do not re-inline this arithmetic.
    try:
        import postBoRank as _pbr
        analysis_df, available_metrics, _dropped_zero = _pbr.unweight_postrank_metrics(
            analysis_df, available_metrics, verbose=True, label='OLS fit: ')
    except Exception as _e:
        print('  !! could not un-weight postRank metrics (%s: %s) -- coefficient signs for '
              'NEGATIVE-weight metrics (CycleHeat) are INVERTED in the output below.'
              % (type(_e).__name__, _e), flush=True)
    
    # Also filter to metrics with valid data (no all-NaN, no all-inf)
    valid_metrics = []
    for col in available_metrics:
        col_data = analysis_df[col].replace([np.inf, -np.inf], np.nan)
        if col_data.notna().sum() >= 5:  # At least 5 valid values
            valid_metrics.append(col)
            analysis_df[col] = col_data
    
    if verbose:
        print(f"PostRank metrics for OLS: {len(valid_metrics)}")
        print(f"  {valid_metrics}")
    
    if len(valid_metrics) == 0:
        if verbose:
            print("No valid postRank metrics for regression")
        return None
    
    if len(analysis_df) < 10:
        if verbose:
            print(f"Insufficient samples ({len(analysis_df)} < 10)")
        return None
    
    # Run Ridge regression
    try:
        from sklearn.linear_model import Ridge
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        
        X = analysis_df[valid_metrics].copy()
        y = analysis_df['total_return'].clip(-5, 5)  # Winsorize
        
        mask = y.notna() & np.isfinite(y)
        X, y = X[mask], y[mask]
        
        if len(y) < 10:
            if verbose:
                print(f"Insufficient samples after filtering ({len(y)} < 10)")
            return None
        
        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(imputer.fit_transform(X))
        
        model = Ridge(alpha=1.0)
        model.fit(X_scaled, y)
        r_squared = model.score(X_scaled, y)
        
        coef_df = pd.DataFrame({
            'metric': valid_metrics,
            'coefficient': model.coef_,
            'abs_coef': np.abs(model.coef_)
        }).sort_values('abs_coef', ascending=False)
        
        if verbose:
            print(f"\nRidge Regression on TOP {len(y)} postRank stocks:")
            print(f"R-squared: {r_squared:.4f}")
            print(f"\nCoefficients (standardized):")
            print(coef_df.to_string(index=False))
            
            print(f"\nInterpretation (for top-ranked stocks):")
            top_pos = coef_df[coef_df['coefficient'] > 0.05].head(5)
            top_neg = coef_df[coef_df['coefficient'] < -0.05].head(5)
            if not top_pos.empty:
                print("  HELPED returns:")
                for _, r in top_pos.iterrows():
                    print(f"    {r['metric']}: +{r['coefficient']:.4f}")
            if not top_neg.empty:
                print("  HURT returns:")
                for _, r in top_neg.iterrows():
                    print(f"    {r['metric']}: {r['coefficient']:.4f}")
        
        return {
            'r_squared': r_squared,
            'coefficients': coef_df,
            'n_samples': len(y),
            'postrank_file': latest_file,
            'analysis_df': analysis_df
        }
        
    except Exception as e:
        if verbose:
            print(f"Regression failed: {e}")
            import traceback
            traceback.print_exc()
        return None


def run_all(dmdic=None, loadfname=None, buy_years=None, eval_years_list=None, 
            topn=100, verbose=True, save_results=True):
    """
    Run all backtest scenarios using ONLY pickle data (no API calls).
    
    Parameters:
    -----------
    dmdic : dict, optional
        Data dictionary from pipeline. If None, loads from loadfname.
    loadfname : str, optional
        Pickle file to load if dmdic not provided.
    buy_years : list of int
        Years to test as buy dates. Default: based on data range
    eval_years_list : list of int
        Evaluation periods to test. Default: [1, 2, 3]
    topn : int
        Number of top stocks to analyze
    verbose : bool
        Print progress
    save_results : bool
        Save results to CSV
        
    Returns:
    --------
    dict with all scenario results and summary
    """
    
    # Load data if needed
    if dmdic is None:
        cfg = cf.getDataFetchConfiguration([])
        if loadfname is None:
            loadfname = cfg.get('loadBoMetricfname')
        
        if verbose:
            print(f"Loading data from: {loadfname}")
        
        load_dic = {'loadBoMetric': 1, 'loadBoMetricfname': loadfname}
        dmdic = utils.loadWrapper('metric', load_dic)

        # THE QUALITY FILTER RUNS ON THE LOAD PATH (2026-08-08).  A saved panel is RAW
        # with respect to every data-side rule added after it was written, and this
        # module's own CLI is the reason two of them exist:
        #
        #   * the `058820.KQ` quarantine was justified by "Stage-1 is untouched; the
        #     BACKTEST IS hit, since backtest_unified defaults to --buy_years
        #     2020,2021,2022" -- i.e. by THIS entry point, which never applied it;
        #   * the ARS reporting-currency exclusion removes names whose statements are
        #     wrong by three orders of magnitude, and the backtest scores statements.
        #
        # Without this, `python backtest_unified.py --loadfname <panel>` scored exactly the
        # contaminated rows the quarantine was written to remove, and a re-run "against the
        # current tree" would silently reproduce the stale result it was meant to replace.
        # The pipeline path is unaffected: Sbocker filters before calling run_all (both on
        # the fetch path and after -loadbometric), and the filter is idempotent by
        # construction, so this only ever bites the standalone path.  It is applied ONLY
        # here, inside `if dmdic is None`, so an in-pipeline caller is not re-filtered.
        #
        # Guarded, never fatal: a backtest that cannot run at all is worse than one that
        # runs unfiltered -- but an unfiltered one must SAY SO.
        # `save_log=True` on purpose.  A backtest whose numbers depend on what was removed
        # must leave an on-disk record of what it removed -- `removed_data_quality_
        # <timestamp>.csv`, the same channel the pipeline uses.  The alternative (console
        # only) is exactly the class of decision-without-an-artifact this project has been
        # digging out of.  The file is timestamped, so it cannot collide with a pipeline
        # run's; it also cannot be attributed to one, which is the accepted cost.
        try:
            import data_quality as _dq
            dmdic = _dq.apply_data_quality_filter(dmdic, verbose=verbose, save_log=True)
        except Exception as _dqe:
            print('!' * 78, flush=True)
            print('!!! DATA-QUALITY FILTER DID NOT RUN ON THE LOADED PANEL (%s: %s).'
                  % (type(_dqe).__name__, _dqe), flush=True)
            print('!!! This backtest is scoring the RAW saved panel: known vendor-\n'
                  '!!! contaminated windows and excluded reporting currencies are STILL\n'
                  '!!! IN IT. DO NOT read these numbers as a filtered result.', flush=True)
            print('!' * 78, flush=True)

    # Ensure dates are datetime
    dmdic['BoMetric_df']['date'] = pd.to_datetime(dmdic['BoMetric_df']['date'])
    dmdic['cdx_df']['date'] = pd.to_datetime(dmdic['cdx_df']['date'])
    
    # Determine data range
    min_date = dmdic['cdx_df']['date'].min()
    max_date = dmdic['cdx_df']['date'].max()
    
    # Defaults based on data range
    if buy_years is None:
        max_year = max_date.year
        # Default: test 3 years before max, with room for evaluation
        buy_years = [max_year - 4, max_year - 3, max_year - 2]
        # Filter out years without enough data
        buy_years = [y for y in buy_years if y >= min_date.year + 1]
    
    if eval_years_list is None:
        eval_years_list = [1, 2, 3]
    
    # Check for dividend data
    has_dividend_data = 'dividendYield' in dmdic['cdx_df'].columns
    
    if verbose:
        print(f"\n{'='*70}")
        print("UNIFIED BACKTESTING (No API Calls)")
        print('='*70)
        print(f"Data range: {min_date.date()} to {max_date.date()}")
        print(f"Buy years: {buy_years}")
        print(f"Eval periods: {eval_years_list} years")
        print(f"Top N: {topn}")
        if has_dividend_data:
            print(f"\nNote: Total returns include price + dividend yield")
        else:
            print(f"\nNote: Using price returns only (no dividend data in pickle)")
    
    # Run all scenarios
    if verbose:
        print(f"\nRunning scenarios...")
    
    all_results = []
    scenario_details = {}
    
    for buy_year in buy_years:
        for eval_years in eval_years_list:
            scenario_key = f"{buy_year}_{eval_years}yr"
            
            # Check if evaluation date is within data range
            eval_date = pd.Timestamp(f"{buy_year + eval_years}-12-31")
            if eval_date > max_date:
                if verbose:
                    print(f"  Skipping {scenario_key}: eval date {eval_date.date()} > max data {max_date.date()}")
                continue
            
            if verbose:
                print(f"  Running: Buy {buy_year}, Eval {eval_years}yr...", end=" ")
            
            result = run_scenario(dmdic, buy_year, eval_years, topn, verbose=False)
            
            if result:
                all_results.append({
                    'buy_year': buy_year,
                    'eval_years': eval_years,
                    'n_stocks': result['n_with_returns'],
                    'mean_return': result['mean_return'],
                    'median_return': result['median_return'],
                    'std_return': result['std_return'],
                    'positive_pct': result['positive_pct'],
                    'min_return': result['min_return'],
                    'max_return': result['max_return'],
                })
                scenario_details[scenario_key] = result
                
                if verbose:
                    print(f"Mean: {result['mean_return']*100:.1f}%, Pos: {result['positive_pct']:.0f}%")
            else:
                if verbose:
                    print("No data")
    
    # Summary table
    summary_df = pd.DataFrame(all_results)
    
    if verbose:
        print(f"\n{'='*70}")
        print("SUMMARY")
        print('='*70)
        
        if not summary_df.empty:
            # Format for display
            display_df = summary_df.copy()
            for col in ['mean_return', 'median_return', 'std_return', 'min_return', 'max_return']:
                if col in display_df.columns:
                    display_df[col] = display_df[col].apply(lambda x: f"{x*100:.1f}%" if not pd.isna(x) else "N/A")
            display_df['positive_pct'] = display_df['positive_pct'].apply(lambda x: f"{x:.0f}%" if not pd.isna(x) else "N/A")
            
            print(display_df.to_string(index=False))
            
            # Best/worst scenarios
            if len(summary_df) > 1:
                valid = summary_df.dropna(subset=['mean_return'])
                if len(valid) > 0:
                    best = valid.loc[valid['mean_return'].idxmax()]
                    worst = valid.loc[valid['mean_return'].idxmin()]
                    print(f"\nBest scenario: Buy {int(best['buy_year'])}, {int(best['eval_years'])}yr hold ({best['mean_return']*100:.1f}% mean)")
                    print(f"Worst scenario: Buy {int(worst['buy_year'])}, {int(worst['eval_years'])}yr hold ({worst['mean_return']*100:.1f}% mean)")
        
        # Top predictors across all scenarios
        print(f"\n{'='*70}")
        print("TOP PREDICTORS (averaged across scenarios)")
        print('='*70)
        
        all_corrs = []
        for key, result in scenario_details.items():
            if 'correlations' in result and not result['correlations'].empty:
                corr_df = result['correlations'].copy()
                corr_df['scenario'] = key
                all_corrs.append(corr_df)
        
        if all_corrs:
            combined = pd.concat(all_corrs, ignore_index=True)
            avg_corrs = combined.groupby('metric')['correlation'].agg(['mean', 'std', 'count']).reset_index()
            avg_corrs = avg_corrs.sort_values('mean', key=abs, ascending=False)
            print(avg_corrs.head(10).to_string(index=False))
        else:
            print("No correlation data available")
    
    # Run OLS analysis on oldest viable data
    if verbose:
        print(f"\n{'='*70}")
        print("OLS: METRICS vs TOTAL RETURNS (oldest viable data)")
        print('='*70)
    
    ols_result = run_ols_metrics_vs_returns(dmdic, topn, min_stocks=500, verbose=verbose)
    
    # Collect all results
    all_results = {
        'summary': summary_df,
        'scenarios': scenario_details,
        'ols_analysis': ols_result,
    }
    
    # Run OLS on all stocks using BoMetric columns (already done above as ols_result)
    # Now also run OLS specifically on TOP 100 postRank stocks with postRank metrics
    if verbose:
        print(f"\n{'='*70}")
        print("OLS: ALL STOCKS with BoMetric columns (reference)")
        print('='*70)
    
    postrank_ols = run_postrank_ols(dmdic, verbose=verbose)
    all_results['postrank_ols'] = postrank_ols
    
    # Run OLS specifically on TOP 100 postRank stocks
    if verbose:
        print(f"\n{'='*70}")
        print("OLS: TOP 100 POSTRANK STOCKS with postRank metrics")
        print('='*70)
    
    top100_ols = run_top100_postrank_ols(dmdic, verbose=verbose)
    all_results['top100_ols'] = top100_ols
    
    # Save all outputs using the new output module
    if save_results and HAS_OUTPUT_MODULE:
        # THE PICKS TABLE IS JOINED BY UNIVERSE FINGERPRINT, NOT BY FILENAME SORT
        # (2026-08-08).  Without this stamp `save_all_outputs` refuses to write
        # `stock_picks.csv` at all -- which is correct: it used to grab the
        # alphabetically-last `postRank_*.pickle` in the working directory and, on the
        # 2026-08-08 run, published picks from the 126-name TEST universe beside returns
        # computed on the 2,613-source CUR3K panel.
        import os as _os
        _panel_stamp = {
            'universe': dmdic.get('universe') or dmdic.get('tickerfilter'),
            'universe_fingerprint': dmdic.get('universe_fingerprint'),
            'dir': _os.path.dirname(loadfname) if loadfname else '',
        }
        output_folder = bt_out.save_all_outputs(all_results, verbose=verbose,
                                                panel_stamp=_panel_stamp)
        all_results['output_folder'] = output_folder
    elif save_results:
        # Fallback: save simple CSVs if output module not available
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        if not summary_df.empty:
            summary_df.to_csv(f"backtest_summary_{timestamp}.csv", index=False)
            if verbose:
                print(f"\nResults saved to: backtest_summary_{timestamp}.csv")
    
    return all_results


# Command-line interface
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Unified Backtesting (No API Calls)')
    parser.add_argument('--loadfname', type=str, default=None,
                        help='BoMetric pickle file to load')
    parser.add_argument('--buy_years', type=str, default='2020,2021,2022',
                        help='Comma-separated buy years (default: 2020,2021,2022)')
    parser.add_argument('--eval_years', type=str, default='1,2,3',
                        help='Comma-separated eval periods in years (default: 1,2,3)')
    parser.add_argument('--topn', type=int, default=100,
                        help='Number of top stocks (default: 100)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress verbose output')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save results to CSV')
    
    args = parser.parse_args()
    
    buy_years = [int(y.strip()) for y in args.buy_years.split(',')]
    eval_years_list = [int(y.strip()) for y in args.eval_years.split(',')]
    
    results = run_all(
        loadfname=args.loadfname,
        buy_years=buy_years,
        eval_years_list=eval_years_list,
        topn=args.topn,
        verbose=not args.quiet,
        save_results=not args.no_save
    )
