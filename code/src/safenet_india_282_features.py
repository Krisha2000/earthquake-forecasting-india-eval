"""
SafeNet-Inspired India 282-D Catalog Feature Extractor.

This module provides a standalone, testable, and scientifically defensible
reconstruction of the nominal 282-dimensional catalog feature representation
for the Indian earthquake catalog.

IMPORTANT DISCLAIMER:
- The original upstream SafeNet feature extractor script was omitted from
  the archived CodeOcean capsule.
- This module implements the reconstructed specification documented in:
  research_outputs/CODE_AUDIT_FULL/SAFE_NET_INSPIRED_INDIA_282_FEATURE_SPEC_V2.md
- It is NOT claimed to be an exact reproduction of the unreleased original script.
- Contains NO model code, NO training code, and does NOT modify existing generators.
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Reference New Moon: 2000-01-06 18:14:00 UTC
LUNAR_SYNODIC_PERIOD_DAYS = 29.53058867
LUNAR_REF_DATE = datetime(2000, 1, 6, 18, 14, 0)

# Feature Dimension and Ablation Mode Constants
FEATURE_DIM = 282
NON_LUNAR_DIM = 217
LUNAR_DIM = 65
LUNAR_START_IDX = 65
LUNAR_END_IDX = 130  # Slices indices 65 to 129 inclusive (65 dimensions)

MODE_FULL_282 = "FULL_282"
MODE_NO_LUNAR_217 = "NO_LUNAR_217"
SUPPORTED_FEATURE_MODES = [MODE_FULL_282, MODE_NO_LUNAR_217]

def apply_feature_mode(features, feature_mode=MODE_FULL_282, mode=None):
    """
    Applies the feature configuration mode to a 282-D feature vector or tensor.

    Modes:
      - 'FULL_282': Retains all 282 features enabled.
      - 'NO_LUNAR_217': Masks lunar indices 65:130 (65 dimensions) to 0.0,
        leaving 217 active dimensions while preserving exact shape (..., 282).

    Scientific Note:
      - 282-D is the primary SafeNet-inspired structural representation.
      - Lunar features (indices 65-129) are classified as an INDIA-STANDARDIZED ADAPTATION
        and are retained for tensor structural completeness.
      - Lunar features are scientifically treated as an explicit ablation study.
      - The main seismologically conservative representation contains 217 non-lunar dimensions.
      - This does NOT mean the original SafeNet had exactly these executable formulas;
        the upstream extractor is unavailable.
    """
    target_mode = mode if mode is not None else feature_mode
    if target_mode not in SUPPORTED_FEATURE_MODES:
        raise ValueError(f"Unsupported feature_mode '{target_mode}'. Choose from {SUPPORTED_FEATURE_MODES}")

    if target_mode == MODE_FULL_282:
        return features

    # NO_LUNAR_217 mode: zero out indices 65 to 129
    if isinstance(features, np.ndarray):
        out = features.copy()
        out[..., LUNAR_START_IDX:LUNAR_END_IDX] = 0.0
        return out
    else:
        try:
            import torch
            if isinstance(features, torch.Tensor):
                out = features.clone()
                out[..., LUNAR_START_IDX:LUNAR_END_IDX] = 0.0
                return out
        except ImportError:
            pass
        out = np.array(features, copy=True)
        out[..., LUNAR_START_IDX:LUNAR_END_IDX] = 0.0
        return out

MAG_RANGES = [
    (0.0, 3.0),   # 0-3
    (3.0, 5.0),   # 3-5
    (5.0, 7.0),   # 5-7
    (7.0, 10.0)   # 7+
]

def extract_top5_magnitudes(events_df, window_start, window_end):
    """
    Extract top-5 earthquake magnitudes within window [window_start, window_end).
    Ties broken deterministically: magnitude descending, timestamp ascending.
    Returns:
        mags: array of 5 float32 (zero-padded if < 5 events)
        top_events: list of up to 5 event Series
    """
    if events_df.empty:
        return np.zeros(5, dtype=np.float32), []
    
    sub = events_df[
        (events_df['time'] >= window_start) & (events_df['time'] < window_end)
    ]
    if sub.empty:
        return np.zeros(5, dtype=np.float32), []
    
    # Deterministic sort: mag desc, time asc
    sorted_sub = sub.sort_values(by=['mag', 'time'], ascending=[False, True])
    top_records = [row for _, row in sorted_sub.head(5).iterrows()]
    
    mags = np.zeros(5, dtype=np.float32)
    for i, rec in enumerate(top_records):
        mags[i] = float(rec['mag'])
        
    return mags, top_records

def extract_lunar_features(top_records):
    """
    Extract lunar phase information for each of the top-5 events.
    Formula: theta = 2*pi*(delta_days % 29.530588)/29.530588
             lunar = (sin(theta) + 1.0) / 2.0
    Returns:
        lunars: array of 5 float32 in [0, 1], zero-padded for missing events.
    """
    lunars = np.zeros(5, dtype=np.float32)
    for i, rec in enumerate(top_records):
        t = rec['time']
        delta_days = (t - LUNAR_REF_DATE).total_seconds() / 86400.0
        phase_days = delta_days % LUNAR_SYNODIC_PERIOD_DAYS
        theta = 2.0 * np.pi * (phase_days / LUNAR_SYNODIC_PERIOD_DAYS)
        val = (np.sin(theta) + 1.0) / 2.0
        lunars[i] = float(np.clip(val, 0.0, 1.0))
    return lunars

def extract_magnitude_counts(events_df, window_start, window_end):
    """
    Extract event counts across the 4 standard magnitude bins:
    [0, 3), [3, 5), [5, 7), [7, inf) in [window_start, window_end).
    Returns:
        counts: array of 4 float32
    """
    counts = np.zeros(4, dtype=np.float32)
    if events_df.empty:
        return counts
        
    sub = events_df[
        (events_df['time'] >= window_start) & (events_df['time'] < window_end)
    ]
    if sub.empty:
        return counts
        
    mags = sub['mag'].values
    counts[0] = float(np.sum((mags >= 0.0) & (mags < 3.0)))
    counts[1] = float(np.sum((mags >= 3.0) & (mags < 5.0)))
    counts[2] = float(np.sum((mags >= 5.0) & (mags < 7.0)))
    counts[3] = float(np.sum(mags >= 7.0))
    return counts

def extract_depth_counts(events_df, window_start, window_end):
    """
    Extract event counts across 2 focal depth bins:
    gt70km (>70 km) and lt70km (<=70 km) in [window_start, window_end).
    Missing depths treated as crustal (<= 70 km).
    Returns:
        counts: array of 2 float32 [gt70km, lt70km]
    """
    counts = np.zeros(2, dtype=np.float32)
    if events_df.empty:
        return counts
        
    sub = events_df[
        (events_df['time'] >= window_start) & (events_df['time'] < window_end)
    ]
    if sub.empty:
        return counts
        
    depths = sub['depth'].fillna(0.0).values
    counts[0] = float(np.sum(depths > 70.0))
    counts[1] = float(np.sum(depths <= 70.0))
    return counts

def calculate_gr(magnitudes):
    """
    Aki (1965) maximum-likelihood Gutenberg-Richter estimator.
    Returns:
        a_val, b_val (float32)
    """
    if len(magnitudes) < 2:
        return 0.0, 0.0
    min_mag = float(np.min(magnitudes))
    mean_mag = float(np.mean(magnitudes))
    diff = mean_mag - min_mag
    if diff <= 1e-5:
        return 0.0, 0.0
    b_val = 1.0 / (diff * np.log(10.0))
    a_val = np.log10(len(magnitudes)) + b_val * min_mag
    return float(a_val), float(b_val)

def calculate_gr_statistics(events_df, window_start, window_end):
    """
    Compute Gutenberg-Richter and statistical indicators:
    b_value, a_value, mean_mag, std_dev_mag, prob_dense_M6.
    Returns:
        dict of floats
    """
    res = {
        'b_value': 0.0, 'a_value': 0.0,
        'mean_mag': 0.0, 'std_dev_mag': 0.0, 'prob_dense_M6': 0.0
    }
    if events_df.empty:
        return res
        
    sub = events_df[
        (events_df['time'] >= window_start) & (events_df['time'] < window_end)
    ]
    if sub.empty:
        return res
        
    mags = sub['mag'].values
    N = len(mags)
    res['mean_mag'] = float(np.mean(mags))
    if N >= 2:
        res['std_dev_mag'] = float(np.std(mags, ddof=1))
        a_val, b_val = calculate_gr(mags)
        res['a_value'] = a_val
        res['b_value'] = b_val
        min_mag = float(np.min(mags))
        if b_val > 0.0:
            res['prob_dense_M6'] = float(10.0 ** (-b_val * (6.0 - min_mag)))
            
    return res

def calculate_latest100_features(events_df, target_date):
    """
    Compute features from the latest 100 events prior to target_date:
    b_value, a_value, mean_mag, a_div_b, mse_gr, delta_T, dE.
    Returns:
        dict of floats
    """
    res = {
        'b_value_100': 0.0, 'a_value_100': 0.0, 'mean_mag_100': 0.0,
        'a_div_b_100': 0.0, 'mse_gr_100': 0.0,
        'delta_T_100': 0.0, 'dE_100': 0.0
    }
    if events_df.empty:
        return res
        
    sub = events_df[events_df['time'] < target_date]
    if sub.empty:
        return res
        
    sub_100 = sub.sort_values(by='time', ascending=True).tail(100)
    N = len(sub_100)
    mags = sub_100['mag'].values
    res['mean_mag_100'] = float(np.mean(mags))
    
    # RMS Energy release
    res['dE_100'] = float(np.sqrt(np.mean(10.0 ** (4.8 + 1.5 * mags))))
    
    if N >= 2:
        t_first = sub_100['time'].iloc[0]
        t_last = sub_100['time'].iloc[-1]
        res['delta_T_100'] = float((t_last - t_first).total_seconds() / 86400.0)
        
        a_val, b_val = calculate_gr(mags)
        res['a_value_100'] = a_val
        res['b_value_100'] = b_val
        if b_val > 1e-5:
            res['a_div_b_100'] = float(a_val / b_val)
            
        # G-R MSE
        if N >= 5:
            unique_mags = np.sort(np.unique(mags))
            cum_counts = np.array([np.sum(mags >= m) for m in unique_mags])
            log_n = np.log10(cum_counts)
            pred_log_n = a_val - b_val * unique_mags
            res['mse_gr_100'] = float(np.mean((log_n - pred_log_n) ** 2))
            
    return res

def calculate_interval_features(events_df, window_start, window_end):
    """
    Calculate inter-event time and dispersion ratio across 4 magnitude bins
    in [window_start, window_end).
    Returns:
        mean_intervals: array of 4 floats
        dispersion_ratios: array of 4 floats
    """
    mean_intervals = np.zeros(4, dtype=np.float32)
    dispersions = np.zeros(4, dtype=np.float32)
    if events_df.empty:
        return mean_intervals, dispersions
        
    sub = events_df[
        (events_df['time'] >= window_start) & (events_df['time'] < window_end)
    ]
    if sub.empty:
        return mean_intervals, dispersions
        
    for r_idx, (m_low, m_high) in enumerate(MAG_RANGES):
        sub_bin = sub[(sub['mag'] >= m_low) & (sub['mag'] < m_high)]
        if len(sub_bin) >= 2:
            sub_bin = sub_bin.sort_values(by='time', ascending=True)
            times = sub_bin['time'].values
            dts = (times[1:] - times[:-1]) / np.timedelta64(1, 'D')
            m_dt = float(np.mean(dts))
            s_dt = float(np.std(dts, ddof=1)) if len(dts) >= 2 else 0.0
            mean_intervals[r_idx] = m_dt
            if m_dt > 1e-5:
                dispersions[r_idx] = float(s_dt / m_dt)
                
    return mean_intervals, dispersions

def extract_raw_282_vector(catalog_df, target_date, min_lat, max_lat, min_lon, max_lon, feature_mode=MODE_FULL_282, mode=None):
    """
    Extract unnormalized 282-D feature vector for a single spatial cell and target date.

    Args:
        catalog_df: DataFrame of earthquake events
        target_date: Target prediction date (datetime)
        min_lat, max_lat, min_lon, max_lon: Cell bounding box
        feature_mode: Feature ablation mode ('FULL_282' or 'NO_LUNAR_217')
        mode: Alias for feature_mode (for backward compatibility)

    Returns:
        feat_vector: (282,) numpy array, float32
    """
    target_mode = mode if mode is not None else feature_mode
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    
    # 1. Filter spatially
    cell_events = catalog_df[
        (catalog_df['latitude'] >= min_lat) & (catalog_df['latitude'] < max_lat) &
        (catalog_df['longitude'] >= min_lon) & (catalog_df['longitude'] < max_lon)
    ]
    
    # Define windows
    annual_start = target_date - timedelta(days=365)
    monthly_windows = [
        (target_date - timedelta(days=30 * m), target_date - timedelta(days=30 * (m - 1)))
        for m in range(1, 13)
    ]
    
    # --- Group 1 & 2: Top-5 Magnitudes and Lunar Phase (0-129) ---
    # Annual: 0-4 (mag), 65-69 (lunar)
    ann_mags, ann_top = extract_top5_magnitudes(cell_events, annual_start, target_date)
    ann_lunar = extract_lunar_features(ann_top)
    vec[0:5] = ann_mags
    vec[65:70] = ann_lunar
    
    # 12 Months: 5-64 (mag), 70-129 (lunar)
    for m_idx, (w_start, w_end) in enumerate(monthly_windows):
        m_mags, m_top = extract_top5_magnitudes(cell_events, w_start, w_end)
        m_lunar = extract_lunar_features(m_top)
        vec[5 + m_idx*5 : 5 + (m_idx+1)*5] = m_mags
        vec[70 + m_idx*5 : 70 + (m_idx+1)*5] = m_lunar
        
    # --- Group 3: Event Counts by Magnitude (130-177) ---
    for m_idx, (w_start, w_end) in enumerate(monthly_windows):
        vec[130 + m_idx*4 : 130 + (m_idx+1)*4] = extract_magnitude_counts(cell_events, w_start, w_end)
        
    # --- Group 4: Event Counts by Depth (178-201) ---
    for m_idx, (w_start, w_end) in enumerate(monthly_windows):
        vec[178 + m_idx*2 : 178 + (m_idx+1)*2] = extract_depth_counts(cell_events, w_start, w_end)
        
    # --- Group 5: G-R and Statistics (202-271) ---
    # Annual stats
    ann_gr = calculate_gr_statistics(cell_events, annual_start, target_date)
    vec[202] = ann_gr['b_value']
    vec[216] = ann_gr['a_value']
    vec[230] = ann_gr['mean_mag']
    vec[244] = ann_gr['std_dev_mag']
    vec[257] = ann_gr['prob_dense_M6']
    
    # 12 Monthly stats
    for m_idx, (w_start, w_end) in enumerate(monthly_windows):
        m_gr = calculate_gr_statistics(cell_events, w_start, w_end)
        vec[203 + m_idx] = m_gr['b_value']
        vec[217 + m_idx] = m_gr['a_value']
        vec[231 + m_idx] = m_gr['mean_mag']
        vec[245 + m_idx] = m_gr['std_dev_mag']
        vec[258 + m_idx] = m_gr['prob_dense_M6']
        
    # Latest 100 events stats
    l100 = calculate_latest100_features(cell_events, target_date)
    vec[215] = l100['b_value_100']
    vec[229] = l100['a_value_100']
    vec[243] = l100['mean_mag_100']
    vec[270] = l100['a_div_b_100']
    vec[271] = l100['mse_gr_100']
    
    # --- Group 6: Interval & Energy Features (272-281) ---
    vec[272] = l100['delta_T_100']
    vec[273] = l100['dE_100']
    
    # Recurrence intervals (Annual)
    m_intervals, d_ratios = calculate_interval_features(cell_events, annual_start, target_date)
    vec[274:278] = m_intervals
    vec[278:282] = d_ratios
    
    return apply_feature_mode(vec, feature_mode=target_mode)

def normalize_282_vector(raw_vector, norm_params, feature_mode=MODE_FULL_282, mode=None):
    """
    Normalize raw 282-D vector using training-only statistics.
    Formula: (x - min) / (max - min), clipped to [0.0, 1.0].
    If max == min: 0.0.

    Args:
        raw_vector: (..., 282) numpy array of unnormalized features
        norm_params: Dict of training min and max arrays
        feature_mode: Feature ablation mode ('FULL_282' or 'NO_LUNAR_217')
        mode: Alias for feature_mode (for backward compatibility)

    Returns:
        norm: (..., 282) normalized float32 array
    """
    target_mode = mode if mode is not None else feature_mode
    mins = norm_params['train_min']
    maxs = norm_params['train_max']
    diffs = maxs - mins
    
    norm = np.zeros_like(raw_vector, dtype=np.float32)
    valid_mask = diffs > 1e-7
    norm[valid_mask] = (raw_vector[valid_mask] - mins[valid_mask]) / diffs[valid_mask]
    norm[~valid_mask] = 0.0
    norm = np.clip(norm, 0.0, 1.0)
    return apply_feature_mode(norm, feature_mode=target_mode)
