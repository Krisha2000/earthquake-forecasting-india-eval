"""
Data Preparation for FARA Model.

Loads and processes India earthquake data into the format required for FARA training.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
try:
    from .config_production import *
except ImportError:
    from config_production import *

# Add parent directory to path for accessing existing data utilities
sys.path.append(os.path.join(BASE_DIR, '..'))

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_lunar_day(dt):
    ref_new_moon = datetime(2000, 1, 6)
    days_since_ref = (dt - ref_new_moon).days
    lunar_day = days_since_ref % 29.53058867
    return int(lunar_day) + 1

def calculate_gutenberg_richter(magnitudes):
    if len(magnitudes) < 2:
        return np.nan, np.nan
    min_mag, mean_mag = np.min(magnitudes), np.mean(magnitudes)
    if (mean_mag - min_mag) == 0:
        return np.nan, np.nan
    b_value = 1 / ((mean_mag - min_mag) * np.log(10))
    a_value = np.log10(len(magnitudes)) + b_value * min_mag
    return a_value, b_value

def get_level(magnitude, maglst=[5, 6, 7]):
    maglevel = 0
    for i, m in enumerate(maglst):
        if magnitude >= m:
            maglevel = i + 1
    return maglevel


def safe_pickle_load(path):
    """Handles legacy pickle formats."""
    import types
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except ModuleNotFoundError as e:
        if "numpy._core" in str(e):
            import sys, types, numpy as np
            np_core = types.ModuleType("numpy._core")
            np_core_multiarray = types.ModuleType("numpy._core.multiarray")
            np_core_umath = types.ModuleType("numpy._core.umath")
            np_core_numeric = types.ModuleType("numpy._core.numeric")

            np_core_multiarray.__dict__.update(np.core.multiarray.__dict__)
            np_core_umath.__dict__.update(np.core.umath.__dict__)
            np_core_numeric.__dict__.update(np.core.numeric.__dict__)

            sys.modules["numpy._core"] = np_core
            sys.modules["numpy._core.multiarray"] = np_core_multiarray
            sys.modules["numpy._core.umath"] = np_core_umath
            sys.modules["numpy._core.numeric"] = np_core_numeric

            with open(path, 'rb') as f:
                return pickle.load(f)
        else:
            raise e


def load_india_catalog():
    """
    Load India earthquake catalog.
    
    Returns:
        DataFrame with columns: date, lat, lon, magnitude, depth, region_id
    """
    catalog_path = os.path.join(DATA_PATH, 'india_data_1970_to_2025.csv')
    
    if not os.path.exists(catalog_path):
        raise FileNotFoundError(f"Catalog not found: {catalog_path}")
    
    print(f"[DATA] Loading catalog from {catalog_path}")
    df = pd.read_csv(catalog_path)
    
    # Assign region IDs based on lat/lon
    df['region_id'] = df.apply(lambda row: get_region_id(row['latitude'], row['longitude']), axis=1)
    
    # Filter valid regions
    df = df[df['region_id'] >= 0]
    
    # Rename columns for consistency
    df = df.rename(columns={'time': 'date', 'latitude': 'lat', 'longitude': 'lon', 'mag': 'magnitude'})
    
    print(f"[DATA] Loaded {len(df)} earthquakes")
    print(f"[DATA] Date range: {df['date'].min()} to {df['date'].max()}")
    
    return df


def get_region_id(lat, lon):
    """
    Convert lat/lon to region ID.
    
    Returns:
        region_id: 0 to NUM_REGIONS-1, or -1 if out of bounds
    """
    if lat < LAT_MIN or lat >= LAT_MAX or lon < LON_MIN or lon >= LON_MAX:
        return -1
    
    lat_idx = int((lat - LAT_MIN) / GRID_SIZE_DEG)
    lon_idx = int((lon - LON_MIN) / GRID_SIZE_DEG)
    
    if lat_idx >= NUM_REGIONS_Y or lon_idx >= NUM_REGIONS_X:
        return -1
    
    return lat_idx * NUM_REGIONS_X + lon_idx


def prepare_daily_data(start_year, end_year):
    """
    Prepare daily earthquake data for training.
    
    Args:
        start_year: Start year for training data
        end_year: End year for training data
    
    Returns:
        X_maps: (days, regions, 50, 50, 5) - daily maps
        X_feats: (days, regions, 282) - daily features
        y: (days, regions) - daily labels
        dates: List of dates
    """
    print(f"\n[DATA] Preparing data for {start_year}-{end_year}")
    
    # Load catalog
    catalog = load_india_catalog()
    print(f"\n[DATA] Preparing REAL data for {start_year}-{end_year}")
    
    # Imports for data processing
    import geopandas as gpd
    from PIL import Image, ImageDraw
    from tqdm import tqdm
    from shapely.geometry import box
    
    # Paths
    INDIA_CATALOG_CSV = os.path.join(DATA_PATH, "india_data_1970_to_2025.csv")
    INDIA_GEOLOGY_SHP = os.path.join(DATA_PATH, "geology", "Geology 2M.shp")
    INDIA_FAULT_SHP = os.path.join(DATA_PATH, "fault", "FAULT_2M.shp")
    
    if not os.path.exists(INDIA_CATALOG_CSV):
        raise FileNotFoundError(f"Catalog not found: {INDIA_CATALOG_CSV}")
        
    # --- Load Raw Data ---
    print(f"[DATA] Loading catalog from {INDIA_CATALOG_CSV}")
    raw_catalog = pd.read_csv(INDIA_CATALOG_CSV)
    raw_catalog['time'] = pd.to_datetime(raw_catalog['time']).dt.tz_localize(None)
    # Handle magnitude parsing if needed (some files have '4.5 mb')
    if raw_catalog['mag'].dtype == object:
        raw_catalog['mag'] = pd.to_numeric(raw_catalog['mag'].astype(str).str.split(' ').str[0], errors='coerce')
    
    raw_catalog.dropna(subset=['mag', 'time', 'latitude', 'longitude'], inplace=True)
    print(f"[DATA] Catalog loaded ({len(raw_catalog)} records)")

    # --- Load Shapefiles ---
    print("[DATA] Loading shapefiles...")
    geology_shp = gpd.read_file(INDIA_GEOLOGY_SHP)
    fault_shp = gpd.read_file(INDIA_FAULT_SHP)
    
    GEOLOGY_ATTRIBUTE_COLUMN = 'STRATIGRAP'
    if GEOLOGY_ATTRIBUTE_COLUMN not in geology_shp.columns:
        # Try to find the column if name is different
        print(f"⚠️ Column '{GEOLOGY_ATTRIBUTE_COLUMN}' not found. Available: {geology_shp.columns}")
        # Fallback or error? Let's assume it exists or use the first column
        pass

    # --- Grid setup ---
    # Use config values
    lat_bins = np.arange(LAT_MIN, LAT_MAX + GRID_SIZE_DEG, GRID_SIZE_DEG)
    lon_bins = np.arange(LON_MIN, LON_MAX + GRID_SIZE_DEG, GRID_SIZE_DEG)
    
    # Define regions
    regions = [
        {'id': i * NUM_REGIONS_X + j,
         'min_lon': lon_bins[j], 'max_lon': lon_bins[j+1],
         'min_lat': lat_bins[i], 'max_lat': lat_bins[i+1]}
        for i in range(NUM_REGIONS_Y)
        for j in range(NUM_REGIONS_X)
    ]
    
    # --- Rasterize static maps ---
    STATIC_MAPS_CACHE = os.path.join(DATA_PATH, "static_maps_cache.npy")
    
    if os.path.exists(STATIC_MAPS_CACHE):
        print(f"[DATA] Loading cached static maps from {STATIC_MAPS_CACHE}")
        static_maps = np.load(STATIC_MAPS_CACHE, allow_pickle=True).item()
    else:
        print("[DATA] Rasterizing static maps (Geology & Faults) using PIL...")
        unique_geologies = geology_shp[GEOLOGY_ATTRIBUTE_COLUMN].astype(str).unique()
        lithology_to_int = {name: i for i, name in enumerate(unique_geologies, 1)}
    
        # Consistent color map
        np.random.seed(42)
        color_map = np.random.randint(0, 256, (len(lithology_to_int) + 1, 3))
        color_map[0] = [0, 0, 0]
    
        static_maps = {}
        
        def transform_coords(coords, min_lon, max_lon, min_lat, max_lat, width, height):
            """Transform lat/lon to pixel coordinates."""
            pixels = []
            for x, y in coords:
                px = int((x - min_lon) / (max_lon - min_lon) * width)
                py = int((max_lat - y) / (max_lat - min_lat) * height)
                pixels.append((px, py))
            return pixels

        for region in tqdm(regions, desc="Rasterizing static maps"):
            # Geology Map
            geo_img = Image.new('I', (MAP_WIDTH, MAP_HEIGHT), 0) # 32-bit integer for lithology ID
            draw_geo = ImageDraw.Draw(geo_img)
            
            # Filter geology shapes that intersect region
            # Optimization: Use spatial index if possible, but for now just iterate relevant ones?
            # Or just rely on clipping.
            # Actually, iterating all shapes for every region is slow.
            # But we only do this once.
            
            # Let's use geopandas cx index for speed
            region_box = box(region['min_lon'], region['min_lat'], region['max_lon'], region['max_lat'])
            
            # Geology
            # Use simple intersection check or just draw all? Drawing all is too slow.
            # Use cx index
            relevant_geo = geology_shp.cx[region['min_lon']:region['max_lon'], region['min_lat']:region['max_lat']]
            
            for _, row in relevant_geo.iterrows():
                geom = row.geometry
                val = lithology_to_int.get(str(row[GEOLOGY_ATTRIBUTE_COLUMN]), 0)
                
                if geom.geom_type == 'Polygon':
                    polys = [geom]
                elif geom.geom_type == 'MultiPolygon':
                    polys = geom.geoms
                else:
                    continue
                    
                for poly in polys:
                    # Transform coords
                    ext_coords = transform_coords(poly.exterior.coords, 
                                                region['min_lon'], region['max_lon'], 
                                                region['min_lat'], region['max_lat'], 
                                                MAP_WIDTH, MAP_HEIGHT)
                    draw_geo.polygon(ext_coords, fill=val)

            geo_arr = np.array(geo_img)
            # Map IDs to RGB
            # Handle out of bounds indices if any (shouldn't be)
            geo_arr = np.clip(geo_arr, 0, len(color_map)-1)
            geo_map_rgb = color_map[geo_arr].astype(np.uint8)

            # Faults Map
            fault_img = Image.new('L', (MAP_WIDTH, MAP_HEIGHT), 0) # 8-bit grayscale
            draw_fault = ImageDraw.Draw(fault_img)
            
            relevant_faults = fault_shp.cx[region['min_lon']:region['max_lon'], region['min_lat']:region['max_lat']]
            
            for _, row in relevant_faults.iterrows():
                geom = row.geometry
                
                if geom.geom_type == 'LineString':
                    lines = [geom]
                elif geom.geom_type == 'MultiLineString':
                    lines = geom.geoms
                else:
                    continue
                    
                for line in lines:
                    coords = transform_coords(line.coords, 
                                            region['min_lon'], region['max_lon'], 
                                            region['min_lat'], region['max_lat'], 
                                            MAP_WIDTH, MAP_HEIGHT)
                    draw_fault.line(coords, fill=255, width=1)
                    
            fault_map = np.array(fault_img)
            fault_map = fault_map[..., np.newaxis] # (H, W, 1)

            static_maps[region['id']] = (geo_map_rgb, fault_map)
        
        # Save cache
        print(f"[DATA] Saving static maps to {STATIC_MAPS_CACHE}")
        np.save(STATIC_MAPS_CACHE, static_maps)

    # --- Process Daily Data ---
    start_date = datetime(start_year, 1, 1)
    end_date = datetime(end_year + 1, 1, 1)
    
    # Filter catalog for relevant period (need history for features)
    history_start = start_date - timedelta(days=365)
    relevant_catalog = raw_catalog[raw_catalog['time'] >= history_start]
    
    dates = pd.date_range(start_date, end_date - timedelta(days=1), freq='D')
    num_days = len(dates)
    
    # Check cache
    cache_file = os.path.join(DATA_PATH, f"daily_data_cache_v2_{start_year}_{end_year}.npz")
    if os.path.exists(cache_file):
        print(f"[DATA] Loading cached daily data from {cache_file}")
        data = np.load(cache_file, allow_pickle=True)
        return data['X_static'], data['X_dynamic'], data['X_feats'], data['y'], pd.to_datetime(data['dates'])

    print(f"[DATA] Processing {num_days} days from {start_date.date()} to {dates[-1].date()}")
    
    # Prepare Static Maps (Regions, H, W, 4)
    # Channels: Geology(3) + Fault(1)
    print("[DATA] Preparing static maps array...")
    X_static = np.zeros((NUM_REGIONS, MAP_HEIGHT, MAP_WIDTH, 4), dtype=np.uint8)
    for r_id in range(NUM_REGIONS):
        if r_id in static_maps:
            geo_map, fault_map = static_maps[r_id]
            X_static[r_id] = np.concatenate([geo_map, fault_map], axis=-1)
            
    # Initialize Dynamic Arrays
    # X_dynamic: (Days, Regions, H, W, 1) - EQ Density
    X_dynamic = np.zeros((num_days, NUM_REGIONS, MAP_HEIGHT, MAP_WIDTH, 1), dtype=np.float32)
    X_feats = np.zeros((num_days, NUM_REGIONS, FEATURE_SIZE), dtype=np.float32)
    y = np.zeros((num_days, NUM_REGIONS), dtype=np.int32)
    
    for day_idx, target_date in enumerate(tqdm(dates, desc="Processing daily data")):
        one_year_prior = target_date - timedelta(days=365)
        one_year_later = target_date + timedelta(days=365)
        
        # Slices for this day
        catalog_past_year = relevant_catalog[
            (relevant_catalog['time'] >= one_year_prior) & (relevant_catalog['time'] < target_date)
        ]
        catalog_future_year = raw_catalog[
            (raw_catalog['time'] >= target_date) & (raw_catalog['time'] < one_year_later)
        ]
        
        for region in regions:
            r_id = region['id']
            
            # 1. Earthquake Density Map (Channel 5)
            eq_dist_map = np.zeros((MAP_HEIGHT, MAP_WIDTH, 1), dtype=np.uint8)
            
            region_eqs_past = catalog_past_year[
                (catalog_past_year['latitude'] >= region['min_lat']) &
                (catalog_past_year['latitude'] < region['max_lat']) &
                (catalog_past_year['longitude'] >= region['min_lon']) &
                (catalog_past_year['longitude'] < region['max_lon'])
            ]
            
            if not region_eqs_past.empty:
                lons = region_eqs_past['longitude'].values
                lats = region_eqs_past['latitude'].values
                mags = region_eqs_past['mag'].values
                
                # Map lat/lon to pixel coordinates
                px = ((lons - region['min_lon']) / (region['max_lon'] - region['min_lon'])) * MAP_WIDTH
                py = ((region['max_lat'] - lats) / (region['max_lat'] - region['min_lat'])) * MAP_HEIGHT
                
                for x_px, y_px, m in zip(px, py, mags):
                    x_px = int(np.clip(x_px, 0, MAP_WIDTH - 1))
                    y_px = int(np.clip(y_px, 0, MAP_HEIGHT - 1))
                    # Simple density: max magnitude * 30 (clipped at 255 later)
                    val = int(m * 30)
                    eq_dist_map[y_px, x_px, 0] = max(eq_dist_map[y_px, x_px, 0], val)
            
            # Save dynamic map (normalized)
            X_dynamic[day_idx, r_id] = eq_dist_map.astype(np.float32) / 255.0
            
            # 2. Features
            features = np.zeros(FEATURE_SIZE, dtype=np.float32)
            if not region_eqs_past.empty:
                mags_past = region_eqs_past['mag'].values
                a_val, b_val = calculate_gutenberg_richter(mags_past)
                
                features[206] = b_val if not np.isnan(b_val) else 0
                features[228] = a_val if not np.isnan(a_val) else 0
                features[65] = get_lunar_day(region_eqs_past['time'].max())
                
                features[0] = len(mags_past) # Count
                features[1] = np.mean(mags_past) # Mean mag
                features[2] = np.max(mags_past) # Max mag
                
            X_feats[day_idx, r_id] = features
            
            # 3. Label (Max mag in next year)
            region_eqs_future = catalog_future_year[
                (catalog_future_year['latitude'] >= region['min_lat']) &
                (catalog_future_year['latitude'] < region['max_lat']) &
                (catalog_future_year['longitude'] >= region['min_lon']) &
                (catalog_future_year['longitude'] < region['max_lon'])
            ]
            
            max_mag_future = region_eqs_future['mag'].max() if not region_eqs_future.empty else 0
            y[day_idx, r_id] = get_level(max_mag_future)
    
    print(f"[DATA] X_static shape: {X_static.shape}", flush=True)
    print(f"[DATA] X_dynamic shape: {X_dynamic.shape}", flush=True)
    print(f"[DATA] X_feats shape: {X_feats.shape}")
    print(f"[DATA] y shape: {y.shape}")
    
    # Save cache (v2)
    # Save cache (v2)
    print(f"[DATA] Saving daily data cache to {cache_file}", flush=True)
    try:
        # Use savez instead of savez_compressed to save memory/cpu
        np.savez(cache_file, X_static=X_static, X_dynamic=X_dynamic, X_feats=X_feats, y=y, dates=dates)
        print(f"[DATA] Cache saved successfully.", flush=True)
    except Exception as e:
        print(f"[DATA] ⚠️ Failed to save cache: {e}", flush=True)

    return X_static, X_dynamic, X_feats, y, dates


def create_sliding_windows(X_maps, X_feats, y, window_size=WINDOW_SIZE):
    """
    Create sliding window sequences.
    
    Args:
        X_maps: (days, regions, h, w, c)
        X_feats: (days, regions, features)
        y: (days, regions)
        window_size: Number of days in each window
    
    Returns:
        X_maps_seq: (samples, window_size, regions, h, w, c)
        X_feats_seq: (samples, window_size, regions, features)
        y_seq: (samples, regions) - target for last day
    """
    num_days = X_maps.shape[0]
    num_samples = num_days - window_size + 1
    
    X_maps_seq = []
    X_feats_seq = []
    y_seq = []
    
    for i in range(num_samples):
        X_maps_seq.append(X_maps[i:i+window_size])
        X_feats_seq.append(X_feats[i:i+window_size])
        y_seq.append(y[i+window_size-1])  # Target is last day
    
    X_maps_seq = np.array(X_maps_seq)
    X_feats_seq = np.array(X_feats_seq)
    y_seq = np.array(y_seq)
    
    print(f"[DATA] Created {num_samples} sliding window samples")
    print(f"[DATA] X_maps_seq shape: {X_maps_seq.shape}")
    print(f"[DATA] X_feats_seq shape: {X_feats_seq.shape}")
    print(f"[DATA] y_seq shape: {y_seq.shape}")
    
    return X_maps_seq, X_feats_seq, y_seq


def save_prepared_data(X_maps, X_feats, y, dates, prefix='train'):
    """Save prepared data to disk."""
    np.save(os.path.join(DATA_PATH, f'{prefix}_maps.npy'), X_maps)
    np.save(os.path.join(DATA_PATH, f'{prefix}_feats.npy'), X_feats)
    np.save(os.path.join(DATA_PATH, f'{prefix}_labels.npy'), y)
    
    with open(os.path.join(DATA_PATH, f'{prefix}_dates.pkl'), 'wb') as f:
        pickle.dump(dates, f)
    
    print(f"[DATA] Saved prepared data to {DATA_PATH}")


def load_prepared_data(prefix='train'):
    """Load prepared data from disk."""
    X_maps = np.load(os.path.join(DATA_PATH, f'{prefix}_maps.npy'))
    X_feats = np.load(os.path.join(DATA_PATH, f'{prefix}_feats.npy'))
    y = np.load(os.path.join(DATA_PATH, f'{prefix}_labels.npy'))
    
    with open(os.path.join(DATA_PATH, f'{prefix}_dates.pkl'), 'rb') as f:
        dates = pickle.load(f)
    
    print(f"[DATA] Loaded prepared data from {DATA_PATH}")
    
    return X_maps, X_feats, y, dates


if __name__ == "__main__":
    # Prepare training data
    X_maps, X_feats, y, dates = prepare_daily_data(
        start_year=TRAIN_START_YEAR,
        end_year=TRAIN_END_YEAR
    )
    
    # Create sliding windows
    X_maps_seq, X_feats_seq, y_seq = create_sliding_windows(X_maps, X_feats, y)
    
    # Save
    save_prepared_data(X_maps_seq, X_feats_seq, y_seq, dates, prefix='train')
    
    print("\n✅ Data preparation complete!")
