"""
Builds the geological matrices (D, F) for India using REAL data.
Strictly follows the mathematical formulation:
- D: Great-Circle Distance (Haversine)
- F: Fault Connectivity (Intersection with Fault Shapefile)

NO HEURISTICS. NO RANDOM DATA.
"""

import numpy as np
import os
import geopandas as gpd
from shapely.geometry import box, LineString, Point
from math import radians, cos, sin, asin, sqrt

try:
    from .config_production import *
except ImportError:
    from config_production import *


def haversine(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees).
    """
    # Convert decimal degrees to radians 
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])

    # Haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371 # Radius of earth in kilometers. Use 6371 for km
    return c * r


def get_region_center(region_id):
    """Get (lon, lat) center of a region."""
    row = region_id // NUM_REGIONS_X
    col = region_id % NUM_REGIONS_X
    
    # Grid bins from config
    lat_min = LAT_BINS[row]
    lat_max = LAT_BINS[row+1]
    lon_min = LON_BINS[col]
    lon_max = LON_BINS[col+1]
    
    center_lat = (lat_min + lat_max) / 2.0
    center_lon = (lon_min + lon_max) / 2.0
    
    return center_lon, center_lat


def get_region_polygon(region_id):
    """Get shapely Polygon for a region."""
    row = region_id // NUM_REGIONS_X
    col = region_id % NUM_REGIONS_X
    
    lat_min = LAT_BINS[row]
    lat_max = LAT_BINS[row+1]
    lon_min = LON_BINS[col]
    lon_max = LON_BINS[col+1]
    
    return box(lon_min, lat_min, lon_max, lat_max)


def build_distance_matrix(num_regions=NUM_REGIONS):
    """
    Build Distance Matrix (D) using Great-Circle Distance.
    Returns: (num_regions, num_regions) matrix in Kilometers.
    """
    print(f"[GRAPH] Building Distance Matrix (Great-Circle) for {num_regions} regions...")
    D = np.zeros((num_regions, num_regions), dtype=np.float32)
    
    centers = [get_region_center(i) for i in range(num_regions)]
    
    for i in range(num_regions):
        for j in range(num_regions):
            if i == j:
                D[i, j] = 0.0
            else:
                lon1, lat1 = centers[i]
                lon2, lat2 = centers[j]
                D[i, j] = haversine(lon1, lat1, lon2, lat2)
                
    print(f"[GRAPH] Distance Matrix built. Max dist: {D.max():.2f} km")
    return D


def build_fault_matrix(fault_shp_path, num_regions=NUM_REGIONS):
    """
    Build Fault Connectivity Matrix (F) using Shapefile Intersection.
    F[i,j] = 1 if region i and region j are connected by the SAME fault line.
    """
    print(f"[GRAPH] Building Fault Matrix from {fault_shp_path}...")
    
    if not os.path.exists(fault_shp_path):
        raise FileNotFoundError(f"CRITICAL: Fault shapefile not found at {fault_shp_path}")
        
    gdf = gpd.read_file(fault_shp_path)
    print(f"[GRAPH] Loaded {len(gdf)} fault lines.")
    
    F = np.zeros((num_regions, num_regions), dtype=np.float32)
    
    # Pre-compute region polygons
    region_polys = [get_region_polygon(i) for i in range(num_regions)]
    
    # Optimization: Instead of N^2 intersection checks against all faults,
    # iterate through faults and find which regions they touch.
    
    # Create a spatial index for regions could be faster, but N=110 is small.
    # We can just iterate.
    
    for idx, fault in gdf.iterrows():
        geom = fault.geometry
        if not geom.is_valid:
            continue
            
        # Find all regions this fault intersects
        intersecting_regions = []
        for r_id, poly in enumerate(region_polys):
            if geom.intersects(poly):
                intersecting_regions.append(r_id)
        
        # Connect all pairs of regions touched by this fault
        # (Clique expansion for each fault)
        for i in range(len(intersecting_regions)):
            for j in range(i + 1, len(intersecting_regions)):
                r1 = intersecting_regions[i]
                r2 = intersecting_regions[j]
                F[r1, r2] = 1.0
                F[r2, r1] = 1.0
                
    print(f"[GRAPH] Fault Matrix built. {F.sum()/2:.0f} connections found.")
    return F


def build_real_matrices():
    """Build and return D and F matrices."""
    D = build_distance_matrix()
    F = build_fault_matrix(FAULT_SHAPEFILE)
    
    return {'D': D, 'F': F}


if __name__ == "__main__":
    print("🚀 Generating REAL Geological Matrices...")
    
    matrices = build_real_matrices()
    
    os.makedirs(DATA_PATH, exist_ok=True)
    
    # Save D
    np.save(DISTANCE_MATRIX_PATH, matrices['D'])
    print(f"✅ Saved D to {DISTANCE_MATRIX_PATH}")
    
    # Save F
    np.save(FAULT_MATRIX_PATH, matrices['F'])
    print(f"✅ Saved F to {FAULT_MATRIX_PATH}")
    
    # Verify
    print("\nVerification:")
    print(f"D shape: {matrices['D'].shape}, Mean: {matrices['D'].mean():.2f}")
    print(f"F shape: {matrices['F'].shape}, Sum: {matrices['F'].sum()}")
