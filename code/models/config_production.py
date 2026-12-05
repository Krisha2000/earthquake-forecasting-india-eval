"""
Configuration file for Fault-Aware Region-Adaptive Attention (FARA) module.
"""

import os

# =====================================================================
# GRID CONFIGURATION
# =====================================================================
GRID_SIZE_DEG = 3.0  # Grid resolution in degrees
LAT_MIN = 6
LAT_MAX = 37
LON_MIN = 68
LON_MAX = 98

# Computed grid dimensions
import numpy as np
LAT_BINS = np.arange(LAT_MIN, LAT_MAX + GRID_SIZE_DEG, GRID_SIZE_DEG)
LON_BINS = np.arange(LON_MIN, LON_MAX + GRID_SIZE_DEG, GRID_SIZE_DEG)
NUM_REGIONS_Y = len(LAT_BINS) - 1
NUM_REGIONS_X = len(LON_BINS) - 1
NUM_REGIONS = NUM_REGIONS_Y * NUM_REGIONS_X

# =====================================================================
# MAP & FEATURE CONFIGURATION
# =====================================================================
MAP_HEIGHT = 50
MAP_WIDTH = 50
MAP_CHANNELS = 5  # geology, distribution, fault, slab, lunar

FEATURE_SIZE = 282  # Earthquake catalog features
WINDOW_SIZE = 10    # 10-day sliding window

# =====================================================================
# MODEL CONFIGURATION
# =====================================================================
PROJECTION_DIM = 512
NUM_HEADS = 8
TRANSFORMER_LAYERS = 3
NUM_CLASSES = 4  # Magnitude bins

# FARA-specific
FARA_INIT_WEIGHTS = {
    'w_distance': 0.1,
    'w_fault': 0.1,
    'w_adj': 0.1,
    'w_sim': 0.1
}

INITIAL_BETA_CLASS_WEIGHT = 0.01

# =====================================================================
# TRAINING CONFIGURATION
# =====================================================================
BATCH_SIZE = 16
LEARNING_RATE = 1e-5
EPOCHS = 25  # Extended for comprehensive training
DROPOUT_RATE = 0.3

# Class weights for imbalanced data
# Aggressive Class weights for High Recall
CLASS_WEIGHTS = {
    0: 1.0,
    1: 5.0,
    2: 20.0,
    3: 100.0
}

# Focal Loss Parameter
FOCAL_LOSS_GAMMA = 2.0

# =====================================================================
# PATH CONFIGURATION
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
for _sub in [BASE_DIR, os.path.join(BASE_DIR, "models"), os.path.join(BASE_DIR, "src")]:
    if _sub not in sys.path:
        sys.path.insert(0, _sub)

DATA_PATH = os.path.join(BASE_DIR, "data")
RUNS_PATH = os.path.join(BASE_DIR, "runs")

# Fault data
FAULT_SHAPEFILE = os.path.join(DATA_PATH, "fault", "FAULT_2M.shp")

# Graph matrices
DISTANCE_MATRIX_PATH = os.path.join(DATA_PATH, "D.npy")
FAULT_MATRIX_PATH = os.path.join(DATA_PATH, "F.npy")
ADJACENCY_MATRIX_PATH = os.path.join(DATA_PATH, "A.npy")
SIMILARITY_MATRIX_PATH = os.path.join(DATA_PATH, "S.npy")

# Pretrained China model
CHINA_MODEL_PATH = os.path.join(BASE_DIR, "checkpoints", "china_pretrained", "epoch_151_lr_2e-05.ckpt")

# =====================================================================
# PREDICTION YEARS
# =====================================================================
TRAIN_START_YEAR = 2004
TRAIN_END_YEAR = 2014  # Train on 2004-2014
PREDICT_YEARS = list(range(2015, 2026))  # Test on 2015-2025 (year-wise evaluation) 

# =====================================================================
# ADDITIONAL CONFIGURATION (for compatibility)
# =====================================================================
INDIA_TRAIN_YEARS = list(range(TRAIN_START_YEAR, TRAIN_END_YEAR + 1))
INDIA_DATA_ROOT = DATA_PATH
CHINA_CKPT_PATH = CHINA_MODEL_PATH
FAULT_GRAPH_PATH = FAULT_MATRIX_PATH
RUNS_ROOT = RUNS_PATH
LR = LEARNING_RATE

# =====================================================================
# ENSURE DIRECTORIES EXIST
# =====================================================================
 # Directory creation belongs to an explicitly authorized runner.
 # Configuration import performs no filesystem writes.

print(f"[CONFIG] Grid: {NUM_REGIONS_X} x {NUM_REGIONS_Y} = {NUM_REGIONS} regions")
print(f"[CONFIG] Data path: {DATA_PATH}")
print(f"[CONFIG] Runs path: {RUNS_PATH}")
print(f"[CONFIG] Training years: {INDIA_TRAIN_YEARS}")
