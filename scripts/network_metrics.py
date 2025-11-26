"""
step4_network_metrics.py
------------------------------------------------------------
PURPOSE:
    Derives fog/network performance metrics (latency, bandwidth, queue length,
    CPU utilization, energy consumption) for each record based on distance
    and task characteristics.

INPUT:
    - data/fog_task_moderate.csv: Dataset with vehicle positions and task attributes

OUTPUT:
    - data/fog_network_moderate.csv: Dataset with network metrics appended

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import os
import sys

# ===== CONFIGURATION =====
IN_FILE = "data/fog_task_moderate.csv"
OUT_FILE = "data/fog_network_moderate.csv"
RANDOM_SEED = 42  # For reproducibility

# Network parameters
BASE_LATENCY_MS = 2.0      # Minimal wired/core delay (ms)
LATENCY_ALPHA = 0.05       # Latency scaling factor per meter (ms/m)
LATENCY_NOISE_MAX = 3.0    # Maximum random latency noise (ms)

MAX_BANDWIDTH_MBPS = 100.0  # Maximum bandwidth (Mbps)
BW_DISTANCE_FACTOR = 0.03   # Bandwidth reduction per meter (Mbps/m)
BW_NOISE_RANGE = 2.0        # Bandwidth noise range (±Mbps)
MIN_BANDWIDTH_MBPS = 5.0    # Minimum bandwidth threshold (Mbps)

QUEUE_LEN_MIN = 1           # Minimum queue length
QUEUE_LEN_MAX = 20          # Maximum queue length

CPU_UTIL_BASE = 50.0        # Base CPU utilization (%)
CPU_UTIL_STD = 10.0         # CPU utilization standard deviation (%)
CPU_UTIL_QUEUE_FACTOR = 0.01  # CPU utilization increase per queue item
CPU_UTIL_MIN = 10.0         # Minimum CPU utilization (%)
CPU_UTIL_MAX = 95.0         # Maximum CPU utilization (%)

ENERGY_FACTOR = 0.02        # Energy consumption factor (J per MB per % CPU)
ENERGY_NOISE_MIN = 0.9      # Energy noise minimum multiplier
ENERGY_NOISE_MAX = 1.1      # Energy noise maximum multiplier


def compute_network_metrics(df, random_seed=None):
    """
    Compute network and fog performance metrics for each record.
    
    Args:
        df (pd.DataFrame): Input dataframe with vehicle and task data
        random_seed (int, optional): Random seed for reproducibility
        
    Returns:
        pd.DataFrame: DataFrame with network metrics added
        
    Raises:
        ValueError: If required columns are missing
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Validate required columns
    required_cols = ["dist_to_fog", "task_size_MB"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    df = df.copy()
    n_records = len(df)
    
    # ---- 1) Latency (ms) ----
    # Latency increases with distance + random noise
    df["latency_ms"] = (
        BASE_LATENCY_MS 
        + LATENCY_ALPHA * df["dist_to_fog"] 
        + np.random.uniform(0, LATENCY_NOISE_MAX, n_records)
    )
    
    # ---- 2) Bandwidth (Mbps) ----
    # Bandwidth decreases with distance + random noise
    df["bandwidth_mbps"] = (
        MAX_BANDWIDTH_MBPS 
        - BW_DISTANCE_FACTOR * df["dist_to_fog"] 
        + np.random.uniform(-BW_NOISE_RANGE, BW_NOISE_RANGE, n_records)
    )
    df["bandwidth_mbps"] = df["bandwidth_mbps"].clip(lower=MIN_BANDWIDTH_MBPS)
    
    # ---- 3) Queue length ----
    df["queue_len"] = np.random.randint(QUEUE_LEN_MIN, QUEUE_LEN_MAX + 1, n_records)
    
    # ---- 4) Fog CPU utilization (%) ----
    # CPU utilization depends on base load + queue length + noise
    df["fog_cpu_util"] = np.clip(
        CPU_UTIL_BASE 
        + CPU_UTIL_STD * np.random.randn(n_records) 
        + CPU_UTIL_QUEUE_FACTOR * df["queue_len"],
        CPU_UTIL_MIN,
        CPU_UTIL_MAX
    )
    
    # ---- 5) Fog energy (J) ----
    # Energy consumption proportional to task size and CPU utilization
    df["fog_energy_J"] = (
        ENERGY_FACTOR 
        * df["task_size_MB"] 
        * (df["fog_cpu_util"] / 100) 
        * np.random.uniform(ENERGY_NOISE_MIN, ENERGY_NOISE_MAX, n_records)
    )
    
    return df


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 4: Network Metrics Computation")
    print("=" * 60)
    
    # ---- 1) Load input dataset ----
    print(f"\n📂 Loading input file: {IN_FILE}")
    if not os.path.exists(IN_FILE):
        print(f"❌ Error: Input file not found: {IN_FILE}")
        sys.exit(1)
    
    try:
        df = pd.read_csv(IN_FILE)
        print(f"✅ Loaded: {IN_FILE} | rows: {len(df)}")
    except Exception as e:
        print(f"❌ Error reading input file: {e}")
        sys.exit(1)
    
    if len(df) == 0:
        print("❌ Error: Input file is empty")
        sys.exit(1)
    
    # ---- 2) Compute network metrics ----
    print("\n📊 Computing network metrics...")
    try:
        df = compute_network_metrics(df, random_seed=RANDOM_SEED)
        print("✅ Network metrics computed")
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error computing metrics: {e}")
        sys.exit(1)
    
    # ---- 3) Save output ----
    print(f"\n💾 Saving output to: {OUT_FILE}")
    try:
        # Create output directory if it doesn't exist
        out_dir = os.path.dirname(OUT_FILE) if os.path.dirname(OUT_FILE) else "."
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
            
        df.to_csv(OUT_FILE, index=False)
        print(f"✅ Network metrics dataset saved → {OUT_FILE}")
    except Exception as e:
        print(f"❌ Error saving output file: {e}")
        sys.exit(1)
    
    # ---- 4) Summary statistics ----
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    print("\n📊 Network metrics summary:")
    metrics_cols = ["latency_ms", "bandwidth_mbps", "queue_len", "fog_cpu_util", "fog_energy_J"]
    for col in metrics_cols:
        if col in df.columns:
            print(f"\n{col}:")
            print(df[col].describe().round(2))
    print(f"\n📋 Total columns: {len(df.columns)}")
    print("\n✅ Step 4 completed successfully!")


if __name__ == "__main__":
    main()
