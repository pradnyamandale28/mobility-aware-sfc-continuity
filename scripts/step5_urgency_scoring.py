"""
step5_urgency_scoring.py
------------------------------------------------------------
PURPOSE:
    Computes urgency scores for each task based on deadline, speed, distance,
    and request weight. Implements 4-tier urgency routing:
    - U > 0.85 → nearest RFN
    - 0.60 < U ≤ 0.85 → nearest GFN
    - 0.40 < U ≤ 0.60 → GFN or Cloud
    - U ≤ 0.40 → Cloud

INPUT:
    - data/fog_network_moderate.csv: Dataset with network metrics

OUTPUT:
    - data/fog_urgency_moderate.csv: Dataset with urgency scores and routing assignments

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import os
import sys

# ===== CONFIGURATION =====
IN_FILE = "data/fog_network_moderate.csv"
OUT_FILE = "data/fog_urgency_moderate.csv"

# Urgency score weights (must sum to 1.0)
W_DEADLINE = 0.4   # Deadline importance weight
W_SPEED = 0.3      # Speed importance weight
W_DISTANCE = 0.2   # Distance importance weight
W_WEIGHT = 0.1     # Request weight importance weight

# 4-tier urgency routing thresholds
TIER1_THRESHOLD = 0.85  # U > 0.85 → RFN
TIER2_THRESHOLD = 0.60  # 0.60 < U ≤ 0.85 → GFN
TIER3_THRESHOLD = 0.40  # 0.40 < U ≤ 0.60 → GFN or Cloud

# Ground Fog Node (GFN) coordinates (must match fog_mapping.py)
GFNS = {
    "GFN_0": (   0.0,    0.0),
    "GFN_1": ( 500.0,    0.0),
    "GFN_2": (1000.0,    0.0),
    "GFN_3": (   0.0,  500.0),
    "GFN_4": ( 500.0,  500.0),
    "GFN_5": (1000.0,  500.0),
    "GFN_6": (   0.0, 1000.0),
    "GFN_7": ( 500.0, 1000.0),
    "GFN_8": (1000.0, 1000.0),
}

# Roadside Fog Node (RFN) coordinates (must match fog_mapping.py)
RFNS = {
    "RFN_1": ( 250.0,  250.0),
    "RFN_2": ( 750.0,  250.0),
    "RFN_3": ( 500.0,  750.0),
}


def normalize(series):
    """
    Normalize a pandas Series to [0, 1] range using min-max scaling.
    
    Args:
        series (pd.Series): Input series to normalize
        
    Returns:
        pd.Series: Normalized series
    """
    series_min = series.min()
    series_max = series.max()
    denominator = series_max - series_min + 1e-9  # Avoid divide-by-zero
    return (series - series_min) / denominator


def compute_nearest_node(vehicle_coords, node_coords, node_names):
    """
    Compute the nearest node for each vehicle position.
    
    Args:
        vehicle_coords (np.ndarray): Vehicle coordinates (N, 2)
        node_coords (np.ndarray): Node coordinates (M, 2)
        node_names (list): List of node names
        
    Returns:
        tuple: (nearest_node_names, distances) arrays
    """
    vx = vehicle_coords[:, 0].reshape(-1, 1)
    vy = vehicle_coords[:, 1].reshape(-1, 1)
    nx = node_coords[:, 0].reshape(1, -1)
    ny = node_coords[:, 1].reshape(1, -1)
    
    # Compute Euclidean distances
    dists = np.sqrt((vx - nx) ** 2 + (vy - ny) ** 2)
    nearest_idx = np.argmin(dists, axis=1)
    nearest_nodes = [node_names[i] for i in nearest_idx]
    distances = dists[np.arange(dists.shape[0]), nearest_idx]
    
    return nearest_nodes, distances


def compute_urgency_routing(df, w_deadline, w_speed, w_distance, w_weight, gfns, rfns):
    """
    Compute urgency scores and implement 4-tier routing for each task record.
    
    4-tier routing:
    - U > 0.85 → nearest RFN
    - 0.60 < U ≤ 0.85 → nearest GFN
    - 0.40 < U ≤ 0.60 → GFN or Cloud (randomly assigned based on load)
    - U ≤ 0.40 → Cloud
    
    Args:
        df (pd.DataFrame): Input dataframe with required features
        w_deadline (float): Weight for deadline component
        w_speed (float): Weight for speed component
        w_distance (float): Weight for distance component
        w_weight (float): Weight for request weight component
        gfns (dict): GFN coordinates dictionary
        rfns (dict): RFN coordinates dictionary
        
    Returns:
        pd.DataFrame: DataFrame with urgency scores and routing assignments
        
    Raises:
        ValueError: If required columns are missing or weights don't sum to 1.0
    """
    # Validate weights
    weight_sum = w_deadline + w_speed + w_distance + w_weight
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0, got {weight_sum}")
    
    # Validate required columns
    required_cols = ["speed", "dist_to_fog", "deadline_s", "request_weight", "x", "y"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    df = df.copy()
    
    # Normalize features
    df["speed_norm"] = normalize(df["speed"])
    df["dist_norm"] = normalize(df["dist_to_fog"])
    df["deadline_inv"] = 1 / (df["deadline_s"] + 1e-6)  # Avoid divide-by-zero
    df["deadline_norm"] = normalize(df["deadline_inv"])
    df["weight_norm"] = normalize(df["request_weight"])
    
    # Compute urgency score (weighted combination)
    df["urgency_score"] = (
        w_deadline * df["deadline_norm"]
        + w_speed * df["speed_norm"]
        + w_distance * (1 - df["dist_norm"])  # Closer to fog = more urgent
        + w_weight * df["weight_norm"]
    )
    
    # Normalize final urgency score to [0, 1]
    df["urgency_score"] = normalize(df["urgency_score"])
    
    # Prepare node coordinates
    gfn_names = list(gfns.keys())
    gfn_coords = np.array([gfns[k] for k in gfn_names])
    rfn_names = list(rfns.keys())
    rfn_coords = np.array([rfns[k] for k in rfn_names])
    
    # Get vehicle coordinates
    vehicle_coords = df[["x", "y"]].to_numpy()
    
    # Compute nearest GFN and RFN for all vehicles
    nearest_gfns, dist_to_gfn = compute_nearest_node(vehicle_coords, gfn_coords, gfn_names)
    nearest_rfns, dist_to_rfn = compute_nearest_node(vehicle_coords, rfn_coords, rfn_names)
    
    df["nearest_gfn"] = nearest_gfns
    df["dist_to_gfn"] = dist_to_gfn
    df["nearest_rfn"] = nearest_rfns
    df["dist_to_rfn"] = dist_to_rfn
    
    # Initialize routing columns
    df["assigned_node"] = None
    df["processing_layer"] = None
    df["routing_tier"] = None
    
    # Tier 1: U > 0.85 → nearest RFN
    tier1_mask = df["urgency_score"] > TIER1_THRESHOLD
    df.loc[tier1_mask, "assigned_node"] = df.loc[tier1_mask, "nearest_rfn"]
    df.loc[tier1_mask, "processing_layer"] = "RFN"
    df.loc[tier1_mask, "routing_tier"] = 1
    
    # Tier 2: 0.60 < U ≤ 0.85 → nearest GFN
    tier2_mask = (df["urgency_score"] > TIER2_THRESHOLD) & (df["urgency_score"] <= TIER1_THRESHOLD)
    df.loc[tier2_mask, "assigned_node"] = df.loc[tier2_mask, "nearest_gfn"]
    df.loc[tier2_mask, "processing_layer"] = "GFN"
    df.loc[tier2_mask, "routing_tier"] = 2
    
    # Tier 3: 0.40 < U ≤ 0.60 → GFN or Cloud (assign to GFN if queue not too high, else Cloud)
    tier3_mask = (df["urgency_score"] > TIER3_THRESHOLD) & (df["urgency_score"] <= TIER2_THRESHOLD)
    # For tier 3, use queue length to decide: if queue_len < 15, use GFN, else Cloud
    if "queue_len" in df.columns:
        tier3_gfn_mask = tier3_mask & (df["queue_len"] < 15)
        tier3_cloud_mask = tier3_mask & (df["queue_len"] >= 15)
    else:
        # If queue_len not available, randomly assign 70% to GFN, 30% to Cloud
        np.random.seed(42)
        tier3_gfn_mask = tier3_mask & (np.random.rand(len(df)) < 0.7)
        tier3_cloud_mask = tier3_mask & ~tier3_gfn_mask
    
    df.loc[tier3_gfn_mask, "assigned_node"] = df.loc[tier3_gfn_mask, "nearest_gfn"]
    df.loc[tier3_gfn_mask, "processing_layer"] = "GFN"
    df.loc[tier3_gfn_mask, "routing_tier"] = 3
    
    df.loc[tier3_cloud_mask, "assigned_node"] = "Cloud"
    df.loc[tier3_cloud_mask, "processing_layer"] = "Cloud"
    df.loc[tier3_cloud_mask, "routing_tier"] = 3
    
    # Tier 4: U ≤ 0.40 → Cloud
    tier4_mask = df["urgency_score"] <= TIER3_THRESHOLD
    df.loc[tier4_mask, "assigned_node"] = "Cloud"
    df.loc[tier4_mask, "processing_layer"] = "Cloud"
    df.loc[tier4_mask, "routing_tier"] = 4
    
    # Legacy urgency_level for compatibility (optional, can be removed)
    df["urgency_level"] = df["routing_tier"].map({
        1: "critical",
        2: "high",
        3: "medium",
        4: "low"
    })
    
    return df


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 5: Urgency Scoring")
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
    
    # ---- 2) Compute urgency scores and routing ----
    print("\n📊 Computing urgency scores and 4-tier routing...")
    print(f"   Tier 1 (U > {TIER1_THRESHOLD}): RFN")
    print(f"   Tier 2 ({TIER2_THRESHOLD} < U ≤ {TIER1_THRESHOLD}): GFN")
    print(f"   Tier 3 ({TIER3_THRESHOLD} < U ≤ {TIER2_THRESHOLD}): GFN or Cloud")
    print(f"   Tier 4 (U ≤ {TIER3_THRESHOLD}): Cloud")
    try:
        df = compute_urgency_routing(
            df, 
            W_DEADLINE, 
            W_SPEED, 
            W_DISTANCE, 
            W_WEIGHT,
            GFNS,
            RFNS
        )
        print("✅ Urgency scoring and routing completed")
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error computing urgency scores: {e}")
        sys.exit(1)
    
    # ---- 3) Save output ----
    print(f"\n💾 Saving output to: {OUT_FILE}")
    try:
        # Create output directory if it doesn't exist
        out_dir = os.path.dirname(OUT_FILE) if os.path.dirname(OUT_FILE) else "."
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
            
        df.to_csv(OUT_FILE, index=False)
        print(f"✅ Urgency dataset saved → {OUT_FILE}")
    except Exception as e:
        print(f"❌ Error saving output file: {e}")
        sys.exit(1)
    
    # ---- 4) Summary statistics ----
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    print("\n📊 Routing tier distribution:")
    tier_dist = df["routing_tier"].value_counts().sort_index()
    print(tier_dist)
    print("\n📊 Processing layer distribution:")
    layer_dist = df["processing_layer"].value_counts()
    print(layer_dist)
    print("\n📊 Assigned node distribution:")
    node_dist = df["assigned_node"].value_counts()
    print(node_dist)
    print("\n📊 Urgency score statistics:")
    print(df["urgency_score"].describe().round(3))
    print("\n📊 Routing breakdown by tier:")
    routing_breakdown = df.groupby("routing_tier")["processing_layer"].value_counts().unstack(fill_value=0)
    print(routing_breakdown)
    print(f"\n📋 Total columns: {len(df.columns)}")
    print("\n✅ Step 5 completed successfully!")


if __name__ == "__main__":
    main()
