"""
step2_fog_mapping.py
------------------------------------------------------------
PURPOSE:
    Maps each vehicle position (t, vehicle_id) to the nearest Ground Fog Node (GFN)
    and calculates the Euclidean distance. Processes SUMO FCD XML data.
    Note: Only GFNs are used for vehicle attachment; RFNs are excluded.

INPUT:
    - fcd_moderate.xml: SUMO Floating Car Data XML file

OUTPUT:
    - mobility_fog_moderate.csv: Vehicle positions with GFN assignments

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
import os
import sys
from math import sqrt

# ===== CONFIGURATION =====
FCD_FILE = "fcd_moderate.xml"
OUT_FILE = "mobility_fog_moderate.csv"
COVERAGE_RADIUS_M = 600.0  # Fog node coverage radius in meters

# Ground Fog Node (GFN) layout (3x3 grid ~500m cells)
# Coordinates in SUMO units (meters). Adjust if your map origin differs.
# Vehicles attach only to GFNs, not RFNs.
GFNS = {
    "GFN_0": (   0.0,    0.0),  # Top-left
    "GFN_1": ( 500.0,    0.0),  # Top-center
    "GFN_2": (1000.0,    0.0),  # Top-right
    "GFN_3": (   0.0,  500.0),  # Middle-left
    "GFN_4": ( 500.0,  500.0),  # Center
    "GFN_5": (1000.0,  500.0),  # Middle-right
    "GFN_6": (   0.0, 1000.0),  # Bottom-left
    "GFN_7": ( 500.0, 1000.0),  # Bottom-center
    "GFN_8": (1000.0, 1000.0),  # Bottom-right
}

# Roadside Fog Node (RFN) layout
# RFNs are NOT used for vehicle attachment - only GFNs are used.
# RFNs are kept separate for potential future use or analysis.
RFNS = {
    "RFN_1": ( 250.0,  250.0),  # Strategic location 1
    "RFN_2": ( 750.0,  250.0),  # Strategic location 2
    "RFN_3": ( 500.0,  750.0),  # Strategic location 3
}


def parse_fcd_xml(fcd_file):
    """
    Parse SUMO FCD XML file and extract vehicle position data.
    
    Args:
        fcd_file (str): Path to the FCD XML file
        
    Returns:
        list: List of dictionaries containing vehicle records
        
    Raises:
        FileNotFoundError: If the FCD file doesn't exist
        ET.ParseError: If the XML file is malformed
        ValueError: If required attributes are missing
    """
    if not os.path.exists(fcd_file):
        raise FileNotFoundError(f"FCD file not found: {fcd_file}")
    
    records = []
    current_timestep = None
    
    try:
        for event, elem in ET.iterparse(fcd_file, events=("start", "end")):
            if elem.tag == "timestep" and event == "start":
                try:
                    current_timestep = float(elem.attrib["time"])
                except (KeyError, ValueError) as e:
                    print(f"⚠️ Warning: Invalid timestep attribute: {e}")
                    continue
                    
            elif elem.tag == "vehicle" and event == "start":
                if current_timestep is None:
                    print("⚠️ Warning: Vehicle record without timestep, skipping")
                    elem.clear()
                    continue
                    
                try:
                    rec = {
                        "t": current_timestep,
                        "vehicle_id": elem.attrib["id"],
                        "x": float(elem.attrib["x"]),
                        "y": float(elem.attrib["y"]),
                        "speed": float(elem.attrib["speed"]),
                        "acceleration": float(elem.attrib.get("accel", 0.0)),
                        "lane_id": elem.attrib.get("lane", ""),
                        "distance_travelled": float(elem.attrib.get("distance", np.nan)),
                    }
                    records.append(rec)
                except (KeyError, ValueError) as e:
                    print(f"⚠️ Warning: Invalid vehicle attributes: {e}, skipping record")
                    
            # Free memory
            elem.clear()
            
    except ET.ParseError as e:
        raise ET.ParseError(f"XML parsing error in {fcd_file}: {e}")
    
    if len(records) == 0:
        raise ValueError(f"No valid vehicle records found in {fcd_file}")
    
    return records


def compute_nearest_fog(vehicle_coords, fog_coords, fog_names):
    """
    Compute the nearest GFN node for each vehicle position.
    Note: Only GFNs are considered; RFNs are excluded from this computation.
    
    Args:
        vehicle_coords (np.ndarray): Vehicle coordinates (N, 2)
        fog_coords (np.ndarray): GFN node coordinates (M, 2)
        fog_names (list): List of GFN node names
        
    Returns:
        tuple: (nearest_gfn_names, distances) arrays
    """
    vx = vehicle_coords[:, 0].reshape(-1, 1)
    vy = vehicle_coords[:, 1].reshape(-1, 1)
    fx = fog_coords[:, 0].reshape(1, -1)
    fy = fog_coords[:, 1].reshape(1, -1)
    
    # Compute Euclidean distances
    dists = np.sqrt((vx - fx) ** 2 + (vy - fy) ** 2)  # shape (rows, fogs)
    nearest_idx = np.argmin(dists, axis=1)
    nearest_fogs = [fog_names[i] for i in nearest_idx]
    distances = dists[np.arange(dists.shape[0]), nearest_idx]
    
    return nearest_fogs, distances


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 2: GFN Node Mapping")
    print("=" * 60)
    
    # ---- 1) Load FCD XML ----
    print(f"\n📂 Loading FCD file: {FCD_FILE}")
    try:
        records = parse_fcd_xml(FCD_FILE)
        print(f"✅ Parsed {len(records)} vehicle records")
    except (FileNotFoundError, ET.ParseError, ValueError) as e:
        print(f"❌ Error loading FCD file: {e}")
        sys.exit(1)
    
    # ---- 2) Create DataFrame ----
    try:
        df = pd.DataFrame.from_records(records)
        df.sort_values(["t", "vehicle_id"], inplace=True, ignore_index=True)
        print(f"✅ Created DataFrame with {len(df)} rows")
    except Exception as e:
        print(f"❌ Error creating DataFrame: {e}")
        sys.exit(1)
    
    # Validate required columns
    required_cols = ["t", "x", "y", "vehicle_id"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # ---- 3) Define fog layout ----
    # Only GFNs are used for vehicle attachment (RFNs are excluded)
    gfn_names = list(GFNS.keys())
    gfn_coords = np.array([GFNS[k] for k in gfn_names])  # shape (N, 2)
    print(f"✅ Defined {len(gfn_names)} GFN nodes: {gfn_names}")
    print(f"ℹ️  RFN nodes defined (not used for attachment): {list(RFNS.keys())}")
    
    # ---- 4) Compute nearest GFN + distance ----
    print("\n🔍 Computing nearest GFN nodes (RFNs excluded)...")
    try:
        vehicle_coords = df[["x", "y"]].to_numpy()
        nearest_gfns, distances = compute_nearest_fog(vehicle_coords, gfn_coords, gfn_names)
        
        df["from_fog"] = nearest_gfns  # Keep column name for compatibility
        df["dist_to_fog"] = distances
        df["coverage_radius"] = COVERAGE_RADIUS_M
        df["traffic_level"] = "moderate"
        print("✅ GFN assignment completed (only GFNs used, RFNs excluded)")
    except Exception as e:
        print(f"❌ Error computing fog assignments: {e}")
        sys.exit(1)
    
    # ---- 5) Save output ----
    print(f"\n💾 Saving output to: {OUT_FILE}")
    try:
        # Create output directory if it doesn't exist
        out_dir = os.path.dirname(OUT_FILE) if os.path.dirname(OUT_FILE) else "."
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
            
        df.to_csv(OUT_FILE, index=False)
        print(f"✅ Saved: {OUT_FILE} | rows: {len(df)}")
    except Exception as e:
        print(f"❌ Error saving output file: {e}")
        sys.exit(1)
    
    # ---- 6) Summary statistics ----
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    print("\n📊 Fog node distribution:")
    print(df["from_fog"].value_counts().sort_index())
    print("\n📏 Distance to fog (meters):")
    print(df["dist_to_fog"].describe().round(2))
    print("\n✅ Step 2 completed successfully!")


if __name__ == "__main__":
    main()
