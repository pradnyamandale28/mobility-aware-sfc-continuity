"""
step6_migration_simulation.py
------------------------------------------------------------
PURPOSE:
    Simulates service migration between GFN nodes based on vehicle movement.
    Only GFN→GFN migrations are allowed; RFN→GFN and GFN→RFN migrations are blocked.
    Compares reactive (post-migration) and proactive (pre-migration) strategies
    in terms of delay and energy consumption.

INPUT:
    - data/fog_urgency_moderate.csv: Dataset with vehicle positions and fog assignments

OUTPUT:
    - data/migration_log.csv: Detailed migration events (GFN→GFN only)
    - data/migration_summary.csv: Aggregated comparison of strategies

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import os
import sys

# ===== CONFIGURATION =====
IN_FILE = "data/fog_urgency_moderate.csv"
OUT_FILE = "data/migration_log.csv"
SUMMARY_FILE = "data/migration_summary.csv"

# Migration parameters
BASE_DELAY_MS = 5.0           # Base migration delay (ms)
MIGRATION_OVERHEAD = 1.2      # Relative cost multiplier for migration
PROACTIVE_SAVINGS = 0.7       # Proactive migration saves 30% (multiplier = 0.7)
ENERGY_FACTOR = 0.05          # Energy consumption factor


def detect_migration_events(df):
    """
    Detect GFN change events (migration triggers) for each vehicle.
    Only GFN→GFN migrations are allowed; RFN→GFN and GFN→RFN are blocked.
    
    Args:
        df (pd.DataFrame): Input dataframe sorted by vehicle_id and time
        
    Returns:
        pd.DataFrame: DataFrame with migration flags and next_fog column
    """
    df = df.copy()
    
    # Sort by vehicle and time
    df = df.sort_values(["vehicle_id", "t"]).reset_index(drop=True)
    
    # Determine current fog node (use assigned_node if available, else from_fog)
    if "assigned_node" in df.columns:
        current_fog = df["assigned_node"]
    elif "from_fog" in df.columns:
        current_fog = df["from_fog"]
    else:
        raise ValueError("Neither 'assigned_node' nor 'from_fog' column found")
    
    # Identify next fog for each vehicle
    df["next_fog"] = df.groupby("vehicle_id")[current_fog.name].shift(-1)
    
    # Check if both current and next are GFNs (migration only allowed between GFNs)
    is_current_gfn = current_fog.str.startswith("GFN", na=False)
    is_next_gfn = df["next_fog"].str.startswith("GFN", na=False)
    
    # Migration flag: only if both are GFNs and they're different
    df["migrate_flag"] = (
        (current_fog != df["next_fog"]) 
        & df["next_fog"].notna()
        & is_current_gfn
        & is_next_gfn
    )
    
    # Store current fog for reference
    df["from_fog"] = current_fog
    
    # Count blocked migrations for reporting
    blocked_mask = (
        (current_fog != df["next_fog"]) 
        & df["next_fog"].notna()
        & ~(is_current_gfn & is_next_gfn)
    )
    blocked_count = blocked_mask.sum()
    
    if blocked_count > 0:
        # Show breakdown of blocked migrations
        blocked_df = df[blocked_mask].copy()
        blocked_df["from_type"] = blocked_df["from_fog"].apply(
            lambda x: "RFN" if str(x).startswith("RFN") else ("GFN" if str(x).startswith("GFN") else "Other")
        )
        blocked_df["to_type"] = blocked_df["next_fog"].apply(
            lambda x: "RFN" if str(x).startswith("RFN") else ("GFN" if str(x).startswith("GFN") else "Other")
        )
        blocked_breakdown = blocked_df.groupby(["from_type", "to_type"]).size()
        print(f"   ⚠️ Blocked {blocked_count} non-GFN→GFN migrations:")
        for (from_type, to_type), count in blocked_breakdown.items():
            print(f"      - {from_type}→{to_type}: {count}")
    
    return df


def simulate_migration(row, strategy="reactive"):
    """
    Simulate migration delay and energy for a given strategy.
    
    Args:
        row (pd.Series): Row containing latency_ms and fog_energy_J
        strategy (str): "reactive" or "proactive"
        
    Returns:
        pd.Series: Series with delay and energy values
    """
    if strategy == "reactive":
        delay = row["latency_ms"] * MIGRATION_OVERHEAD
    else:  # proactive
        # Proactive migration saves ~30% delay
        delay = row["latency_ms"] * MIGRATION_OVERHEAD * PROACTIVE_SAVINGS
    
    energy = ENERGY_FACTOR * row["fog_energy_J"] * MIGRATION_OVERHEAD
    
    return pd.Series([delay, energy])


def compute_migration_metrics(migration_events):
    """
    Compute migration metrics for both reactive and proactive strategies.
    
    Args:
        migration_events (pd.DataFrame): DataFrame containing migration events
        
    Returns:
        pd.DataFrame: DataFrame with migration metrics for both strategies
    """
    if len(migration_events) == 0:
        print("⚠️ Warning: No migration events detected")
        return pd.DataFrame({
            "Strategy": ["Reactive", "Proactive"],
            "Avg_Delay_ms": [0.0, 0.0],
            "Avg_Energy_J": [0.0, 0.0],
            "Total_Migrations": [0, 0]
        })
    
    # Validate required columns
    required_cols = ["latency_ms", "fog_energy_J"]
    missing_cols = [col for col in required_cols if col not in migration_events.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Apply both strategies
    migration_events[["reactive_delay", "reactive_energy"]] = migration_events.apply(
        lambda r: simulate_migration(r, "reactive"), axis=1
    )
    migration_events[["proactive_delay", "proactive_energy"]] = migration_events.apply(
        lambda r: simulate_migration(r, "proactive"), axis=1
    )
    
    # Aggregate summary
    summary = pd.DataFrame({
        "Strategy": ["Reactive", "Proactive"],
        "Avg_Delay_ms": [
            migration_events["reactive_delay"].mean(),
            migration_events["proactive_delay"].mean()
        ],
        "Avg_Energy_J": [
            migration_events["reactive_energy"].mean(),
            migration_events["proactive_energy"].mean()
        ],
        "Total_Migrations": [len(migration_events), len(migration_events)]
    })
    
    return summary, migration_events


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 6: Migration Simulation")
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
    
    # Validate required columns
    required_cols = ["vehicle_id", "t"]
    # Check for either assigned_node or from_fog
    if "assigned_node" not in df.columns and "from_fog" not in df.columns:
        print("❌ Error: Missing required columns: need either 'assigned_node' or 'from_fog'")
        sys.exit(1)
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"❌ Error: Missing required columns: {missing_cols}")
        sys.exit(1)
    
    # ---- 2) Detect migration events (GFN→GFN only) ----
    print("\n🔍 Detecting GFN→GFN migration events...")
    print("   (Blocking RFN→GFN, GFN→RFN, and other non-GFN migrations)")
    try:
        df = detect_migration_events(df)
        migration_events = df[df["migrate_flag"] == True].copy()
        print(f"✅ Found {len(migration_events)} GFN→GFN migration events")
        
        # Show migration breakdown
        if len(migration_events) > 0:
            print("\n📊 Migration breakdown:")
            migration_pairs = migration_events.groupby(["from_fog", "next_fog"]).size().reset_index(name="count")
            migration_pairs = migration_pairs.sort_values("count", ascending=False)
            print(migration_pairs.to_string(index=False))
    except Exception as e:
        print(f"❌ Error detecting migration events: {e}")
        sys.exit(1)
    
    # ---- 3) Validate GFN→GFN only ----
    if len(migration_events) > 0:
        # Double-check that all migrations are GFN→GFN
        invalid_migrations = migration_events[
            ~(migration_events["from_fog"].str.startswith("GFN") & 
              migration_events["next_fog"].str.startswith("GFN"))
        ]
        if len(invalid_migrations) > 0:
            print(f"⚠️ Warning: Found {len(invalid_migrations)} invalid migrations (non-GFN→GFN)")
            print("   These will be excluded from metrics calculation.")
            migration_events = migration_events[
                migration_events["from_fog"].str.startswith("GFN") & 
                migration_events["next_fog"].str.startswith("GFN")
            ]
            print(f"   ✅ Valid GFN→GFN migrations: {len(migration_events)}")
    
    # ---- 4) Compute migration metrics ----
    print("\n📊 Computing migration metrics (GFN→GFN only)...")
    try:
        summary, migration_events = compute_migration_metrics(migration_events)
        print("✅ Migration metrics computed")
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error computing migration metrics: {e}")
        sys.exit(1)
    
    # ---- 5) Save outputs ----
    print(f"\n💾 Saving outputs...")
    try:
        # Create output directory if it doesn't exist
        out_dir = os.path.dirname(OUT_FILE) if os.path.dirname(OUT_FILE) else "."
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        
        summary_dir = os.path.dirname(SUMMARY_FILE) if os.path.dirname(SUMMARY_FILE) else "."
        if summary_dir and not os.path.exists(summary_dir):
            os.makedirs(summary_dir, exist_ok=True)
        
        migration_events.to_csv(OUT_FILE, index=False)
        summary.to_csv(SUMMARY_FILE, index=False)
        print(f"✅ Migration log saved → {OUT_FILE}")
        print(f"✅ Summary saved → {SUMMARY_FILE}")
    except Exception as e:
        print(f"❌ Error saving output files: {e}")
        sys.exit(1)
    
    # ---- 6) Display summary ----
    print("\n" + "=" * 60)
    print("Migration Strategy Comparison")
    print("=" * 60)
    print("\n", summary.to_string(index=False))
    print("\n✅ Step 6 completed successfully!")


if __name__ == "__main__":
    main()
