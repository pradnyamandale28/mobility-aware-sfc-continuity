"""
step8_scheduler.py
------------------------------------------------------------
PURPOSE:
    Simulates task scheduling with priority queues for each GFN node.
    Implements priority-based scheduling using 4-tier routing system:
    - Tier 1 (U > 0.85): RFN
    - Tier 2 (0.60 < U ≤ 0.85): GFN
    - Tier 3 (0.40 < U ≤ 0.60): GFN or Cloud
    - Tier 4 (U ≤ 0.40): Cloud
    Includes deadline checking and cloud offloading when capacity is exceeded.

INPUT:
    - data/fog_urgency_moderate.csv: Dataset with tasks and 4-tier routing assignments

OUTPUT:
    - results/scheduling_results.csv: Detailed scheduling events log

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import os
import sys
from collections import deque

# ===== CONFIGURATION =====
IN_FILE = "data/fog_urgency_moderate.csv"
OUT_FILE = "results/scheduling_results.csv"

# Ground Fog Node (GFN) configuration
# Note: RFNs are not used in scheduling - only GFNs
GFNS = ["GFN_0", "GFN_1", "GFN_2", "GFN_3", "GFN_4", "GFN_5", "GFN_6", "GFN_7", "GFN_8"]
CAPACITY = {f: 20 for f in GFNS}  # Processing capacity units per tick
QUEUE_MAX = {f: 200 for f in GFNS}  # Maximum queue length per fog

# Task processing costs (in capacity units)
TASK_COST = {
    "collision": 5,
    "route_update": 3,
    "infotainment": 1
}

# Routing tier priority ranking (lower tier = higher priority)
# Tier 1 (critical) > Tier 2 (high) > Tier 3 (medium) > Tier 4 (low)
TIER_RANK = {1: 0, 2: 1, 3: 2, 4: 3}


def prepare_target_fog(df):
    """
    Prepare to_fog column if it doesn't exist.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: DataFrame with to_fog column
    """
    df = df.copy()
    
    if "to_fog" not in df.columns:
        if "next_fog" in df.columns:
            df["to_fog"] = df["next_fog"]
        elif "from_fog" in df.columns:
            # Use from_fog as fallback
            df["to_fog"] = df["from_fog"]
        else:
            raise ValueError("Neither 'to_fog', 'next_fog', nor 'from_fog' column found")
    
    # Fill missing to_fog with from_fog if available
    if "from_fog" in df.columns:
        df["to_fog"] = df["to_fog"].fillna(df["from_fog"])
    
    return df


def schedule_tasks(df, gfns, capacity, queue_max, task_cost):
    """
    Simulate task scheduling with priority queues using 4-tier routing.
    
    Args:
        df (pd.DataFrame): Input dataframe with tasks
        gfns (list): List of GFN node names
        capacity (dict): Capacity per fog node
        queue_max (dict): Maximum queue length per fog
        task_cost (dict): Processing cost per task type
        
    Returns:
        pd.DataFrame: Scheduling events log
    """
    events = []
    queues = {f: deque() for f in gfns}
    
    # Get time range
    time_min = int(df["t"].min())
    time_max = int(df["t"].max())
    
    for t in range(time_min, time_max + 1):
        # Gather arrivals at tick t
        arrivals = df[df["t"] == t].copy()
        
        if len(arrivals) == 0:
            # No arrivals, but still process queues
            arrivals = pd.DataFrame()
        
        # Split arrivals by GFN
        by_fog = {f: arrivals[arrivals["to_fog"] == f].copy() if len(arrivals) > 0 else pd.DataFrame() 
                  for f in gfns}
        
        # Process each GFN node
        for f in gfns:
            cap = capacity[f]
            used = 0
            
            # Process arrivals: push into queue or early offload
            if not by_fog[f].empty:
                # Sort arrivals by priority (routing_tier -> deadline -> urgency_score)
                by_fog[f] = by_fog[f].sort_values(
                    ["routing_tier", "deadline_s", "urgency_score"],
                    ascending=[True, True, False]
                )
                
                for _, r in by_fog[f].iterrows():
                    # Early offload if tier 4 (low urgency) and queue is full
                    if (r["routing_tier"] == 4 and 
                        len(queues[f]) >= queue_max[f]):
                        events.append((
                            t, f, r["vehicle_id"], r["task_type"],
                            "offload_cloud", 0, True
                        ))
                    else:
                        queues[f].append(r)
            
            # Serve from queue by priority
            if queues[f]:
                # Sort queue snapshot by priority (routing_tier -> deadline -> urgency_score)
                batch = list(queues[f])
                batch.sort(key=lambda r: (
                    r.get("routing_tier", 4),  # Default to tier 4 if missing
                    r["deadline_s"],
                    -r["urgency_score"]
                ))
                new_queue = deque()
                
                for r in batch:
                    cost = task_cost.get(r["task_type"], 2)
                    
                    # Check deadline before scheduling
                    deadline_miss = (t - int(r["created_t"])) > float(r["deadline_s"])
                    if deadline_miss:
                        events.append((
                            t, f, r["vehicle_id"], r["task_type"],
                            "drop_deadline", 0, False
                        ))
                        continue
                    
                    # Try to schedule in fog (GFN or RFN)
                    if used + cost <= cap:
                        used += cost
                        # Determine processing action based on assigned node
                        assigned_node = r.get("assigned_node", r.get("to_fog", "GFN"))
                        if assigned_node.startswith("RFN"):
                            action = "process_rfn"
                        elif assigned_node.startswith("GFN"):
                            action = "process_gfn"
                        else:
                            action = "process_fog"  # Fallback
                        
                        events.append((
                            t, f, r["vehicle_id"], r["task_type"],
                            action, cost, True
                        ))
                    else:
                        # Fallback strategies based on routing tier
                        routing_tier = r.get("routing_tier", 4)
                        if routing_tier == 1:
                            # Tier 1 (critical): Try RFN (already assigned, keep in queue)
                            new_queue.append(r)
                        elif routing_tier == 2:
                            # Tier 2 (high): Try GFN (already assigned, keep in queue)
                            new_queue.append(r)
                        elif routing_tier == 3:
                            # Tier 3 (medium): Offload to cloud if queue full
                            if len(new_queue) >= queue_max[f]:
                                events.append((
                                    t, f, r["vehicle_id"], r["task_type"],
                                    "offload_cloud", 0, True
                                ))
                            else:
                                new_queue.append(r)
                        else:  # Tier 4 (low)
                            # Tier 4 (low): Offload to cloud
                            events.append((
                                t, f, r["vehicle_id"], r["task_type"],
                                "offload_cloud", 0, True
                            ))
                
                queues[f] = new_queue
            
            # Record utilization metric
            events.append((
                t, f, "-", "-",
                "utilization", used / cap, True
            ))
    
    # Build results DataFrame
    res = pd.DataFrame(
        events,
        columns=["t", "fog", "vehicle_id", "task_type", "action", "value", "success"]
    )
    
    return res


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 8a: Task Scheduler Simulation")
    print("=" * 60)
    
    # Create results directory
    os.makedirs(os.path.dirname(OUT_FILE) if os.path.dirname(OUT_FILE) else ".", exist_ok=True)
    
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
    
    # ---- 2) Validate and prepare required columns ----
    print("\n🔧 Validating and preparing columns...")
    required_cols = [
        "t", "vehicle_id", "task_type", "deadline_s",
        "urgency_score", "routing_tier", "processing_layer", "assigned_node"
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"❌ Error: Missing required columns: {missing_cols}")
        sys.exit(1)
    
    try:
        df = prepare_target_fog(df)
        df["t"] = df["t"].astype(int)
        df["created_t"] = df["t"]  # Created time = sample tick
        
        # Ensure routing_tier exists (should be from step5)
        if "routing_tier" not in df.columns:
            print("⚠️ Warning: routing_tier not found, creating from urgency_score...")
            # Fallback: create routing_tier from urgency_score if missing
            df["routing_tier"] = pd.cut(
                df["urgency_score"],
                bins=[-np.inf, 0.40, 0.60, 0.85, np.inf],
                labels=[4, 3, 2, 1]
            ).astype(int)
        
        print("✅ Columns prepared")
    except Exception as e:
        print(f"❌ Error preparing columns: {e}")
        sys.exit(1)
    
    # ---- 3) Run scheduling simulation ----
    print("\n⚙️ Running scheduling simulation...")
    try:
        res = schedule_tasks(
            df, GFNS, CAPACITY, QUEUE_MAX, TASK_COST
        )
        print(f"✅ Simulation completed | events: {len(res)}")
    except Exception as e:
        print(f"❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # ---- 4) Save results ----
    print(f"\n💾 Saving results to: {OUT_FILE}")
    try:
        res.to_csv(OUT_FILE, index=False)
        print(f"✅ Scheduling results saved → {OUT_FILE}")
    except Exception as e:
        print(f"❌ Error saving results: {e}")
        sys.exit(1)
    
    # ---- 5) Generate summary statistics ----
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    
    try:
        # Action counts
        summary = res.groupby("action").size().rename("count").to_frame()
        print("\n📊 Action counts:")
        print(summary)
        
        # Utilization by fog
        utilization_data = res[res["action"] == "utilization"]
        if len(utilization_data) > 0:
            by_fog = utilization_data.groupby("fog")["value"].mean().rename("avg_utilization").to_frame()
            print("\n📊 Average utilization by fog:")
            print(by_fog)
        
        # Task type and action breakdown
        task_actions = res[res["action"].isin([
            "process_gfn", "process_rfn", "process_fog", "offload_cloud", "drop_deadline"
        ])]
        if len(task_actions) > 0:
            by_type = task_actions.groupby(["task_type", "action"]).size().unstack(fill_value=0)
            print("\n📊 Task type and action breakdown:")
            print(by_type)
    except Exception as e:
        print(f"⚠️ Warning: Error generating summary: {e}")
    
    print("\n✅ Step 8a completed successfully!")


if __name__ == "__main__":
    main()
