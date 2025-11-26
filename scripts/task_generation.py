"""
step3_task_generation.py
------------------------------------------------------------
PURPOSE:
    Simulates computational tasks for each vehicle sample and appends
    task attributes (type, size, deadline, weight) to the fog-mapped dataset.

INPUT:
    - data/mobility_fog_moderate.csv: Vehicle positions with fog assignments

OUTPUT:
    - data/fog_task_moderate.csv: Dataset with task attributes appended

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import uuid
import os
import sys

# ===== CONFIGURATION =====
IN_FILE = "data/mobility_fog_moderate.csv"
OUT_FILE = "data/fog_task_moderate.csv"
RANDOM_SEED = 42  # For reproducibility

# Task catalog: task type -> {size (MB), deadline (s), weight}
TASK_TYPES = {
    "collision":     {"size": 1.2,  "deadline": 0.1, "weight": 1.0},
    "route_update":  {"size": 5.0,  "deadline": 1.0, "weight": 0.6},
    "infotainment":  {"size": 20.0, "deadline": 3.0, "weight": 0.3},
}

# Task assignment probabilities (roughly realistic traffic mix)
TASK_PROBS = [0.15, 0.40, 0.45]  # collision, route_update, infotainment


def validate_task_config():
    """
    Validate that task configuration is consistent.
    
    Raises:
        ValueError: If probabilities don't sum to 1 or task types mismatch
    """
    if abs(sum(TASK_PROBS) - 1.0) > 1e-6:
        raise ValueError(f"Task probabilities must sum to 1.0, got {sum(TASK_PROBS)}")
    
    if len(TASK_PROBS) != len(TASK_TYPES):
        raise ValueError(f"Number of probabilities ({len(TASK_PROBS)}) must match "
                        f"number of task types ({len(TASK_TYPES)})")


def assign_tasks(df, task_types, task_probs, random_seed=None):
    """
    Randomly assign task types to each vehicle record.
    
    Args:
        df (pd.DataFrame): Input dataframe with vehicle records
        task_types (dict): Task type definitions
        task_probs (list): Probabilities for each task type
        random_seed (int, optional): Random seed for reproducibility
        
    Returns:
        pd.DataFrame: DataFrame with task attributes added
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    task_names = list(task_types.keys())
    
    # Randomly assign tasks
    task_choices = np.random.choice(
        task_names,
        size=len(df),
        p=task_probs
    )
    
    # Add task attributes
    df = df.copy()
    df["task_type"] = task_choices
    df["task_id"] = [str(uuid.uuid4()) for _ in range(len(df))]
    df["task_size_MB"] = df["task_type"].apply(lambda t: task_types[t]["size"])
    df["deadline_s"] = df["task_type"].apply(lambda t: task_types[t]["deadline"])
    df["request_weight"] = df["task_type"].apply(lambda t: task_types[t]["weight"])
    
    return df


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 3: Task Generation")
    print("=" * 60)
    
    # Validate configuration
    try:
        validate_task_config()
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        sys.exit(1)
    
    # ---- 1) Load fog-mapped dataset ----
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
    
    # ---- 2) Assign tasks ----
    print("\n🎲 Assigning tasks to vehicles...")
    try:
        df = assign_tasks(df, TASK_TYPES, TASK_PROBS, random_seed=RANDOM_SEED)
        print("✅ Task assignment completed")
    except Exception as e:
        print(f"❌ Error assigning tasks: {e}")
        sys.exit(1)
    
    # ---- 3) Save result ----
    print(f"\n💾 Saving output to: {OUT_FILE}")
    try:
        # Create output directory if it doesn't exist
        out_dir = os.path.dirname(OUT_FILE) if os.path.dirname(OUT_FILE) else "."
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
            
        df.to_csv(OUT_FILE, index=False)
        print(f"✅ Task dataset saved → {OUT_FILE}")
    except Exception as e:
        print(f"❌ Error saving output file: {e}")
        sys.exit(1)
    
    # ---- 4) Summary statistics ----
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)
    print("\n📊 Task type distribution:")
    task_dist = df["task_type"].value_counts(normalize=True).round(3)
    print(task_dist)
    print("\n📋 Columns in output:", list(df.columns))
    print("\n✅ Step 3 completed successfully!")


if __name__ == "__main__":
    main()
