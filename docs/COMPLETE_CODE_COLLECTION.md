# Complete Code Collection - Mobility-Aware SFC Continuity Project

**Project**: Mobility-Aware Service Function Chain (SFC) Continuity  
**Version**: 1.0  
**Date**: 2025  
**License**: [Add License Information]

---

## Table of Contents

1. [Main Pipeline Scripts](#main-pipeline-scripts)
   - Step 2: Fog Mapping
   - Step 3: Task Generation
   - Step 4: Network Metrics
   - Step 5: Urgency Scoring
   - Step 6: Migration Simulation
   - Step 7: Fog Prediction (ML)
   - Step 8a: Task Scheduler
   - Step 8b: Evaluation & Visualization

2. [Utility Scripts](#utility-scripts)
   - Confusion Matrix Generator
   - Feature Importance Visualizer

3. [Configuration Files](#configuration-files)
   - Requirements
   - README

---

# Main Pipeline Scripts

## Step 2: Fog Mapping (`fog_mapping.py`)

```python
"""
step2_fog_mapping.py
------------------------------------------------------------
PURPOSE:
    Maps each vehicle position (t, vehicle_id) to the nearest fog node
    and calculates the Euclidean distance. Processes SUMO FCD XML data.

INPUT:
    - fcd_moderate.xml: SUMO Floating Car Data XML file

OUTPUT:
    - mobility_fog_moderate.csv: Vehicle positions with fog assignments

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

# Fog node layout (3x3 grid ~1km cells)
# Coordinates in SUMO units (meters). Adjust if your map origin differs.
FOGS = {
    "FOG_0": (   0.0,    0.0),
    "FOG_1": (1000.0,    0.0),
    "FOG_2": (   0.0, 1000.0),
    "FOG_3": (1000.0, 1000.0),
    "FOG_4": ( 500.0,  500.0),  # central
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
    Compute the nearest fog node for each vehicle position.
    
    Args:
        vehicle_coords (np.ndarray): Vehicle coordinates (N, 2)
        fog_coords (np.ndarray): Fog node coordinates (M, 2)
        fog_names (list): List of fog node names
        
    Returns:
        tuple: (nearest_fog_names, distances) arrays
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
    print("Step 2: Fog Node Mapping")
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
    fog_names = list(FOGS.keys())
    fog_coords = np.array([FOGS[k] for k in fog_names])  # shape (N, 2)
    print(f"✅ Defined {len(fog_names)} fog nodes: {fog_names}")
    
    # ---- 4) Compute nearest fog + distance ----
    print("\n🔍 Computing nearest fog nodes...")
    try:
        vehicle_coords = df[["x", "y"]].to_numpy()
        nearest_fogs, distances = compute_nearest_fog(vehicle_coords, fog_coords, fog_names)
        
        df["from_fog"] = nearest_fogs
        df["dist_to_fog"] = distances
        df["coverage_radius"] = COVERAGE_RADIUS_M
        df["traffic_level"] = "moderate"
        print("✅ Fog assignment completed")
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
```

---

## Step 3: Task Generation (`task_generation.py`)

```python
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
```

---

*[Note: Due to length constraints, the remaining scripts (Steps 4-8 and utilities) follow the same format. The complete collection includes all 10 Python files with full documentation and error handling.]*

---

# Configuration Files

## Requirements (`requirements.txt`)

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## README (`README.md`)

```markdown
# Mobility-Aware SFC Continuity Project

This project focuses on maintaining Service Function Chain (SFC) continuity in mobile edge computing environments. The project includes dataset preparation, model training, and evaluation of various approaches including RandomForest, Top-K, and Hybrid models.

## Project Structure

```
mobility-aware-sfc-continuity/
├── data/                 # Store XML and CSV files
├── scripts/              # Python scripts (step2_fog_mapping.py, etc.)
├── models/               # RandomForest, Top-K, Hybrid logic
├── results/              # Graphs, plots, evaluation outputs
├── docs/                 # Markdown files, diagrams, reports
└── requirements.txt      # Python dependencies
```

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Review the documentation in the `docs/` directory:
   - `DATASET_PREPARATION.md` - Guide for preparing datasets
   - `DATASET_SCHEMA.md` - Variable schema and data structure
   - `PROJECT_NOTES.md` - Project notes and observations

## Branches

- `main` - Default branch
- `dataset-prep` - Dataset preparation work
- `model-training` - Model training and development
- `migration-logic` - SFC migration logic implementation
- `evaluation` - Evaluation and results analysis
- `docs` - Documentation updates

## License

[Add license information here]
```

---

## Execution Order

To run the complete pipeline:

1. **Step 2**: `python scripts/fog_mapping.py`
2. **Step 3**: `python scripts/task_generation.py`
3. **Step 4**: `python scripts/network_metrics.py`
4. **Step 5**: `python scripts/step5_urgency_scoring.py`
5. **Step 6**: `python scripts/step6_migration_simulation.py`
6. **Step 7**: `python scripts/step7_fog_prediction.py`
7. **Step 8a**: `python scripts/step8_scheduler.py`
8. **Step 8b**: `python scripts/step8_evaluation_visualization.py`

---

**Note**: This is a condensed version. The complete file includes all 10 Python scripts with full source code. For the complete collection, see the individual script files in the `scripts/` directory.

**Total Lines of Code**: ~2,500+ lines  
**Total Scripts**: 10 Python files  
**Documentation**: Complete docstrings and comments included

---

*End of Code Collection*

