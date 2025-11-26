# Code Files Index

This document provides a comprehensive list of all code files in the Mobility-Aware SFC Continuity project.

## Repository Structure

```
mobility-aware-sfc-continuity/
├── scripts/              # All Python scripts
├── models/               # Model definitions (currently empty)
├── data/                 # Input/Output data files
├── results/              # Evaluation results and visualizations
├── docs/                 # Documentation files
├── requirements.txt      # Python dependencies
└── README.md            # Project overview
```

## Python Scripts (scripts/)

### 1. Main Pipeline Scripts

#### `fog_mapping.py` (Step 2)
- **Purpose**: Maps vehicle positions to nearest fog nodes
- **Input**: `fcd_moderate.xml` (SUMO FCD data)
- **Output**: `mobility_fog_moderate.csv`
- **Key Functions**:
  - `parse_fcd_xml()`: Parses SUMO XML files
  - `compute_nearest_fog()`: Calculates nearest fog node

#### `task_generation.py` (Step 3)
- **Purpose**: Simulates computational tasks for vehicles
- **Input**: `data/mobility_fog_moderate.csv`
- **Output**: `data/fog_task_moderate.csv`
- **Key Functions**:
  - `assign_tasks()`: Randomly assigns task types
  - `validate_task_config()`: Validates task configuration

#### `network_metrics.py` (Step 4)
- **Purpose**: Computes network and fog performance metrics
- **Input**: `data/fog_task_moderate.csv`
- **Output**: `data/fog_network_moderate.csv`
- **Key Functions**:
  - `compute_network_metrics()`: Calculates latency, bandwidth, CPU, energy

#### `step5_urgency_scoring.py` (Step 5)
- **Purpose**: Computes urgency scores and assigns processing layers
- **Input**: `data/fog_network_moderate.csv`
- **Output**: `data/fog_urgency_moderate.csv`
- **Key Functions**:
  - `normalize()`: Normalizes features
  - `compute_urgency_scores()`: Calculates weighted urgency scores

#### `step6_migration_simulation.py` (Step 6)
- **Purpose**: Simulates service migration between fog nodes
- **Input**: `data/fog_urgency_moderate.csv`
- **Output**: `data/migration_log.csv`, `data/migration_summary.csv`
- **Key Functions**:
  - `detect_migration_events()`: Finds fog change events
  - `simulate_migration()`: Simulates reactive/proactive migration
  - `compute_migration_metrics()`: Calculates delay and energy costs

#### `step7_fog_prediction.py` (Step 7)
- **Purpose**: Trains Random Forest model to predict next fog node
- **Input**: `data/fog_urgency_moderate.csv`
- **Output**: 
  - `results/confusion_matrix.png`
  - `results/fog_feature_importance.csv`
  - `results/fog_prediction_report.csv`
- **Key Functions**:
  - `prepare_target_variable()`: Creates to_fog column
  - `prepare_features()`: Prepares feature matrix
  - `top_k_accuracy()`: Computes Top-K accuracy

#### `step8_scheduler.py` (Step 8a)
- **Purpose**: Simulates task scheduling with priority queues
- **Input**: `data/fog_urgency_moderate.csv`
- **Output**: `results/scheduling_results.csv`
- **Key Functions**:
  - `prepare_target_fog()`: Prepares fog assignments
  - `schedule_tasks()`: Implements priority-based scheduling

#### `step8_evaluation_visualization.py` (Step 8b)
- **Purpose**: Evaluates and visualizes all strategies
- **Input**: 
  - `data/migration_summary.csv`
  - `results/fog_prediction_report.csv`
- **Output**:
  - `results/avg_delay_comparison.png`
  - `results/avg_energy_comparison.png`
  - `results/accuracy_comparison.png`
  - `results/final_strategy_comparison.csv`
- **Key Functions**:
  - `load_results()`: Loads migration and RF reports
  - `create_comparison_dataframe()`: Creates strategy comparison
  - `create_visualizations()`: Generates bar charts

### 2. Utility Scripts

#### `Confusion_Matrix.py`
- **Purpose**: Standalone confusion matrix visualization
- **Usage**: Can be run independently or with predictions from Step 7
- **Output**: `confusion_matrix.png`

#### `visuals.py`
- **Purpose**: Feature importance visualization
- **Usage**: Can load from CSV or use example data
- **Output**: `feature_importance.png`

## Configuration Files

### `requirements.txt`
Lists all Python dependencies:
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0

### `.gitignore`
Specifies files to exclude from version control:
- `*.xml`, `*.csv`
- `__pycache__/`, `.ipynb_checkpoints/`
- `.env`

## Data Files

### Input Data
- `data/fcd_moderate.xml`: SUMO Floating Car Data
- `fcd_moderate.xml`: Alternative location
- `grid_moderate.net.xml`: SUMO network file
- `trips_moderate.rou.xml`: Vehicle routes
- `sim_moderate.sumocfg`: SUMO configuration

### Intermediate Data
- `mobility_fog_moderate.csv`: Step 2 output
- `data/fog_task_moderate.csv`: Step 3 output
- `data/fog_network_moderate.csv`: Step 4 output
- `data/fog_urgency_moderate.csv`: Step 5 output

### Output Data
- `data/migration_log.csv`: Migration events
- `data/migration_summary.csv`: Strategy comparison
- `results/scheduling_results.csv`: Scheduling events
- `results/fog_feature_importance.csv`: Feature rankings
- `results/fog_prediction_report.csv`: ML model metrics
- `results/final_strategy_comparison.csv`: Final comparison

## Documentation Files

### `README.md`
Project overview, structure, and getting started guide

### `docs/DATASET_PREPARATION.md`
Dataset preparation guide (placeholder)

### `docs/DATASET_SCHEMA.md`
Variable schema documentation (placeholder)

### `docs/PROJECT_NOTES.md`
Project notes and observations

### `docs/CODE_INDEX.md` (this file)
Comprehensive code files index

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

## Notes

- All scripts include comprehensive error handling and documentation
- Random seeds are set for reproducibility (seed=42)
- All scripts create output directories if they don't exist
- Progress indicators and summary statistics are printed during execution

