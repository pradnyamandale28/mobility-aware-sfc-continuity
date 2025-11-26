"""
visuals.py
------------------------------------------------------------
PURPOSE:
    Utility script to generate feature importance visualization from
    Random Forest model results. Can be used with example data or actual
    feature importances from step7_fog_prediction.py.

USAGE:
    Replace features and importances with your actual data, or load from CSV.

OUTPUT:
    - feature_importance.png: High-resolution feature importance bar chart

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import sys

# ===== CONFIGURATION =====
OUTPUT_FILE = "feature_importance.png"
FIGURE_SIZE = (6, 5)
DPI = 400
COLOR = '#1a2c80'  # Navy blue

# Example feature importances (from your Random Forest model)
# TODO: Replace with actual data from results/fog_feature_importance.csv
FEATURES_EXAMPLE = [
    "Vehicle Position (x,y)",
    "(1−OAD)",
    "Fog Distance",
    "Latency (Inverse DL)",
    "(1−LOAD)",
    "Current Fog Load",
    "Congestion Level",
    "Urgency Score U",
    "Request Weight",
    "Task Type Weight",
    "Vehicle Type Weight"
]

IMPORTANCES_EXAMPLE = [0.55, 0.33, 0.10, 0.08, 0.07, 0.04, 0.03, 0.02, 0.015, 0.01, 0.005]


def create_feature_importance_plot(features, importances, output_file, top_n=None):
    """
    Create and save a feature importance bar chart.
    
    Args:
        features (list): List of feature names
        importances (list): List of feature importance values
        output_file (str): Path to save the output image
        top_n (int, optional): Show only top N features
        
    Raises:
        ValueError: If features and importances have different lengths
    """
    features = np.array(features)
    importances = np.array(importances)
    
    if len(features) != len(importances):
        raise ValueError(f"Features and importances must have same length. "
                        f"Got {len(features)} and {len(importances)}")
    
    if len(features) == 0:
        raise ValueError("Empty arrays provided")
    
    # Sort descending
    indices = np.argsort(importances)[::-1]
    
    # Select top N if specified
    if top_n is not None and top_n < len(features):
        indices = indices[:top_n]
    
    sorted_features = features[indices]
    sorted_importances = importances[indices] * 100  # Convert to percentage
    
    # Create plot
    plt.figure(figsize=FIGURE_SIZE)
    plt.barh(sorted_features, sorted_importances, color=COLOR)
    plt.xlabel("Importance (%)", fontsize=11)
    plt.ylabel("Feature", fontsize=11)
    plt.title("Feature Importance", fontsize=13, weight='bold')
    plt.gca().invert_yaxis()  # Highest importance on top
    
    # Add grid for better readability
    plt.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Tight layout and save high-resolution version
    plt.tight_layout()
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()  # Close instead of show() for non-interactive use


def load_from_csv(csv_file):
    """
    Load feature importances from CSV file (from step7 output).
    
    Args:
        csv_file (str): Path to CSV file with 'Feature' and 'Importance' columns
        
    Returns:
        tuple: (features, importances) arrays
    """
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"CSV file not found: {csv_file}")
    
    df = pd.read_csv(csv_file)
    
    if "Feature" not in df.columns or "Importance" not in df.columns:
        raise ValueError("CSV must contain 'Feature' and 'Importance' columns")
    
    features = df["Feature"].values
    importances = df["Importance"].values
    
    return features, importances


def main():
    """Main execution function."""
    print("=" * 60)
    print("Feature Importance Visualization")
    print("=" * 60)
    
    # Option 1: Load from CSV (recommended)
    csv_file = "results/fog_feature_importance.csv"
    if os.path.exists(csv_file):
        print(f"\n📂 Loading from CSV: {csv_file}")
        try:
            features, importances = load_from_csv(csv_file)
            print(f"✅ Loaded {len(features)} features from CSV")
        except Exception as e:
            print(f"⚠️ Warning: Error loading CSV: {e}")
            print("📊 Using example data instead...")
            features = FEATURES_EXAMPLE
            importances = IMPORTANCES_EXAMPLE
    else:
        # Option 2: Use example data
        print("\n📊 Using example data...")
        print(f"⚠️ Note: CSV file not found at {csv_file}")
        print("   Replace FEATURES_EXAMPLE and IMPORTANCES_EXAMPLE with your actual data")
        features = FEATURES_EXAMPLE
        importances = IMPORTANCES_EXAMPLE
    
    try:
        # Create visualization
        print(f"\n📊 Generating feature importance plot...")
        create_feature_importance_plot(features, importances, OUTPUT_FILE, top_n=10)
        print(f"✅ Feature importance figure saved as '{OUTPUT_FILE}'")
        
        # Print top features
        indices = np.argsort(importances)[::-1]
        print("\n🔥 Top 5 Features:")
        for i, idx in enumerate(indices[:5], 1):
            print(f"  {i}. {features[idx]}: {importances[idx]*100:.2f}%")
        
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error creating visualization: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
