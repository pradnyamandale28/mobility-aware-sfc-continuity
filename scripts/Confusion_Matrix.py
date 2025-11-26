"""
Confusion_Matrix.py
------------------------------------------------------------
PURPOSE:
    Utility script to generate a confusion matrix visualization from
    true and predicted GFN node labels. Can be used with example data
    or actual predictions from step7_fog_prediction.py.
    Supports 9 GFN classes (GFN_0 to GFN_8).

USAGE:
    Replace y_true and y_pred with your actual data, or load from CSV/array.

OUTPUT:
    - confusion_matrix.png: High-resolution confusion matrix heatmap

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import os
import sys

# ===== CONFIGURATION =====
OUTPUT_FILE = "confusion_matrix.png"
FIGURE_SIZE = (6, 5)
DPI = 400

# Example true and predicted GFN node labels
# TODO: Replace these with your actual y_true and y_pred from step7_fog_prediction.py
# Or load from CSV: y_true = pd.read_csv("y_true.csv")["label"].values
# Note: For 9 GFN classes, use labels 0-8 (GFN_0 to GFN_8)
Y_TRUE_EXAMPLE = [0]*200 + [1]*300 + [2]*250 + [3]*400 + [4]*500 + [5]*350 + [6]*200 + [7]*300 + [8]*250
Y_PRED_EXAMPLE = [0]*200 + [1]*300 + [2]*250 + [3]*400 + [4]*500 + [5]*350 + [6]*200 + [7]*300 + [8]*250  # Perfect match example


def create_confusion_matrix(y_true, y_pred, output_file, labels=None):
    """
    Create and save a confusion matrix visualization.
    
    Args:
        y_true (array-like): True class labels
        y_pred (array-like): Predicted class labels
        output_file (str): Path to save the output image
        labels (list, optional): Class labels for axis annotation
        
    Raises:
        ValueError: If y_true and y_pred have different lengths
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have same length. "
                        f"Got {len(y_true)} and {len(y_pred)}")
    
    if len(y_true) == 0:
        raise ValueError("Empty arrays provided")
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Set up labels if not provided
    if labels is None:
        unique_labels = sorted(set(y_true) | set(y_pred))
        labels = unique_labels
    
    # Plot style (IEEE-friendly)
    plt.figure(figsize=FIGURE_SIZE)
    sns.set(font_scale=1.0)
    sns.set_style("whitegrid")
    
    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        annot_kws={"size": 10, "weight": "bold"},
        xticklabels=labels,
        yticklabels=labels
    )
    
    plt.title("Confusion Matrix — Predicted vs Actual GFN Nodes", 
              fontsize=12, weight="bold", pad=10)
    plt.xlabel("Predicted GFN", fontsize=11)
    plt.ylabel("Actual GFN", fontsize=11)
    
    # Tight layout and save high-resolution version
    plt.tight_layout()
    plt.savefig(output_file, dpi=DPI, bbox_inches='tight')
    plt.close()  # Close instead of show() for non-interactive use
    
    return cm


def main():
    """Main execution function."""
    print("=" * 60)
    print("Confusion Matrix Visualization")
    print("=" * 60)
    
    # Use example data (replace with your actual data)
    print("\n📊 Using example data...")
    print("⚠️ Note: Replace Y_TRUE_EXAMPLE and Y_PRED_EXAMPLE with your actual data")
    
    try:
        y_true = Y_TRUE_EXAMPLE
        y_pred = Y_PRED_EXAMPLE
        
        # Labels for GFN nodes (9 GFN classes: GFN_0 to GFN_8)
        labels = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # 9 GFN nodes (GFN_0–GFN_8)
        
        print(f"✅ Data prepared | samples: {len(y_true)}")
        
        # Create confusion matrix
        print(f"\n📊 Generating confusion matrix...")
        cm = create_confusion_matrix(y_true, y_pred, OUTPUT_FILE, labels=labels)
        print(f"✅ Confusion matrix figure saved as '{OUTPUT_FILE}'")
        
        # Print summary
        print("\n📊 Confusion Matrix Summary:")
        print(f"Matrix shape: {cm.shape}")
        print(f"Total samples: {cm.sum()}")
        print(f"Correct predictions: {np.trace(cm)}")
        print(f"Accuracy: {np.trace(cm) / cm.sum():.3f}")
        
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error creating confusion matrix: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
