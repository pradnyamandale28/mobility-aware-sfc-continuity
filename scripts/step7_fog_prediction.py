"""
step7_fog_prediction.py
------------------------------------------------------------
PURPOSE:
    Trains a Random Forest classifier to predict the next GFN node (to_fog)
    for proactive service migration. Evaluates base accuracy and Top-K accuracy
    metrics for migration decision support. Supports 9 GFN classes (GFN_0 to GFN_8).

INPUT:
    - data/fog_urgency_moderate.csv: Dataset with vehicle positions and GFN assignments

OUTPUT:
    - results/confusion_matrix.png: Confusion matrix visualization
    - results/fog_feature_importance.csv: Feature importance rankings
    - results/fog_prediction_report.csv: Model performance metrics

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ===== CONFIGURATION =====
IN_FILE = "data/fog_urgency_moderate.csv"
RESULTS_DIR = "results"
RANDOM_SEED = 42
TEST_SIZE = 0.2
TOP_K = 3  # Top-K accuracy (Top-3 for 9 GFN classes)

# Expected GFN classes (GFN_0 to GFN_8)
EXPECTED_GFN_CLASSES = [f"GFN_{i}" for i in range(9)]  # GFN_0 to GFN_8

# Model hyperparameters
N_ESTIMATORS = 200
MAX_DEPTH = 10

# Columns to drop (non-predictive)
DROP_COLS = ["edge_id", "vehicle_id", "lane_id", "task_id", "next_fog"]


def prepare_target_variable(df):
    """
    Prepare target variable (to_fog) from next_fog or from_fog.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: DataFrame with to_fog column added
    """
    df = df.copy()
    
    # Check if next_fog exists (from step6), otherwise use from_fog shifted
    if "next_fog" in df.columns:
        df["to_fog"] = df["next_fog"]
    elif "from_fog" in df.columns:
        # Create to_fog by shifting from_fog for each vehicle
        df = df.sort_values(["vehicle_id", "t"]).reset_index(drop=True)
        df["to_fog"] = df.groupby("vehicle_id")["from_fog"].shift(-1)
        # Fill NaN values with current from_fog (for last record of each vehicle)
        df["to_fog"] = df["to_fog"].fillna(df["from_fog"])
    else:
        raise ValueError("Neither 'next_fog' nor 'from_fog' column found in dataset")
    
    # Remove rows with missing target
    df = df.dropna(subset=["to_fog"])
    
    return df


def prepare_features(df, target_col="to_fog"):
    """
    Prepare feature matrix by dropping non-numeric and non-predictive columns.
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_col (str): Name of target column
        
    Returns:
        tuple: (X, y) feature matrix and target vector
    """
    df = df.copy()
    
    # Drop non-predictive columns
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True, errors="ignore")
    
    # Remove non-numeric columns EXCEPT the target label
    non_num = df.select_dtypes(include=["object"]).columns.tolist()
    if target_col in non_num:
        non_num.remove(target_col)
    
    if len(non_num) > 0:
        print(f"⚠️ Dropping non-numeric columns: {non_num}")
        df.drop(columns=non_num, inplace=True)
    
    # Check if target exists
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")
    
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Check for empty feature matrix
    if X.shape[1] == 0:
        raise ValueError("No features remaining after preprocessing")
    
    return X, y


def top_k_accuracy(y_true, y_pred_proba, class_labels, k=3):
    """
    Compute Top-K accuracy: percentage of samples where true label
    is in the top K predicted classes.
    
    Args:
        y_true (np.ndarray): True class labels (string labels like "GFN_0")
        y_pred_proba (np.ndarray): Predicted class probabilities (n_samples, n_classes)
        class_labels (np.ndarray): Class labels corresponding to probability columns
        k (int): Number of top predictions to consider
        
    Returns:
        float: Top-K accuracy score
    """
    # Get top K class indices for each sample
    top_k_indices = np.argsort(y_pred_proba, axis=1)[:, -k:]
    
    # Convert indices to class labels
    top_k_labels = class_labels[top_k_indices]
    
    # Check if true label is in top K predictions
    correct = np.array([
        y_true[i] in top_k_labels[i] for i in range(len(y_true))
    ])
    
    return np.mean(correct)


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 7: GFN Node Prediction (Random Forest)")
    print("=" * 60)
    
    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # ---- 1) Load dataset ----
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
    
    # ---- 2) Prepare target variable ----
    print("\n🔧 Preparing target variable...")
    try:
        df = prepare_target_variable(df)
        print(f"✅ Target variable prepared | rows: {len(df)}")
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error preparing target variable: {e}")
        sys.exit(1)
    
    # ---- 3) Prepare features ----
    print("\n🔧 Preparing features...")
    try:
        X, y = prepare_features(df, target_col="to_fog")
        print(f"✅ Features prepared | features: {X.shape[1]}, samples: {len(X)}")
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error preparing features: {e}")
        sys.exit(1)
    
    # Check for sufficient samples
    if len(X) < 10:
        print("❌ Error: Insufficient samples for training")
        sys.exit(1)
    
    # Validate GFN classes
    unique_classes = sorted(y.unique())
    print(f"\n📊 Detected {len(unique_classes)} unique GFN classes:")
    print(f"   {unique_classes}")
    
    # Check if we have the expected 9 GFN classes
    if len(unique_classes) != 9:
        print(f"⚠️ Warning: Expected 9 GFN classes, found {len(unique_classes)}")
    else:
        print("✅ All 9 GFN classes detected (GFN_0 to GFN_8)")
    
    # ---- 4) Train-test split ----
    print(f"\n📊 Splitting data (test_size={TEST_SIZE})...")
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
        )
        print(f"✅ Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    except Exception as e:
        print(f"❌ Error splitting data: {e}")
        sys.exit(1)
    
    # ---- 5) Normalize features ----
    print("\n📊 Normalizing features...")
    try:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print("✅ Features normalized")
    except Exception as e:
        print(f"❌ Error normalizing features: {e}")
        sys.exit(1)
    
    # ---- 6) Train Random Forest ----
    print(f"\n🌲 Training Random Forest (n_estimators={N_ESTIMATORS}, max_depth={MAX_DEPTH})...")
    print(f"   Classes: {len(unique_classes)} GFN nodes")
    try:
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_SEED,
            n_jobs=-1,  # Use all available cores
            class_weight='balanced'  # Handle class imbalance if present
        )
        model.fit(X_train_scaled, y_train)
        print("✅ Model trained")
        print(f"   Model supports {len(model.classes_)} classes")
    except Exception as e:
        print(f"❌ Error training model: {e}")
        sys.exit(1)
    
    # ---- 7) Evaluate base accuracy ----
    print("\n📊 Evaluating model...")
    try:
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f"✅ Random Forest Accuracy: {acc:.3f}")
        print("\n📊 Classification Report:")
        print(classification_report(y_test, y_pred))
    except Exception as e:
        print(f"❌ Error evaluating model: {e}")
        sys.exit(1)
    
    # ---- 8) Confusion matrix ----
    print("\n📊 Generating confusion matrix...")
    try:
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        plt.figure(figsize=(10, 8))  # Larger figure for 9x9 matrix
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues', 
            cbar=False,
            xticklabels=model.classes_,
            yticklabels=model.classes_,
            annot_kws={'size': 8}
        )
        plt.title("Confusion Matrix — Predicted vs Actual GFN Nodes", fontsize=12, weight='bold')
        plt.xlabel("Predicted GFN", fontsize=11)
        plt.ylabel("Actual GFN", fontsize=11)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📁 Saved: {cm_path}")
    except Exception as e:
        print(f"⚠️ Warning: Error generating confusion matrix: {e}")
    
    # ---- 9) Feature importance ----
    print("\n📊 Computing feature importance...")
    try:
        importances = model.feature_importances_
        importance_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        
        importance_path = os.path.join(RESULTS_DIR, "fog_feature_importance.csv")
        importance_df.to_csv(importance_path, index=False)
        print(f"📁 Saved: {importance_path}")
        print(f"\n🔥 Top 10 Important Features:")
        print(importance_df.head(10).to_string(index=False))
    except Exception as e:
        print(f"⚠️ Warning: Error computing feature importance: {e}")
    
    # ---- 10) Top-K accuracy ----
    print(f"\n📊 Computing Top-{TOP_K} accuracy...")
    try:
        y_proba = model.predict_proba(X_test_scaled)
        class_labels = np.array(model.classes_)
        topk_acc = top_k_accuracy(y_test.to_numpy(), y_proba, class_labels, k=TOP_K)
        print(f"✅ Top-{TOP_K} Accuracy: {topk_acc:.3f}")
        print(f"   (True GFN is in top {TOP_K} predictions)")
    except Exception as e:
        print(f"⚠️ Warning: Error computing Top-K accuracy: {e}")
        import traceback
        traceback.print_exc()
        topk_acc = 0.0
    
    # ---- 11) Save summary ----
    print("\n💾 Saving summary report...")
    try:
        report = {
            "Base Accuracy": acc,
            f"Top-{TOP_K} Accuracy": topk_acc,
            "Num_Features": X.shape[1],
            "Train_Samples": len(X_train),
            "Test_Samples": len(X_test),
            "Num_Classes": len(y.unique())
        }
        report_path = os.path.join(RESULTS_DIR, "fog_prediction_report.csv")
        pd.DataFrame([report]).to_csv(report_path, index=False)
        print(f"📁 Saved: {report_path}")
    except Exception as e:
        print(f"⚠️ Warning: Error saving report: {e}")
    
    print("\n✅ Step 7 completed successfully!")


if __name__ == "__main__":
    main()
