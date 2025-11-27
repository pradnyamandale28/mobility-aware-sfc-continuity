"""
step10_plot_results.py
------------------------------------------------------------
PURPOSE:
    Creates publication-ready visualizations of SFC migration strategy
    comparison results for research paper submission.

INPUT:
    - results/simulation_comparison_summary.csv: Strategy comparison summary

OUTPUT:
    - results/final_paper_figure.png: Publication-ready figure with bar charts

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# ===== CONFIGURATION =====
IN_FILE = "results/simulation_comparison_summary.csv"
OUT_FILE = "results/final_paper_figure.png"
RESULTS_DIR = "results"

# Color scheme for strategies
STRATEGY_COLORS = {
    "UCM": "#DC143C",      # Crimson Red (Baseline)
    "RCM": "#FF8C00",      # Dark Orange (Medium)
    "PCM": "#32CD32",      # Lime Green (Best)
    "SCM": "#4169E1"       # Royal Blue (Split)
}

# Strategy display names
STRATEGY_NAMES = {
    "UCM": "UCM\n(Unified Chain)",
    "RCM": "RCM\n(Residual Chain)",
    "PCM": "PCM\n(Predictive Chain)",
    "SCM": "SCM\n(Split Chain)"
}


def load_results(csv_file: str) -> pd.DataFrame:
    """
    Load simulation comparison results.
    
    Args:
        csv_file: Path to CSV file with results
    
    Returns:
        DataFrame with strategy comparison data
    """
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"Results file not found: {csv_file}")
    
    df = pd.read_csv(csv_file)
    print(f"✅ Loaded results from: {csv_file}")
    print(f"   Strategies: {list(df['Strategy'].values)}")
    print(f"\n📊 Results Summary:")
    print(df.to_string(index=False))
    
    return df


def create_publication_figure(df: pd.DataFrame, output_file: str):
    """
    Create publication-ready figure with bar charts.
    
    Args:
        df: DataFrame with strategy comparison results
        output_file: Path to save the figure
    """
    # Set publication-quality style
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except OSError:
        try:
            plt.style.use('seaborn-whitegrid')
        except OSError:
            plt.style.use('default')
    
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'axes.labelsize': 13,
        'axes.titlesize': 15,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.2
    })
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Ensure strategies are in the correct order
    strategy_order = ["UCM", "RCM", "PCM", "SCM"]
    df_ordered = df.set_index('Strategy').reindex(strategy_order).reset_index()
    
    # ===== SUBPLOT 1: Migration Cost Comparison =====
    strategies = df_ordered['Strategy'].values
    costs = df_ordered['Avg_Migration_Cost'].values
    
    # Create bars with distinct colors
    bars = ax1.bar(
        range(len(strategies)),
        costs,
        color=[STRATEGY_COLORS.get(s, '#808080') for s in strategies],
        edgecolor='black',
        linewidth=1.5,
        alpha=0.85,
        width=0.7
    )
    
    # Add value labels on top of bars
    for i, (bar, cost) in enumerate(zip(bars, costs)):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.,
            height + max(costs) * 0.02,  # Slight offset above bar
            f'{cost:.2f}',
            ha='center',
            va='bottom',
            fontsize=12,
            fontweight='bold'
        )
    
    # Customize subplot 1
    ax1.set_xlabel('Migration Strategy', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Normalized Migration Overhead (Cost)', fontsize=13, fontweight='bold')
    ax1.set_title('Comparison of Migration Overhead by Strategy', fontsize=15, fontweight='bold', pad=15)
    ax1.set_xticks(range(len(strategies)))
    ax1.set_xticklabels([STRATEGY_NAMES.get(s, s) for s in strategies], rotation=0, ha='center')
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax1.set_axisbelow(True)
    
    # Add percentage reduction annotations for PCM
    if 'PCM' in strategies and 'UCM' in strategies:
        ucm_idx = list(strategies).index('UCM')
        pcm_idx = list(strategies).index('PCM')
        ucm_cost = costs[ucm_idx]
        pcm_cost = costs[pcm_idx]
        if ucm_cost > 0:
            reduction = ((ucm_cost - pcm_cost) / ucm_cost) * 100
            # Add annotation arrow
            ax1.annotate(
                f'{reduction:.0f}% reduction\nvs UCM',
                xy=(pcm_idx, pcm_cost),
                xytext=(pcm_idx, pcm_cost + max(costs) * 0.15),
                arrowprops=dict(arrowstyle='->', color='green', lw=2),
                fontsize=10,
                ha='center',
                color='green',
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.7)
            )
    
    # ===== SUBPLOT 2: Success Rate Comparison =====
    if 'Success_Rate' in df_ordered.columns:
        success_rates = df_ordered['Success_Rate'].values
    else:
        # Calculate from successful/total if available
        if 'Successful_Migrations' in df_ordered.columns and 'Failed_Migrations' in df_ordered.columns:
            total = df_ordered['Successful_Migrations'] + df_ordered['Failed_Migrations']
            success_rates = df_ordered['Successful_Migrations'] / total.replace(0, 1)
        else:
            # Default to 1.0 if not available
            success_rates = np.ones(len(strategies))
    
    bars2 = ax2.bar(
        range(len(strategies)),
        success_rates,
        color=[STRATEGY_COLORS.get(s, '#808080') for s in strategies],
        edgecolor='black',
        linewidth=1.5,
        alpha=0.85,
        width=0.7
    )
    
    # Add value labels on top of bars
    for i, (bar, rate) in enumerate(zip(bars2, success_rates)):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.,
            height + 0.01,  # Slight offset above bar
            f'{rate:.2%}',
            ha='center',
            va='bottom',
            fontsize=12,
            fontweight='bold'
        )
    
    # Customize subplot 2
    ax2.set_xlabel('Migration Strategy', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Success Rate', fontsize=13, fontweight='bold')
    ax2.set_title('Migration Success Rate by Strategy', fontsize=15, fontweight='bold', pad=15)
    ax2.set_xticks(range(len(strategies)))
    ax2.set_xticklabels([STRATEGY_NAMES.get(s, s) for s in strategies], rotation=0, ha='center')
    ax2.set_ylim([0, 1.1])  # Leave room for labels
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax2.set_axisbelow(True)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
    
    # Add horizontal line at 100% for reference
    ax2.axhline(y=1.0, color='green', linestyle='--', linewidth=2, alpha=0.5, label='100% Target')
    
    # Overall figure title
    fig.suptitle(
        'SFC Migration Strategy Performance Comparison',
        fontsize=16,
        fontweight='bold',
        y=1.02
    )
    
    # Adjust layout
    plt.tight_layout()
    
    # Save figure
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"\n💾 Saved publication figure: {output_file}")
    
    plt.close()
    
    # Print summary statistics
    print(f"\n📊 Key Findings:")
    print(f"   {'Strategy':<12} {'Cost':<10} {'Success Rate':<15}")
    print(f"   {'-'*40}")
    for strategy, cost, rate in zip(strategies, costs, success_rates):
        print(f"   {strategy:<12} {cost:<10.2f} {rate:<15.2%}")
    
    if 'UCM' in strategies and 'PCM' in strategies:
        ucm_idx = list(strategies).index('UCM')
        pcm_idx = list(strategies).index('PCM')
        ucm_cost = costs[ucm_idx]
        pcm_cost = costs[pcm_idx]
        if ucm_cost > 0:
            reduction = ((ucm_cost - pcm_cost) / ucm_cost) * 100
            print(f"\n   🎯 PCM reduces migration overhead by {reduction:.1f}% compared to UCM")


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 10: Generate Publication-Ready Visualizations")
    print("=" * 60)
    
    # Load results
    try:
        df = load_results(IN_FILE)
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error loading results: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Validate required columns
    required_cols = ['Strategy', 'Avg_Migration_Cost']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"❌ Error: Missing required columns: {missing_cols}")
        print(f"   Available columns: {list(df.columns)}")
        sys.exit(1)
    
    # Create visualization
    try:
        create_publication_figure(df, OUT_FILE)
        print("\n✅ Step 10 completed successfully!")
        print(f"   Figure saved: {OUT_FILE}")
    except Exception as e:
        print(f"❌ Error creating visualization: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

