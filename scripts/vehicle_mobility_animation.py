"""
vehicle_mobility_animation.py
------------------------------------------------------------
PURPOSE:
    Creates a high-quality animation of vehicle mobility in a Fog Computing
    environment, showing vehicles moving through a 3x3 grid network and
    connecting to Ground Fog Nodes (GFNs).

OUTPUT:
    - Interactive animation displayed via plt.show()
    - Optional: Save as .mp4 or .gif (commented out)

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from math import sqrt

# ===== CONFIGURATION =====
N_VEHICLES = 200
TIME_START = 0
TIME_END = 50
TIME_STEP = 1.0
AREA_X_MIN = 0
AREA_X_MAX = 1500
AREA_Y_MIN = 0
AREA_Y_MAX = 1500
COVERAGE_RADIUS = 600.0

# Ground Fog Node (GFN) coordinates
GFNS = {
    "GFN_0": (0, 0),      # Row 1, Col 1
    "GFN_1": (500, 0),    # Row 1, Col 2
    "GFN_2": (1000, 0),   # Row 1, Col 3
    "GFN_3": (0, 500),    # Row 2, Col 1
    "GFN_4": (500, 500),  # Row 2, Col 2
    "GFN_5": (1000, 500), # Row 2, Col 3
    "GFN_6": (0, 1000),   # Row 3, Col 1
    "GFN_7": (500, 1000), # Row 3, Col 2
    "GFN_8": (1000, 1000) # Row 3, Col 3
}

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def generate_synthetic_data():
    """
    Generate synthetic vehicle mobility data with realistic movement patterns.
    
    Returns:
        pd.DataFrame: DataFrame with columns [t, vehicle_id, x, y]
    """
    print("🔄 Generating synthetic vehicle mobility data...")
    
    records = []
    timesteps = np.arange(TIME_START, TIME_END + TIME_STEP, TIME_STEP)
    
    for vehicle_id in range(N_VEHICLES):
        # Initialize vehicle at random position
        x = np.random.uniform(AREA_X_MIN, AREA_X_MAX)
        y = np.random.uniform(AREA_Y_MIN, AREA_Y_MAX)
        
        # Random velocity components (m/s) - realistic speeds 5-15 m/s
        vx = np.random.uniform(-8, 8)
        vy = np.random.uniform(-8, 8)
        
        # Random direction change probability
        direction_change_prob = 0.1
        
        for t in timesteps:
            records.append({
                't': t,
                'vehicle_id': vehicle_id,
                'x': x,
                'y': y
            })
            
            # Update position based on velocity
            x += vx * TIME_STEP
            y += vy * TIME_STEP
            
            # Boundary reflection (bounce off walls)
            if x < AREA_X_MIN:
                x = AREA_X_MIN
                vx = abs(vx)  # Bounce right
            elif x > AREA_X_MAX:
                x = AREA_X_MAX
                vx = -abs(vx)  # Bounce left
            
            if y < AREA_Y_MIN:
                y = AREA_Y_MIN
                vy = abs(vy)  # Bounce up
            elif y > AREA_Y_MAX:
                y = AREA_Y_MAX
                vy = -abs(vy)  # Bounce down
            
            # Occasional direction changes (realistic vehicle behavior)
            if np.random.random() < direction_change_prob:
                vx += np.random.uniform(-2, 2)
                vy += np.random.uniform(-2, 2)
                # Limit max speed
                max_speed = 15
                vx = np.clip(vx, -max_speed, max_speed)
                vy = np.clip(vy, -max_speed, max_speed)
    
    df = pd.DataFrame(records)
    print(f"✅ Generated {len(df)} records for {N_VEHICLES} vehicles over {len(timesteps)} timesteps")
    return df


def calculate_distance(x1, y1, x2, y2):
    """Calculate Euclidean distance between two points."""
    return sqrt((x2 - x1)**2 + (y2 - y1)**2)


def find_nearest_gfn(vehicle_x, vehicle_y, gfns):
    """
    Find the nearest GFN to a vehicle and check if within coverage.
    
    Args:
        vehicle_x (float): Vehicle X coordinate
        vehicle_y (float): Vehicle Y coordinate
        gfns (dict): Dictionary of GFN names to (x, y) coordinates
        
    Returns:
        tuple: (gfn_name, gfn_coords, distance, within_coverage)
    """
    min_dist = float('inf')
    nearest_gfn = None
    nearest_coords = None
    
    for gfn_name, (gfn_x, gfn_y) in gfns.items():
        dist = calculate_distance(vehicle_x, vehicle_y, gfn_x, gfn_y)
        if dist < min_dist:
            min_dist = dist
            nearest_gfn = gfn_name
            nearest_coords = (gfn_x, gfn_y)
    
    within_coverage = min_dist <= COVERAGE_RADIUS
    return nearest_gfn, nearest_coords, min_dist, within_coverage


def create_animation(df):
    """
    Create and display the vehicle mobility animation.
    
    Args:
        df (pd.DataFrame): DataFrame with vehicle mobility data
    """
    print("🎬 Creating animation...")
    
    # Set up the figure and axis
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_xlim(-200, 1600)
    ax.set_ylim(-200, 1600)
    ax.set_aspect('equal')
    ax.set_xlabel('X Position (meters)', fontsize=12)
    ax.set_ylabel('Y Position (meters)', fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # ===== STATIC BACKGROUND ELEMENTS =====
    
    # Plot GFNs as red triangles
    gfn_x_coords = [coords[0] for coords in GFNS.values()]
    gfn_y_coords = [coords[1] for coords in GFNS.values()]
    ax.scatter(gfn_x_coords, gfn_y_coords, 
               s=500, c='red', marker='^', 
               edgecolors='darkred', linewidths=2,
               label='Ground Fog Nodes (GFNs)', zorder=5)
    
    # Draw coverage circles (faint red)
    for gfn_name, (gfn_x, gfn_y) in GFNS.items():
        circle = Circle((gfn_x, gfn_y), COVERAGE_RADIUS, 
                       fill=True, alpha=0.1, color='red', 
                       edgecolor='red', linestyle='--', linewidth=1)
        ax.add_patch(circle)
    
    # Add GFN labels
    for gfn_name, (gfn_x, gfn_y) in GFNS.items():
        ax.annotate(gfn_name, (gfn_x, gfn_y), 
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, color='darkred', weight='bold')
    
    # ===== DYNAMIC ELEMENTS (will be updated each frame) =====
    vehicle_scatter = ax.scatter([], [], s=50, c='blue', 
                                 marker='o', alpha=0.7, 
                                 label='Vehicles', zorder=3)
    connection_lines = []
    title_text = ax.text(0.5, 0.98, '', transform=ax.transAxes,
                        fontsize=14, weight='bold', ha='center',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.legend(loc='upper right', fontsize=10)
    
    # Get unique timesteps
    timesteps = sorted(df['t'].unique())
    
    def animate(frame):
        """Update function for each animation frame."""
        t = timesteps[frame]
        
        # Get vehicles at current timestep
        current_data = df[df['t'] == t]
        
        if len(current_data) == 0:
            return vehicle_scatter, title_text
        
        # Update vehicle positions
        vehicle_scatter.set_offsets(current_data[['x', 'y']].values)
        
        # Clear previous connection lines
        for line in connection_lines:
            line.remove()
        connection_lines.clear()
        
        # Draw connections to nearest GFN if within coverage
        for _, row in current_data.iterrows():
            vehicle_x = row['x']
            vehicle_y = row['y']
            
            nearest_gfn, nearest_coords, distance, within_coverage = find_nearest_gfn(
                vehicle_x, vehicle_y, GFNS
            )
            
            if within_coverage and nearest_coords:
                gfn_x, gfn_y = nearest_coords
                line = ax.plot([vehicle_x, gfn_x], [vehicle_y, gfn_y],
                              'g-', alpha=0.4, linewidth=0.8, zorder=2)
                connection_lines.extend(line)
        
        # Update title
        title_text.set_text(f'Time: {t:.1f}s | Vehicles: {len(current_data)} | '
                           f'Connected: {len(connection_lines)}')
        
        return vehicle_scatter, title_text
    
    # Create animation
    anim = animation.FuncAnimation(
        fig, animate, frames=len(timesteps),
        interval=200, blit=False, repeat=True
    )
    
    print("✅ Animation created successfully!")
    print("📺 Displaying animation (close window to exit)...")
    
    plt.tight_layout()
    plt.show()
    
    # ===== OPTIONAL: SAVE ANIMATION =====
    # Uncomment the section below to save the animation as a video file
    
    # # Save as MP4 (requires ffmpeg)
    # print("💾 Saving animation as MP4...")
    # Writer = animation.writers['ffmpeg']
    # writer = Writer(fps=5, metadata=dict(artist='Mobility-Aware SFC'), bitrate=1800)
    # anim.save('results/vehicle_mobility_animation.mp4', writer=writer)
    # print("✅ Animation saved as 'results/vehicle_mobility_animation.mp4'")
    
    # # Save as GIF (requires Pillow)
    # print("💾 Saving animation as GIF...")
    # anim.save('results/vehicle_mobility_animation.gif', 
    #           writer='pillow', fps=5)
    # print("✅ Animation saved as 'results/vehicle_mobility_animation.gif'")
    
    return anim


def main():
    """Main execution function."""
    print("=" * 60)
    print("🚗 Vehicle Mobility Animation - Fog Computing Environment")
    print("=" * 60)
    
    # Step 1: Generate synthetic data
    df = generate_synthetic_data()
    
    # Step 2: Create and display animation
    anim = create_animation(df)
    
    print("\n✅ Animation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

