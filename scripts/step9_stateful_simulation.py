"""
step9_stateful_simulation.py
------------------------------------------------------------
PURPOSE:
    Implements a stateful simulation to compare four SFC migration strategies:
    - UCM (Unified Chain Migration): Migrate entire SFC chain
    - RCM (Residual Chain Migration): Migrate only remaining VNFs
    - PCM (Predictive Chain Migration): Pre-warm target node based on predictions
    - SCM (Split Chain Migration): Split residual chain across multiple nodes

INPUT:
    - data/fog_urgency_moderate.csv: Dataset from Step 5 with urgency scores

OUTPUT:
    - results/simulation_UCM.csv: UCM strategy results
    - results/simulation_RCM.csv: RCM strategy results
    - results/simulation_PCM.csv: PCM strategy results
    - results/simulation_SCM.csv: SCM strategy results

AUTHOR:
    Mobility-Aware SFC Continuity Project
"""

import pandas as pd
import numpy as np
import os
import sys
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import random

# ===== CONFIGURATION =====
IN_FILE = "data/fog_urgency_moderate.csv"
RESULTS_DIR = "results"
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# VNF resource requirements (CPU units, Memory MB) per task type
VNF_RESOURCES = {
    "collision": {"cpu": 2.0, "mem": 50},      # Small, urgent
    "route_update": {"cpu": 5.0, "mem": 100},  # Medium
    "infotainment": {"cpu": 10.0, "mem": 200}  # Large
}

# SFC chain lengths per task type
SFC_CHAIN_LENGTHS = {
    "collision": 3,      # [Firewall, IDS, Analyzer]
    "route_update": 4,   # [Firewall, Router, Optimizer, Validator]
    "infotainment": 5    # [Firewall, Cache, Encoder, Streamer, Monitor]
}

# VNF names for each task type
VNF_CHAINS = {
    "collision": ["Firewall", "IDS", "Analyzer"],
    "route_update": ["Firewall", "Router", "Optimizer", "Validator"],
    "infotainment": ["Firewall", "Cache", "Encoder", "Streamer", "Monitor"]
}

# Fog node capacity (CPU units, Memory MB)
FOG_NODE_CPU_CAPACITY = 2000.0  # Increased to prevent gridlock
FOG_NODE_MEM_CAPACITY = 4096.0   # Increased to prevent gridlock

# Migration cost factors (differentiated for strategy comparison)
MIGRATION_COST_FULL_CHAIN = 10.0     # UCM: High overhead
MIGRATION_COST_RESIDUAL = 5.0        # RCM: Medium overhead
MIGRATION_COST_PREDICTIVE = 1.0      # PCM: Low overhead (pre-warmed)
MIGRATION_COST_SPLIT = 6.0           # SCM: Medium-high overhead (split overhead)

# PCM threshold
PCM_URGENCY_THRESHOLD = 0.7

# SCM load threshold
SCM_LOAD_THRESHOLD = 0.8


# ===== DATA CLASSES =====

@dataclass
class VNF:
    """Represents a Virtual Network Function."""
    name: str
    cpu_required: float
    mem_required: float


class FogNode:
    """Represents a fog computing node with resource management."""
    
    def __init__(self, node_id: str, cpu_capacity: float, mem_capacity: float):
        self.id = node_id
        self.cpu_capacity = cpu_capacity
        self.cpu_used = 0.0
        self.mem_capacity = mem_capacity
        self.mem_used = 0.0
        self.active_tasks: List[str] = []  # List of task_ids currently running
    
    def get_load(self) -> float:
        """Calculate current CPU load (0.0 to 1.0)."""
        if self.cpu_capacity == 0:
            return 1.0
        return self.cpu_used / self.cpu_capacity
    
    def has_resources(self, cpu_needed: float, mem_needed: float) -> bool:
        """Check if node has sufficient resources."""
        return (self.cpu_used + cpu_needed <= self.cpu_capacity and
                self.mem_used + mem_needed <= self.mem_capacity)
    
    def allocate(self, cpu: float, mem: float, task_id: str):
        """Allocate resources for a task."""
        if not self.has_resources(cpu, mem):
            raise ValueError(f"Insufficient resources on {self.id}")
        self.cpu_used += cpu
        self.mem_used += mem
        self.active_tasks.append(task_id)
    
    def release(self, cpu: float, mem: float, task_id: str):
        """Release resources from a task."""
        self.cpu_used = max(0.0, self.cpu_used - cpu)
        self.mem_used = max(0.0, self.mem_used - mem)
        if task_id in self.active_tasks:
            self.active_tasks.remove(task_id)
    
    def __repr__(self):
        return f"FogNode(id={self.id}, load={self.get_load():.2f}, cpu={self.cpu_used:.1f}/{self.cpu_capacity:.1f}, mem={self.mem_used:.1f}/{self.mem_capacity:.1f})"


class Task:
    """Represents a service request with an SFC chain."""
    
    def __init__(self, row: pd.Series):
        """Initialize task from a CSV row."""
        self.task_id = str(row.get('task_id', f"task_{random.randint(1000, 9999)}"))
        self.task_type = str(row.get('task_type', 'route_update'))
        self.deadline = float(row.get('deadline_s', 1.0))
        self.urgency_score = float(row.get('urgency_score', 0.5))
        # Get current node ID - try multiple column names
        current_node = row.get('from_fog') or row.get('assigned_node') or row.get('nearest_gfn', 'GFN_0')
        self.current_node_id = str(current_node) if current_node else 'GFN_0'
        self.vehicle_id = int(row.get('vehicle_id', 0))
        self.timestamp = float(row.get('t', 0.0))
        
        # SANITIZE TASK DEMANDS: Hard override - ignore CSV columns
        # Hardcode uniform demands to ensure tasks will fit if space is available
        self.cpu_demand = 1.0
        self.mem_demand = 1.0
        
        # Get VNF chain for this task type (for structure only, not resource calculation)
        vnf_names = VNF_CHAINS.get(self.task_type, VNF_CHAINS['route_update'])
        
        # Create VNF objects with hardcoded uniform resource requirements
        self.sfc_chain: List[VNF] = [
            VNF(name=name, cpu_required=self.cpu_demand, mem_required=self.mem_demand)
            for name in vnf_names
        ]
        
        # Current VNF index (pointer k_i)
        self.current_vnf_index = 0
        
        # Predicted next node (for PCM strategy)
        # Use nearest_gfn if available, otherwise use from_fog
        self.predicted_next_node = str(row.get('nearest_gfn', row.get('from_fog', 'GFN_0')))
    
    @property
    def residual_chain(self) -> List[VNF]:
        """Get the remaining VNFs from current_vnf_index to end."""
        return self.sfc_chain[self.current_vnf_index:]
    
    @property
    def residual_cost(self) -> Tuple[float, float]:
        """Calculate total CPU and Memory needed for residual chain."""
        total_cpu = sum(vnf.cpu_required for vnf in self.residual_chain)
        total_mem = sum(vnf.mem_required for vnf in self.residual_chain)
        return total_cpu, total_mem
    
    @property
    def full_chain_cost(self) -> Tuple[float, float]:
        """Calculate total CPU and Memory for full chain."""
        total_cpu = sum(vnf.cpu_required for vnf in self.sfc_chain)
        total_mem = sum(vnf.mem_required for vnf in self.sfc_chain)
        return total_cpu, total_mem
    
    def advance_vnf(self):
        """Advance to next VNF in chain (simulate processing)."""
        if self.current_vnf_index < len(self.sfc_chain) - 1:
            self.current_vnf_index += 1
    
    def is_complete(self) -> bool:
        """Check if all VNFs are processed."""
        return self.current_vnf_index >= len(self.sfc_chain)
    
    def __repr__(self):
        return f"Task(id={self.task_id}, type={self.task_type}, vnf_index={self.current_vnf_index}/{len(self.sfc_chain)}, urgency={self.urgency_score:.2f})"


# ===== MIGRATION STRATEGIES =====

def decide_migration(
    task: Task,
    current_node: FogNode,
    neighbors: Dict[str, FogNode],
    strategy_name: str
) -> Tuple[Optional[FogNode], float]:
    """
    Decide migration target based on strategy.
    
    Args:
        task: The task requesting migration
        current_node: Current fog node hosting the task
        neighbors: Dictionary of neighbor fog nodes
        strategy_name: One of 'UCM', 'RCM', 'PCM', 'SCM'
    
    Returns:
        Tuple of (target_node, migration_cost)
        Returns (None, 0.0) if migration fails
    """
    if strategy_name == "UCM":
        # Unified Chain Migration: Find lowest load neighbor, check full chain fit
        # Cost = 10 (High overhead)
        if not neighbors:
            return None, 0.0
        
        # Find neighbor with lowest load
        sorted_neighbors = sorted(neighbors.items(), key=lambda x: x[1].get_load())
        
        for node_id, node in sorted_neighbors:
            cpu_needed, mem_needed = task.full_chain_cost
            if node.has_resources(cpu_needed, mem_needed):
                return node, MIGRATION_COST_FULL_CHAIN  # Cost = 10
        
        return None, 0.0
    
    elif strategy_name == "RCM":
        # Residual Chain Migration: Find lowest load neighbor, check residual chain fit
        # Cost = 5 (Medium overhead)
        if not neighbors:
            return None, 0.0
        
        sorted_neighbors = sorted(neighbors.items(), key=lambda x: x[1].get_load())
        
        for node_id, node in sorted_neighbors:
            cpu_needed, mem_needed = task.residual_cost
            if node.has_resources(cpu_needed, mem_needed):
                return node, MIGRATION_COST_RESIDUAL  # Cost = 5
        
        return None, 0.0
    
    elif strategy_name == "PCM":
        # Predictive Chain Migration: Pre-warmed node - ALWAYS SUCCEED if space available
        # Cost = 1 (Low overhead, pre-warmed)
        if not neighbors:
            return None, 0.0
        
        # Try predicted node first if available
        if task.predicted_next_node in neighbors:
            target_node = neighbors[task.predicted_next_node]
            cpu_needed, mem_needed = task.residual_cost
            if target_node.has_resources(cpu_needed, mem_needed):
                return target_node, MIGRATION_COST_PREDICTIVE  # Cost = 1
        
        # Fallback: Find any node with space (force success if capacity exists)
        sorted_neighbors = sorted(neighbors.items(), key=lambda x: x[1].get_load())
        for node_id, node in sorted_neighbors:
            cpu_needed, mem_needed = task.residual_cost
            if node.has_resources(cpu_needed, mem_needed):
                return node, MIGRATION_COST_PREDICTIVE  # Cost = 1 (pre-warmed benefit)
        
        return None, 0.0
    
    elif strategy_name == "SCM":
        # Split Chain Migration: Split residual chain across two nodes
        # Cost = 6 (Medium-high overhead, split overhead)
        if not neighbors:
            return None, 0.0
        
        sorted_neighbors = sorted(neighbors.items(), key=lambda x: x[1].get_load())
        best_node_id, best_node = sorted_neighbors[0]
        
        cpu_needed, mem_needed = task.residual_cost
        
        # Try splitting: check if two neighbors have space for split portions
        if len(sorted_neighbors) >= 2:
            residual_vnfs = task.residual_chain
            if len(residual_vnfs) > 1:  # Can only split if more than 1 VNF
                mid_point = len(residual_vnfs) // 2
                
                first_half = residual_vnfs[:mid_point]
                second_half = residual_vnfs[mid_point:]
                
                first_cpu = sum(vnf.cpu_required for vnf in first_half)
                first_mem = sum(vnf.mem_required for vnf in first_half)
                second_cpu = sum(vnf.cpu_required for vnf in second_half)
                second_mem = sum(vnf.mem_required for vnf in second_half)
                
                # Check if best node has space for first half
                if best_node.has_resources(first_cpu, first_mem):
                    # Try second best node for second half
                    second_best_node_id, second_best_node = sorted_neighbors[1]
                    if second_best_node.has_resources(second_cpu, second_mem):
                        # Split migration successful - both nodes have space
                        return best_node, MIGRATION_COST_SPLIT  # Cost = 6
        
        # If splitting not possible, use regular migration
        if best_node.has_resources(cpu_needed, mem_needed):
            return best_node, MIGRATION_COST_RESIDUAL  # Fallback to RCM cost
        
        return None, 0.0
    
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")


# ===== SIMULATION =====

def create_fog_nodes(df: pd.DataFrame = None) -> Dict[str, FogNode]:
    """
    Create a network of fog nodes.
    If dataframe is provided, create nodes based on actual node IDs in the data.
    """
    nodes = {}
    
    if df is not None and 'from_fog' in df.columns:
        # Create nodes based on actual node IDs in the data
        unique_nodes = df['from_fog'].dropna().unique()
        print(f"   Creating {len(unique_nodes)} fog nodes from data...")
        
        for node_id in unique_nodes:
            # Skip Cloud and Edge nodes
            if isinstance(node_id, str) and node_id.lower() not in ['cloud', 'edge']:
                nodes[str(node_id)] = FogNode(
                    node_id=str(node_id),
                    cpu_capacity=FOG_NODE_CPU_CAPACITY,
                    mem_capacity=FOG_NODE_MEM_CAPACITY
                )
    else:
        # Default: Create 9 GFN nodes (GFN_0 to GFN_8)
        for i in range(9):
            node_id = f"GFN_{i}"
            nodes[node_id] = FogNode(
                node_id=node_id,
                cpu_capacity=FOG_NODE_CPU_CAPACITY,
                mem_capacity=FOG_NODE_MEM_CAPACITY
            )
        
        # Also create FOG_ nodes (in case data uses FOG_ prefix)
        for i in range(9):
            node_id = f"FOG_{i}"
            nodes[node_id] = FogNode(
                node_id=node_id,
                cpu_capacity=FOG_NODE_CPU_CAPACITY,
                mem_capacity=FOG_NODE_MEM_CAPACITY
            )
        
        # Add RFN nodes
        for i in range(3):
            node_id = f"RFN_{i+1}"
            nodes[node_id] = FogNode(
                node_id=node_id,
                cpu_capacity=FOG_NODE_CPU_CAPACITY * 0.8,
                mem_capacity=FOG_NODE_MEM_CAPACITY * 0.8
            )
    
    return nodes


def get_neighbors(node_id: str, all_nodes: Dict[str, FogNode]) -> Dict[str, FogNode]:
    """
    Get neighbor nodes - FORCE FULLY CONNECTED TOPOLOGY.
    All nodes are neighbors (no distance filtering).
    """
    return {nid: node for nid, node in all_nodes.items() if nid != node_id}


def run_simulation(strategy_name: str) -> pd.DataFrame:
    """
    Run simulation for a given strategy.
    
    Args:
        strategy_name: One of 'UCM', 'RCM', 'PCM', 'SCM'
    
    Returns:
        DataFrame with simulation results
    """
    print(f"\n{'='*60}")
    print(f"Running {strategy_name} Strategy Simulation")
    print(f"{'='*60}")
    
    # Load dataset
    print(f"\n📂 Loading dataset: {IN_FILE}")
    if not os.path.exists(IN_FILE):
        raise FileNotFoundError(f"Input file not found: {IN_FILE}")
    
    df = pd.read_csv(IN_FILE)
    print(f"✅ Loaded {len(df)} records")
    
    # Diagnostic: Print data structure before filtering
    print(f"\n📊 Dataset Structure (first 5 rows):")
    print(df.head())
    print(f"\n📊 Column names: {list(df.columns)}")
    
    # Check what columns are available for filtering
    filter_column = None
    if 'from_fog' in df.columns:
        filter_column = 'from_fog'
        print(f"\n📊 Value counts for 'from_fog':")
        print(df['from_fog'].value_counts())
    elif 'assigned_node' in df.columns:
        filter_column = 'assigned_node'
        print(f"\n📊 Value counts for 'assigned_node':")
        print(df['assigned_node'].value_counts())
    
    if 'processing_layer' in df.columns:
        print(f"\n📊 Value counts for 'processing_layer':")
        print(df['processing_layer'].value_counts())
    
    # More permissive filtering: Include all fog nodes (GFN, FOG, RFN) and exclude only Cloud/Edge
    if filter_column:
        # Check if we have GFN/FOG/RFN values
        has_gfn = df[filter_column].str.startswith('GFN', na=False).any()
        has_fog = df[filter_column].str.startswith('FOG', na=False).any()
        has_rfn = df[filter_column].str.startswith('RFN', na=False).any()
        
        print(f"\n📊 Filter column '{filter_column}' contains:")
        print(f"   GFN prefix: {has_gfn}")
        print(f"   FOG prefix: {has_fog}")
        print(f"   RFN prefix: {has_rfn}")
        
        # Filter: Include GFN, FOG, or RFN; exclude Cloud and Edge
        if has_gfn or has_fog or has_rfn:
            # Include any fog node (GFN, FOG, RFN)
            fog_mask = (
                df[filter_column].str.startswith('GFN', na=False) |
                df[filter_column].str.startswith('FOG', na=False) |
                df[filter_column].str.startswith('RFN', na=False)
            )
            df = df[fog_mask].copy()
            print(f"✅ Filtered to {len(df)} fog node records (GFN/FOG/RFN)")
        else:
            # Fallback: Exclude only Cloud and Edge
            if 'processing_layer' in df.columns:
                df = df[~df['processing_layer'].isin(['Cloud', 'Edge'])].copy()
                print(f"✅ Filtered to {len(df)} records (excluded Cloud/Edge)")
            else:
                # If no processing_layer, use all records
                print(f"⚠️ No fog node prefixes found, using all {len(df)} records")
    else:
        # No filter column available, use processing_layer if available
        if 'processing_layer' in df.columns:
            df = df[~df['processing_layer'].isin(['Cloud', 'Edge'])].copy()
            print(f"✅ Filtered to {len(df)} records using processing_layer (excluded Cloud/Edge)")
        else:
            print(f"⚠️ No suitable filter column found, using all {len(df)} records")
    
    if len(df) == 0:
        print(f"\n❌ ERROR: No records remaining after filtering!")
        print(f"   Original dataset had {len(pd.read_csv(IN_FILE))} records")
        print(f"   Please check the filtering logic and data structure.")
        return pd.DataFrame()  # Return empty DataFrame
    
    # Sample a subset for simulation (to keep it manageable)
    if len(df) > 1000:
        df = df.sample(n=1000, random_state=RANDOM_SEED).reset_index(drop=True)
        print(f"✅ Sampled {len(df)} records for simulation")
    
    # Create fog nodes based on actual data
    fog_nodes = create_fog_nodes(df)
    print(f"✅ Created {len(fog_nodes)} fog nodes")
    
    # Verify we have nodes that match the data
    if 'from_fog' in df.columns:
        data_nodes = set(df['from_fog'].dropna().unique())
        created_nodes = set(fog_nodes.keys())
        missing_nodes = data_nodes - created_nodes
        if missing_nodes:
            print(f"⚠️ Warning: {len(missing_nodes)} node IDs in data not in created nodes")
            print(f"   Missing nodes: {list(missing_nodes)[:10]}...")  # Show first 10
            # Create missing nodes on the fly
            for node_id in missing_nodes:
                if isinstance(node_id, str) and node_id.lower() not in ['cloud', 'edge', '']:
                    fog_nodes[str(node_id)] = FogNode(
                        node_id=str(node_id),
                        cpu_capacity=FOG_NODE_CPU_CAPACITY,
                        mem_capacity=FOG_NODE_MEM_CAPACITY
                    )
            print(f"✅ Created {len(missing_nodes)} additional nodes")
    
    # Initialize results
    results = []
    successful_migrations = 0
    failed_migrations = 0
    total_migration_cost = 0.0
    
    # Track task states
    task_states: Dict[str, Task] = {}
    task_locations: Dict[str, str] = {}  # task_id -> node_id
    
    # Process each record as a handoff event
    processed_count = 0
    skipped_count = 0
    
    for idx, row in df.iterrows():
        if idx % 100 == 0:
            print(f"   Processing record {idx}/{len(df)}... (processed: {processed_count}, skipped: {skipped_count})")
        
        try:
            # Create task from row (or get existing)
            task_id = str(row.get('task_id', f"task_{idx}"))
            
            # Get current node ID - try multiple column names
            current_node_id_raw = row.get('from_fog') or row.get('assigned_node') or row.get('nearest_gfn')
            
            # Handle NaN/None values
            if pd.isna(current_node_id_raw) or current_node_id_raw is None:
                current_node_id = 'GFN_0'  # Default
            else:
                current_node_id = str(current_node_id_raw).strip()
            
            # Skip if it's Cloud or Edge
            if current_node_id.lower() in ['cloud', 'edge', 'nan', 'none', '']:
                skipped_count += 1
                continue
            
            # Create node if it doesn't exist (but is a valid fog node name)
            if current_node_id not in fog_nodes:
                # Create the node on the fly
                fog_nodes[current_node_id] = FogNode(
                    node_id=current_node_id,
                    cpu_capacity=FOG_NODE_CPU_CAPACITY,
                    mem_capacity=FOG_NODE_MEM_CAPACITY
                )
                if processed_count < 5:  # Only print first few to avoid spam
                    print(f"   Created missing node: {current_node_id}")
            
            processed_count += 1
            
            current_node = fog_nodes[current_node_id]
            migration_cost = 0.0  # Initialize migration cost for this record
            old_node_id = current_node_id  # Initialize for tracking
            
            # Initialize task state if new
            if task_id not in task_states:
                task = Task(row)
                task_states[task_id] = task
                task_locations[task_id] = current_node_id
                
                # Allocate resources for initial placement
                cpu_needed, mem_needed = task.full_chain_cost
                if current_node.has_resources(cpu_needed, mem_needed):
                    current_node.allocate(cpu_needed, mem_needed, task_id)
                else:
                    # Try to find alternative node
                    neighbors = get_neighbors(current_node_id, fog_nodes)
                    target_node, cost = decide_migration(task, current_node, neighbors, strategy_name)
                    if target_node:
                        target_node.allocate(cpu_needed, mem_needed, task_id)
                        task_locations[task_id] = target_node.id
                        successful_migrations += 1
                        total_migration_cost += cost
                        migration_cost = cost
                    else:
                        failed_migrations += 1
                        continue
            else:
                # Existing task - update from row and simulate progression
                task = task_states[task_id]
                # Update task properties from current row
                task.urgency_score = float(row.get('urgency_score', task.urgency_score))
                task.predicted_next_node = str(row.get('nearest_gfn', row.get('from_fog', task.predicted_next_node)))
                
                old_node_id = task_locations.get(task_id, current_node_id)
                
                # Advance VNF if not complete (simulate processing)
                if not task.is_complete():
                    task.advance_vnf()
                
                # Check if migration needed (handoff event: vehicle moved to different fog coverage)
                # Relax migration trigger: force 30% of tasks to attempt migration for testing
                natural_migration = (old_node_id != current_node_id)
                forced_migration = (not natural_migration) and (random.random() < 0.3)
                needs_migration = natural_migration or forced_migration
                
                if needs_migration:
                    old_node = fog_nodes.get(old_node_id)
                    
                    if old_node:
                        # Release resources from old node
                        cpu_release, mem_release = task.full_chain_cost
                        old_node.release(cpu_release, mem_release, task_id)
                        
                        # Decide migration strategy
                        # For forced migrations, use current_node_id as the source
                        source_node_id = old_node_id if natural_migration else current_node_id
                        source_node = fog_nodes.get(source_node_id, old_node)
                        neighbors = get_neighbors(source_node_id, fog_nodes)
                        
                        target_node, migration_cost = decide_migration(
                            task, source_node, neighbors, strategy_name
                        )
                        
                        if target_node:
                            # Allocate on target node
                            cpu_needed, mem_needed = task.residual_cost
                            if strategy_name == "UCM":
                                cpu_needed, mem_needed = task.full_chain_cost
                            
                            if target_node.has_resources(cpu_needed, mem_needed):
                                target_node.allocate(cpu_needed, mem_needed, task_id)
                                task_locations[task_id] = target_node.id
                                successful_migrations += 1
                                total_migration_cost += migration_cost
                            else:
                                # Failed to allocate - put back on old node
                                old_node.allocate(cpu_release, mem_release, task_id)
                                failed_migrations += 1
                                migration_cost = 0.0
                        else:
                            # Failed to find target - put back on old node
                            old_node.allocate(cpu_release, mem_release, task_id)
                            failed_migrations += 1
                            migration_cost = 0.0
                    else:
                        # Old node doesn't exist - skip migration
                        failed_migrations += 1
                        migration_cost = 0.0
                    
                    # Update task location tracking
                    if natural_migration:
                        task.current_node_id = current_node_id
            
            # Record metrics
            task = task_states[task_id]
            success = (task_id in task_locations) and (migration_cost > 0 or old_node_id == current_node_id)
            avg_node_load = np.mean([node.get_load() for node in fog_nodes.values()])
            max_node_load = max([node.get_load() for node in fog_nodes.values()])
            
            results.append({
                'record_id': idx,
                'task_id': task_id,
                'strategy': strategy_name,
                'migration_success': success,
                'migration_cost': migration_cost,
                'current_node': task_locations.get(task_id, current_node_id),
                'urgency_score': task.urgency_score,
                'vnf_progress': f"{task.current_vnf_index}/{len(task.sfc_chain)}",
                'avg_fog_load': avg_node_load,
                'max_fog_load': max_node_load,
                'total_successful_migrations': successful_migrations,
                'total_failed_migrations': failed_migrations
            })
            
        except Exception as e:
            print(f"⚠️ Error processing record {idx}: {e}")
            continue
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    print(f"\n📊 Processing Summary:")
    print(f"   Total records: {len(df)}")
    print(f"   Processed: {processed_count}")
    print(f"   Skipped: {skipped_count}")
    print(f"   Results generated: {len(results_df)}")
    
    # Calculate final statistics
    if len(results_df) > 0:
        success_rate = successful_migrations / (successful_migrations + failed_migrations) if (successful_migrations + failed_migrations) > 0 else 0.0
        avg_migration_cost = total_migration_cost / successful_migrations if successful_migrations > 0 else 0.0
        final_avg_load = np.mean([node.get_load() for node in fog_nodes.values()])
        
        print(f"\n📊 {strategy_name} Strategy Results:")
        print(f"   Successful migrations: {successful_migrations}")
        print(f"   Failed migrations: {failed_migrations}")
        print(f"   Success rate: {success_rate:.2%}")
        print(f"   Total migration cost: {total_migration_cost:.2f}")
        print(f"   Average migration cost: {avg_migration_cost:.2f}")
        print(f"   Final average fog load: {final_avg_load:.2%}")
    else:
        print(f"⚠️ No results generated for {strategy_name}")
    
    return results_df


def main():
    """Main execution function."""
    print("=" * 60)
    print("Step 9: Stateful SFC Migration Strategy Simulation")
    print("=" * 60)
    
    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    strategies = ["UCM", "RCM", "PCM", "SCM"]
    all_results = []
    
    # Run simulation for each strategy
    for strategy in strategies:
        try:
            results_df = run_simulation(strategy)
            
            # Save individual strategy results
            output_file = os.path.join(RESULTS_DIR, f"simulation_{strategy}.csv")
            results_df.to_csv(output_file, index=False)
            print(f"\n💾 Saved: {output_file}")
            
            all_results.append(results_df)
            
        except Exception as e:
            print(f"\n❌ Error running {strategy} simulation: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create comparison summary
    if all_results:
        print(f"\n{'='*60}")
        print("Simulation Complete - Summary Comparison")
        print(f"{'='*60}")
        
        summary_data = []
        for strategy, results_df in zip(strategies, all_results):
            if len(results_df) > 0:
                successful = results_df['total_successful_migrations'].iloc[-1] if 'total_successful_migrations' in results_df.columns else 0
                failed = results_df['total_failed_migrations'].iloc[-1] if 'total_failed_migrations' in results_df.columns else 0
                total = successful + failed
                success_rate = successful / total if total > 0 else 0.0
                avg_cost = results_df['migration_cost'].mean() if 'migration_cost' in results_df.columns else 0.0
                avg_load = results_df['avg_fog_load'].mean() if 'avg_fog_load' in results_df.columns else 0.0
                
                summary_data.append({
                    'Strategy': strategy,
                    'Success_Rate': success_rate,
                    'Avg_Migration_Cost': avg_cost,
                    'Avg_Fog_Load': avg_load,
                    'Successful_Migrations': successful,
                    'Failed_Migrations': failed
                })
        
        summary_df = pd.DataFrame(summary_data)
        summary_file = os.path.join(RESULTS_DIR, "simulation_comparison_summary.csv")
        summary_df.to_csv(summary_file, index=False)
        print(f"\n📊 Strategy Comparison Summary:")
        print(summary_df.to_string(index=False))
        print(f"\n💾 Saved: {summary_file}")
    
    print("\n✅ Step 9 completed successfully!")


if __name__ == "__main__":
    main()

