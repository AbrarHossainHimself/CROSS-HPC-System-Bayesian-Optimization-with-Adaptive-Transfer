# hpc_transfer_systems.py
import numpy as np
import pandas as pd
from itertools import product
from pyDOE import lhs
import matplotlib.pyplot as plt

# For reproducibility
np.random.seed(42)

# Define the Parameter Space (unchanged)
param_grid = {
    'num_threads': np.arange(1, 17),  # 1 to 16
    'block_size': np.array([64, 128, 256, 512, 1024]),
    'storage_format': np.array(['row-major', 'column-major']),
    'comm_protocol': np.array(['MPI', 'OpenMP', 'Hybrid']),
    'precision': np.array(['single', 'double']),
    'scheduling': np.array(['static', 'dynamic', 'guided']),
    'cache_blocking': np.array(['enabled', 'disabled'])
}

# Define source system (System A) - Your original mock function
def system_a_execution_time(config):
    base_time = 100
    time = base_time
    time *= (1 / np.log2(config['num_threads'] + 1))
    if config['block_size'] == 1024:
        time *= 0.8
    elif config['block_size'] == 512:
        time *= 0.9
    else:
        time *= 1.0
    if config['storage_format'] == 'column-major':
        time *= 0.95
    if config['comm_protocol'] == 'Hybrid':
        time *= 0.85
    elif config['comm_protocol'] == 'OpenMP':
        time *= 0.9
    else:
        time *= 1.0
    if config['precision'] == 'single':
        time *= 0.9
    if config['scheduling'] == 'dynamic':
        time *= 0.95
    elif config['scheduling'] == 'guided':
        time *= 0.97
    if config['cache_blocking'] == 'enabled':
        time *= 0.9
    time += np.random.normal(0, 2)  # Add some noise
    return time

# Define target system (System B) - Similar architecture but different scaling
def system_b_execution_time(config):
    base_time = 80  # Faster base system
    time = base_time
    # Different thread scaling behavior (diminishing returns occur earlier)
    time *= (1 / np.log2(config['num_threads'] * 0.8 + 1))
    # Different block size preferences
    if config['block_size'] == 1024:
        time *= 0.75
    elif config['block_size'] == 512:
        time *= 0.85
    elif config['block_size'] == 256:
        time *= 0.9  # Better mid-range performance
    else:
        time *= 1.0
    # Storage format matters more
    if config['storage_format'] == 'column-major':
        time *= 0.85
    # Different communication protocol behavior
    if config['comm_protocol'] == 'Hybrid':
        time *= 0.8
    elif config['comm_protocol'] == 'OpenMP':
        time *= 0.95  # Worse OpenMP performance compared to System A
    else:
        time *= 1.0
    # Precision matters less
    if config['precision'] == 'single':
        time *= 0.95
    # Different scheduling preferences
    if config['scheduling'] == 'dynamic':
        time *= 0.9
    elif config['scheduling'] == 'guided':
        time *= 0.85  # Better guided performance
    # Cache blocking has bigger impact
    if config['cache_blocking'] == 'enabled':
        time *= 0.8
    time += np.random.normal(0, 1.5)  # Different noise profile
    return time

# Define target system (System C) - More dramatically different architecture
def system_c_execution_time(config):
    base_time = 120  # Slower base system
    time = base_time
    # Very different thread scaling - benefits more from higher thread counts
    time *= (1 / np.power(config['num_threads'], 0.5))
    # Very different block size preferences - smaller is better
    if config['block_size'] == 64:
        time *= 0.7
    elif config['block_size'] == 128:
        time *= 0.8
    elif config['block_size'] == 256:
        time *= 0.9
    else:
        time *= 1.1  # Penalty for large blocks
    # Storage format has opposite effect
    if config['storage_format'] == 'row-major':
        time *= 0.9
    # Different communication protocol behavior
    if config['comm_protocol'] == 'MPI':
        time *= 0.8  # MPI works best on this system
    elif config['comm_protocol'] == 'OpenMP':
        time *= 1.1  # OpenMP performs poorly
    else:
        time *= 0.95
    # Precision has bigger impact
    if config['precision'] == 'single':
        time *= 0.75
    # Different scheduling preferences
    if config['scheduling'] == 'static':
        time *= 0.85  # Static works best here
    # Cache blocking has opposite effect
    if config['cache_blocking'] == 'disabled':
        time *= 0.95  # Less benefit from cache blocking
    time += np.random.normal(0, 3)  # More variability in performance
    return time

# Generate all possible configurations
def generate_all_configs(param_grid):
    keys, values = zip(*param_grid.items())
    return [dict(zip(keys, v)) for v in product(*values)]

# Function for initial sampling
def initial_sampling(param_grid, n_samples):
    n_params = len(param_grid)
    lhs_samples = lhs(n_params, samples=n_samples)
    configs = []
    for sample in lhs_samples:
        config = {}
        for i, (param, values) in enumerate(param_grid.items()):
            if isinstance(values[0], (int, float, np.integer)):
                idx = int(sample[i] * len(values))
                idx = min(idx, len(values) - 1)
                config[param] = values[idx]
            else:
                idx = int(sample[i] * len(values))
                idx = min(idx, len(values) - 1)
                config[param] = values[idx]
        configs.append(config)
    return configs

# Main function to generate baseline datasets
def generate_system_datasets(sample_size=100):
    # Generate sample configurations
    sample_configs = initial_sampling(param_grid, sample_size)
    print(f"Generated {len(sample_configs)} sample configurations")
    
    # Create datasets for each system
    system_a_data = []
    system_b_data = []
    system_c_data = []
    
    for config in sample_configs:
        # System A
        exec_time_a = system_a_execution_time(config)
        system_a_data.append({**config, 'execution_time': exec_time_a})
        
        # System B
        exec_time_b = system_b_execution_time(config)
        system_b_data.append({**config, 'execution_time': exec_time_b})
        
        # System C
        exec_time_c = system_c_execution_time(config)
        system_c_data.append({**config, 'execution_time': exec_time_c})
    
    # Create DataFrames
    df_system_a = pd.DataFrame(system_a_data)
    df_system_b = pd.DataFrame(system_b_data)
    df_system_c = pd.DataFrame(system_c_data)
    
    # Save datasets
    df_system_a.to_csv('hpc_system_a.csv', index=False)
    df_system_b.to_csv('hpc_system_b.csv', index=False)
    df_system_c.to_csv('hpc_system_c.csv', index=False)
    
    # Find optimal configurations for each system
    best_a = df_system_a.loc[df_system_a['execution_time'].idxmin()]
    best_b = df_system_b.loc[df_system_b['execution_time'].idxmin()]
    best_c = df_system_c.loc[df_system_c['execution_time'].idxmin()]
    
    print("\nSystem A optimal configuration:")
    print(best_a)
    print(f"Optimal execution time: {best_a['execution_time']:.2f} seconds")
    
    print("\nSystem B optimal configuration:")
    print(best_b)
    print(f"Optimal execution time: {best_b['execution_time']:.2f} seconds")
    
    print("\nSystem C optimal configuration:")
    print(best_c)
    print(f"Optimal execution time: {best_c['execution_time']:.2f} seconds")
    
    # Analyze similarities and differences between optimal configurations
    print("\nParameter differences between systems:")
    for param in param_grid.keys():
        print(f"{param}: A={best_a[param]}, B={best_b[param]}, C={best_c[param]}")
    
    return df_system_a, df_system_b, df_system_c

# Run the data generation
# At the end of the generate_system_datasets function
if __name__ == "__main__":
    df_system_a, df_system_b, df_system_c = generate_system_datasets(sample_size=200)
    
    # Set font style
    plt.rcParams['font.family'] = 'Gill Sans'
    plt.rcParams['xtick.labelsize'] = 20
    plt.rcParams['ytick.labelsize'] = 20
    
    # Define custom colors
    color_system_a = "#1E88E5"  # Blue for System A
    color_system_b = "#FFC107"  # Amber for System B
    color_system_c = "#D81B60"  # Pink for System C
    
    # Plot distribution of execution times for each system
    plt.figure(figsize=(10, 6))
    plt.hist(df_system_a['execution_time'], bins=30, alpha=0.5, label='System A', color=color_system_a)
    plt.hist(df_system_b['execution_time'], bins=30, alpha=0.5, label='System B', color=color_system_b)
    plt.hist(df_system_c['execution_time'], bins=30, alpha=0.5, label='System C', color=color_system_c)
    plt.xlabel('Execution Time (seconds)', fontsize=26)
    plt.ylabel('Count', fontsize=26)
    plt.legend(fontsize=20)
    plt.savefig('system_distributions.pdf', bbox_inches='tight')
    plt.savefig('system_distributions.png', bbox_inches='tight', dpi=300)
    
    # Sample correlation plot for num_threads parameter
    plt.figure(figsize=(10, 6))
    for system, df, color, marker in zip(['A', 'B', 'C'], 
                                         [df_system_a, df_system_b, df_system_c],
                                         [color_system_a, color_system_b, color_system_c],
                                         ['o', 's', '^']):
        # Group by num_threads and average execution time
        thread_perf = df.groupby('num_threads')['execution_time'].mean().reset_index()
        plt.plot(thread_perf['num_threads'], thread_perf['execution_time'], 
                 marker=marker, color=color, label=f'System {system}', linewidth=3, markersize=10)
    
    plt.xlabel('Number of Threads', fontsize=26)
    plt.ylabel('Average Execution Time (seconds)', fontsize=26)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('thread_scaling.pdf', bbox_inches='tight')
    plt.savefig('thread_scaling.png', bbox_inches='tight', dpi=300)
    
    print("Datasets and baseline visualizations generated successfully!")