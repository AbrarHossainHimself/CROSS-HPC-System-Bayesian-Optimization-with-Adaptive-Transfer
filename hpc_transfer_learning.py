# hpc_transfer_learning.py
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from scipy.stats import norm
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from sklearn.gaussian_process.kernels import Matern, RBF, ConstantKernel
import time

# Import from previous files
from hpc_transfer_systems import param_grid, initial_sampling, system_a_execution_time, system_b_execution_time, system_c_execution_time
from hpc_baseline_optimization import preprocess_data, expected_improvement

# Function for transfer learning optimization
def optimize_with_transfer(source_system_func, target_system_func, 
                          n_source_samples=30, n_target_initial=5, n_iterations=40,
                          source_name="Source", target_name="Target"):
    """
    Run transfer learning-based optimization from source to target system.
    """
    print(f"\nRunning transfer learning from {source_name} to {target_name}...")
    start_time = time.time()
    
    # Step 1: Generate substantial data from source system
    print(f"Collecting {n_source_samples} samples from {source_name}...")
    source_configs = initial_sampling(param_grid, n_source_samples)
    
    source_data = []
    for config in source_configs:
        exec_time = source_system_func(config)
        source_data.append({**config, 'execution_time': exec_time})
    
    df_source = pd.DataFrame(source_data)
    
    # Step 2: Generate limited data from target system
    print(f"Collecting {n_target_initial} samples from {target_name}...")
    target_configs = initial_sampling(param_grid, n_target_initial)
    
    target_data = []
    for config in target_configs:
        exec_time = target_system_func(config)
        target_data.append({**config, 'execution_time': exec_time})
    
    df_target_initial = pd.DataFrame(target_data)
    
    # Step 3: Preprocess data
    categorical_vars = ['storage_format', 'comm_protocol', 'precision', 'scheduling', 'cache_blocking']
    numerical_vars = ['num_threads', 'block_size']
    all_vars = numerical_vars + categorical_vars
    
    # Preprocess source data
    X_source, y_source, source_encoders = preprocess_data(df_source, categorical_vars, numerical_vars)
    
    # Preprocess target data
    X_target, y_target, target_encoders = preprocess_data(df_target_initial, categorical_vars, numerical_vars)
    
    # Step 4: Train source model
    source_kernel = Matern(nu=2.5)
    source_model = GaussianProcessRegressor(kernel=source_kernel, alpha=1e-6, normalize_y=True, random_state=42)
    source_model.fit(X_source, y_source)
    
    # Keep track of all evaluated target configs
    evaluated_target_configs = df_target_initial.copy()
    best_times = [df_target_initial['execution_time'].min()]
    
    # Step 6: Run optimization loop
    for iteration in range(n_iterations):
        # Train a model on target data
        target_kernel = Matern(nu=2.5)
        target_model = GaussianProcessRegressor(kernel=target_kernel, alpha=1e-6, normalize_y=True, random_state=42)
        target_model.fit(X_target, y_target)
        
        # Generate candidates
        n_candidates = 500
        candidate_configs = initial_sampling(param_grid, n_candidates)
        
        # Preprocess candidates
        candidate_df = pd.DataFrame(candidate_configs)
        for var in categorical_vars:
            # Use target system encoders
            le = target_encoders[var]
            # Transform with handling of unknown values
            candidate_df[var] = candidate_df[var].map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        
        X_candidates = candidate_df[all_vars].values
        
        # Calculate Expected Improvement from target model
        ei = expected_improvement(X_target, y_target, X_candidates, target_model)
        
        # Get source model predictions for transfer learning
        # First encode with source system encoders
        source_candidate_df = pd.DataFrame(candidate_configs)
        for var in categorical_vars:
            le = source_encoders[var]
            source_candidate_df[var] = source_candidate_df[var].map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        
        X_source_candidates = source_candidate_df[all_vars].values
        source_pred, source_std = source_model.predict(X_source_candidates, return_std=True)
        
        # Determine source weight (higher in early iterations, lower later)
        source_weight = max(0.5 * (1 - iteration / n_iterations), 0.1)
        
        # Scale source predictions to match target range
        source_min, source_max = y_source.min(), y_source.max()
        target_min, target_max = y_target.min(), y_target.max()
        
        # Avoid division by zero
        if source_max - source_min > 0:
            source_pred_scaled = ((source_pred - source_min) / (source_max - source_min)) * (target_max - target_min) + target_min
        else:
            source_pred_scaled = source_pred
        
        # Normalize EI and source predictions for proper weighting
        if ei.max() - ei.min() > 0:
            ei_norm = (ei - ei.min()) / (ei.max() - ei.min())
        else:
            ei_norm = ei
            
        if source_pred_scaled.max() - source_pred_scaled.min() > 0:
            source_norm = 1 - (source_pred_scaled - source_pred_scaled.min()) / (source_pred_scaled.max() - source_pred_scaled.min())
        else:
            source_norm = 1 - source_pred_scaled / source_pred_scaled.max() if source_pred_scaled.max() > 0 else 0.5 * np.ones_like(source_pred_scaled)
        
        # Combined score (higher is better)
        combined_score = (1 - source_weight) * ei_norm + source_weight * source_norm
        
        # Select next point
        best_idx = np.argmax(combined_score)
        best_config = candidate_configs[best_idx]
        
        # Evaluate new point
        exec_time = target_system_func(best_config)
        
        # Update data
        new_data = {**best_config, 'execution_time': exec_time}
        evaluated_target_configs = pd.concat([evaluated_target_configs, pd.DataFrame([new_data])], ignore_index=True)
        
        # Update model inputs
        new_row = pd.DataFrame([new_data])
        for var in categorical_vars:
            le = target_encoders[var]
            new_row[var] = le.transform(new_row[var])
        
        X_new = new_row[all_vars].values
        X_target = np.vstack([X_target, X_new])
        y_target = np.append(y_target, exec_time)
        
        # Track best time found so far
        best_times.append(min(best_times[-1], exec_time))
        
        if iteration % 5 == 0:
            print(f"  Iteration {iteration}: Best time so far: {best_times[-1]:.2f}s (Source weight: {source_weight:.2f})")
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # Results
    best_idx = evaluated_target_configs['execution_time'].idxmin()
    best_config = evaluated_target_configs.loc[best_idx]
    
    print(f"\nTransfer learning optimization complete from {source_name} to {target_name}:")
    print(f"Best configuration found:")
    for key, value in best_config.items():
        if key != 'execution_time':
            print(f"  {key}: {value}")
    print(f"Best execution time: {best_config['execution_time']:.2f}s")
    print(f"Total optimization time: {total_time:.2f}s")
    print(f"Total target system evaluations: {len(evaluated_target_configs)}")
    
    return evaluated_target_configs, best_times, n_source_samples

# Main function to run transfer learning experiments
# Update the visualization part in run_transfer_learning_experiments
def run_transfer_learning_experiments():
    # Load baseline results for comparison
    try:
        baseline_results = pd.read_csv('baseline_optimization_results.csv')
        baseline_times_b = baseline_results['System B'].tolist()
        baseline_times_c = baseline_results['System C'].tolist()
    except:
        print("Baseline results not found. Please run baseline optimization first.")
        return
    
    # Run transfer learning from System A to System B
    results_ab, times_ab, source_samples_ab = optimize_with_transfer(
        system_a_execution_time, system_b_execution_time,
        n_source_samples=30, n_target_initial=5, n_iterations=40,
        source_name="System A", target_name="System B"
    )
    
    # Run transfer learning from System A to System C
    results_ac, times_ac, source_samples_ac = optimize_with_transfer(
        system_a_execution_time, system_c_execution_time,
        n_source_samples=30, n_target_initial=5, n_iterations=40,
        source_name="System A", target_name="System C"
    )
    
    # Set font style
    plt.rcParams['font.family'] = 'Gill Sans'
    plt.rcParams['xtick.labelsize'] = 20
    plt.rcParams['ytick.labelsize'] = 20
    
    # Define custom colors
    color_standard_bo = "#20D5F0"  # Cyan color for Standard BO
    color_transfer_learning = "#F03B20"  # Red color for Transfer Learning
    
    # Plot comparative convergence for System B
    plt.figure(figsize=(10, 6))
    plt.plot(baseline_times_b, label='Standard BO (50 evals)', color=color_standard_bo, linewidth=3)
    plt.plot(times_ab, label='TL : 5+40 (Target), 30(Source)', color=color_transfer_learning, linewidth=3)
    plt.axhline(y=min(baseline_times_b), linestyle="dashed", color=color_standard_bo, linewidth=2, label='Standard BO best')
    plt.axhline(y=min(times_ab), linestyle="dashed", color=color_transfer_learning, linewidth=2, label='TL best')
    plt.xlabel('Iterations', fontsize=26)
    plt.ylabel('Best Execution Time Found (seconds)', fontsize=26)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('transfer_learning_system_b.pdf', bbox_inches='tight')
    plt.savefig('transfer_learning_system_b.png', bbox_inches='tight', dpi=300)
    
    # Plot comparative convergence for System C
    plt.figure(figsize=(10, 6))
    plt.plot(baseline_times_c, label='Standard BO (50 evals)', color=color_standard_bo, linewidth=3)
    plt.plot(times_ac, label='TL : 5+40 (Target), 30(Source)', color=color_transfer_learning, linewidth=3)
    plt.axhline(y=min(baseline_times_c), linestyle="dashed", color=color_standard_bo, linewidth=2, label='Standard BO best')
    plt.axhline(y=min(times_ac), linestyle="dashed", color=color_transfer_learning, linewidth=2, label='TL best')
    plt.xlabel('Iterations', fontsize=26)
    plt.ylabel('Best Execution Time Found (seconds)', fontsize=26)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('transfer_learning_system_c.pdf', bbox_inches='tight')
    plt.savefig('transfer_learning_system_c.png', bbox_inches='tight', dpi=300)
    
    # Save combined results
    combined_results = pd.DataFrame({
        'Standard B': baseline_times_b,
        'Transfer A→B': times_ab,
        'Standard C': baseline_times_c,
        'Transfer A→C': times_ac
    })
    combined_results.to_csv('transfer_learning_results.csv', index=False)
    
    # Summary data for the research poster
    summary = {
        'System': ['B', 'B', 'C', 'C'],
        'Method': ['Standard BO', 'Transfer Learning', 'Standard BO', 'Transfer Learning'],
        'Target Evaluations': [50, 45, 50, 45],
        'Source Evaluations': [0, 30, 0, 30],
        'Best Time': [min(baseline_times_b), min(times_ab), min(baseline_times_c), min(times_ac)],
        'Iterations to Best': [baseline_times_b.index(min(baseline_times_b)), times_ab.index(min(times_ab)), 
                               baseline_times_c.index(min(baseline_times_c)), times_ac.index(min(times_ac))]
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv('transfer_learning_summary.csv', index=False)
    
    print("\nSummary of Results:")
    print(summary_df)
    
    return results_ab, results_ac, times_ab, times_ac

if __name__ == "__main__":
    results_ab, results_ac, times_ab, times_ac = run_transfer_learning_experiments()