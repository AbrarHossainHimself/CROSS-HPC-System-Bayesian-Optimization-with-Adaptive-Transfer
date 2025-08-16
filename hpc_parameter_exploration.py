# hpc_parameter_exploration.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from hpc_transfer_systems import param_grid, system_a_execution_time, system_b_execution_time, system_c_execution_time
from sklearn.preprocessing import LabelEncoder

# First, let's run simplified optimization functions that track parameter exploration history
def optimize_system_with_history(system_func, n_initial=10, n_iterations=40, system_name="Unknown"):
    """
    Run standard Bayesian optimization for a given system, tracking parameter history.
    """
    print(f"\nRunning standard BO with history tracking for {system_name}...")
    
    # Import functions here to avoid circular imports
    from hpc_baseline_optimization import initial_sampling, preprocess_data, expected_improvement
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern
    
    # Generate initial samples
    initial_configs = initial_sampling(param_grid, n_initial)
    
    # Evaluate initial samples
    initial_data = []
    for config in initial_configs:
        exec_time = system_func(config)
        initial_data.append({**config, 'execution_time': exec_time})
    
    df_initial = pd.DataFrame(initial_data)
    
    # Define variable types
    categorical_vars = ['storage_format', 'comm_protocol', 'precision', 'scheduling', 'cache_blocking']
    numerical_vars = ['num_threads', 'block_size']
    all_vars = numerical_vars + categorical_vars
    
    # Preprocess data
    X_initial, y_initial, label_encoders = preprocess_data(df_initial, categorical_vars, numerical_vars)
    
    # Initialize GP model
    kernel = Matern(nu=2.5)
    model = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, random_state=42)
    
    # Keep track of all evaluated configs
    evaluated_configs = df_initial.copy()
    best_times = [df_initial['execution_time'].min()]
    
    # Track parameter history
    param_history = []
    for i, config in enumerate(initial_configs):
        history_entry = {**config, 'iteration': i, 'performance': initial_data[i]['execution_time']}
        param_history.append(history_entry)
    
    # Run optimization loop
    for iteration in range(n_iterations):
        # Fit model
        model.fit(X_initial, y_initial)
        
        # Generate candidates
        n_candidates = 500
        candidate_configs = initial_sampling(param_grid, n_candidates)
        
        # Preprocess candidates
        candidate_df = pd.DataFrame(candidate_configs)
        for var in categorical_vars:
            le = label_encoders[var]
            # Transform with handling of unknown values
            candidate_df[var] = candidate_df[var].map(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        
        X_candidates = candidate_df[all_vars].values
        
        # Calculate Expected Improvement
        ei = expected_improvement(X_initial, y_initial, X_candidates, model)
        
        # Select next point
        best_idx = np.argmax(ei)
        best_config = candidate_configs[best_idx]
        
        # Evaluate new point
        exec_time = system_func(best_config)
        
        # Track parameter history
        history_entry = {**best_config, 'iteration': n_initial + iteration, 'performance': exec_time}
        param_history.append(history_entry)
        
        # Update data
        new_data = {**best_config, 'execution_time': exec_time}
        evaluated_configs = pd.concat([evaluated_configs, pd.DataFrame([new_data])], ignore_index=True)
        
        # Update model inputs
        new_row = pd.DataFrame([new_data])
        for var in categorical_vars:
            le = label_encoders[var]
            new_row[var] = le.transform(new_row[var])
        
        X_new = new_row[all_vars].values
        X_initial = np.vstack([X_initial, X_new])
        y_initial = np.append(y_initial, exec_time)
        
        # Track best time found so far
        best_times.append(min(best_times[-1], exec_time))
        
        if iteration % 5 == 0:
            print(f"  Iteration {iteration}: Best time so far: {best_times[-1]:.2f}s")
    
    # Results
    best_idx = evaluated_configs['execution_time'].idxmin()
    best_config = evaluated_configs.loc[best_idx]
    
    print(f"\nOptimization complete for {system_name}:")
    print(f"Best execution time: {best_config['execution_time']:.2f}s")
    
    return evaluated_configs, best_times, param_history

def optimize_with_transfer_history(source_system_func, target_system_func, 
                          n_source_samples=30, n_target_initial=5, n_iterations=40,
                          source_name="Source", target_name="Target"):
    """
    Run transfer learning-based optimization with history tracking.
    """
    print(f"\nRunning transfer learning with history tracking from {source_name} to {target_name}...")
    
    # Import functions here to avoid circular imports
    from hpc_baseline_optimization import initial_sampling, preprocess_data, expected_improvement
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern
    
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
    
    # Track parameter history
    param_history = []
    for i, config in enumerate(target_configs):
        history_entry = {**config, 'iteration': i, 'performance': target_data[i]['execution_time']}
        param_history.append(history_entry)
    
    # Step 6: Run optimization loop
    for iteration in range(n_iterations):
        # Train a model on target data
        target_kernel = Matern(nu=2.5)
        target_model = GaussianProcessRegressor(kernel=target_kernel, alpha=1e-6, normalize_y=True, random_state=42)
        target_model.fit(X_target, y_target)
        
        # Generate candidates
        n_candidates = 500
        candidate_configs = initial_sampling(param_grid, n_candidates)
        
        # Preprocess candidates for target model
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
        
        # Track parameter history
        history_entry = {**best_config, 'iteration': n_target_initial + iteration, 
                          'performance': exec_time, 'source_weight': source_weight}
        param_history.append(history_entry)
        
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
    
    # Results
    best_idx = evaluated_target_configs['execution_time'].idxmin()
    best_config = evaluated_target_configs.loc[best_idx]
    
    print(f"\nTransfer learning optimization complete from {source_name} to {target_name}:")
    print(f"Best execution time: {best_config['execution_time']:.2f}s")
    
    return evaluated_target_configs, best_times, param_history

def analyze_parameter_exploration():
    # Set font style
    plt.rcParams['font.family'] = 'Gill Sans'
    plt.rcParams['xtick.labelsize'] = 20
    plt.rcParams['ytick.labelsize'] = 20
    
    # Define custom colors
    color_standard_bo = "#20D5F0"  # Cyan color for Standard BO
    color_transfer_learning = "#F03B20"  # Red color for Transfer Learning
    
    # Run standard BO for System C (with history tracking)
    print("Running standard BO with history tracking...")
    _, _, param_history_standard = optimize_system_with_history(
        system_c_execution_time, n_initial=10, n_iterations=40,
        system_name="System C (Standard)"
    )
    
    # Run transfer learning for System C (with history tracking)
    print("Running transfer learning with history tracking...")
    _, _, param_history_transfer = optimize_with_transfer_history(
        system_a_execution_time, system_c_execution_time,
        n_source_samples=30, n_target_initial=5, n_iterations=40,
        source_name="System A", target_name="System C (Transfer)"
    )
    
    # Convert parameter history to DataFrames
    df_standard = pd.DataFrame(param_history_standard)
    df_transfer = pd.DataFrame(param_history_transfer)
    
    # Add method column for later identification
    df_standard['method'] = 'Standard BO'
    df_transfer['method'] = 'Transfer Learning'
    
    # Combine DataFrames
    df_combined = pd.concat([df_standard, df_transfer])
    
    # Save parameter history for future analysis
    df_standard.to_csv('standard_parameter_history.csv', index=False)
    df_transfer.to_csv('transfer_parameter_history.csv', index=False)
    
    # 1. Create exploration pattern plots for key parameters
    numeric_params = ['num_threads', 'block_size']
    
    for param in numeric_params:
        plt.figure(figsize=(10, 6))
        
        # Plot parameter values explored over iterations
        plt.scatter(df_standard['iteration'], df_standard[param], 
                   s=120, color=color_standard_bo, alpha=0.7, label='Standard BO')
        plt.scatter(df_transfer['iteration'], df_transfer[param], 
                   s=120, color=color_transfer_learning, alpha=0.7, label='Transfer Learning')
        
        plt.xlabel('Iteration', fontsize=26)
        plt.ylabel(f'{param.replace("_", " ").title()}', fontsize=26)
        plt.title(f'Parameter Exploration Pattern: {param.replace("_", " ").title()}', fontsize=26)
        plt.legend(fontsize=20)
        plt.grid(True, linestyle='--', alpha=0.5)
        
        plt.savefig(f'exploration_pattern_{param}.pdf', bbox_inches='tight')
        plt.savefig(f'exploration_pattern_{param}.png', bbox_inches='tight', dpi=300)
    
    # 2. Create heatmap to show parameter value frequencies
    for param in numeric_params:
        plt.figure(figsize=(10, 6))
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6), sharey=True)
        
        # Standard BO
        sns.histplot(data=df_standard, x='iteration', y=param, bins=10, 
                    ax=ax1, cmap="Blues", cbar=True)
        ax1.set_title('Standard BO', fontsize=26)
        ax1.set_xlabel('Iteration', fontsize=26)
        ax1.set_ylabel(f'{param.replace("_", " ").title()}', fontsize=26)
        
        # Transfer Learning
        sns.histplot(data=df_transfer, x='iteration', y=param, bins=10, 
                    ax=ax2, cmap="Reds", cbar=True)
        ax2.set_title('Transfer Learning', fontsize=22)
        ax2.set_xlabel('Iteration', fontsize=20)
        ax2.set_ylabel('')  # No need for second y-label
        
        # plt.suptitle(f'Parameter Value Exploration Heatmap: {param.replace("_", " ").title()}', 
                    # fontsize=26, y=1.05)
        plt.tight_layout()
        
        plt.savefig(f'exploration_heatmap_{param}.pdf', bbox_inches='tight')
        plt.savefig(f'exploration_heatmap_{param}.png', bbox_inches='tight', dpi=300)
        plt.close()
    
    # 3. Create plots for categorical parameters
    categorical_params = ['storage_format', 'comm_protocol', 'precision', 'scheduling', 'cache_blocking']
    
    for param in categorical_params:
        plt.figure(figsize=(10, 6))
        
        # First subplot: Standard BO
        plt.subplot(2, 1, 1)
        
        # Get counts of each value at each iteration
        pivot_std = pd.crosstab(df_standard['iteration'], df_standard[param])
        
        # Plot stacked area chart
        pivot_std.plot.area(stacked=True, alpha=0.7, ax=plt.gca(), colormap='Blues')
        
        plt.title('Standard BO', fontsize=26)
        plt.xlabel('')  # No x-label needed here
        plt.ylabel('Count', fontsize=26)
        plt.legend(title=param.replace('_', ' ').title(), title_fontsize=26, fontsize=26)
        plt.grid(True, linestyle='--', alpha=0.3)
        
        # Second subplot: Transfer Learning
        plt.subplot(2, 1, 2)
        
        # Get counts of each value at each iteration
        pivot_tl = pd.crosstab(df_transfer['iteration'], df_transfer[param])
        
        # Plot stacked area chart
        pivot_tl.plot.area(stacked=True, alpha=0.7, ax=plt.gca(), colormap='Reds')
        
        plt.title('Transfer Learning', fontsize=26)
        plt.xlabel('Iteration', fontsize=26)
        plt.ylabel('Count', fontsize=26)
        plt.legend(title=param.replace('_', ' ').title(), title_fontsize=26, fontsize=26)
        plt.grid(True, linestyle='--', alpha=0.3)
        
        # plt.suptitle(f'Categorical Parameter Exploration: {param.replace("_", " ").title()}', 
        #             fontsize=26, y=0.98)
        plt.tight_layout()
        
        plt.savefig(f'categorical_exploration_{param}.pdf', bbox_inches='tight')
        plt.savefig(f'categorical_exploration_{param}.png', bbox_inches='tight', dpi=300)
        plt.close()
    
    # 4. Performance over time with parameter settings
    # For numeric parameters
    for param in numeric_params:
        plt.figure(figsize=(10, 6))
        
        # Scatter plot of parameter value vs performance
        plt.scatter(df_standard[param], df_standard['performance'], 
                   s=120, color=color_standard_bo, alpha=0.5, label='Standard BO')
        plt.scatter(df_transfer[param], df_transfer['performance'], 
                   s=120, color=color_transfer_learning, alpha=0.5, label='Transfer Learning')
        
        # Add best values as larger markers
        best_std_idx = df_standard['performance'].idxmin()
        best_tl_idx = df_transfer['performance'].idxmin()
        
        plt.scatter(df_standard.loc[best_std_idx, param], df_standard.loc[best_std_idx, 'performance'],
                  s=250, color=color_standard_bo, edgecolor='black', linewidth=2, marker='*', label='Standard BO Best')
        
        plt.scatter(df_transfer.loc[best_tl_idx, param], df_transfer.loc[best_tl_idx, 'performance'],
                  s=250, color=color_transfer_learning, edgecolor='black', linewidth=2, marker='*', label='Transfer Learning Best')
        
        plt.xlabel(f'{param.replace("_", " ").title()}', fontsize=26)
        plt.ylabel('Execution Time (seconds)', fontsize=26)
        plt.title(f'Performance vs. {param.replace("_", " ").title()}', fontsize=26)
        plt.legend(fontsize=20)
        plt.grid(True, linestyle='--', alpha=0.5)
        
        plt.savefig(f'performance_vs_{param}.pdf', bbox_inches='tight')
        plt.savefig(f'performance_vs_{param}.png', bbox_inches='tight', dpi=300)
        plt.close()
    
    return df_standard, df_transfer

if __name__ == "__main__":
    df_standard, df_transfer = analyze_parameter_exploration()