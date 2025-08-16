# hpc_baseline_optimization.py
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from scipy.stats import norm
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from sklearn.gaussian_process.kernels import Matern
import time

# Import functions from the first file
from hpc_transfer_systems import param_grid, initial_sampling, system_a_execution_time, system_b_execution_time, system_c_execution_time

# Function to preprocess data
def preprocess_data(df, categorical_vars, numerical_vars):
    # Initialize label encoders for categorical variables
    label_encoders = {}
    df_processed = df.copy()
    for var in categorical_vars:
        le = LabelEncoder()
        df_processed[var] = le.fit_transform(df_processed[var])
        label_encoders[var] = le
    
    X = df_processed[numerical_vars + categorical_vars].values
    y = df_processed['execution_time'].values
    
    return X, y, label_encoders

# Expected Improvement acquisition function
def expected_improvement(X_sample, Y_sample, X_candidates, model):
    mu, sigma = model.predict(X_candidates, return_std=True)
    mu_sample_opt = np.min(Y_sample)

    with np.errstate(divide='warn'):
        imp = mu_sample_opt - mu
        Z = imp / sigma
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        ei[sigma == 0.0] = 0.0

    return ei

# Function to run standard Bayesian optimization
def optimize_system(system_func, n_initial=10, n_iterations=40, system_name="Unknown"):
    """
    Run standard Bayesian optimization for a given system.
    """
    print(f"\nRunning standard optimization for {system_name}...")
    start_time = time.time()
    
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
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # Results
    best_idx = evaluated_configs['execution_time'].idxmin()
    best_config = evaluated_configs.loc[best_idx]
    
    print(f"\nOptimization complete for {system_name}:")
    print(f"Best configuration found:")
    for key, value in best_config.items():
        if key != 'execution_time':
            print(f"  {key}: {value}")
    print(f"Best execution time: {best_config['execution_time']:.2f}s")
    print(f"Total optimization time: {total_time:.2f}s")
    print(f"Total configurations evaluated: {len(evaluated_configs)}")
    
    return evaluated_configs, best_times

# Main function to run baseline optimizations
# Update the visualization part in run_baseline_optimizations function
def run_baseline_optimizations():
    # Run baseline optimization for each system
    results_a, times_a = optimize_system(system_a_execution_time, n_initial=10, n_iterations=40, system_name="System A")
    results_b, times_b = optimize_system(system_b_execution_time, n_initial=10, n_iterations=40, system_name="System B")
    results_c, times_c = optimize_system(system_c_execution_time, n_initial=10, n_iterations=40, system_name="System C")
    
    # Set font style
    plt.rcParams['font.family'] = 'Gill Sans'
    plt.rcParams['xtick.labelsize'] = 20
    plt.rcParams['ytick.labelsize'] = 20
    
    # Define custom colors
    color_system_a = "#1E88E5"  # Blue for System A
    color_system_b = "#FFC107"  # Amber for System B
    color_system_c = "#D81B60"  # Pink for System C
    
    # Plot convergence for each system
    plt.figure(figsize=(10, 6))
    plt.plot(times_a, label='System A', color=color_system_a, linewidth=3)
    plt.plot(times_b, label='System B', color=color_system_b, linewidth=3)
    plt.plot(times_c, label='System C', color=color_system_c, linewidth=3)
    plt.xlabel('Iterations', fontsize=26)
    plt.ylabel('Best Execution Time (seconds)', fontsize=26)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('baseline_convergence.pdf', bbox_inches='tight')
    plt.savefig('baseline_convergence.png', bbox_inches='tight', dpi=300)
    
    # Save results for later comparison
    results_df = pd.DataFrame({
        'System A': times_a, 
        'System B': times_b, 
        'System C': times_c
    })
    results_df.to_csv('baseline_optimization_results.csv', index=False)
    
    return results_a, results_b, results_c, times_a, times_b, times_c
if __name__ == "__main__":
    results_a, results_b, results_c, times_a, times_b, times_c = run_baseline_optimizations()