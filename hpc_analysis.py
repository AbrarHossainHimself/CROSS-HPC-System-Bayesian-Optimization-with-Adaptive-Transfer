# hpc_analysis.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def generate_poster_visualizations():
    # Load results
    try:
        baseline_results = pd.read_csv('baseline_optimization_results.csv')
        transfer_results = pd.read_csv('transfer_learning_results.csv')
        summary = pd.read_csv('transfer_learning_summary.csv')
    except:
        print("Result files not found. Please run the experiments first.")
        return
    
    # Set font style
    plt.rcParams['font.family'] = 'Gill Sans'
    plt.rcParams['xtick.labelsize'] = 20
    plt.rcParams['ytick.labelsize'] = 20
    
    # Define custom colors
    color_standard_bo = "#20D5F0"  # Cyan color for Standard BO
    color_transfer_learning = "#F03B20"  # Red color for Transfer Learning
    
    # Define iteration count based on the dataframe length
    iterations = range(len(transfer_results))
    
    # 1. Create plot for System B
    plt.figure(figsize=(10, 6))
    
    plt.plot(iterations, baseline_results['System B'], label="Standard BO (50 evals)", color=color_standard_bo, linewidth=3)
    plt.plot(iterations, transfer_results['Transfer A→B'], label="TL : 5+40 (Target), 30(Source)", color=color_transfer_learning, linewidth=3)
    
    # Dashed lines for best execution time
    plt.axhline(y=baseline_results['System B'].min(), linestyle="dashed", color=color_standard_bo, linewidth=2, label="Standard BO best")
    plt.axhline(y=transfer_results['Transfer A→B'].min(), linestyle="dashed", color=color_transfer_learning, linewidth=2, label="TL best")
    
    # Formatting
    plt.xlabel("Iterations", fontsize=26)
    plt.ylabel("Best Execution Time (seconds)", fontsize=26)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle="--", alpha=0.7)
    
    plt.savefig("Transfer_Learning_vs_Standard_Optimization_System_B.pdf", bbox_inches='tight')
    plt.savefig("Transfer_Learning_vs_Standard_Optimization_System_B.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 2. Create plot for System C
    plt.figure(figsize=(10, 6))
    
    plt.plot(iterations, baseline_results['System C'], label="Standard BO (50 evals)", color=color_standard_bo, linewidth=3)
    plt.plot(iterations, transfer_results['Transfer A→C'], label="TL : 5+40 (Target), 30(Source)", color=color_transfer_learning, linewidth=3)
    
    # Dashed lines for best execution time
    plt.axhline(y=baseline_results['System C'].min(), linestyle="dashed", color=color_standard_bo, linewidth=2, label="Standard BO best")
    plt.axhline(y=transfer_results['Transfer A→C'].min(), linestyle="dashed", color=color_transfer_learning, linewidth=2, label="TL best")
    
    # Formatting
    plt.xlabel("Iterations", fontsize=26)
    plt.ylabel("Best Execution Time (seconds)", fontsize=26)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle="--", alpha=0.7)
    
    plt.savefig("Transfer_Learning_vs_Standard_Optimization_System_C.pdf", bbox_inches='tight')
    plt.savefig("Transfer_Learning_vs_Standard_Optimization_System_C.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 3. Create a bar chart comparing final performance with the same styling
    plt.figure(figsize=(10, 6))
    
    # Prepare data for bar chart
    systems = ['System B', 'System C']
    standard_results = [min(baseline_results['System B']), min(baseline_results['System C'])]
    transfer_results_vals = [min(transfer_results['Transfer A→B']), min(transfer_results['Transfer A→C'])]
    
    # Set width of bars
    barWidth = 0.35
    r1 = np.arange(len(systems))
    r2 = [x + barWidth for x in r1]
    
    # Create bars
    plt.bar(r1, standard_results, width=barWidth, edgecolor='grey', label='Standard BO', color=color_standard_bo)
    plt.bar(r2, transfer_results_vals, width=barWidth, edgecolor='grey', label='Transfer Learning', color=color_transfer_learning)
    
    # Add values on top of bars
    for i, v in enumerate(standard_results):
        plt.text(r1[i], v + 0.1, f"{v:.2f}s", ha='center', fontsize=16)
    
    for i, v in enumerate(transfer_results_vals):
        plt.text(r2[i], v + 0.1, f"{v:.2f}s", ha='center', fontsize=16)
    
    # Add labels and legend
    plt.xlabel('System', fontsize=26)
    plt.ylabel('Best Execution Time (seconds)', fontsize=26)
    plt.xticks([r + barWidth/2 for r in range(len(systems))], systems, fontsize=20)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    
    plt.savefig("Final_Performance_Comparison.pdf", bbox_inches='tight')
    plt.savefig("Final_Performance_Comparison.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 4. Create a data efficiency plot for System C
    plt.figure(figsize=(10, 6))
    
    # Extract data points at specific iterations
    specific_iterations = [5, 10, 15, 20, 25, 30, 35, 40]
    std_c_vals = [baseline_results['System C'][i] for i in specific_iterations]
    tl_c_vals = [transfer_results['Transfer A→C'][i] for i in specific_iterations]
    
    # Calculate improvement percentage for System C
    improvement_c = [(std_c_vals[i] - tl_c_vals[i]) / std_c_vals[i] * 100 for i in range(len(specific_iterations))]
    
    # Plot improvement percentage
    plt.plot(specific_iterations, improvement_c, color=color_transfer_learning, marker='o', markersize=10, linewidth=3)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=2)
    plt.fill_between(specific_iterations, 0, improvement_c, alpha=0.2, color=color_transfer_learning)
    
    plt.xlabel('Iteration', fontsize=26)
    plt.ylabel('Improvement (%) with Transfer Learning', fontsize=26)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    
    plt.savefig("Transfer_Efficiency_System_C.pdf", bbox_inches='tight')
    plt.savefig("Transfer_Efficiency_System_C.png", bbox_inches='tight', dpi=300)
    plt.close()
    
    # 5. Combined visualization showing parameter importance similarity
    # Load the system data files
    try:
        system_a = pd.read_csv('hpc_system_a.csv')
        system_b = pd.read_csv('hpc_system_b.csv')
        system_c = pd.read_csv('hpc_system_c.csv')
        
        # Calculate parameter importance through correlation with execution time
        categorical_params = ['storage_format', 'comm_protocol', 'precision', 'scheduling', 'cache_blocking']
        
        # Create dummy variables for categorical params
        system_a_encoded = pd.get_dummies(system_a, columns=categorical_params)
        system_b_encoded = pd.get_dummies(system_b, columns=categorical_params)  
        system_c_encoded = pd.get_dummies(system_c, columns=categorical_params)
        
        # Calculate correlation with execution time (absolute value)
        corr_a = system_a_encoded.corr()['execution_time'].abs().sort_values(ascending=False)[1:11]
        corr_b = system_b_encoded.corr()['execution_time'].abs().sort_values(ascending=False)[1:11]
        corr_c = system_c_encoded.corr()['execution_time'].abs().sort_values(ascending=False)[1:11]
        
        # Create a heatmap of parameter importance
        plt.figure(figsize=(12, 8))
        
        # Combine correlations into a DataFrame
        corr_data = pd.DataFrame({
            'System A': corr_a,
            'System B': corr_b,
            'System C': corr_c
        }).fillna(0)
        
        # Plot heatmap
        sns.heatmap(corr_data, annot=True, cmap='YlGnBu', fmt='.2f', 
                    annot_kws={"size": 16}, cbar_kws={'label': 'Correlation Magnitude'})
        plt.title('Parameter Importance Across Systems', fontsize=26)
        plt.yticks(fontsize=18)
        plt.xticks(fontsize=20)
        plt.tight_layout()
        
        plt.savefig("Parameter_Importance.pdf", bbox_inches='tight')
        plt.savefig("Parameter_Importance.png", bbox_inches='tight', dpi=300)
        plt.close()
    except:
        print("System data files not found or error in creating parameter importance plot")
    
    print("Visualizations for research poster generated successfully!")

if __name__ == "__main__":
    generate_poster_visualizations()