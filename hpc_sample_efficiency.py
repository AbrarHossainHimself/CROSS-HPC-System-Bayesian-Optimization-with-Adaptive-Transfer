# hpc_sample_efficiency.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def analyze_sample_efficiency():
    # Load existing results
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
    
    # Create a comparison of convergence rates
    plt.figure(figsize=(10, 6))
    
    # Extract System C data (where transfer learning outperformed standard BO)
    std_c = baseline_results['System C']
    tl_c = transfer_results['Transfer A→C']
    iterations = range(len(std_c))
    
    # Add markers at specific iterations
    marker_iterations = [5, 10, 15, 20, 25, 30, 35, 40]
    
    # Plot convergence with markers at specific iterations
    plt.plot(iterations, std_c, color=color_standard_bo, linewidth=3, label='Standard BO')
    plt.plot(iterations, tl_c, color=color_transfer_learning, linewidth=3, label='Transfer Learning')
    
    plt.plot(marker_iterations, [std_c[i] for i in marker_iterations], 'o', 
             color=color_standard_bo, markersize=10)
    plt.plot(marker_iterations, [tl_c[i] for i in marker_iterations], 's', 
             color=color_transfer_learning, markersize=10)
    
    # Add dotted lines for best values
    plt.axhline(y=min(std_c), linestyle='--', color=color_standard_bo, linewidth=2, 
                label='Standard BO best')
    plt.axhline(y=min(tl_c), linestyle='--', color=color_transfer_learning, linewidth=2, 
                label='Transfer Learning best')
    
    # Calculate and annotate the performance improvement
    improvement = (min(std_c) - min(tl_c)) / min(std_c) * 100
    
    # Find where transfer learning first beats standard BO's final result
    crossover_point = None
    for i, value in enumerate(tl_c):
        if value <= min(std_c):
            crossover_point = i
            break
    
    if crossover_point is not None:
        plt.annotate(f'TL matches standard BO\'s\nbest result in {crossover_point} iterations',
                    xy=(crossover_point, min(std_c)),
                    xytext=(crossover_point+5, min(std_c)+0.5),
                    fontsize=16,
                    arrowprops=dict(facecolor='black', shrink=0.05, width=1.5))
    
    # Add annotation for final improvement
    plt.annotate(f'{improvement:.1f}% better final result',
                xy=(len(tl_c)-1, min(tl_c)),
                xytext=(len(tl_c)-15, min(tl_c)-0.8),
                fontsize=16,
                arrowprops=dict(facecolor='black', shrink=0.05, width=1.5))
    
    plt.xlabel('Iterations', fontsize=26)
    plt.ylabel('Best Execution Time (seconds)', fontsize=26)
    plt.title('Convergence Speed & Performance: System C', fontsize=26)
    plt.legend(fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.savefig('sample_efficiency.pdf', bbox_inches='tight')
    plt.savefig('sample_efficiency.png', bbox_inches='tight', dpi=300)
    
    # Create bar chart showing evaluation efficiency
    plt.figure(figsize=(10, 6))
    
    # Data for bar chart
    systems = ['System B', 'System C']
    
    # Standard BO evaluations
    std_evals = [summary[summary['Method'] == 'Standard BO'][summary['System'] == 'B']['Target Evaluations'].values[0],
                summary[summary['Method'] == 'Standard BO'][summary['System'] == 'C']['Target Evaluations'].values[0]]
    
    # Transfer learning evaluations (split between source and target)
    tl_target_evals = [summary[summary['Method'] == 'Transfer Learning'][summary['System'] == 'B']['Target Evaluations'].values[0],
                      summary[summary['Method'] == 'Transfer Learning'][summary['System'] == 'C']['Target Evaluations'].values[0]]
    
    tl_source_evals = [summary[summary['Method'] == 'Transfer Learning'][summary['System'] == 'B']['Source Evaluations'].values[0],
                      summary[summary['Method'] == 'Transfer Learning'][summary['System'] == 'C']['Source Evaluations'].values[0]]
    
    # Calculate evaluation efficiency
    # If transfer learning is better, how many evaluations it saved on the target system
    # If standard BO is better, this will be negative
    efficiency_b = std_evals[0] - tl_target_evals[0]
    efficiency_c = std_evals[1] - tl_target_evals[1]
    
    # Set width of bars
    barWidth = 0.3
    r1 = np.arange(len(systems))
    r2 = [x + barWidth for x in r1]
    r3 = [x + barWidth for x in r2]
    
    # Create stacked bars for transfer learning (target + source)
    plt.bar(r1, std_evals, width=barWidth, edgecolor='grey', label='Standard BO', color=color_standard_bo)
    plt.bar(r2, tl_target_evals, width=barWidth, edgecolor='grey', label='TL (Target System)', color=color_transfer_learning)
    plt.bar(r2, tl_source_evals, width=barWidth, edgecolor='grey', label='TL (Source System)', 
           color='#FF9E80', bottom=tl_target_evals)
    
    # Add efficiency labels
    for i, system in enumerate(systems):
        # Label for standard BO
        plt.text(r1[i], std_evals[i] + 1, f"{std_evals[i]}", ha='center', fontsize=16)
        
        # Label for transfer learning (combined)
        plt.text(r2[i], tl_target_evals[i] + tl_source_evals[i] + 1, 
                f"Total: {tl_target_evals[i] + tl_source_evals[i]}", ha='center', fontsize=16)
        
        # Label for target only
        plt.text(r2[i], tl_target_evals[i] - 5, f"{tl_target_evals[i]}", ha='center', fontsize=16, color='white')
        
        # Label for source only
        plt.text(r2[i], tl_target_evals[i] + tl_source_evals[i]/2, f"{tl_source_evals[i]}", 
                ha='center', fontsize=16, color='white')
    
    # Add labels and legend
    plt.xlabel('System', fontsize=26)
    plt.ylabel('Number of Evaluations', fontsize=26)
    plt.title('Evaluation Efficiency Comparison', fontsize=26)
    plt.xticks([r + barWidth/2 for r in range(len(systems))], systems, fontsize=20)
    plt.legend(fontsize=18)
    plt.grid(True, linestyle='--', alpha=0.7, axis='y')
    
    plt.savefig('evaluation_efficiency.pdf', bbox_inches='tight')
    plt.savefig('evaluation_efficiency.png', bbox_inches='tight', dpi=300)
    
    return std_c, tl_c

if __name__ == "__main__":
    std_c, tl_c = analyze_sample_efficiency()