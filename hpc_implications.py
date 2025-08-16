# hpc_implications.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def analyze_implications():
    # Load summary results
    try:
        summary = pd.read_csv('transfer_learning_summary.csv')
    except:
        print("Summary file not found. Please run the experiments first.")
        return
    
    # Set font style
    plt.rcParams['font.family'] = 'Gill Sans'
    plt.rcParams['xtick.labelsize'] = 20
    plt.rcParams['ytick.labelsize'] = 20
    
    # Define custom colors
    color_standard_bo = "#20D5F0"  # Cyan color for Standard BO
    color_transfer_learning = "#F03B20"  # Red color for Transfer Learning
    
    # Extract results
    std_b_time = summary[summary['Method'] == 'Standard BO'][summary['System'] == 'B']['Best Time'].values[0]
    tl_b_time = summary[summary['Method'] == 'Transfer Learning'][summary['System'] == 'B']['Best Time'].values[0]
    std_c_time = summary[summary['Method'] == 'Standard BO'][summary['System'] == 'C']['Best Time'].values[0]
    tl_c_time = summary[summary['Method'] == 'Transfer Learning'][summary['System'] == 'C']['Best Time'].values[0]
    
    # Calculate improvements (positive means transfer learning is better)
    b_improvement = (std_b_time - tl_b_time) / std_b_time * 100
    c_improvement = (std_c_time - tl_c_time) / std_c_time * 100
    
    # Create figure to show performance improvement
    plt.figure(figsize=(10, 6))
    
    # Data for bars
    systems = ['System B\n(Similar to Source)', 'System C\n(Different from Source)']
    improvements = [b_improvement, c_improvement]
    
    # Bar colors - red for positive improvement, cyan for negative
    colors = ['#F03B20' if imp > 0 else '#20D5F0' for imp in improvements]
    
    # Create bars
    bars = plt.bar(systems, improvements, color=colors)
    
    # Add a horizontal line at y=0
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=2)
    
    # Add improvement values on top of bars
    for i, bar in enumerate(bars):
        label = f"{improvements[i]:.1f}%" if improvements[i] > 0 else f"{improvements[i]:.1f}%"
        y_pos = max(0.5, bar.get_height()) if improvements[i] > 0 else min(-0.5, bar.get_height())
        plt.text(bar.get_x() + bar.get_width()/2, y_pos, 
                label, ha='center', va='bottom' if improvements[i] > 0 else 'top', 
                fontsize=16, color='black')
    
    plt.xlabel('System Type', fontsize=26)
    plt.ylabel('Performance Improvement (%)', fontsize=26)
    plt.title('Transfer Learning Performance Impact', fontsize=26)
    plt.grid(True, linestyle='--', alpha=0.5, axis='y')
    
    plt.savefig('performance_improvement.pdf', bbox_inches='tight')
    plt.savefig('performance_improvement.png', bbox_inches='tight', dpi=300)
    
    # Create plot showing cost/time savings with realistic assumptions
    plt.figure(figsize=(10, 6))
    
    # Assumptions
    hourly_cost = 100  # Cost per hour of HPC system
    avg_job_time = 12  # Hours per job on average
    num_jobs_per_year = 10000  # Number of jobs run per year
    
    # Calculate cost savings per year
    b_savings = hourly_cost * avg_job_time * num_jobs_per_year * (b_improvement/100)
    c_savings = hourly_cost * avg_job_time * num_jobs_per_year * (c_improvement/100)
    
    # Data for cost savings bars
    cost_savings = [b_savings, c_savings]
    colors = ['#F03B20' if saving > 0 else '#20D5F0' for saving in cost_savings]
    
    # Create bars
    bars = plt.bar(systems, cost_savings, color=colors)
    
    # Add a horizontal line at y=0
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3, linewidth=2)
    
    # Add savings values on top of bars
    for i, bar in enumerate(bars):
        if cost_savings[i] > 0:
            label = f"${cost_savings[i]/1000:.0f}K savings/year"
            y_pos = max(5000, bar.get_height())
            va = 'bottom'
        else:
            label = f"${-cost_savings[i]/1000:.0f}K extra cost/year"
            y_pos = min(-5000, bar.get_height())
            va = 'top'
        
        plt.text(bar.get_x() + bar.get_width()/2, y_pos, 
                label, ha='center', va=va, 
                fontsize=16, color='black')
    
    plt.xlabel('System Type', fontsize=26)
    plt.ylabel('Annual Cost Impact ($)', fontsize=26)
    plt.title('Estimated Financial Impact of Transfer Learning', fontsize=26)
    plt.grid(True, linestyle='--', alpha=0.5, axis='y')
    
    # Add assumptions note
    plt.figtext(0.5, 0.01, 
               f"Assumptions: ${hourly_cost}/hour HPC cost, {avg_job_time} hours average job time, {num_jobs_per_year} jobs per year", 
               ha="center", fontsize=14, bbox={"facecolor":"lightgrey", "alpha":0.5, "pad":5})
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig('cost_impact.pdf', bbox_inches='tight')
    plt.savefig('cost_impact.png', bbox_inches='tight', dpi=300)
    
    return b_improvement, c_improvement, b_savings, c_savings

if __name__ == "__main__":
    b_improvement, c_improvement, b_savings, c_savings = analyze_implications()
    print(f"System B: {b_improvement:.2f}% improvement, ${b_savings/1000:.2f}K annual impact")
    print(f"System C: {c_improvement:.2f}% improvement, ${c_savings/1000:.2f}K annual impact")