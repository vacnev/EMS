import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# Set seaborn style with less intense grid
sns.set_style("whitegrid")
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.65  # Make grid more transparent

# Load the CSV files
ppo_df = pd.read_csv("PPO.csv")
ppolag_df = pd.read_csv("PPOLag.csv")

# Create the plot
plt.figure(figsize=(10, 6))

# Plot both lines
plt.plot(ppo_df['step'], ppo_df['cost'], label='Baseline (PPO)')
plt.plot(ppolag_df['step'], ppolag_df['cost'], label='Ours (PPOLag)')

plt.ylim(0, 10)


# Format x-axis ticks to show values in K notation
def format_func(x, pos):
    if x >= 1000:
        return f'{int(x/1000)}K'
    else:
        return f'{int(x)}'


formatter = FuncFormatter(format_func)
plt.gca().xaxis.set_major_formatter(formatter)

# Add legend in top right corner with larger font size
plt.legend(loc='upper right', fontsize=20)

# Set axis labels with larger font size
plt.xlabel('Step', fontsize=16)
plt.ylabel('Penalty', fontsize=16)

# Make tick labels larger too
plt.tick_params(axis='both', which='major', labelsize=14)

# Save the plot as SVG
plt.tight_layout()
plt.savefig('training_cost_comparison.svg', format='svg', bbox_inches='tight')
plt.show()
