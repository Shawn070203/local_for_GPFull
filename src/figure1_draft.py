import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
import seaborn as sns

# Set seaborn style for better appearance
sns.set()
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)

# Create figure with subplots
fig = plt.figure(figsize=(14, 8))

# =============================================================================
# Subplot 1: MCTS Trees Visualization
# =============================================================================
ax1 = plt.subplot(2, 2, (1, 2))

# Draw MCTS trees with different shapes
def draw_tree_node(ax, x, y, width, height, color, text, fontsize=10):
    """Draw a tree node"""
    rect = FancyBboxPatch((x-width/2, y-height/2), width, height,
                         boxstyle="round,pad=0.02", 
                         facecolor=color, edgecolor='black', linewidth=1)
    ax.add_patch(rect)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, weight='bold')

def draw_tree_edge(ax, x1, y1, x2, y2, color='black', linewidth=1):
    """Draw a tree edge"""
    ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth)

# Tree 1: 2 branches, 4 leaves (more dynamic)
draw_tree_node(ax1, 1, 8, 0.8, 0.4, 'lightblue', 'Root', 8)
draw_tree_node(ax1, 0.3, 7, 0.6, 0.3, 'lightgreen', 'A1', 7)
draw_tree_node(ax1, 1.7, 7, 0.6, 0.3, 'lightgreen', 'A2', 7)
draw_tree_node(ax1, 0.1, 6, 0.5, 0.25, 'lightcoral', 'A1.1', 6)
draw_tree_node(ax1, 0.5, 6, 0.5, 0.25, 'lightcoral', 'A1.2', 6)
draw_tree_node(ax1, 1.3, 6, 0.5, 0.25, 'lightcoral', 'A2.1', 6)
draw_tree_node(ax1, 2.1, 6, 0.5, 0.25, 'lightcoral', 'A2.2', 6)

# Tree edges with varying thickness
draw_tree_edge(ax1, 1, 7.8, 0.3, 7.15)
draw_tree_edge(ax1, 1, 7.8, 1.7, 7.15)
draw_tree_edge(ax1, 0.3, 6.85, 0.1, 6.125)
draw_tree_edge(ax1, 0.3, 6.85, 0.5, 6.125)
draw_tree_edge(ax1, 1.7, 6.85, 1.3, 6.125)
draw_tree_edge(ax1, 1.7, 6.85, 2.1, 6.125)

# Tree 2: 3 branches, 6 leaves (more dynamic)
draw_tree_node(ax1, 3, 8, 0.8, 0.4, 'lightblue', 'Root', 8)
draw_tree_node(ax1, 2.2, 7, 0.6, 0.3, 'lightgreen', 'B1', 7)
draw_tree_node(ax1, 3, 7, 0.6, 0.3, 'lightgreen', 'B2', 7)
draw_tree_node(ax1, 3.8, 7, 0.6, 0.3, 'lightgreen', 'B3', 7)
draw_tree_node(ax1, 1.8, 6, 0.5, 0.25, 'lightcoral', 'B1.1', 6)
draw_tree_node(ax1, 2.6, 6, 0.5, 0.25, 'lightcoral', 'B1.2', 6)
draw_tree_node(ax1, 2.7, 6, 0.5, 0.25, 'lightcoral', 'B2.1', 6)
draw_tree_node(ax1, 3.3, 6, 0.5, 0.25, 'lightcoral', 'B2.2', 6)
draw_tree_node(ax1, 3.4, 6, 0.5, 0.25, 'lightcoral', 'B3.1', 6)
draw_tree_node(ax1, 4.2, 6, 0.5, 0.25, 'lightcoral', 'B3.2', 6)

# Tree edges with varying thickness
draw_tree_edge(ax1, 3, 7.8, 2.2, 7.15)
draw_tree_edge(ax1, 3, 7.8, 3, 7.15)
draw_tree_edge(ax1, 3, 7.8, 3.8, 7.15)
draw_tree_edge(ax1, 2.2, 6.85, 1.8, 6.125)
draw_tree_edge(ax1, 2.2, 6.85, 2.6, 6.125)
draw_tree_edge(ax1, 3, 6.85, 2.7, 6.125)
draw_tree_edge(ax1, 3, 6.85, 3.3, 6.125)
draw_tree_edge(ax1, 3.8, 6.85, 3.4, 6.125)
draw_tree_edge(ax1, 3.8, 6.85, 4.2, 6.125)

# Tree 3: 2 branches, 3 leaves (asymmetric, more dynamic)
draw_tree_node(ax1, 5, 8, 0.8, 0.4, 'lightblue', 'Root', 8)
draw_tree_node(ax1, 4.4, 7, 0.6, 0.3, 'lightgreen', 'C1', 7)
draw_tree_node(ax1, 5.6, 7, 0.6, 0.3, 'lightgreen', 'C2', 7)
draw_tree_node(ax1, 4.0, 6, 0.5, 0.25, 'lightcoral', 'C1.1', 6)
draw_tree_node(ax1, 4.8, 6, 0.5, 0.25, 'lightcoral', 'C1.2', 6)
draw_tree_node(ax1, 5.6, 6, 0.5, 0.25, 'lightcoral', 'C2.1', 6)

# Tree edges with varying thickness
draw_tree_edge(ax1, 5, 7.8, 4.4, 7.15)
draw_tree_edge(ax1, 5, 7.8, 5.6, 7.15)
draw_tree_edge(ax1, 4.4, 6.85, 4.0, 6.125)
draw_tree_edge(ax1, 4.4, 6.85, 4.8, 6.125)
draw_tree_edge(ax1, 5.6, 6.85, 5.6, 6.125)

# Add statistics collection arrows
ax1.annotate('', xy=(1, 5.5), xytext=(1, 5.8), 
            arrowprops=dict(arrowstyle='->', color='red', lw=2))
ax1.annotate('', xy=(3, 5.5), xytext=(3, 5.8), 
            arrowprops=dict(arrowstyle='->', color='red', lw=2))
ax1.annotate('', xy=(5, 5.5), xytext=(5, 5.8), 
            arrowprops=dict(arrowstyle='->', color='red', lw=2))

# Add text labels
ax1.text(1, 5.2, 'Stats', ha='center', va='center', fontsize=8, color='red', weight='bold')
ax1.text(3, 5.2, 'Stats', ha='center', va='center', fontsize=8, color='red', weight='bold')
ax1.text(5, 5.2, 'Stats', ha='center', va='center', fontsize=8, color='red', weight='bold')

# Add aggregation arrow
ax1.annotate('', xy=(3, 4.5), xytext=(3, 5), 
            arrowprops=dict(arrowstyle='->', color='blue', lw=3))
ax1.text(3, 4.2, 'Aggregate', ha='center', va='center', fontsize=10, color='blue', weight='bold')

# Add aggregated statistics box
draw_tree_node(ax1, 3, 3.5, 2, 0.6, 'lightyellow', 'Aggregated\nStatistics', 10)

ax1.set_xlim(-0.5, 6.5)
ax1.set_ylim(2.5, 8.5)
ax1.set_title('(a) MCTS Tree Statistics Collection', fontsize=14, weight='bold', pad=20)
ax1.axis('off')

# =============================================================================
# Subplot 2: GP-based Action Interpolation
# =============================================================================
ax2 = plt.subplot(2, 2, 3)

# Generate 1D function data
np.random.seed(42)
x = np.linspace(0, 10, 100)
true_function = 0.5 * np.sin(0.8 * x) + 0.3 * np.cos(1.2 * x) + 0.1 * x

# Sample some actions (discrete points)
sampled_actions = np.array([1.5, 3.2, 5.8, 7.1, 8.5])
sampled_values = 0.5 * np.sin(0.8 * sampled_actions) + 0.3 * np.cos(1.2 * sampled_actions) + 0.1 * sampled_actions
sampled_values += np.random.normal(0, 0.1, len(sampled_actions))  # Add noise

# Plot true function (background)
ax2.plot(x, true_function, 'lightgray', linewidth=1, alpha=0.5, label='True Function')

# Plot sampled actions as discrete points
ax2.scatter(sampled_actions, sampled_values, color='red', s=120, zorder=5, 
           label='Sampled Actions', edgecolors='darkred', linewidth=2)

# GP-based interpolation (smooth curve)
gp_interp_x = np.linspace(1, 9, 200)
gp_interp_y = 0.5 * np.sin(0.8 * gp_interp_x) + 0.3 * np.cos(1.2 * gp_interp_x) + 0.1 * gp_interp_x
gp_interp_y += np.random.normal(0, 0.05, len(gp_interp_x))  # GP noise

# Plot GP interpolation
ax2.plot(gp_interp_x, gp_interp_y, 'blue', linewidth=3, alpha=0.8, label='GP Interpolation')

# Highlight a specific interpolated action
chosen_action = 4.5
chosen_value = 0.5 * np.sin(0.8 * chosen_action) + 0.3 * np.cos(1.2 * chosen_action) + 0.1 * chosen_action
ax2.scatter([chosen_action], [chosen_value], color='green', s=150, zorder=6, 
           label='Chosen Action', edgecolors='darkgreen', linewidth=3, marker='*')

# Add GP uncertainty band
gp_std = 0.1 + 0.05 * np.abs(np.sin(0.5 * gp_interp_x))
ax2.fill_between(gp_interp_x, gp_interp_y - gp_std, gp_interp_y + gp_std, 
                alpha=0.2, color='blue', label='GP Uncertainty')

# Add text annotation
ax2.text(6, 1.5, 'GP-based\nInterpolation', ha='center', va='center', 
         fontsize=12, color='blue', weight='bold',
         bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))

ax2.set_xlabel('Action Space', fontsize=12)
ax2.set_ylabel('Value', fontsize=12)
ax2.set_title('(b) GP-based Action Interpolation', fontsize=14, weight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# =============================================================================
# Subplot 3: Comparison with Existing Methods
# =============================================================================
ax3 = plt.subplot(2, 2, 4)

# Show sampled vs interpolated actions
x_sampled = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])
y_sampled = np.array([0.2, 0.8, 0.6, 0.9, 0.4, 0.7, 0.3, 0.5, 0.1])

x_interpolated = np.linspace(1, 9, 100)
y_interpolated = 0.3 * np.sin(0.8 * x_interpolated) + 0.2 * np.cos(1.2 * x_interpolated) + 0.4

# Plot sampled actions (existing methods)
ax3.scatter(x_sampled, y_sampled, color='red', s=80, zorder=5, 
           label='Sampled Actions\n(Existing Methods)', edgecolors='darkred', linewidth=2)

# Plot interpolated actions (our method)
ax3.plot(x_interpolated, y_interpolated, 'blue', linewidth=2, label='Interpolated Actions\n(Our Method)')

# Highlight a specific interpolated and chosen action
chosen_interp_action = 4.5
chosen_interp_value = 0.3 * np.sin(0.8 * chosen_interp_action) + 0.2 * np.cos(1.2 * chosen_interp_action) + 0.4
ax3.scatter([chosen_interp_action], [chosen_interp_value], color='green', s=150, zorder=6, 
           label='Chosen Interpolated Action', edgecolors='darkgreen', linewidth=3, marker='*')

# Highlight the difference
ax3.annotate('Limited to\nsampled points', xy=(5, 0.4), xytext=(6.5, 0.7),
            arrowprops=dict(arrowstyle='->', color='red', lw=2),
            fontsize=10, ha='center', color='red')
ax3.annotate('Can choose\ninterpolated actions', xy=(4.5, 0.5), xytext=(2.5, 0.8),
            arrowprops=dict(arrowstyle='->', color='green', lw=2),
            fontsize=10, ha='center', color='green')

ax3.set_xlabel('Action Space', fontsize=12)
ax3.set_ylabel('Value', fontsize=12)
ax3.set_title('(c) Sampled vs Interpolated Actions', fontsize=14, weight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)

# =============================================================================
# Overall Figure Settings
# =============================================================================
plt.suptitle('Figure 1: Continuous MCTS with Gaussian Process Aggregation', 
             fontsize=18, weight='bold', y=0.95)

plt.tight_layout()
plt.subplots_adjust(top=0.9, hspace=0.3, wspace=0.3)

# Save the figure
plt.savefig('figure1_draft.png', dpi=300, bbox_inches='tight')
plt.show()

print("Figure 1 created successfully!")
