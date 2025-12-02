import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, ConnectionPatch
import seaborn as sns

SAMPLE_COLOR = "#e4572e"

# Set seaborn style for better appearance
sns.set()
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)

# Create figure with two subplots (a) and (b)
fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(13.2, 4.65),
    gridspec_kw={"wspace": 0.04}
)

# =============================================================================
# Subplot 1: Traditional MCTS Rollouts (two trees)
# =============================================================================
def node_radius(role: str) -> float:
    return {
        "root": 0.30,
        "first": 0.25,
        "internal": 0.20,
        "leaf": 0.17,
    }[role]


def draw_node(ax, x, y, label, role):
    color_map = {
        "root": "#4c72b0",
        "first": SAMPLE_COLOR,
        "internal": "#bdc9e1",
        "leaf": "#e9e9e9",
    }
    text_colors = {
        "root": "white",
        "first": "white",
        "internal": "#1a1a1a",
        "leaf": "#4d4d4d",
    }
    circle = Circle(
        (x, y),
        node_radius(role),
        facecolor=color_map[role],
        edgecolor="#1a1a1a",
        linewidth=1.2,
        alpha=0.95 if role in {"root", "first"} else 0.65,
    )
    ax.add_patch(circle)
    ax.text(x, y, label, ha="center", va="center", fontsize=8, color=text_colors[role], weight="bold")


def draw_edge(ax, start_node, end_node, lw=1.6):
    (x1, y1) = start_node["pos"]
    (x2, y2) = end_node["pos"]
    dx = x2 - x1
    dy = y2 - y1
    dist = np.hypot(dx, dy)
    if dist == 0:
        return
    r1 = node_radius(start_node["role"])
    r2 = node_radius(end_node["role"])
    start_x = x1 + dx * (r1 / dist)
    start_y = y1 + dy * (r1 / dist)
    end_x = x2 - dx * (r2 / dist)
    end_y = y2 - dy * (r2 / dist)
    ax.plot([start_x, end_x], [start_y, end_y], color="#2f2f2f", linewidth=lw, alpha=0.7)


tree_a_nodes = {
    "a_root": {"pos": (1.3, 7.9-1.5), "label": "root", "role": "root"},
    "a_a1": {"pos": (0.35, 6.3-1.5), "label": "a1", "role": "first"},
    "a_a2": {"pos": (1.3, 6.2-1.5), "label": "a2", "role": "first"},
    "a_a3": {"pos": (2.25, 6.25-1.5), "label": "a3", "role": "first"},
    "a_l1": {"pos": (0.1, 4.6-1.5), "label": "l1", "role": "leaf"},
    "a_l2": {"pos": (0.55, 4.6-1.5), "label": "l2", "role": "leaf"},
    "a_l3": {"pos": (0.95, 4.8-1.5), "label": "l3", "role": "leaf"},
    "a_l4": {"pos": (1.55, 4.4-1.5), "label": "l4", "role": "leaf"},
    "a_l5": {"pos": (2.15, 4.8-1.5), "label": "l5", "role": "leaf"},
    "a_l6": {"pos": (2.6, 4.4-1.5), "label": "l6", "role": "leaf"},
}

tree_a_edges = [
    ("a_root", "a_a1"),
    ("a_root", "a_a2"),
    ("a_root", "a_a3"),
    ("a_a1", "a_l1"),
    ("a_a1", "a_l2"),
    ("a_a2", "a_l3"),
    ("a_a2", "a_l4"),
    ("a_a3", "a_l5"),
    ("a_a3", "a_l6"),
]

tree_b_nodes = {
    "b_root": {"pos": (4.8, 7.9-1.5), "label": "root", "role": "root"},
    "b_first1": {"pos": (4.0, 6.6-1.5), "label": "b1", "role": "first"},
    "b_first2": {"pos": (5.2, 6.4-1.5), "label": "b2", "role": "first"},
    "b_chain1": {"pos": (3.6, 5.0-1.5), "label": "c1", "role": "leaf"},
    "b_chain2": {"pos": (3.2, 3.4-1.5), "label": "c2", "role": "leaf"},
    "b_side": {"pos": (4.6, 4.4-1.5), "label": "c3", "role": "leaf"},
}

tree_b_edges = [
    ("b_root", "b_first1"),
    ("b_root", "b_first2"),
    ("b_first1", "b_chain1"),
    ("b_chain1", "b_chain2"),
    ("b_first2", "b_side"),
]

for parent, child in tree_a_edges:
    draw_edge(ax1, tree_a_nodes[parent], tree_a_nodes[child])

for parent, child in tree_b_edges:
    draw_edge(ax1, tree_b_nodes[parent], tree_b_nodes[child], lw=1.3)

for node in tree_a_nodes.values():
    draw_node(ax1, *node["pos"], node["label"], node["role"])

for node in tree_b_nodes.values():
    draw_node(ax1, *node["pos"], node["label"], node["role"])

first_layer_lookup = {
    "a1": tree_a_nodes["a_a1"]["pos"],
    "a2": tree_a_nodes["a_a2"]["pos"],
    "a3": tree_a_nodes["a_a3"]["pos"],
    "b1": tree_b_nodes["b_first1"]["pos"],
    "b2": tree_b_nodes["b_first2"]["pos"],
}

ax1.text(1.3, 8.3-1.3, "Tree A", ha="center", fontsize=12, color="#1a1a1a", weight="bold")
ax1.text(4.8, 8.3-1.3, "Tree B", ha="center", fontsize=12, color="#1a1a1a", weight="bold")

ax1.set_xlim(-0.2, 6.4)
ax1.set_ylim(0.8, 9.0)
ax1.axis("off")

# =============================================================================
# Subplot 2: GP-based Action Interpolation
# =============================================================================
ax2 = plt.subplot(1, 2, 2)

# Generate 1D function data
np.random.seed(42)
x = np.linspace(0, 10, 100)
true_function = 1.25 - 0.045 * (x - 5) ** 2 + 0.1 * np.sin(0.6 * (x - 5))
y_lower = true_function.min() - 0.6
y_upper = true_function.max() + 0.3

# Sample some actions (discrete points)
sampled_actions = np.array([1.5, 3.2, 4.2, 7.1, 8.5])
# Construct values that climb toward the center to emphasize GP improvement
sampled_values = np.array([0.3, 0.65, 1.05, 1.05, 0.35]) + np.random.normal(0, 0.03, len(sampled_actions))

# Plot true function (background)
ax2.plot(x, true_function, 'lightgray', linewidth=1, alpha=0.5)

# Plot sampled actions as discrete points
sample_scatter = ax2.scatter(
    sampled_actions,
    sampled_values,
    color=SAMPLE_COLOR,
    s=150,
    zorder=6,
    label='Sampled Actions',
    edgecolors='#4b120c',
    linewidth=2.2,
)

sample_labels = ["a1", "a2", "a3", "b1", "b2"]
for sx, sy, label in zip(sampled_actions, sampled_values, sample_labels):
    ax2.text(
        sx,
        sy + 0.18,
        label,
        ha='center',
        va='bottom',
        fontsize=10,
        color='#3c0500',
        weight='bold',
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffe4d8", edgecolor="#c6684a", linewidth=0.8, alpha=0.85)
    )

for label, sx, sy in zip(sample_labels, sampled_actions, sampled_values):
    tree_pos = first_layer_lookup.get(label)
    if tree_pos is None:
        continue
    rad = 0.18 if label.startswith("a") else -0.22
    conn = ConnectionPatch(
        xyA=tree_pos,
        coordsA=ax1.transData,
        xyB=(sx, sy),
        coordsB=ax2.transData,
        color="#878b52ec",
        linewidth=1.6,
        linestyle=(0, (4, 4)),
        alpha=0.7,
        zorder=4.5,
        clip_on=False,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=node_radius("first") * 0.8,
        shrinkB=0.0,
    )
    fig.add_artist(conn)

# GP-based interpolation (smoother GP posterior from sampled actions)
gp_interp_x = np.linspace(1, 9, 200)

def se_kernel(xa, xb, length_scale=1.3, amplitude=1.0):
    diff = xa[:, None] - xb[None, :]
    return amplitude**2 * np.exp(-0.5 * (diff / length_scale) ** 2)

noise_var = 0.02
K = se_kernel(sampled_actions, sampled_actions) + noise_var * np.eye(len(sampled_actions))
K_inv = np.linalg.inv(K)
K_s = se_kernel(gp_interp_x, sampled_actions)
gp_mean = K_s @ K_inv @ sampled_values
cov = se_kernel(gp_interp_x, gp_interp_x) - K_s @ K_inv @ K_s.T
gp_var = np.maximum(1e-6, np.diag(cov))
gp_std = np.sqrt(gp_var) + 0.02

# Plot GP interpolation
gp_line, = ax2.plot(gp_interp_x, gp_mean, color='#1f7a8c', linewidth=3.4, alpha=0.92, label='GP Posterior Mean')

# Highlight best GP estimate (global maximum of posterior mean)
best_idx = int(np.argmax(gp_mean))
chosen_action = gp_interp_x[best_idx]
chosen_value = gp_mean[best_idx]
# ax2.axvline(chosen_action, color='#ffda44', linestyle='--', linewidth=1.8, alpha=0.75)
ax2.fill_between(
    [chosen_action - 0.15, chosen_action + 0.15],
    chosen_value - 0.05,
    chosen_value + 0.05,
    color='#ffef9f',
    alpha=0.35
)
best_marker = ax2.scatter(
    [chosen_action],
    [chosen_value],
    color='#ffda44',
    s=220,
    zorder=7,
    edgecolors='#8c6b00',
    linewidth=2.5,
    marker='*'
)

# Add GP uncertainty band
ax2.fill_between(
    gp_interp_x,
    gp_mean - gp_std,
    gp_mean + gp_std,
    alpha=0.18,
    color='#7fc3d7',
)

ax2.set_xlabel('Action Space', fontsize=12)
ax2.set_ylabel('Value', fontsize=12)

ax2.set_ylim(y_lower+0.5, y_upper)
ax2.legend(
    [best_marker],
    ['Best action'],
    fontsize=10,
    frameon=False,
    loc='upper left'
)
ax2.grid(True, alpha=0.3)

# =============================================================================
# Overall Figure Settings
# =============================================================================
plt.tight_layout()

# Save the figure
plt.savefig('figure1_draft.png', dpi=300, bbox_inches='tight')
plt.show()

print("Figure 1 created successfully!")
