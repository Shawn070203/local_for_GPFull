import matplotlib.pyplot as plt
import numpy as np

# Set start and end points, adjusted to a square range.
start = np.array([0, -8])
end = np.array([0, 8])  # Adjusted to a square range.

# Channel width, adjustable. Increase the width to make it more visible.
channel_width = 2.5

# Create the grid. Greatly reduce arrow density and adjust to a square range.
x = np.linspace(-10, 10, 12)  # Adjusted to a square x range.
y = np.linspace(-10, 10, 12)  # Adjusted to a square y range.
X, Y = np.meshgrid(x, y)

# Initialize force directions.
U = np.zeros_like(X)
V = np.zeros_like(Y)

# Define the force field: guiding forces inside the corridor and opposing forces outside it.
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        dist_to_center = abs(X[i, j])  # Distance to the corridor center.
        current_pos = np.array([X[i, j], Y[i, j]])
        
        if dist_to_center <= channel_width / 2:
            # Inside the corridor: guiding force toward the endpoint.
            vec_to_end = end - current_pos
            norm = np.linalg.norm(vec_to_end)
            if norm != 0:
                vec_to_end = vec_to_end / norm
            else:
                vec_to_end = np.array([0.0, 0.0])
            U[i, j] = vec_to_end[0] * 2.0  # Horizontal component.
            V[i, j] = vec_to_end[1] * 2.0  # Vertical component.
        else:
            # Outside the corridor: opposing force that grows with distance and points away from the corridor center.
            distance_from_corridor = dist_to_center - channel_width / 2
            force_strength = min(3.0, distance_from_corridor / 2)  # Force strength increases with distance.
            
            # Horizontal force: points away from the corridor center.
            horizontal_force = np.sign(X[i, j]) * force_strength
            # Vertical force: random or downward opposing force.
            vertical_force = -force_strength * 0.5  # Downward opposing force.
            
            U[i, j] = horizontal_force
            V[i, j] = vertical_force

# Create the figure with a square aspect ratio.
plt.figure(figsize=(8.4, 7.5))

# Set the background color to light blue to mimic the example image.
plt.gca().set_facecolor('lightblue')

# Highlight the corridor area in white.
plt.fill_betweenx(y, -channel_width / 2, channel_width / 2, color='white', alpha=0.8, label='Corridor')
# Add corridor boundary lines.
plt.axvline(x=channel_width/2, color='black', linestyle='-', alpha=0.8, linewidth=2)
plt.axvline(x=-channel_width/2, color='black', linestyle='-', alpha=0.8, linewidth=2)

# Draw force-field arrows in the simple style of the example image, using uniform black arrows.
plt.quiver(X, Y, U, V, angles='xy', scale_units='xy', scale=2.0, 
           width=0.003, headwidth=3, headlength=4, headaxislength=3, 
           color='black', alpha=0.7)

# Mark the start and end points with star markers to mimic the example image.
plt.plot(start[0], start[1], '*', color='green', markersize=20, markeredgecolor='darkgreen', markeredgewidth=1, label='Start')
plt.plot(end[0], end[1], '*', color='red', markersize=20, markeredgecolor='darkred', markeredgewidth=1, label='End')
plt.legend(fontsize=16, loc='upper right')  # Increase legend font size.

# Figure settings: adjust axis ranges so the plot is square.
plt.xlim(-10, 10)
plt.ylim(-10, 10)
plt.xlabel('X', fontsize=16)
plt.ylabel('Y', fontsize=16)
# Increase tick-label font size.
plt.tick_params(axis='both', which='major', labelsize=14)
# Remove the title for paper-ready use.
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.show()
plt.savefig('force_field_channel_width.png', dpi=300, bbox_inches='tight')
