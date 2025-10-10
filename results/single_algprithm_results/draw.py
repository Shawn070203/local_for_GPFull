import matplotlib.pyplot as plt
import numpy as np

# Data
iterations = np.array([100, 200, 500, 1000, 2000])

# UCT-PW (Averaging different seeds)
uctpw_seeds = np.array([
    [0.0, 0.0, 0.312, 0.627, 0.8005],
    [0.0, 0.0, 0.01, 0.456, 0.709],
    [0.0, 0.0, 0.08, 0.489, 0.729],
    [0.0, 0.0, 0.296, 0.602, 0.783]
])
uctpw_mean = np.mean(uctpw_seeds, axis=0)

leaf_min_runs8 = [0.0, 0.00375, 0.307, 0.607625, 0.7850625]
leaf_min_runs16 = [0.0, 0.0, 0.1005, 0.4883125, 0.72278125]

avg_runs8 = [0.0, 0.0025, 0.31775, 0.615875, 0.7890625]
avg_runs16 = [0.0, 0.0025, 0.31775, 0.615875, 0.85275]

vote_runs4 = [0.0, 0.2175, 0.611, 0.7735, 0.87075] 
vote_runs8 = [0.045, 0.235, 0.610, 0.769, 0.86625]

# Plot
plt.figure(figsize=(10, 6))

# UCT-PW (Single Line as Mean Value)
plt.plot(iterations, uctpw_mean, marker='o', linestyle='-', label='UCT-PW')

# Leaf Parallelization (8 and 16 runs)
plt.plot(iterations, leaf_min_runs8, marker='s', linestyle='--', label='Min Parallel (8 processes)')
plt.plot(iterations, leaf_min_runs16, marker='^', linestyle='--', label='Min Parallel (16 processes)')

# Average Parallelization (8 and 16 runs)
plt.plot(iterations, avg_runs8, marker='d', linestyle='-.', label='Average Parallel (8 processes)')
plt.plot(iterations, avg_runs16, marker='v', linestyle='-.', label='Average Parallel (16 processes)')

plt.plot(iterations, vote_runs4, marker='^', linestyle=':', label='Similarity Vote (4 runs)')
plt.plot(iterations, vote_runs8, marker='^', linestyle=':', label='Similarity Vote (8 runs)')

# Labels and Legends
plt.xlabel("Iterations")
plt.ylabel("Performance Value")
plt.title("Comparison of Parallel Algorithms")
plt.legend()
plt.grid()
# plt.show()
plt.savefig("output.png")