import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# import all the defined function
import element_removal as er
import finite_element as fem
import firefly_shape as fire
import grubler as gru
import positive_definite_matrix as posi
import weight as W
import ploting as pl


# initial parameter in inch square
Dim = 10
LB = 0.09
UB = 35

# firefly algorithm parameter
# population size
Pop_size = 10

# maximum iteration
MaxT = 5000

# light absorption coefficient
gamma = 1

# attration coefficient
beta0 = 1

# mutation coefficient
alpha = 0.5

# damping coefficient
alpha_damp = 0.978

# Instead of a dict, make Best_sol a list to store all solutions
num_iter = 100
Best_sol = []
Best_weight = np.zeros(num_iter)

for i in range(num_iter):
    # Run fireflies algorithm
    best_sol, Best_weight = fire.fire_fly(
        W.w_cal, LB, UB, Dim, MaxT, Pop_size,
        gamma=1, beta0=1, alpha=0.5, alpha_damp=0.95
    )

    # Append the solution dict to the list
    Best_sol.append(best_sol)


# Get directory of current script file
script_dir = os.path.dirname(os.path.abspath(__file__))

# Create full file path
file_path = os.path.join(script_dir, "fireflies results.xlsx")

# Save dataframe
df = pd.DataFrame(Best_sol)
df.to_excel(file_path, index=True)

# plot the conversion curve
pl.plot_convergence_curve()
plt.show()

# plot the three optimal topology
pl.plot_topologies()
plt.show()

# Filter out invalid solutions
pop = [individual for individual in Best_sol if individual["weight"] is not None]

# Sort by weight ascending
pop = sorted(pop, key=lambda x: x["weight"])

# Keep only top Pop_size solutions
pop = pop[:Pop_size]

# Sort again (optional, already sorted)
Best_sol = sorted(pop, key=lambda x: x["weight"])

best_sol = Best_sol[0]
print("\nBest solution overall:")
print(f"Area: {best_sol['new area']}")
print(f"Weight: {best_sol['weight']}")
print(f"Node: {best_sol['new_node']}")
print(f"Bars: {best_sol['bars']}")
