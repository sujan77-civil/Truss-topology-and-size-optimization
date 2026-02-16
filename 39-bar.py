# ground structure generation
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# --------------first the modules are generated sperately at last the final iteration is done according to panalization of the structure-----------------#

# ---------------------------------------------------------------------------------------------------------------------------------------------
# generation of ground structure with random area generation
# ---------------------------------------------------------------------------------------------------------------------------------------------

E = 1e7


def ele_remove(node, bars, A):
    remobar = bars.copy()
    NN = len(node)
    NE = len(bars)
    dof = 2
    ndof = dof*NN
    old_area = []
    ranno = A.copy()
    # print(ranno)
    for i in range(NE):
        if (35 >= ranno[i] >= 0.05):
            ranno[i] = ranno[i]
        else:
            ranno[i] = 0
    # print("\n", ranno)

    for i in range(NN):
        # valid rows where ranno != 0
        valid_rows = bars[ranno != 0]
        row_numbers = np.where((ranno != 0) & (bars == i).any(axis=1))[0]

        # number of rows containing i
        nej = np.sum((valid_rows == i).any(axis=1))
        # print(f"i={i}, rows with nej={nej}")
        # print(row_numbers)

        if (nej == 0) and (i == 7 or i == 8 or i == 9 or i == 10 or i == 11):

            return 1e9

        elif (nej == 1) and (i == 8 or i == 9 or i == 10):
            return 1e9

        if i != 7 and i != 11:

            if nej == 1:
                ranno[row_numbers] = 0

            elif nej == 2 and i != 8 and i != 9 and i != 10:
                ranno[row_numbers] = 0

    bars = bars[ranno != 0]
    # print(bars)
    unique_vals = np.unique(bars)          # [5, 7, 10, 12]
    mapping = {old: new for new, old in enumerate(unique_vals)}
    n_bars = np.vectorize(lambda x: mapping[x], otypes=[int])(bars)
    flat = bars.flatten()
    # print(flat)

    # Remove duplicates and sort
    node_no = sorted(set(flat))
    # print(node_no)
    new_nodes = []
    for i in node_no:
        new_nodes.append(node[i])
    new_nodes = np.array(new_nodes)

    # print(new_nodes)

    p = np.zeros_like(new_nodes)
    coords_to_update = [[120, 0], [240, 0], [360, 0]]
    for coord in coords_to_update:
        # Find matching rows
        matches = np.where((new_nodes == coord).all(axis=1))[0]
        # Update those rows
        p[matches, 1] = -20000

    support = np.zeros(len(new_nodes))
    coords_to_update = [[0, 0], [480, 0]]
    for coord in coords_to_update:
        # Find matching rows
        matches = np.where((new_nodes == coord).all(axis=1))[0]
        # Update those rows
        support[matches] = 1
    old_area = ranno
    ranno = ranno[ranno != 0]
    dofcon = np.ones_like(new_nodes).astype(int)
    for i in range(len(new_nodes)):
        if support[i] == 1:
            dofcon[i] = 0

    return new_nodes, n_bars, ranno, dofcon, p


def plot(nodes, n_bars, A, c, lt, lw, lg):
    for i in range(len(n_bars)):
        if A[i] != 0:
            xi, xf = nodes[n_bars[i, 0], 0], nodes[n_bars[i, 1], 0]
            yi, yf = nodes[n_bars[i, 0], 1], nodes[n_bars[i, 1], 1]
            line, = plt.plot([xi, xf], [yi, yf], color=c,
                             linestyle=lt, linewidth=lw)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# check for grublers criteria
# ---------------------------------------------------------------------------------------------------------------------------------------------


def grubler(node, bars):
    NN = len(node)
    NE = len(bars)
    gru = 2*NN-NE-4
    if (gru > 0):
        return False
    else:
        return True


# ---------------------------------------------------------------------------------------------------------------------------------------------
# check for positive definite matrix by Cholesky decomposition
# ---------------------------------------------------------------------------------------------------------------------------------------------

def is_pos_def(node, bars, dofcon, p, A):
    NN = len(node)
    NE = len(bars)
    dof = 2
    ndof = dof*NN
    # structural analysis
    d = node[bars[:, 1], :]-node[bars[:, 0], :]
    l = np.sqrt((d**2).sum(axis=1))
    angle = d.T/l
    a = np.concatenate((-angle.T, angle.T), axis=1)
    K = np.zeros([ndof, ndof])
    for k in range(NE):
        aux = 2*bars[k, :]
        index = np.r_[aux[0]:aux[0]+2, aux[1]:aux[1]+2]
        # local stifness
        ES = np.dot(a[k][np.newaxis].T*E*A[k], a[k][np.newaxis])/l[k]
        K[np.ix_(index, index)] = K[np.ix_(index, index)] + ES
    K = np.array(K)+1e-12

    freeDOF = dofcon.flatten().nonzero()[0]
    supportDOF = (dofcon.flatten() == 0).nonzero()[0]
    kff = K[np.ix_(freeDOF, freeDOF)]
    kfr = K[np.ix_(freeDOF, supportDOF)]
    krf = kfr.T
    krr = K[np.ix_(supportDOF, supportDOF)]

    try:
        # Attempt Cholesky decomposition
        np.linalg.cholesky(K)
        # print(K)
        return True
    except np.linalg.LinAlgError:
        return False

# ---------------------------------------------------------------------------------------------------------------------------------------------
# check for displacement , compressive/tensile strength
# ---------------------------------------------------------------------------------------------------------------------------------------------
# q=density


def w_cal(node, bars, A, q=0.1):
    """
    node : (N x 2) coordinates in inches
    bars : (NE x 2) connectivity
    A    : (NE) areas in in^2
    q    : density in lb/in^3   (your 'q')
    """
    W = 0.0
    for i, (n1, n2) in enumerate(bars):
        x1, y1 = node[n1]
        x2, y2 = node[n2]
        L = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)   # inches
        W += A[i] * L * q   # lb
    return W


def safe_solve(kff, pf):
    try:
        # Attempt to solve
        uf = np.linalg.solve(kff, pf)
        return uf
    except np.linalg.LinAlgError:
        # Singular matrix detected
        print("⚠️ Singular stiffness matrix detected. Check constraints or geometry.")
        return None

# ---------------------------------------------------------------------------------------------------------------------------------------------
# check for displacement , compressive/tensile strength
# ---------------------------------------------------------------------------------------------------------------------------------------------


def truss_analysis(node, bars, dofcon, p, A):
    ur = [0, 0, 0, 0]
    NN = len(node)
    NE = len(bars)
    dof = 2
    ndof = dof*NN
    # structural analysis
    d = node[bars[:, 1], :]-node[bars[:, 0], :]
    l = np.sqrt((d**2).sum(axis=1))
    angle = d.T/l
    a = np.concatenate((-angle.T, angle.T), axis=1)
    K = np.zeros([ndof, ndof])
    for k in range(NE):
        aux = 2*bars[k, :]
        index = np.r_[aux[0]:aux[0]+2, aux[1]:aux[1]+2]
        # local stifness
        ES = np.dot(a[k][np.newaxis].T*E*A[k], a[k][np.newaxis])/l[k]
        K[np.ix_(index, index)] = K[np.ix_(index, index)] + ES
    freeDOF = dofcon.flatten().nonzero()[0]
    supportDOF = (dofcon.flatten() == 0).nonzero()[0]
    kff = K[np.ix_(freeDOF, freeDOF)]
    kfr = K[np.ix_(freeDOF, supportDOF)]
    krf = kfr.T
    krr = K[np.ix_(supportDOF, supportDOF)]
    pf = p.flatten()[freeDOF]
    # uf = np.linalg.solve(kff, pf)
    uf = safe_solve(kff, pf)
    if uf is None:
        return 10e7, None, None, None

    u = dofcon.astype(float).flatten()
    u[freeDOF] = uf
    u[supportDOF] = ur
    u = u.reshape(NN, dof)
    U = np.concatenate((u[bars[:, 0]], u[bars[:, 1]]), axis=1)
    N = E/l[:]*(a[:]*U[:]).sum(axis=1)
    R = (krf[:]*uf).sum(axis=1)+(krr[:]*ur).sum(axis=1)
    R = R.reshape(2, dof)
    # print("\n the forces are", N)
    # # print(R)
    # print("\n the deflection are", u)
# check for displacement
    if (u < -2).any() or (u > 2).any():
        return 1e6, bars.flatten(), node.flatten(), A
# check for compressive and tensile stress
    if (N < -20000).any() or (N > 20000).any():
        return 1e5, bars.flatten(), node.flatten(), A

    print("\n the forces are", N)
    # print(R)
    print("\n the deflection are", u)

    return w_cal(node, bars, A, q=0.1), bars.flatten(), node.flatten(), A


# ---------------------------------------------------------------------------------------------------------------------------------------------
# main program for the iteration
# ---------------------------------------------------------------------------------------------------------------------------------------------
# input structural data all are in in and ksi

def constrain(A):
    q = 0.1
    E = 1e7
    com_ten = 20
    allow_dis = 2
    # define the node
    Node = np.array([
        [120, 240],
        [240, 240],
        [360, 240],

        [0, 120],
        [120, 120],
        [360, 120],
        [480, 120],

        [0, 0],
        [120, 0],
        [240, 0],
        [360, 0],
        [480, 0],
    ]).astype(float)

    # define elements
    Bars = np.array([
        [0, 1],
        [1, 2],
        [0, 2],
        [3, 4],
        [4, 5],
        [5, 6],
        [7, 8],
        [8, 9],
        [9, 10],
        [10, 11],

        [4, 0],
        [5, 2],
        [7, 3],
        [8, 4],
        [8, 0],
        [9, 1],
        [10, 5],
        [10, 2],
        [11, 6],


        [0, 9],

        [1, 10],
        [1, 5],
        [1, 6],

        [2, 11],
        [2, 6],


        [3, 0],
        [3, 1],
        [3, 8],
        [3, 9],

        [4, 1],
        [4, 9],

        [5, 11],

        [7, 0],
        [7, 4],
        [8, 1],

        [9, 2],
        [9, 5],
        [9, 6],
        [10, 6],
    ])

    # define applied force ,this is taken from the ground structure generation program
    # p = np.zeros_like(node)
    # p[4, 1] = -100000
    # p[5, 1] = -100000

    # support dispalacement
    # ur = [0, 0, 0, 0]

    # condition of dof (1=free , 0= fiixed) , this is taken from the ground structure generation program
    # dofcon = np.ones_like(node).astype(int)
    # dofcon[0, :] = 0
    # dofcon[3, :] = 0


# generation of the ground structure
    res = ele_remove(Node, Bars, A)

    if isinstance(res, tuple):
        node, bars, A, dofcon, p = res
        # print(node)
        # print(bars)
        # print(A)
        # print(dofcon)
        # print(p)

    else:
        return res, None, None, None


# check for grublers criteria

    if grubler(node, bars) == False:
        return 1e8, None, None, None


# check for positive stiffness matrix

    if is_pos_def(node, bars, dofcon, p, A) == False:
        return 1e7, None, None, None

# check the deflection and stress

    return truss_analysis(node, bars, dofcon, p, A)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# firefly algorithm to determine optimal weight of the structure
# ---------------------------------------------------------------------------------------------------------------------------------------------


def fire_fly(w_cal, LB, UB, Dim, MaxT, Pop_size,  gamma=1, beta0=1, alpha=0.5, alpha_damp=0.978):

    # initialize best solution
    Best_sol = {"area": None, "weight": np.inf, "bars": None, "new area": None}

    # store best fitness
    Best_weight = np.zeros(MaxT)

    # calculate dmax
    dmax = np.sqrt(Dim)*np.sum((UB-LB)**2)

    # initialize firefly solution
    fireflies = [
        {"area": np.random.uniform(LB, UB, Dim),
         "weight": None, "bars": None, "new area": None}
        for _ in range(Pop_size)
    ]

    # calculate fitness value
    for i in range(Pop_size):
        weight, bars, node, new_area = constrain(fireflies[i]["area"])
        fireflies[i]["weight"] = weight
        fireflies[i]["bars"] = bars
        fireflies[i]["node"] = node
        fireflies[i]["new area"] = new_area

    # check infinite cost
    if any(not np.isfinite(fireflies["weight"]) for fireflies in fireflies):
        print("solution have infinite weight")
        return Best_sol, Best_weight

    # firefly main loops starts now
    for it in range(MaxT):
        New_pop = [{"area": None, "weight": None, "bars": None, "node": None, "new area": None}
                   for _ in range(Pop_size)]

        for i in range(Pop_size):
            for j in range(Pop_size):

                # comparing the brightness of firefies i and j
                if fireflies[j]["weight"] < fireflies[i]["weight"]:

                    # finding the position of firefly j from i
                    rij = np.linalg.norm(
                        fireflies[i]["area"]-fireflies[j]["area"])/dmax

                    # changing the brightness value
                    beta = beta0*np.exp(-gamma*rij**2)

                    # determining the randomization factor
                    e = alpha*(np.random.rand(Dim)-0.5)*(UB-LB)

                    # fireflies is attracted to new fireflies
                    New_sol = {"area": fireflies[i]["area"]+beta*(
                        fireflies[j]["area"]-fireflies[i]["area"])+e, "weight": None, "bars": None, "node": None, "new area": None}
                    # New_sol["area"] = np.maximum(New_sol["area"], LB)
                    # New_sol["area"] = np.minimum(New_sol["area"], UB)
                    weight, bars, node, new_area = constrain(New_sol["area"])
                    New_sol["weight"] = weight
                    New_sol["bars"] = bars
                    New_sol["node"] = node
                    New_sol["new area"] = new_area

                    # fireflis transfer the position according tho brightness
                    if New_sol["weight"] < fireflies[i]["weight"]:
                        fireflies[i] = New_sol

                        # choosing the best fireflies among
                        if fireflies[i]["weight"] < Best_sol["weight"]:
                            Best_sol = fireflies[i].copy()

        # merge the population
        pop = sorted([individual for individual in fireflies +
                     New_pop if individual["weight"] is not None], key=lambda x: x["weight"])
        pop = pop[:Pop_size]

        # sort population
        fireflies = sorted(pop, key=lambda x: x["weight"])

        # damp mutation cofficient
        alpha *= alpha_damp

        # store best solution
        Best_weight[it] = Best_sol["weight"]

        # display iteration wize solution
        print(f"iteration{it+1}:best weight ={Best_weight[it]}")

        # display best solution
        # print(
        #     f"best solution at it {it+1}:{Best_sol['area']}(weight:{Best_sol['weight']}(node:{Best_sol['node']}(bars:{Best_sol['bars']}  )")

    return Best_sol, Best_weight


# initial parameter in inch square
Dim = 39
LB = 0.05
UB = 2.25

# firefly algorithm parameter
# population size
Pop_size = 20

# maximum iteration
MaxT = 1000

# light absorption coefficient
gamma = 1

# attration coefficient
beta0 = 1

# mutation coefficient
alpha = 0.5

# damping coefficient
alpha_damp = 0.978

# Instead of a dict, make Best_sol a list to store all solutions
iteration = 10
Best_sol = []
Best_weight = np.zeros(iteration)

for i in range(iteration):
    # Run fireflies algorithm
    best_sol, Best_weight = fire_fly(
        w_cal, LB, UB, Dim, MaxT, Pop_size,
        gamma=1, beta0=1, alpha=0.5, alpha_damp=0.95
    )

    # Append the solution dict to the list
    Best_sol.append(best_sol)

# it saves value to make conversion plot
df = pd.DataFrame(Best_sol)
df.to_excel("fireflies results.xlsx", index=True)


# Filter out invalid solutions
pop = [individual for individual in Best_sol if individual["weight"] is not None]

# Sort by weight ascending
pop = sorted(pop, key=lambda x: x["weight"])

# Keep only top Pop_size solutions
pop = pop[:Pop_size]

# Sort again (optional, already sorted)
Best_sol = sorted(pop, key=lambda x: x["weight"])

# ✅ Show top 3 solutions
# print("\nTop 3 solutions based on weight:")
# for sol in Best_sol[:3]:
#     print(
#         f"Area: {sol['area']}, Weight: {sol['weight']}, Node: {sol['node']}, Bars: {sol['bars']}")

# ✅ Show the best solution (lowest weight)
best_sol = Best_sol[0]
print("\nBest solution overall:")
print(f"Area: {best_sol['new area']}")
print(f"Weight: {best_sol['weight']}")
print(f"Node: {best_sol['node']}")
print(f"Bars: {best_sol['bars']}")
