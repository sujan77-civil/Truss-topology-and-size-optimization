import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import penalty_fun as bs


def shape(i, j, node_i, node_j, beta0, gamma, alpha):
    bound = np.array([[[240, 0], [120, 360]],
                     [[0, 0], [120, 480]],
                     [[360, 120], [0, 240]],
                     [[240, 0], [0, 240]]], dtype=object)

    LB, UB = bound[i][j]
    if UB == LB:                  # z=0 fixed — no movement
        return node_i
    dmax = np.sqrt(np.sum((UB - LB)**2))
    rij = np.linalg.norm(node_i-node_j)/dmax
    beta = beta0*np.exp(-gamma*rij**2)
    e = alpha*(np.random.rand()-0.5)*(UB-LB)
    node_i = node_i+beta*(node_j-node_i)+e
    return node_i


def node_up(node_i, node_j,  beta0, gamma, alpha):
    node_i = node_i.copy()
    for i in range(4):
        for j in range(2):
            if i == 1 and j == 0:
                continue
            node_i[i][j] = shape(i, j, node_i[i][j], node_j[i]
                                 [j], beta0, gamma, alpha)

    return node_i


def fire_fly(w_cal, LB, UB, Dim, MaxT, Pop_size,  gamma=1, beta0=1, alpha=0.5, alpha_damp=0.97):

    # initialize best solution
    Best_sol = {"area": None, "Node": None,
                "weight": np.inf, "bars": None, "new area": None, "New_node": None}

    # store best fitness
    Best_weight = np.zeros(MaxT)

    # calculate dmax
    dmax = np.sqrt(Dim)*np.sum((UB-LB)**2)

    # initialize firefly solution
    fireflies = [
        {"area": np.random.uniform(LB, UB, Dim),
         "node": np.array([
             [np.random.uniform(240, 0), np.random.uniform(
                 120, 360)],
             [0, np.random.uniform(120, 480)],
             [np.random.uniform(360, 120), np.random.uniform(
                 0, 240)],
             [np.random.uniform(240, 0), np.random.uniform(
                 0, 240)],
         ]).astype(float),
         "bars": None,
         "new area": None,
         "New_node": None}

        for _ in range(Pop_size)
    ]

    # calculate fitness value
    for i in range(Pop_size):
        weight, bars, node, new_area = bs.constrain(
            fireflies[i]["area"], fireflies[i]["node"])
        fireflies[i]["weight"] = weight
        fireflies[i]["bars"] = bars
        fireflies[i]["new area"] = new_area
        fireflies[i]["New_node"] = node

    # check infinite cost
    if any(not np.isfinite(fireflies["weight"]) for fireflies in fireflies):
        print("solution have infinite weight")
        return Best_sol, Best_weight

    convo = []

    # firefly main loops starts now
    for it in range(MaxT):
        New_pop = [{"area": None, "node": None, "weight": None, "bars": None, "new area": None, "New_node": None}
                   for _ in range(Pop_size)]

        for i in range(Pop_size):
            for j in range(Pop_size):

                # comparing the brightness of firefies i and j
                if fireflies[j]["weight"] < fireflies[i]["weight"]:

                    # finding the position of firefly j from i
                    rij = np.linalg.norm(
                        fireflies[i]["area"]-fireflies[j]["area"])/dmax

                    # function for node update
                    Node = node_up(
                        fireflies[i]['node'], fireflies[j]['node'],  beta0, gamma, alpha)
                    # changing the brightness value
                    beta = beta0*np.exp(-gamma*rij**2)

                    # determining the randomization factor
                    e = alpha*(np.random.rand(Dim)-0.5)*(UB-LB)

                    # fireflies is attracted to new fireflies
                    New_sol = {"area": fireflies[i]["area"]+beta*(
                        fireflies[j]["area"]-fireflies[i]["area"])+e,
                        "node": Node,
                        "weight": None, "bars": None, "new area": None, "New_node": None}
                    weight, bars, node, new_area = bs.constrain(
                        New_sol["area"], New_sol["node"])
                    New_sol["weight"] = weight
                    New_sol["bars"] = bars
                    New_sol["new area"] = new_area
                    New_sol["new_node"] = node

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

        # save data for the coversion plot
        convo.append({"iteration": it+1, "weight": Best_weight[it]})

        # display iteration wize solution
        print(f"iteration{it+1}:best weight ={Best_weight[it]}")

        # display best solution
        # print(
        #     f"best solution at it {it+1}:{Best_sol['area']}(weight:{Best_sol['weight']}(node:{Best_sol['node']}(bars:{Best_sol['bars']}  )")

    return Best_sol, Best_weight, convo
