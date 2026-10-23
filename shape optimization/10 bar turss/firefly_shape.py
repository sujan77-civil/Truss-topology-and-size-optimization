import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import penalty_fun as pf


def node_up(node_i, node_j, dmax, beta0, gamma, alpha):
    for i in range(len(node_i)):
        if i == 0 or i == 1 or i == 2:
            rij = np.linalg.norm(node_i[i][1]-node_j[i][1])/dmax
            beta = beta0*np.exp(-gamma*rij**2)
            e = alpha*(np.random.rand(1)-0.5)*(1000-180)
            node_i[i][1] = node_i[i][1]+beta*(node_j[i][1]-node_i[i][1])+e

    return node_i


def fire_fly(w_cal, LB, UB, Dim, MaxT, Pop_size,  gamma=1, beta0=1, alpha=0.5, alpha_damp=0.97):

    # initialize best solution
    Best_sol = {"area": None, "Node": None,
                "weight": np.inf, "bars": None, "new area": None, "New_node": None}

    # store best fitness
    Best_weight = np.zeros(MaxT)

    # calculate dmax
    dmax = np.sqrt(Dim)*np.sum((UB-LB)**2)
    dmax_N = np.sqrt(3)*np.sum((1000-180)**2)

    # initialize firefly solution
    fireflies = [
        {"area": np.random.uniform(LB, UB, Dim),
         "node": np.array([[0, np.random.uniform(180, 1000), 0], [360, np.random.uniform(180, 1000), 1], [720, np.random.uniform(180, 1000), 2], [0, 0, 3], [360, 0, 4], [720, 0, 5]]).astype(float),
         "weight": None,
         "bars": None,
         "new area": None,
         "New_node": None}

        for _ in range(Pop_size)
    ]

    # calculate fitness value
    for i in range(Pop_size):
        weight, bars, node, new_area = pf.constrain(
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
                        fireflies[i]['node'], fireflies[j]['node'], dmax_N, beta0, gamma, alpha)
                    # changing the brightness value
                    beta = beta0*np.exp(-gamma*rij**2)

                    # determining the randomization factor
                    e = alpha*(np.random.rand(Dim)-0.5)*(UB-LB)

                    # fireflies is attracted to new fireflies
                    New_sol = {"area": fireflies[i]["area"]+beta*(
                        fireflies[j]["area"]-fireflies[i]["area"])+e,
                        "node": Node,
                        "weight": None, "bars": None, "new area": None, "New_node": None}
                    # New_sol["area"] = np.maximum(New_sol["area"], LB)
                    # New_sol["area"] = np.minimum(New_sol["area"], UB)
                    weight, bars, node, new_area = pf.constrain(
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
