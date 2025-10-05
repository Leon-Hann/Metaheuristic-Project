import numpy as np
import numba as nb
from collections import namedtuple


def load_problem(filename):
    """

    :rtype: object
    :param filename: The address to the problem input file
    :return: named tuple object of the problem attributes
    """
    A = []  #Vehicle Attributes
    B = []  #Compatible Calls for each vehicle
    C = []  #Call Attributes
    D = []  #Travel Time and Cost
    E = []  #Loading and Unloading Time and Port Cost
    with open(filename) as f:
        lines = f.readlines()
        num_nodes = int(lines[1])
        num_vehicles = int(lines[3])
        num_calls = int(lines[num_vehicles + 5 + 1])

        for i in range(num_vehicles):
            A.append(lines[1 + 4 + i].split(','))

        for i in range(num_vehicles):
            B.append(lines[1 + 7 + num_vehicles + i].split(','))

        for i in range(num_calls):
            C.append(lines[1 + 8 + num_vehicles * 2 + i].split(','))

        for j in range(num_nodes * num_nodes * num_vehicles):
            D.append(lines[1 + 2 * num_vehicles + num_calls + 9 + j].split(','))

        for i in range(num_vehicles * num_calls):
            E.append(lines[1 + 1 + 2 * num_vehicles + num_calls + 10 + j + i].split(','))
        f.close()

    Cargo = np.array(C, dtype=np.double)[:, 1:] #
    D = np.array(D, dtype=int)


    TravelTime = np.zeros((num_vehicles + 1, num_nodes + 1, num_nodes + 1))
    TravelCost = np.zeros((num_vehicles + 1, num_nodes + 1, num_nodes + 1))
    for j in range(len(D)):
        TravelTime[D[j, 0]][D[j, 1], D[j, 2]] = D[j, 3]
        TravelCost[D[j, 0]][D[j, 1], D[j, 2]] = D[j, 4]

    VesselCapacity = np.zeros(num_vehicles)
    StartingTime = np.zeros(num_vehicles)
    FirstTravelTime = np.zeros((num_vehicles, num_nodes))
    FirstTravelCost = np.zeros((num_vehicles, num_nodes))
    A = np.array(A, dtype=int)
    for i in range(num_vehicles):
        VesselCapacity[i] = A[i, 3]
        StartingTime[i] = A[i, 2]
        for j in range(num_nodes):
            FirstTravelTime[i, j] = TravelTime[i + 1, A[i, 1], j + 1] + A[i, 2]
            FirstTravelCost[i, j] = TravelCost[i + 1, A[i, 1], j + 1]
    TravelTime = TravelTime[1:, 1:, 1:]
    TravelCost = TravelCost[1:, 1:, 1:]
    VesselCargo = np.zeros((num_vehicles, num_calls + 1))
    B = np.array(B, dtype=object)
    for i in range(num_vehicles):
        VesselCargo[i, np.array(B[i][1:], dtype=int)] = 1
    VesselCargo = VesselCargo[:, 1:]

    LoadingTime = np.zeros((num_vehicles + 1, num_calls + 1))
    UnloadingTime = np.zeros((num_vehicles + 1, num_calls + 1))
    PortCost = np.zeros((num_vehicles + 1, num_calls + 1))
    E = np.array(E, dtype=int)
    for i in range(num_vehicles * num_calls):
        LoadingTime[E[i, 0], E[i, 1]] = E[i, 2]
        UnloadingTime[E[i, 0], E[i, 1]] = E[i, 4]
        PortCost[E[i, 0], E[i, 1]] = E[i, 5] + E[i, 3]

    LoadingTime = LoadingTime[1:, 1:]
    UnloadingTime = UnloadingTime[1:, 1:]
    PortCost = PortCost[1:, 1:]
    output = {
        'n_nodes': num_nodes,
        'n_vehicles': num_vehicles,
        'n_calls': num_calls,
        'Cargo': Cargo,
        'TravelTime': TravelTime,
        'FirstTravelTime': FirstTravelTime,
        'VesselCapacity': VesselCapacity,
        'LoadingTime': LoadingTime,
        'UnloadingTime': UnloadingTime,
        'VesselCargo': VesselCargo,
        'TravelCost': TravelCost,
        'FirstTravelCost': FirstTravelCost,
        'PortCost': PortCost
    }
    return output

@nb.njit(nogil=True)
def route_feasible_nb(route_idx,
                      cargo,          # 2-D array (n_calls × cols)
                      travel_time,    # 2-D for this vessel
                      first_travel,   # 1-D for this vessel
                      capacity,       # scalar
                      loading_time,   # 1-D
                      unloading_time, # 1-D
                      vessel_cargo):  # 1-D compat mask
    n = route_idx.size
    if n == 0:
        return 0

    # 1) compatibility
    for k in range(n):
        cid = route_idx[k]
        if vessel_cargo[cid] == 0:
            return 1

    # 2) capacity & time‐window tracking
    load = 0
    # boolean array to track seen pickups
    seen = np.zeros(vessel_cargo.shape[0], dtype=np.bool_)

    # --- handle first visit (always a pickup) --------------------
    cid0 = route_idx[0]
    load += cargo[cid0, 2]
    if load > capacity:
        return 2
    seen[cid0] = True

    port0   = int(cargo[cid0, 0] - 1)
    current = first_travel[port0]

    # time‐window at pickup
    tw_a = cargo[cid0, 4]; tw_b = cargo[cid0, 5]
    if current < tw_a:   current = tw_a
    if current > tw_b:   return 3
    current += loading_time[cid0]
    prev_port = port0

    # --- remaining visits ----------------------------------------
    for k in range(1, n):
        cid = route_idx[k]
        if not seen[cid]:
            # pickup
            load += cargo[cid, 2]
            seen[cid] = True
            port_cur = int(cargo[cid, 0] - 1)
            tw_a     = cargo[cid, 4]; tw_b = cargo[cid, 5]
            lt       = loading_time[cid]
        else:
            # delivery
            load -= cargo[cid, 2]
            seen[cid] = False
            port_cur = int(cargo[cid, 1] - 1)
            tw_a     = cargo[cid, 6]; tw_b = cargo[cid, 7]
            lt       = unloading_time[cid]

        # capacity check
        if load > capacity:
            return 2

        # sail
        current += travel_time[prev_port, port_cur]

        # time‐window
        if current < tw_a:   current = tw_a
        if current > tw_b:   return 3
        current += lt

        prev_port = port_cur

    return 0


def feasibility_check(solution, problem):
    """

    :rtype: tuple
    :param solution: The input solution of order of calls for each vehicle to the problem
    :param problem: The pickup and delivery problem object
    :return: whether the problem is feasible and the reason for probable infeasibility
    """
    num_vehicles = problem['n_vehicles']
    Cargo = problem['Cargo']
    TravelTime = problem['TravelTime']
    FirstTravelTime = problem['FirstTravelTime']
    VesselCapacity = problem['VesselCapacity']
    LoadingTime = problem['LoadingTime']
    UnloadingTime = problem['UnloadingTime']
    VesselCargo = problem['VesselCargo']
    solution = np.append(solution, [0])
    ZeroIndex = np.array(np.where(solution == 0)[0], dtype=int)
    feasibility = True
    tempidx = 0
    status = 'Feasible'
    for i in range(num_vehicles): 
        currentVPlan = solution[tempidx:ZeroIndex[i]]
        currentVPlan = currentVPlan - 1
        NoDoubleCallOnVehicle = len(currentVPlan)
        tempidx = ZeroIndex[i] + 1
        if NoDoubleCallOnVehicle > 0:

            if len(currentVPlan) > 0:                          # same guard as before
                err = route_feasible_nb(
                    currentVPlan.astype(np.int32),             # route_idx
                    Cargo,                                     # 2-D
                    TravelTime[i],                             # 2-D for this vessel
                    FirstTravelTime[i],                        # 1-D
                    VesselCapacity[i],                         # scalar
                    LoadingTime[i],                            # 1-D
                    UnloadingTime[i],                          # 1-D
                    VesselCargo[i]                             # 1-D compat mask
                )
                if err == 1:
                    return False, 'incompatible vessel and cargo'
                if err == 2:
                    return False, 'Capacity exceeded'
                if err == 3:
                    return False, 'Time window exceeded'

    return feasibility, status


@nb.njit(nogil=True)
def route_cost_nb(route_idx,
                  travel_cost,    # 2-D matrix for this vehicle
                  first_cost,     # 1-D “depot→first pickup” cost
                  port_cost,      # 1-D “handling” cost per call (pickup+del combined)
                  cargo):         # full Cargo 2-D array
    """
    Returns travel + port‐handling cost for one vehicle’s route.
    Correctly tracks pickups vs. deliveries by a seen[] boolean array.
    """
    total = 0.0
    n = route_idx.size
    if n == 0:
        return 0.0

    # typed boolean array: False → not yet picked, True → picked but not yet delivered
    seen = np.zeros(cargo.shape[0], dtype=np.bool_)

    # 1) First leg: depot → first pickup
    cid0 = route_idx[0]
    p0   = int(cargo[cid0, 0] - 1)    # pickup port index (0-based)
    total += first_cost[p0]
    total += port_cost[cid0] * 0.5    # half at pickup, half at delivery
    seen[cid0] = True
    prev_port = p0

    # 2) Remaining legs
    for k in range(1, n):
        cid = route_idx[k]
        if not seen[cid]:
            # pickup
            port_cur = int(cargo[cid, 0] - 1)
            seen[cid] = True
        else:
            # delivery
            port_cur = int(cargo[cid, 1] - 1)
            seen[cid] = False

        # sail from prev_port → port_cur
        total += travel_cost[prev_port, port_cur]

        # port handling cost
        total += port_cost[cid] * 0.5

        prev_port = port_cur

    return total



def cost_function(Solution, problem):
    """
    :param Solution: flat array of calls (0 = separator)
    :param problem: dict from load_problem with keys:
         'n_vehicles', 'Cargo', 'TravelCost', 'FirstTravelCost', 'PortCost'
    :return: Total cost = sum over vehicles of (travel + port) + not-transport penalty
    """
    num_vehicles    = problem['n_vehicles']
    Cargo           = problem['Cargo']
    TravelCost      = problem['TravelCost']
    FirstTravelCost = problem['FirstTravelCost']
    PortCost        = problem['PortCost']

    # We'll accumulate per-vehicle travel+port cost here
    RouteTravelCost = np.zeros(num_vehicles, dtype=np.float64)
    NotTransportCost = 0.0

    # Append a dummy separator so we can grab the last segment as well
    sol = np.append(Solution, 0)
    zeros = np.where(sol == 0)[0]
    start = 0

    # Loop over vehicles 0..num_vehicles (the last block is the dummy route)
    for i, z in enumerate(zeros):
        block = sol[start:z] - 1      # zero-based call IDs
        start = z + 1

        if i < num_vehicles:
            if block.size > 0:
                idx = block.astype(np.int32)
                # Fast Numba: travel + port costs
                RouteTravelCost[i] = route_cost_nb(
                    idx,
                    TravelCost[i],
                    FirstTravelCost[i],
                    PortCost[i],
                    Cargo
                )
        else:
            # dummy route: penalty for unserved calls
            NotTransportCost = np.sum(Cargo[block, 3]) * 0.5

    return NotTransportCost + RouteTravelCost.sum()
