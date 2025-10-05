import random
import sys
import numpy as np
import numba as nb
from utils import load_problem, cost_function, feasibility_check, route_feasible_nb, route_cost_nb

# REMOVAL FUNCTIONS
def n_random_removal(solution, problem, n):
    routes = []
    current = []
    for _ in solution: 
        if _ != 0:
            current.append(_)
        else:
            routes.append(current)
            current = []
    routes.append(current)

    unique_calls = list(set([x for r in routes for x in r]))

    n_remove = min(n, len(unique_calls))
    selected_calls = random.sample(unique_calls, n_remove)
    random.shuffle(selected_calls)

    updated_routes = [[x for x in r if x not in selected_calls] for r in routes]
    

    return updated_routes, selected_calls

def most_expensive_call_removal(solution, problem, n):
    """
    Identify the |n| calls whose *current* presence increases the total
    objective the most (marginal route cost) and remove them.

    If n is None we default to ceil(0.20 * #distinct calls in the solution).
    """
    incumbent_cost = cost_function(solution, problem)

    # Split into routes
    routes, curr = [], []
    for x in solution:
        if x:
            curr.append(x)
        else:
            routes.append(curr)
            curr = []
    routes.append(curr)

    unique_calls = list(set(x for r in routes for x in r))

    # --- compute marginal cost of every call -----------------------------
    marginal = {}
    for call in unique_calls:
        # build a “solution minus this call” version
        reduced = [c for c in solution if c != call]
        # keep sequence structure – we *don’t* add it to dummy, we just drop it
        cost_without = cost_function(reduced, problem)
        marginal[call] = incumbent_cost - cost_without

    # Pick the n largest contributors
    removed_calls = sorted(unique_calls, key=lambda c: marginal[c],reverse=True)[:n]

    # Remove them from every vehicle route
    new_routes = [[c for c in r if c not in removed_calls] for r in routes]

    return new_routes, removed_calls

def route_removal(solution, problem, n_routes=1):
    """
    Remove all calls from `n_routes` full vehicle routes.
    Returns (routes with calls removed, list of removed calls).
    """

    routes = []
    route = []
    for call in solution:
        if call == 0:
            routes.append(route)
            route = []
        else:
            route.append(call)
    routes.append(route)

    # Exclude dummy vehicle
    vehicle_indices = list(range(len(routes) - 1))
    selected = random.sample(vehicle_indices, min(n_routes, len(vehicle_indices)))

    removed_calls = []
    for v in selected:
        removed_calls.extend(routes[v])
        routes[v] = []

    return routes, removed_calls

# INSERTION FUNCTIONS
def greedy_insertion(routes, removed_calls, compatible, problem):
    # Unpack problem data
    Cargo            = problem["Cargo"]
    TravelCost       = problem["TravelCost"]
    FirstTravelCost  = problem["FirstTravelCost"]
    PortCost         = problem["PortCost"]
    capacities       = problem["VesselCapacity"]

    # Map each call to its cargo size
    cargo_size = {i+1: Cargo[i, 2] for i in range(len(Cargo))}

    # Build a NumPy array for Numba helpers
    cargo_sizes_arr = np.zeros(len(Cargo) + 1, dtype=np.int32)
    for cid, sz in cargo_size.items():
        cargo_sizes_arr[cid] = sz

    # 1) Precompute per-vehicle route costs
    nveh = len(routes) - 1  # last route is the dummy
    route_costs = []
    for v in range(nveh):
        idx = np.array(routes[v], dtype=np.int32)
        route_costs.append(
            route_cost_nb(idx,
                          TravelCost[v],
                          FirstTravelCost[v],
                          PortCost[v],
                          Cargo)
        )

    # 2) Precompute dummy penalty (calls left in the dummy route)
    dummy_idx     = np.array(routes[-1], dtype=np.int32) - 1
    dummy_penalty = np.sum(Cargo[dummy_idx, 3]) * 0.5

    # 3) Total incumbent cost
    incumbent_cost = sum(route_costs) + dummy_penalty

    # 4) Shuffle removal order
    random.shuffle(removed_calls)

    # 5) Build load traces for fast capacity filtering
    traces = [
        build_load_trace_nb(np.array(r, dtype=np.int32), cargo_sizes_arr)
        for r in routes[:-1]
    ]

    fallback = 0

    # 6) Main loop: try to re-insert each removed call
    for call in removed_calls:
        size           = cargo_size[call]
        best_cost      = float("inf")
        best_rts       = None
        best_v         = None
        best_route_cost = None
        best_dummy_pen   = None

        # Try every compatible vehicle
        for v in compatible.get(call, []):
            route = routes[v]
            n     = len(route)

            # All (pickup,delivery) positions
            positions = [(p, d)
                         for p in range(n+1)
                         for d in range(p+1, n+2)]

            # Filter out those that would exceed capacity
            feasible_pos = [
                pos for pos in positions
                if capacity_ok_nb(traces[v], pos[0], pos[1],
                                  size, capacities[v])
            ]
            if not feasible_pos:
                continue

            # Sample at most 10 capacity-feasible spots
            sampled = random.sample(feasible_pos,
                                    min(10, len(feasible_pos)))

            for p, d in sampled:
                # Build candidate routes
                tmp_routes = [list(r) for r in routes]
                tmp_routes[v].insert(p, call)
                tmp_routes[v].insert(d, call)

                # Flat for feasibility check
                flat = []
                for i, rt in enumerate(tmp_routes):
                    flat.extend(rt)
                    if i < len(tmp_routes)-1:
                        flat.append(0)

                if not feasibility_check(flat, problem)[0]:
                    continue

                # --- incremental cost update ---
                # New cost for vehicle v
                new_idx    = np.array(tmp_routes[v], dtype=np.int32)
                new_v_cost = route_cost_nb(new_idx,
                                           TravelCost[v],
                                           FirstTravelCost[v],
                                           PortCost[v],
                                           Cargo)

                # Candidate total cost
                c = incumbent_cost - route_costs[v] + new_v_cost

                if c < best_cost:
                    best_cost        = c
                    best_rts         = tmp_routes
                    best_v           = v
                    best_route_cost  = new_v_cost
                    best_dummy_pen   = dummy_penalty

        # Apply the best insertion (if any)
        if best_rts is not None:
            routes          = best_rts
            # Update load trace for that vehicle
            traces[best_v]  = build_load_trace_nb(
                                  np.array(routes[best_v], dtype=np.int32),
                                  cargo_sizes_arr
                              )
            # Update our cost bookkeeping
            route_costs[best_v] = best_route_cost
            incumbent_cost      = best_cost
            dummy_penalty       = best_dummy_pen
        else:
            # No feasible insertion → fallback to dummy route
            routes[-1].extend([call, call])
            # Recompute dummy penalty
            dummy_idx     = np.array(routes[-1], dtype=np.int32) - 1
            dummy_penalty = np.sum(Cargo[dummy_idx, 3]) * 0.5
            incumbent_cost = sum(route_costs) + dummy_penalty
            fallback      += 1

    return routes, fallback

def slightly_greedy_insertion(routes, removed_calls, compatible, problem, top_k=3):
    Cargo            = problem["Cargo"]
    TravelCost       = problem["TravelCost"]
    FirstTravelCost  = problem["FirstTravelCost"]
    PortCost         = problem["PortCost"]
    capacities       = problem["VesselCapacity"]

    cargo_size = {i+1: Cargo[i, 2] for i in range(len(Cargo))}

    cargo_sizes_arr = np.zeros(len(Cargo) + 1, dtype=np.int32)
    for cid, sz in cargo_size.items():
        cargo_sizes_arr[cid] = sz

    # 1) Precompute per-vehicle route costs
    nveh = len(routes) - 1
    route_costs = []
    for v in range(nveh):
        idx = np.array(routes[v], dtype=np.int32)
        route_costs.append(
            route_cost_nb(idx,
                          TravelCost[v],
                          FirstTravelCost[v],
                          PortCost[v],
                          Cargo)
        )

    # 2) Dummy penalty
    dummy_idx     = np.array(routes[-1], dtype=np.int32) - 1
    dummy_penalty = np.sum(Cargo[dummy_idx, 3]) * 0.5
    incumbent_cost = sum(route_costs) + dummy_penalty

    # 3) Load traces
    traces = [
        build_load_trace_nb(np.array(r, dtype=np.int32), cargo_sizes_arr)
        for r in routes[:-1]
    ]

    fallback = 0
    random.shuffle(removed_calls)

    for call in removed_calls:
        size = cargo_size[call]
        feasible = []

        for v in compatible.get(call, []):
            route = routes[v]
            n     = len(route)

            positions = [(p, d)
                         for p in range(n + 1)
                         for d in range(p + 1, n + 2)]

            feasible_pos = [pos for pos in positions
                            if capacity_ok_nb(traces[v], pos[0], pos[1],
                                              size, capacities[v])]

            if not feasible_pos:
                continue

            sampled = random.sample(feasible_pos, min(10, len(feasible_pos)))

            for p, d in sampled:
                tmp_routes = [list(r) for r in routes]
                tmp_routes[v].insert(p, call)
                tmp_routes[v].insert(d, call)

                flat = []
                for i, r in enumerate(tmp_routes):
                    flat.extend(r)
                    if i < len(tmp_routes) - 1:
                        flat.append(0)

                if feasibility_check(flat, problem)[0]:
                    idx_new = np.array(tmp_routes[v], dtype=np.int32)
                    new_v_cost = route_cost_nb(idx_new,
                                               TravelCost[v],
                                               FirstTravelCost[v],
                                               PortCost[v],
                                               Cargo)
                    c = incumbent_cost - route_costs[v] + new_v_cost
                    feasible.append((c, tmp_routes, v, new_v_cost, dummy_penalty))

        if feasible:
            feasible.sort(key=lambda x: x[0])
            c, routes, v_chosen, new_v_cost, dummy_penalty = random.choice(feasible[:top_k])
            traces[v_chosen] = build_load_trace_nb(
                np.array(routes[v_chosen], dtype=np.int32),
                cargo_sizes_arr
            )
            route_costs[v_chosen] = new_v_cost
            incumbent_cost = c
        else:
            routes[-1].extend([call, call])
            dummy_idx = np.array(routes[-1], dtype=np.int32) - 1
            dummy_penalty = np.sum(Cargo[dummy_idx, 3]) * 0.5
            incumbent_cost = sum(route_costs) + dummy_penalty
            fallback += 1

    return routes, fallback

def greedy_insertion_least_loaded(routes, removed_calls, compatible, problem):
    Cargo       = problem["Cargo"]
    capacities  = problem["VesselCapacity"]
    cargo_size  = {i + 1: Cargo[i, 2] for i in range(len(Cargo))}

    cargo_sizes_arr = np.zeros(len(Cargo) + 1, dtype=np.int32)
    for cid, sz in cargo_size.items():
        cargo_sizes_arr[cid] = sz

    traces = [
        build_load_trace_nb(np.array(r, dtype=np.int32), cargo_sizes_arr)
        for r in routes[:-1]
    ]

    route_costs = []
    for v in range(len(routes) - 1):
        idx = np.array(routes[v], dtype=np.int32)
        route_costs.append(route_cost_nb(
            idx, problem["TravelCost"][v],
            problem["FirstTravelCost"][v],
            problem["PortCost"][v],
            Cargo
        ))

    dummy_calls = np.array(routes[-1], dtype=np.int32) - 1
    dummy_penalty = np.sum(Cargo[dummy_calls, 3]) * 0.5
    incumbent_cost = sum(route_costs) + dummy_penalty
    fallback = 0

    for call in removed_calls:
        size = cargo_size[call]
        best_cost = float("inf")
        best_rts = None
        best_v = None
        best_route_cost = None
        best_dummy_pen = None

        vehicle_loads = get_least_loaded_vehicles(routes, cargo_size)
        sorted_vehicles = sorted(
            compatible.get(call, []),
            key=lambda v: vehicle_loads[v]
        )

        for v in sorted_vehicles:
            route = routes[v]
            n = len(route)
            positions = [(p, d) for p in range(n + 1) for d in range(p + 1, n + 2)]
            feasible_pos = [pos for pos in positions
                            if capacity_ok_nb(traces[v], pos[0], pos[1],
                                              size, capacities[v])]

            sampled = random.sample(feasible_pos, min(10, len(feasible_pos))) if feasible_pos else []

            for p, d in sampled:
                tmp_routes = [list(r) for r in routes]
                tmp_routes[v].insert(p, call)
                tmp_routes[v].insert(d, call)

                flat = []
                for i, r in enumerate(tmp_routes):
                    flat.extend(r)
                    if i < len(tmp_routes) - 1:
                        flat.append(0)

                if not feasibility_check(flat, problem)[0]:
                    continue

                new_v_cost = route_cost_nb(
                    np.array(tmp_routes[v], dtype=np.int32),
                    problem["TravelCost"][v],
                    problem["FirstTravelCost"][v],
                    problem["PortCost"][v],
                    Cargo
                )

                c = incumbent_cost - route_costs[v] + new_v_cost
                if c < best_cost:
                    best_cost = c
                    best_rts = tmp_routes
                    best_v = v
                    best_route_cost = new_v_cost
                    best_dummy_pen = dummy_penalty

        if best_rts is not None:
            routes = best_rts
            traces[best_v] = build_load_trace_nb(
                np.array(routes[best_v], dtype=np.int32),
                cargo_sizes_arr
            )
            route_costs[best_v] = best_route_cost
            incumbent_cost = best_cost
            dummy_penalty = best_dummy_pen
        else:
            routes[-1].extend([call, call])
            dummy_calls = np.array(routes[-1], dtype=np.int32) - 1
            dummy_penalty = np.sum(Cargo[dummy_calls, 3]) * 0.5
            incumbent_cost = sum(route_costs) + dummy_penalty
            fallback += 1

    return routes, fallback


# OPERATORS

    n = random.choice([round(n_calls * .4) ,round(n_calls*.3)])

    routes, removed_calls = n_random_removal(solution, problem, n)


    updated_routes, fallback_count = greedy_insertion(routes, removed_calls, compatible, problem)

    new_solution = []
    for i, route in enumerate(updated_routes):
        new_solution.extend(route)
        if i < len(updated_routes) - 1:
            new_solution.append(0)
    return new_solution, fallback_count

# OPERATORS
def operator3_random_removal_slightly_greedy_insertion(solution, problem, compatible, n_calls):
    n = random.choice([ round(n_calls * .4) ,round(n_calls*.3)])
    routes, removed_calls = n_random_removal(solution, problem, n)

    updated_routes, fallback_count = slightly_greedy_insertion(routes, removed_calls, compatible, problem, top_k=5)

    new_solution = []
    for i, route in enumerate(updated_routes):
        new_solution.extend(route)
        if i < len(updated_routes) - 1:
            new_solution.append(0)

    return new_solution, fallback_count

def operator9_expensive_call_removal_greedy_insertion(solution, problem, compatible, n_calls):

    n = random.choice([ round(n_calls * .4) ,round(n_calls*.3)])

    routes, removed = most_expensive_call_removal(solution, problem, n)
    routes, fallback = greedy_insertion(routes, removed, compatible, problem)

    new_solution = []
    for i, r in enumerate(routes):
        new_solution.extend(r)
        if i < len(routes) - 1:
            new_solution.append(0)
    return new_solution, fallback

def operator10_expensive_call_removal_slightly_greedy_insertion(solution, problem, compatible, n_calls):
    n = random.choice([ round(n_calls * .4) ,round(n_calls*.3)])

    routes, removed = most_expensive_call_removal(solution, problem, n)
    routes, fallback = slightly_greedy_insertion(routes, removed, compatible, problem)

    new_solution = []
    for i, r in enumerate(routes):
        new_solution.extend(r)
        if i < len(routes) - 1:
            new_solution.append(0)
    return new_solution, fallback

def operator13_route_removal_slightly_greedy_insertion(solution, problem, compatible, n_calls):
    routes, removed_calls = route_removal(solution, problem, n_routes=1)

    routes, fallback = slightly_greedy_insertion(routes, removed_calls, compatible, problem, top_k=5)

    new_solution = []
    for i, r in enumerate(routes):
        new_solution.extend(r)
        if i < len(routes) - 1:
            new_solution.append(0)
    return new_solution, fallback


# HELPER FUNCTIONS
def compatible_calls_vehicles(problem):
    n_calls = problem['n_calls']
    n_vehicles = problem['n_vehicles']
    VesselCargo = problem["VesselCargo"] #For call and vehicle compatibility

    calls = list(range(1, n_calls + 1))
    compatible_call_vehicle = {
        call: np.where(VesselCargo[:, call - 1] == 1)[0].tolist() for call in calls
    }
    return compatible_call_vehicle

def initial_solution(problem):
    n_calls = problem['n_calls']
    n_vehicles = problem['n_vehicles']

    solution = [0] * n_vehicles

    for call in range(1, n_calls + 1):
        solution.append(call)
        solution.append(call)

    return solution

def escape_operator(solution, problem, compatible, removal_func, insertion_func, removal_count, rounds=40):
    routes = None

    for _ in range(rounds):
        routes, removed = removal_func(solution, problem, removal_count)
        routes, fallback = insertion_func(routes, removed, compatible, problem, top_k = 5)
        
        # Rebuild flat solution to feed back in for next removal
        solution = []
        for i, route in enumerate(routes):
            solution.extend(route)
            if i < len(routes) - 1:
                solution.append(0)

    return solution

def get_least_loaded_vehicles(routes, cargo_sizes):
    loads = []
    for route in routes[:-1]:
        load = 0
        picked = set()
        for call in route:
            if call not in picked:
                load += cargo_sizes[call]
                picked.add(call)
            else:
                load -= cargo_sizes[call]
        loads.append(load)
    return loads

@nb.njit(nogil=True)
def build_load_trace_nb(route, cargo_sizes):
    picked = set()
    load   = 0
    trace  = [0]
    for call in route:
        if call not in picked:
            load += cargo_sizes[call]
            picked.add(call)
        else:
            load -= cargo_sizes[call]
        trace.append(load)
    return trace


@nb.njit(nogil=True)
def capacity_ok_nb(trace, p, d, add_load, capacity):
    if p >= d:
        return False
    m = 0
    for k in range(p, d):
        if trace[k] > m:
            m = trace[k]
    return m + add_load <= capacity

# WEIGHTS AND SCORE
def roulette_selection(weights):
    total = sum(weights.values())
    probs = [weights[op] / total for op in weights]
    return np.random.choice(list(weights.keys()), p=probs)

def evaluate_solution_and_score(incumbent, incumbent_cost, new_solution, new_cost, best_cost, operator, scores, usage, problem):
    improved = False

    if incumbent == new_solution: 
        usage[operator] += 1
        return True, False

    feas, _ = feasibility_check(new_solution, problem)

    if not feas:
        return False, False 

    if new_cost < best_cost:
        scores[operator] += 4
        improved = True
    elif new_cost < incumbent_cost:
        scores[operator] += 2
    elif new_solution != incumbent:
        scores[operator] += 1

    usage[operator] += 1

    return feas, improved

def update_operator_weights(weights, scores, usage, r):
    for op in weights:
        if usage[op] > 0:
            avg_score = scores[op] / usage[op]
            weights[op] = (1 - r) * weights[op] + r * avg_score
        scores[op] = 0.0
        usage[op] = 0.0
    return weights

def duek_acceptance_criteria(cur_iter, max_iter, best_cost, new_cost, new_solution, incumbent, incumbent_cost):
    D = 0.2 * ((max_iter - cur_iter)/max_iter) * best_cost
    if new_cost <= best_cost + D:
        incumbent = new_solution
        incumbent_cost = new_cost


    return incumbent, incumbent_cost


#SIMULATED ANNEALING
def adaptive_simulated_annealing(initialsol, problem, operators, max_iter=10000, segment_size=500, r=0.2, escape_threshold=500):
    n_calls = problem['n_calls']
    incumbent = initialsol
    best_solution = initialsol
    best_cost = cost_function(initialsol, problem)

    incumbent_cost = best_cost
    compatible = compatible_calls_vehicles(problem)

    iter_log      = [] 

    op_funcs = [op for _, op, _ in operators]
    weights = {op: w for _, op, w in operators}
    scores = {op: 0.0 for op in op_funcs}
    usage = {op: 0.0 for op in op_funcs}
    operator_calls = {op: 0 for op in op_funcs}
    infeasible_by_operator = {op: 0 for op in op_funcs}
    fallback_by_operator = {op: 0 for op in op_funcs}

    stagnation_counter = 0
    total_stagnation = 0
    hit_counter = 0

    for iter in range(max_iter):
        operator = roulette_selection(weights)
        operator_calls[operator] += 1

        new_solution, fallback_count = operator(incumbent, problem, compatible, n_calls)
        fallback_by_operator[operator] += fallback_count
                
        new_cost = cost_function(new_solution, problem)

        feas, improved = evaluate_solution_and_score(incumbent, incumbent_cost, new_solution, new_cost, best_cost, operator, scores, usage, problem)

        if feas and improved:
            best_solution = new_solution
            best_cost = new_cost
            stagnation_counter = 0
            hit_counter += 1
        elif feas and new_cost < incumbent_cost:
            incumbent = new_solution
            incumbent_cost = new_cost
            stagnation_counter = 0
        elif feas:
            incumbent, incumbent_cost = duek_acceptance_criteria(iter, max_iter, best_cost, new_cost, new_solution, incumbent, incumbent_cost)
            stagnation_counter += 1
        else:
            infeasible_by_operator[operator] += 1
            stagnation_counter += 1


        if (iter + 1) % segment_size == 0:
            weights = update_operator_weights(weights, scores, usage, r)

        if stagnation_counter >= escape_threshold:
            removal_count = random.choice([round(n_calls * .60)])
            incumbent = escape_operator(incumbent, problem, compatible, n_random_removal, slightly_greedy_insertion, removal_count)
            incumbent_cost = cost_function(incumbent, problem)
            stagnation_counter = 0
            total_stagnation += 1

        if (iter + 1) % 100 == 0:
            iter_log.append((iter + 1, best_cost, incumbent_cost, stagnation_counter))



    feas, _ = feasibility_check(best_solution, problem)
    if not feas:
        print("Infeasible solution generated by AS")
        sys.exit(1)
        return initialsol, cost_function(initialsol, problem), operator_calls, total_stagnation, iter_log

    return (best_solution, best_cost, operator_calls, total_stagnation, iter_log)

solution = [4, 4, 23, 23, 11, 11, 7, 7, 18, 18, 0, 9, 14, 9, 14, 27, 27, 22, 22, 0, 19, 19, 24, 24, 13, 13, 25, 25, 31, 31, 0, 34, 15, 15, 30, 34, 30, 33, 33, 5, 5, 2, 2, 29, 29, 20, 20, 0, 8, 17, 35, 8, 17, 35, 26, 32, 32, 26, 0, 16, 16, 1, 3, 3, 21, 28, 28, 21, 1, 0, 12, 12, 10, 10, 0, 6, 6]
problem = load_problem("/Users/leon/Library/CloudStorage/OneDrive-UniversityofBergen/8.Semester/Metaheuristikker/Algorithm/Data_Files/Call_35_Vehicle_7.txt")
cost = cost_function(solution, problem)
feas, _ = feasibility_check(solution, problem)
print("Cost:", cost)
print("Feasibility:", feas)