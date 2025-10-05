import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from utils import load_problem
from Functions import (
    initial_solution,
    operator3_random_removal_slightly_greedy_insertion,
    operator9_expensive_call_removal_greedy_insertion,
    operator10_expensive_call_removal_slightly_greedy_insertion,
    operator13_route_removal_slightly_greedy_insertion,
    adaptive_simulated_annealing,
)

operators = [
    ("Random+SlightlyGreedy", operator3_random_removal_slightly_greedy_insertion, 1.0),
    ("ExpensiveCall+Greedy", operator9_expensive_call_removal_greedy_insertion, 2.0),
    ("ExpensiveCall+SlightlyGreedy", operator10_expensive_call_removal_slightly_greedy_insertion, 2.0),
    ("RouteRemoval+SlightlyGreedy", operator13_route_removal_slightly_greedy_insertion, 1.0),
]

problems = [
    # "/Users/leon/Library/CloudStorage/OneDrive-UniversityofBergen/8.Semester/Metaheuristikker/Algorithm/Data_Files/Call_7_Vehicle_3.txt",
    # "/Users/leon/Library/CloudStorage/OneDrive-UniversityofBergen/8.Semester/Metaheuristikker/Algorithm/Data_Files/Call_18_Vehicle_5.txt",
    "/Users/leon/Library/CloudStorage/OneDrive-UniversityofBergen/8.Semester/Metaheuristikker/Algorithm/Data_Files/Call_35_Vehicle_7.txt",
    # "/Users/leon/Library/CloudStorage/OneDrive-UniversityofBergen/8.Semester/Metaheuristikker/Algorithm/Data_Files/Call_80_Vehicle_20.txt",
    # "/Users/leon/Library/CloudStorage/OneDrive-UniversityofBergen/8.Semester/Metaheuristikker/Algorithm/Data_Files/Call_130_Vehicle_40.txt",
]

runs_per_instance = 3               
max_workers = None                    


def solve_instance(problem_path: str):
    t0 = time.time()
    import os, datetime, pathlib
    name = pathlib.Path(problem_path).name
    print(f"[{datetime.datetime.now():%H:%M:%S}]  "
          f"PID {os.getpid():>6}  →  solving {name}")
    problem = load_problem(problem_path)
    problem["name"] = Path(problem_path).stem  # for logging convenience

    initial_sol = initial_solution(problem)

    best_overall_solution = None
    best_overall_cost = float("inf")
    runtimes = []
    costs = []
    operator_map = {op: name for name, op, _ in operators}
    total_operator_usage = {name: 0 for name, _, _ in operators}

    for _ in range(runs_per_instance):
        run_start = time.time()
        best_solution, best_cost, operator_calls, _stagn, _ = adaptive_simulated_annealing(
            initialsol=initial_sol,
            problem=problem,
            operators=operators,
        )
        run_end = time.time()

        runtimes.append(run_end - run_start)
        costs.append(best_cost)

        for op, cnt in operator_calls.items():
            total_operator_usage[operator_map[op]] += cnt

        if best_cost < best_overall_cost:
            best_overall_cost = best_cost
            best_overall_solution = best_solution

    summary = {
        "problem": problem_path,
        "best_cost": best_overall_cost,
        "avg_cost": sum(costs) / len(costs),
        "avg_runtime": sum(runtimes) / len(runtimes),
        "best_solution": best_overall_solution,
        "operator_usage": total_operator_usage,
        "wallclock": time.time() - t0,
    }
    print(f"[{datetime.datetime.now():%H:%M:%S}]  "
        f"PID {os.getpid():>6}  ←  finish  {name}   "
        f"| best = {best_overall_cost:,.0f}   "
        f"| {summary['wallclock']:.1f} s")
    return summary

def main():
    results = []

    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = {exe.submit(solve_instance, p): p for p in problems}
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            print("-" * 80)
            print(f"Finished {Path(res['problem']).name} | best={res['best_cost']:.2f} | time={res['wallclock']:.1f}s")
            print(f" Best solution: {res['best_solution']}")



if __name__ == "__main__":
    main()
