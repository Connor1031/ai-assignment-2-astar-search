import heapq
import time
import math
ENDGOAL = ((1, 2, 3), (4, 5, 6), (7, 8, 0))

def GoalTest(state):
    return state == ENDGOAL

def find_blank(state):
    # function to find the (row, col) of the blank tile (0).
    for r in range(3):
        for c in range(3):
            if state[r][c] == 0:
                return (r, c)
    return None

def Actions(state):
    actions = []
    r, c = find_blank(state)
    if r > 0: actions.append('UP')
    if r < 2: actions.append('DOWN')
    if c > 0: actions.append('LEFT')
    if c < 2: actions.append('RIGHT')
    return actions

def Transition(state, action):
    r, c = find_blank(state)
    new_state_list = [list(row) for row in state]

    if action == 'UP': new_r, new_c = r - 1, c
    elif action == 'DOWN': new_r, new_c = r + 1, c
    elif action == 'LEFT': new_r, new_c = r, c - 1
    elif action == 'RIGHT': new_r, new_c = r, c + 1
    
    new_state_list[r][c], new_state_list[new_r][new_c] = new_state_list[new_r][new_c], new_state_list[r][c]
    
    return tuple(tuple(row) for row in new_state_list)

def StepCost(state, action, next_state):
    return 1

#Heuristics

def h0_ucs(state):
    #h0: Uniform Cost Search heuristic. Always returns 0.
    return 0

def h1_misplaced_tiles(state):
    #h1: Misplaced Tiles Heuristic.
    misplaced = 0
    for r in range(3):
        for c in range(3):
            if state[r][c] != ENDGOAL[r][c] and state[r][c] != 0:
                misplaced += 1
    return misplaced

GOAL_POSITIONS = {tile: (r, c) for r, row in enumerate(ENDGOAL) for c, tile in enumerate(row)}

def h2_manhattan_distance(state):
    #h2: Manhattan Distance Heuristic.
    distance = 0
    for r in range(3):
        for c in range(3):
            tile = state[r][c]
            if tile != 0:
                goal_r, goal_c = GOAL_POSITIONS[tile]
                distance += abs(r - goal_r) + abs(c - goal_c)
    return distance

# A* Search Algorithm

def solve(initial_state, heuristic_func):
    start_time = time.time()
    frontier = [(heuristic_func(initial_state), 0, initial_state)]
    best_g = {initial_state: 0}
    nodes_expanded = 0
    nodes_generated = 1
    max_frontier_size = 1

    while frontier:
        if len(frontier) > max_frontier_size:
            max_frontier_size = len(frontier)

        f_cost, g_cost, current_state = heapq.heappop(frontier)
        if g_cost > best_g[current_state]:
            continue
        nodes_expanded += 1

        if GoalTest(current_state):
            end_time = time.time()
            return {
                "cost": g_cost, "nodes_expanded": nodes_expanded,
                "nodes_generated": nodes_generated, "max_frontier_size": max_frontier_size,
                "time": end_time - start_time, "depth": g_cost
            }

        for action in Actions(current_state):
            next_state = Transition(current_state, action)
            nodes_generated += 1
            new_g_cost = g_cost + StepCost(current_state, action, next_state)

            if next_state in best_g and best_g[next_state] <= new_g_cost:
                continue
            
            best_g[next_state] = new_g_cost
            h_cost = heuristic_func(next_state)
            new_f_cost = new_g_cost + h_cost
            heapq.heappush(frontier, (new_f_cost, new_g_cost, next_state))
            
    return None

#setup instances
PUZZLE_INSTANCES = [
    ((1, 2, 3), (4, 5, 6), (7, 8, 0)), # 0
    ((1, 2, 3), (4, 5, 6), (0, 7, 8)), # 2
    ((1, 2, 3), (4, 0, 5), (7, 8, 6)), # 2
    ((1, 3, 0), (4, 2, 5), (7, 8, 6)), # 4
    ((1, 2, 3), (5, 0, 6), (4, 7, 8)), # 4
    ((4, 1, 2), (5, 8, 3), (7, 0, 6)), # 8
    ((2, 3, 5), (1, 4, 6), (7, 0, 8)), # 10
    ((4, 1, 2), (5, 0, 3), (7, 8, 6)), # 12
    ((4, 2, 0), (8, 5, 6), (1, 3, 7)), # 14
    ((1, 8, 2), (0, 4, 3), (7, 6, 5)), # 16
    ((2, 0, 8), (1, 4, 7), (6, 5, 3)), # 18
    ((2, 5, 3), (1, 0, 6), (4, 7, 8)), # 18
    ((7, 2, 4), (5, 0, 6), (8, 3, 1)), # 20
    ((5, 4, 3), (8, 0, 2), (7, 6, 1)), # 22
    ((5, 7, 2), (4, 0, 8), (1, 6, 3)), # 22
    ((8, 7, 1), (6, 0, 2), (5, 4, 3)), # 24
    ((8, 6, 7), (2, 5, 4), (3, 0, 1)), # 26
    ((6, 4, 7), (8, 5, 0), (3, 2, 1)), # 31
    ((0, 1, 2), (3, 4, 5), (6, 7, 8)), # 6
    ((1, 0, 2), (3, 4, 5), (6, 7, 8)), # 5
    ((1, 4, 2), (3, 0, 5), (6, 7, 8)), # 5
    ((1, 4, 2), (0, 3, 5), (6, 7, 8)), # 6
    ((3, 1, 2), (4, 7, 5), (0, 6, 8)), # 10
    ((4, 1, 2), (7, 5, 3), (8, 0, 6)), # 12
    ((5, 1, 7), (2, 6, 3), (4, 0, 8)), # 16
    ((1, 3, 8), (7, 4, 2), (0, 6, 5)), # 20
    ((7, 3, 5), (4, 1, 8), (2, 0, 6)), # 24
    ((8, 2, 7), (3, 4, 0), (5, 1, 6)), # 26
    ((8, 6, 7), (2, 5, 4), (0, 3, 1)), # ~27
    ((6, 4, 7), (8, 0, 5), (3, 2, 1)), # ~30
]

def calculate_b_star(N, d):
    if N == 0 or d == 0: return 0
    return N**(1/d)

# --- Main Execution ---

if __name__ == '__main__':
    heuristics = [
        ("UCS (h=0)", h0_ucs),
        ("A* with Misplaced Tiles (h1)", h1_misplaced_tiles),
        ("A* with Manhattan Distance (h2)", h2_manhattan_distance)
    ]

    all_results = []
    
    print("Running experiments on 30 puzzle instances...")
    
    for i, puzzle in enumerate(PUZZLE_INSTANCES):
        instance_results = {"puzzle_num": i+1}
        for name, h_func in heuristics:
            results = solve(puzzle, h_func)
            if results:
                instance_results[name] = results
        all_results.append(instance_results)
        print(f"  Finished puzzle {i+1}/{len(PUZZLE_INSTANCES)}")

    #printing results
    print("\n--- Experiment Results ---")

    header = "| Puzzle | Depth |"
    for name, _ in heuristics:
        h_short = name.split(' ')[-1].replace(')', '').replace('(', '')
        header += f" Time ({h_short}) | Nodes ({h_short}) | b* ({h_short}) |"
    print(header)
    print("|" + "---|" * (1 + len(heuristics) * 3))

    # Data Rows
    for res in all_results:
        depth = res.get("A* with Manhattan Distance (h2)", {}).get("cost", "N/A")
        row = f"| {res['puzzle_num']:<6} | {depth:<5} |"
        for name, _ in heuristics:
            h_res = res.get(name)
            if h_res and h_res.get('cost', -1) != -1:
                time_val = f"{h_res['time']:.3f}"
                nodes_val = h_res['nodes_expanded']
                b_star = calculate_b_star(nodes_val, depth)
                b_star_val = f"{b_star:.3f}"
                row += f" {time_val:<10} | {nodes_val:<11} | {b_star_val:<10} |"
            else:
                row += " >10min     | >1M         | N/A        |"
        print(row)