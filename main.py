import numpy as np
import random
import heapq
import math
import matplotlib.pyplot as plt
import time

# ---------------- Maze Generation ---------------- #
def create_maze(dim=21, min_sep=8):
    """Generates a maze using DFS backtracking. Returns grid, start, goal."""
    if dim % 2 == 0:
        dim += 1  # ensure odd dimension
    grid = np.ones((dim, dim), dtype=int)

    def carve(x, y):
        directions = [(2,0), (-2,0), (0,2), (0,-2)]
        random.shuffle(directions)
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 < nx < dim-1 and 0 < ny < dim-1 and grid[nx][ny] == 1:
                grid[x + dx//2][y + dy//2] = 0
                grid[nx][ny] = 0
                carve(nx, ny)

    start_cell = (random.randrange(1, dim, 2), random.randrange(1, dim, 2))
    grid[start_cell] = 0
    carve(*start_cell)

    free_positions = [(i,j) for i in range(dim) for j in range(dim) if grid[i][j]==0]

    while True:
        start_pos = random.choice(free_positions)
        goal_pos = random.choice([c for c in free_positions if c != start_pos])
        dist = abs(start_pos[0]-goal_pos[0]) + abs(start_pos[1]-goal_pos[1])
        if dist >= min_sep:
            break

    return grid, start_pos, goal_pos

# ---------------- Heuristics ---------------- #
def manhattan_distance(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def euclidean_distance(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def diagonal_distance(a, b):
    return max(abs(a[0]-b[0]), abs(a[1]-b[1]))

# ---------------- A* Algorithm ---------------- #
def a_star_search(grid, start, goal, heuristic_fn):
    rows, cols = grid.shape
    open_list = []
    heapq.heappush(open_list, (0 + heuristic_fn(start, goal), 0, start))
    parents = {}
    g_values = {start: 0}
    nodes_explored = 0

    while open_list:
        _, g_cost, current = heapq.heappop(open_list)
        nodes_explored += 1

        if current == goal:
            path = []
            while current in parents:
                path.append(current)
                current = parents[current]
            path.append(start)
            path.reverse()
            return path, nodes_explored

        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            neighbor = (current[0]+dx, current[1]+dy)
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols:
                if grid[neighbor] == 1:
                    continue
                new_g = g_values[current] + 1
                if neighbor not in g_values or new_g < g_values[neighbor]:
                    g_values[neighbor] = new_g
                    f_score = new_g + heuristic_fn(neighbor, goal)
                    heapq.heappush(open_list, (f_score, new_g, neighbor))
                    parents[neighbor] = current

    return None, nodes_explored

# ---------------- Experiment Runner ---------------- #
def evaluate_heuristics(grid, start, goal, heuristic_dict):
    results = []
    for name, func in heuristic_dict.items():
        t0 = time.perf_counter()
        path, nodes = func['algorithm'](grid, start, goal, func['heuristic'])
        t1 = time.perf_counter()
        results.append({
            'name': name,
            'path': path,
            'nodes': nodes,
            'time': t1 - t0,
            'length': len(path) if path else None
        })
    return results

# ---------------- Visualization ---------------- #
def show_grid(grid, start, goal, path=None, title=""):
    plt.imshow(grid, cmap='Greys', origin='upper')
    plt.scatter(start[1], start[0], c='green', s=100, label='Start')
    plt.scatter(goal[1], goal[0], c='red', s=100, label='Goal')
    if path:
        px, py = zip(*path)
        plt.plot([y for y in py], [x for x in px], c='blue', linewidth=2, label='Path')
    plt.title(title)
    plt.legend()
    plt.show()

def plot_results(results):
    names = [r['name'] for r in results]
    times = [r['time'] for r in results]
    nodes = [r['nodes'] for r in results]
    lengths = [r['length'] if r['length'] else 0 for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(18,5))

    # Execution Time
    axes[0].bar(names, times)
    axes[0].set_title('Execution Time')
    axes[0].set_ylabel('Seconds (s)')
    min_time = min(times)
    axes[0].set_ylim(min_time*0.95, max(times)*1.05)

    # Nodes Expanded
    axes[1].bar(names, nodes)
    axes[1].set_title('Nodes Expanded')
    axes[1].set_ylabel('Nodes')
    min_nodes = min(nodes)
    axes[1].set_ylim(min_nodes - 1, max(nodes)*1.05)

    # Path Length
    axes[2].bar(names, lengths)
    axes[2].set_title('Path Length')
    axes[2].set_ylabel('Steps')
    min_length = min(lengths)
    axes[2].set_ylim(min_length - 1, max(lengths)*1.05)

    plt.tight_layout()
    plt.show()

# ---------------- Main Execution ---------------- #
if __name__ == "__main__":
    # Parameters
    GRID_SIZE = 51
    MIN_DIST = 30

    maze, start_cell, goal_cell = create_maze(GRID_SIZE, MIN_DIST)
    print(f"Start: {start_cell}, Goal: {goal_cell}")

    heuristics = {
        "Manhattan": {"heuristic": manhattan_distance, "algorithm": a_star_search},
        "Euclidean": {"heuristic": euclidean_distance, "algorithm": a_star_search},
        "Diagonal": {"heuristic": diagonal_distance, "algorithm": a_star_search}
    }

    # Run experiment
    results = evaluate_heuristics(maze, start_cell, goal_cell, heuristics)

    # Show each heuristic path
    for r in results:
        title = f"{r['name']} | Time: {r['time']:.12e}s | Nodes: {r['nodes']} | Path Len: {r['length']}"
        show_grid(maze, start_cell, goal_cell, r['path'], title)

    # Show comparative graphs
    plot_results(results)
