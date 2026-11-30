"""Grid search algorithms for Lab 2, Task 1 (path planning).

One search() function covers every method. They differ only in the
priority given to a cell when it is added to the open list:

    random : a random number         -> expand a random open cell
    bfs    : insertion order         -> first in, first out
    dfs    : negative insertion order -> last in, first out
    greedy : h(n)                    -> closest to the goal first
    astar  : g(n) + h(n)             -> cheapest total estimate first

A cell is a tuple (x, y), where x is the column and y is the row of the map.
"""
import heapq
import itertools
import math
import random

OBSTACLE = -1
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left


class PriorityQueue:
    """Min-heap. Equal priorities come out in insertion order."""

    def __init__(self):
        self.elements = []
        self.counter = itertools.count()

    def isEmpty(self):
        return len(self.elements) == 0

    def add(self, item, priority):
        heapq.heappush(self.elements, (priority, next(self.counter), item))

    def remove(self):
        return heapq.heappop(self.elements)[-1]


# ---------------------------------------------------------------- heuristics

def manhattan(cell, goal):
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


def euclidean(cell, goal):
    return math.hypot(cell[0] - goal[0], cell[1] - goal[1])


def wall_ends(grid, row, x):
    """Free columns just left and right of the obstacle run through (x, row)."""
    left = right = x
    while left > 0 and grid[row, left - 1] == OBSTACLE:
        left -= 1
    while right < grid.shape[1] - 1 and grid[row, right + 1] == OBSTACLE:
        right += 1
    return left - 1, right + 1


def make_h_map_heuristic(grid, info):
    """Custom heuristic for the rotated-H map.

    info = [ytop, ybot, wall_x] from generateMap2d_obstacle().
    The rows between ybot and ytop form a band that the vertical wall
    (from column wall_x) splits into a left cup and a right cup.
    To get from one side to the other, a path must:
      1. leave the left cup around the left end of a horizontal wall,
      2. cross the wall column in a row above ytop or below ybot,
      3. enter the right cup around the right end of a horizontal wall.
    Every move is either horizontal or vertical, so the heuristic adds the
    fewest horizontal moves (steps 1 and 3) to the fewest vertical moves
    (step 2). It never overestimates the true cost, so A* stays optimal.
    """
    ytop, ybot, wall_x = info
    top_left, top_right = wall_ends(grid, ytop, wall_x)
    bottom_left, bottom_right = wall_ends(grid, ybot, wall_x)
    left_exit = max(top_left, bottom_left)       # leave the left cup at x <= this
    right_entry = min(top_right, bottom_right)   # enter the right cup at x >= this

    def in_left_cup(x, y):
        return x < wall_x and ybot < y < ytop

    def in_right_cup(x, y):
        return x >= wall_x and ybot < y < ytop

    def h(cell, goal):
        x, y = cell
        gx, gy = goal

        # horizontal moves: x -> a (out of the left cup) -> b (into the right cup) -> gx
        a = min(x, left_exit) if in_left_cup(x, y) and not in_left_cup(gx, gy) else x
        b = max(gx, right_entry) if in_right_cup(gx, gy) and not in_right_cup(x, y) else gx
        horizontal = abs(x - a) + abs(a - b) + abs(b - gx)

        # vertical moves: cross the wall column above ytop or below ybot
        vertical = abs(y - gy)
        if (x < wall_x) != (gx < wall_x):
            over_top = 2 * max(0, (ytop + 1) - max(y, gy))
            under_bottom = 2 * max(0, min(y, gy) - (ybot - 1))
            vertical += min(over_top, under_bottom)

        return horizontal + vertical

    return h


# -------------------------------------------------------------------- search

def get_neighbors(grid, cell):
    """Free cells reachable in one move (up, right, down, left)."""
    height, width = grid.shape
    x, y = cell
    for dx, dy in MOVES:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height and grid[ny, nx] != OBSTACLE:
            yield (nx, ny)


def cost_function(grid, cell):
    """Cost of moving into a cell. Free cells hold 0 in the maps, so cost 1."""
    value = grid[cell[1], cell[0]]
    return value if value > 0 else 1


def priority(method, g, h, step):
    if method == "random":
        return random.random()
    if method == "bfs":
        return step
    if method == "dfs":
        return -step
    if method == "greedy":
        return h
    if method == "astar":
        return (g + h, h)  # equal f: prefer the cell closer to the goal
    raise ValueError(f"unknown method: {method}")


def search(grid, start, goal, method="astar", heuristic=manhattan):
    """Search for a path from start to goal.

    heuristic is only used by greedy and astar; pass None for the others.

    Returns (path, expanded, g):
        path     : list of cells from start to goal, or None if no path
        expanded : dict cell -> expansion order (1, 2, 3, ...)
        g        : dict cell -> cost from the start along the stored path
    """
    frontier = PriorityQueue()
    frontier.add(start, priority(method, 0, 0, 0))
    came_from = {start: None}
    g = {start: 0}
    expanded = {}
    step = 0

    while not frontier.isEmpty():
        current = frontier.remove()
        if current in expanded:  # already expanded through a better entry
            continue
        expanded[current] = len(expanded) + 1
        if current == goal:
            break

        for nxt in get_neighbors(grid, current):
            if nxt in expanded:
                continue
            new_g = g[current] + cost_function(grid, nxt)
            # A* keeps the cheapest way found so far. The other methods
            # keep the first way they found (no repeated cells).
            if nxt in g and (method != "astar" or new_g >= g[nxt]):
                continue
            g[nxt] = new_g
            came_from[nxt] = current
            step += 1
            h = heuristic(nxt, goal) if heuristic else 0
            frontier.add(nxt, priority(method, new_g, h, step))

    if goal not in expanded:
        return None, expanded, g
    return reconstruct_path(came_from, goal), expanded, g


def reconstruct_path(came_from, goal):
    path = [goal]
    while came_from[path[-1]] is not None:
        path.append(came_from[path[-1]])
    return path[::-1]
