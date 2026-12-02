"""Search algorithms for the grid maps in Lab 2, Task 1.

All methods share search(). The only difference between them is the
priority a cell gets when it goes into the open list, see priority().
A cell is an (x, y) tuple, x is the column and y the row.
"""
import heapq
import itertools
import math
import random

OBSTACLE = -1
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left


class PriorityQueue:
    def __init__(self):
        self.elements = []
        self.counter = itertools.count()  # equal priorities leave in the order they came in

    def isEmpty(self):
        return len(self.elements) == 0

    def add(self, item, priority):
        heapq.heappush(self.elements, (priority, next(self.counter), item))

    def remove(self):
        return heapq.heappop(self.elements)[-1]


def manhattan(cell, goal):
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


def euclidean(cell, goal):
    return math.hypot(cell[0] - goal[0], cell[1] - goal[1])


def wall_ends(grid, row, x):
    """First free column on each side of the wall that goes through (x, row)."""
    left = right = x
    while left > 0 and grid[row, left - 1] == OBSTACLE:
        left -= 1
    while right < grid.shape[1] - 1 and grid[row, right + 1] == OBSTACLE:
        right += 1
    return left - 1, right + 1


def make_h_map_heuristic(grid, info):
    """Heuristic for the rotated-H map, info = [ytop, ybot, wall_x].

    The vertical wall splits the band between the two horizontal walls into
    a left and a right cup. To get from one cup to the other you have to walk
    around a wall end on both sides and pass the H above or below. h is the
    fewest moves for that detour, so it never guesses too much.
    """
    ytop, ybot, wall_x = info
    top_left, top_right = wall_ends(grid, ytop, wall_x)
    bottom_left, bottom_right = wall_ends(grid, ybot, wall_x)
    # we don't know which wall end the path takes, so use the closer one
    left_exit = max(top_left, bottom_left)
    right_entry = min(top_right, bottom_right)

    def in_left_cup(x, y):
        return x < wall_x and ybot < y < ytop

    def in_right_cup(x, y):
        return x >= wall_x and ybot < y < ytop

    def h(cell, goal):
        x, y = cell
        gx, gy = goal

        # sideways: x -> out of the left cup (a) -> into the right cup (b) -> gx
        a = min(x, left_exit) if in_left_cup(x, y) and not in_left_cup(gx, gy) else x
        b = max(gx, right_entry) if in_right_cup(gx, gy) and not in_right_cup(x, y) else gx
        horizontal = abs(x - a) + abs(a - b) + abs(b - gx)

        # up/down: if the wall is in between, go over ytop or under ybot
        vertical = abs(y - gy)
        if (x < wall_x) != (gx < wall_x):
            over_top = 2 * max(0, (ytop + 1) - max(y, gy))
            under_bottom = 2 * max(0, min(y, gy) - (ybot - 1))
            vertical += min(over_top, under_bottom)

        return horizontal + vertical

    return h


def get_neighbors(grid, cell):
    height, width = grid.shape
    x, y = cell
    for dx, dy in MOVES:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height and grid[ny, nx] != OBSTACLE:
            yield (nx, ny)


def cost_function(grid, cell):
    value = grid[cell[1], cell[0]]
    return value if value > 0 else 1  # free cells are 0 in the maps, so a move costs 1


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
        return (g + h, h)  # on a tie, take the cell closer to the goal
    raise ValueError(f"unknown method: {method}")


def search(grid, start, goal, method="astar", heuristic=manhattan):
    """Returns (path, expanded, g).

    path is None when the goal can't be reached, expanded maps each cell to
    the order it was expanded in, and g is the cost from the start.
    """
    frontier = PriorityQueue()
    frontier.add(start, priority(method, 0, 0, 0))
    came_from = {start: None}
    g = {start: 0}
    expanded = {}
    step = 0

    while not frontier.isEmpty():
        current = frontier.remove()
        if current in expanded:
            continue
        expanded[current] = len(expanded) + 1
        if current == goal:
            break

        for nxt in get_neighbors(grid, current):
            if nxt in expanded:
                continue
            new_g = g[current] + cost_function(grid, nxt)
            # A* updates a cell when it finds a cheaper way, the others keep the first one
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
