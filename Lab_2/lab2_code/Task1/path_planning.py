""" Functions for generating 2D grid maps, for AI Lab 2 - path planning.
"""

import random
import time
import numpy as np
import matplotlib.pyplot as plt

from search_algorithm import euclidean, make_h_map_heuristic, manhattan, search

percentOfObstacle = 0.9  # 30% - 60%, random

def generateMap2d(size_):

    '''Generates a random 2d map with obstacles (small blocks) randomly distributed. 
       You can specify any size of this map but your solution has to be independent of map size

    Parameters:
    -----------
    size_ : list
        Width and height of the 2d grid map, e.g. [60, 60]. The height and width of the map shall be greater than 20.

    Returns:
    --------
        map2d : array-like, shape (size_[0], size_[1])
           A 2d grid map, cells with a value of 0: Free cell; 
                                                -1: Obstacle;
                                                -2: Start point;
                                                -3: Goal point;
    '''
    
    size_x, size_y = size_[0], size_[1]

    map2d = np.random.rand(size_y, size_x)
    perObstacles_ = percentOfObstacle
    map2d[map2d <= perObstacles_] = 0
    map2d[map2d > perObstacles_] = -1

    yloc, xloc = [np.random.randint(0, size_x-1, 2), np.random.randint(0, size_y-1, 2)]
    while (yloc[0] == yloc[1]) and (xloc[0] == xloc[1]):
        yloc, xloc = [np.random.randint(0, size_x-1,2), np.random.randint(0, size_y-1, 2)]

    map2d[xloc[0]][yloc[0]] = -2
    map2d[xloc[1]][yloc[1]] = -3

    return map2d

# Generate 2d grid map with rotated-H-shape object
def generateMap2d_obstacle(size_):
    '''Generates a random 2d map with a rotated-H-shape object in the middle and obstacles (small blocks) randomly distributed. 
       You can specify any size of this map but your solution has to be independent of map size

    Parameters:
    -----------
    size_ : list
        Width and height of the 2d grid map, e.g. [60, 60]. The height and width of the map shall be greater than 40.

    Returns:
    --------
        map2d : array-like, shape (size_[0], size_[1])
           A 2d grid map, cells with a value of 0: Free cell; 
                                               -1: Obstacle;
                                               -2: Start point;
                                               -3: Goal point;
                                            
       [ytop, ybot, minx] : list
           information of the rotated-H-shape object
           ytop - y coordinate of the top horizontal wall/part
           ybot - y coordinate of the bottom horizontal wall/part
           minx - X coordinate of the vertical wall 
    '''
    
    size_x, size_y = size_[0], size_[1]
    map2d = generateMap2d(size_)

    map2d[map2d==-2] = 0
    map2d[map2d==-3] = 0

    # add special obstacle
    xtop = [np.random.randint(5, 3*size_x//10-2), np.random.randint(7*size_x//10+3, size_x-5)]
    ytop = np.random.randint(7*size_y//10 + 3, size_y - 5)
    xbot = np.random.randint(3, 3*size_x//10-5), np.random.randint(7*size_x//10+3, size_x-5)
    ybot = np.random.randint(5, size_y//5 - 3)


    map2d[ybot, xbot[0]:xbot[1]+1] = -1
    map2d[ytop, xtop[0]:xtop[1]+1] = -1
    minx = (xbot[0]+xbot[1])//2
    maxx = (xtop[0]+xtop[1])//2
    if minx > maxx:
        tempx = minx
        minx = maxx
        maxx = tempx
    if maxx == minx:
        maxx = maxx+1

    map2d[ybot:ytop, minx:maxx] = -1
    startp = [np.random.randint(0, size_x//2 - 4), np.random.randint(ybot+1, ytop-1)]

    map2d[startp[1], startp[0]] = -2
    goalp = [np.random.randint(size_x//2 + 4, size_x - 3), np.random.randint(ybot+1, ytop-1)]

    map2d[goalp[1],goalp[0]] = -3
    #return map2d, [startp[1], startp[0]], [goalp[1], goalp[0]], [ytop, ybot]
    return map2d, [ytop, ybot, minx]


# helper function for plotting the result
def plotMap(map2d_, path_, title_ ='', *, vmin=None, vmax=None,
            colorbar_label='Diagnostic value'):
    
    '''Plots a map (image) of a 2d matrix with a path from start point to the goal point. 
        cells with a value of 0: Free cell; 
                             -1: Obstacle;
                             -2: Start point;
                             -3: Goal point;
    Parameters:
    -----------
    map2d_ : array-like
        an array with Real Numbers
        
    path_ : array-like
        an array of 2d corrdinates (of the path) in the format of [[x0, y0], [x1, y1], [x2, y2], ..., [x_end, y_end]]
        
    title_ : string
        information/description of the plot

    vmin, vmax : float, optional
        Lower and upper diagnostic values for the colour scale. By default,
        use the range of positive values in this map. Pass the same limits
        to every plot when comparing the same diagnostic across algorithms.
        Positive values are coloured; 0 remains an unexpanded/free cell.

    colorbar_label : string
        Label describing the plotted diagnostic, e.g. 'g (unit moves)'.

    Returns:
    --------

    '''
    
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize
    plt.interactive(False)
    
    diagnostic_values = np.asarray(map2d_)[map2d_ > 0]
    if vmin is None:
        vmin = float(diagnostic_values.min()) if diagnostic_values.size else 0.0
    if vmax is None:
        vmax = float(diagnostic_values.max()) if diagnostic_values.size else vmin + 1.0
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax < vmin:
        raise ValueError('Colour limits must be finite and satisfy vmin <= vmax.')
    if vmax == vmin:
        vmax = vmin + 1.0
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    colors = cm.winter

    colorsMap2d = [[[] for x in range(map2d_.shape[1])] for y in range(map2d_.shape[0])]
    # Assign RGB Val for starting point and ending point
    locStart, locEnd = np.where(map2d_ == -2), np.where(map2d_ == -3)
    
    colorsMap2d[locStart[0][0]][locStart[1][0]] = [.0, .0, .0, 1.0]  # black
    colorsMap2d[locEnd[0][0]][locEnd[1][0]] = [.0, .0, .0, .0]  # white

    # Assign RGB Val for obstacle
    locObstacle = np.where(map2d_ == -1)
    for iposObstacle in range(len(locObstacle[0])):
        colorsMap2d[locObstacle[0][iposObstacle]][locObstacle[1][iposObstacle]] = [1.0, .0, .0, 1.0]
    # Assign 0
    locZero = np.where(map2d_ == 0)

    for iposZero in range(len(locZero[0])):
        colorsMap2d[locZero[0][iposZero]][locZero[1][iposZero]] = [1.0, 1.0, 1.0, 1.0]

    # Assign Expanded nodes
    locExpand = np.where(map2d_>0)

    for iposExpand in range(len(locExpand[0])):
        value = map2d_[locExpand[0][iposExpand]][locExpand[1][iposExpand]]
        colorsMap2d[locExpand[0][iposExpand]][locExpand[1][iposExpand]] = colors(norm(value))

    for irow in range(len(colorsMap2d)):
        for icol in range(len(colorsMap2d[irow])):
            if len(colorsMap2d[irow][icol]) == 0:
                colorsMap2d[irow][icol] = [1.0, 0.0, 0.0, 1.0]
                
    path = path_.T.tolist()
    
    plt.figure()
    plt.title(title_)
    plt.imshow(colorsMap2d, interpolation='nearest')
    scale = cm.ScalarMappable(norm=norm, cmap=colors)
    scale.set_array(diagnostic_values)
    plt.colorbar(scale, ax=plt.gca(), label=colorbar_label)
    plt.plot(path[:][0],path[:][1], color='magenta',linewidth=2.5)
    plt.show()



# =====================================================================
# Task 1: run every search algorithm, plot examples and compare them.
# Run:  python path_planning.py
# The tables are printed first, then each plot opens in its own window.
# =====================================================================

TRIALS = 20
SEED = 1
START, GOAL, FREE = -2, -3, 0


def get_methods(grid, info=None):
    """name -> (method, heuristic). The H-map heuristic needs the wall info."""
    methods = {
        "Random": ("random", None),
        "BFS": ("bfs", None),
        "DFS": ("dfs", None),
        "Greedy (Manhattan)": ("greedy", manhattan),
        "A* (Euclidean)": ("astar", euclidean),
        "A* (Manhattan)": ("astar", manhattan),
    }
    if info is not None:
        methods["A* (H-map heuristic)"] = ("astar", make_h_map_heuristic(grid, info))
    return methods


def random_map(size):
    return generateMap2d(size), None


def h_map(size):
    return generateMap2d_obstacle(size)


def find_cell(grid, value):
    y, x = np.argwhere(grid == value)[0]
    return int(x), int(y)


def run(grid, method, heuristic):
    """Search from start to goal. Returns path, expanded, g and time in seconds."""
    t0 = time.perf_counter()
    path, expanded, g = search(grid, find_cell(grid, START), find_cell(grid, GOAL),
                               method, heuristic)
    return path, expanded, g, time.perf_counter() - t0


def solvable_map(make_map, size):
    """Make maps until one has a path. BFS gives the optimal path length."""
    skipped = 0
    while True:
        grid, info = make_map(size)
        path = run(grid, "bfs", None)[0]
        if path:
            return grid, info, len(path) - 1, skipped
        skipped += 1


def show_values(grid, path, values, title, label):
    """Colour each expanded cell by values[cell] and draw the path."""
    shown = grid.copy()
    for (x, y), value in values.items():
        if grid[y, x] == FREE:
            shown[y, x] = value
    plotMap(shown, np.array(path), title, colorbar_label=label)


def example_plots(grid, info):
    """Expansion order for every method, plus h, g and f for the main A* runs."""
    goal = find_cell(grid, GOAL)
    for name, (method, heuristic) in get_methods(grid, info).items():
        path, expanded, g, _ = run(grid, method, heuristic)
        show_values(grid, path, expanded,
                    f"{name}: {len(expanded)} expanded, {len(path) - 1} moves",
                    "expansion order")
        if name not in ("A* (Manhattan)", "A* (H-map heuristic)"):
            continue
        h = {cell: heuristic(cell, goal) for cell in expanded}
        g = {cell: g[cell] for cell in expanded}
        f = {cell: g[cell] + h[cell] for cell in expanded}
        for key, values in (("h", h), ("g", g), ("f", f)):
            show_values(grid, path, values, f"{name}: {key}(x)", key)


def compare(make_map, size, obstacles, title):
    """Run every method on TRIALS solvable maps and print a summary table."""
    global percentOfObstacle
    percentOfObstacle = 1 - obstacles  # the generator uses the share of free cells
    results = {}
    skipped = 0
    for _ in range(TRIALS):
        grid, info, best, s = solvable_map(make_map, size)
        skipped += s
        for name, (method, heuristic) in get_methods(grid, info).items():
            path, expanded, _, seconds = run(grid, method, heuristic)
            r = results.setdefault(name, {"nodes": [], "moves": [], "ms": [], "optimal": 0})
            r["nodes"].append(len(expanded))
            r["moves"].append(len(path) - 1)
            r["ms"].append(seconds * 1000)
            r["optimal"] += (len(path) - 1 == best)

    def mean_std(values, fmt):
        return f"{np.mean(values):{fmt}} +- {np.std(values):{fmt}}"

    print(f"\n{title}  ({TRIALS} solvable maps, {skipped} unsolvable maps skipped)")
    print(f"{'Method':<22}{'Nodes expanded':>20}{'Path (moves)':>18}"
          f"{'Time (ms)':>16}{'Optimal':>10}")
    for name, r in results.items():
        print(f"{name:<22}{mean_std(r['nodes'], '.1f'):>20}{mean_std(r['moves'], '.1f'):>18}"
              f"{mean_std(r['ms'], '.2f'):>16}{r['optimal']:>7}/{TRIALS}")


def task1():
    global percentOfObstacle
    np.random.seed(SEED)
    random.seed(SEED)

    # Task 1a: random maps with different sizes and obstacle amounts
    for size in ([30, 30], [60, 60], [100, 100]):
        compare(random_map, size, 0.1, f"Random map {size[0]}x{size[1]}, 10% obstacles")
    compare(random_map, [60, 60], 0.3, "Random map 60x60, 30% obstacles")

    # Task 1b: rotated-H map
    compare(h_map, [60, 60], 0.1, "Rotated-H map 60x60, 10% obstacles")

    # Example plots, one map of each type
    percentOfObstacle = 0.9  # 10 % obstacles
    grid, info, _, _ = solvable_map(random_map, [60, 60])
    example_plots(grid, info)
    grid, info, _, _ = solvable_map(h_map, [60, 60])
    print(f"\nExample H map: ytop={info[0]}, ybot={info[1]}, wall x={info[2]}")
    example_plots(grid, info)


if __name__ == "__main__":
    task1()


