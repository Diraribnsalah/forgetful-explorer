"""Seed-based maze generation (Recursive Backtracking) with BFS shortest path.

This module knows nothing about agents, views, observations or rewards.

Geometry: a 15 x 15 grid holds a 7 x 7 lattice of "rooms" at odd coordinates.
Cells between rooms are walls or carved passages, so moving between two
neighbouring rooms costs 2 grid steps. All distances are in GRID steps.

Raw cell values (the environment maps them to observation codes later):
    FLOOR = 0, WALL = 1

Reproducibility: everything comes from np.random.default_rng(seed), drawn in a
FIXED order (1. carving, 2. goal choice). Changing that order changes every maze.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

FLOOR, WALL = 0, 1
Cell = tuple[int, int]
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right 

@dataclass(frozen=True , eq =False)
class Maze:
    """One generated maze (read-only): grid, start, goal and the shortest path."""

    seed: int
    grid: np.ndarray                        #(n,n) uint8 , FLOOR = 0 / WALL = 1
    start: Cell                             # (row , col) of the start cell
    goal: Cell                              # (row , col) of the goal cell 
    shortest_path: tuple[Cell ,...]         # start ... goal, inclusive
    used_fallback : bool                    # True if no room met the min_goal_path_length

    @property
    def grid_size(self) -> int:
        """Side length n of the grid."""
        return int(self.grid.shape[0])

    @property
    def shortest_path_length(self) -> int:
        """Number of GRID steps on the shortest path from start to goal."""
        return len(self.shortest_path) - 1

def check_geometry(grid_size : int , start : Cell) -> None:
    """Role: reject settings that cannot form a valid room lattice.

    grid_size must be odd and >= 5; start must be a room (odd row and column,
    inside the outer wall ring). Raises ValueError otherwise.
    """
    if grid_size < 5 or grid_size % 2 == 0:
        raise ValueError(f"grid_size must be odd and >= 5, got {grid_size}")
    if any(c % 2 == 0 or not (1 <= c <= grid_size - 2) for c in start):
        raise ValueError(f"start {start} must be a room (odd coordinates, inside the grid)")

def _carve(grid_size : int , start : Cell , rng: np.random.Generator) -> np.ndarray:
    """Role: build the maze layout with Recursive Backtracking (iterative DFS).
 
    Start from an all-wall grid, walk from room to room, and knock down the wall
    between the current room and a randomly chosen unvisited neighbour room.
    Backtrack when stuck. Returns a perfect maze (connected, no loops).
    Uses one rng.integers() call per step that has at least one option.
    """
    grid = np.ones((grid_size, grid_size), dtype=np.uint8)  # all walls
    grid[start] = FLOOR
    visited , stack , last = {start} , [start] , grid_size - 2
    while stack:
        r,c = stack[-1]
        options = [(dr , dc) for dr , dc in DIRS
                   if (r + 2*dr , c + 2*dc) not in visited # prevent loops
                   and (1 <= r + 2*dr <= last and 1 <= c + 2*dc <= last)] # prevent out-of-bounds
        if not options:
            stack.pop() # Dead end, backtrack
            continue
        dr , dc = options[int(rng.integers(len(options)))]  # Randomly choose a direction
        nxt = (r + 2*dr , c + 2*dc)
        grid[r + dr , c + dc] = grid[nxt] = FLOOR  # Carve passage to next room
        visited.add(nxt)
        stack.append(nxt)
    return grid

def _bfs(grid : np.ndarray , start : Cell) -> tuple[np.ndarray , dict]:
    """Role: measure walking distance from `start` to every floor cell.
 
    Returns (dist, parent): dist[r, c] is the number of grid steps (-1 if
    unreachable); parent maps each reached cell to the cell before it, which
    lets _path_to rebuild the route.
    """
    n = grid.shape[0]
    dist = np.full((n, n), -1, dtype=np.int32)
    dist[start] = 0
    parent : dict[Cell , Optional[Cell]] = {start: None}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in DIRS:
            nr , nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr, nc] == FLOOR and dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                parent[(nr, nc)] = (r, c)
                queue.append((nr, nc))
    return dist, parent

def _path_to(parent : dict , goal : Cell) -> tuple[Cell , ...]:
    """Role: rebuild the route start -> goal by following parent links backwards."""
    path , cell = [], goal
    while cell is not None:
        path.append(cell)
        cell = parent[cell]
    return tuple(reversed(path))  # Return the path from start to goal

def generate_maze(
        seed : int ,
        grid_size : int = 15 ,
        start : Cell = (1, 1) ,
        goal_mode : str = 'random' ,
        min_goal_path_length : int = 20,
        fixed_goal : Optional[Cell] = None
) -> Maze :
    """Role: main entry point. Build one complete Maze deterministically from a seed.
 
    Steps: carve the layout, BFS from the start, then choose the goal.
      goal_mode="random": pick (with the seeded RNG) a room at least
        `min_goal_path_length` grid steps from the start. If none qualifies,
        use the farthest room and set used_fallback=True.
      goal_mode="fixed": use `fixed_goal` as given (debugging / baselines).
    """
    start = (int(start[0]) , int(start[1]))  # Ensure it's a tuple of ints
    check_geometry(grid_size, start)

    rng = np.random.default_rng(seed)
    grid = _carve(grid_size, start, rng)
    dist, parent = _bfs(grid, start)

    used_fallback = False
    if goal_mode == 'fixed':
        goal = None if fixed_goal is None else (int(fixed_goal[0]), int(fixed_goal[1]))
        if goal is None or goal == start or grid[goal] != FLOOR:
            raise ValueError("goal_mode='fixed' needs fixed_goal: a floor cell other than start")
    elif goal_mode == 'random':
        rooms = [
            (r,c)
            for r in range(1, grid_size - 1, 2)
            for c in range(1, grid_size - 1, 2)
            if (r,c) != start
        ]
        candiates = [room for room in rooms if dist[room] >= min_goal_path_length]
        if candiates:
            goal = candiates[int(rng.integers(len(candiates)))]
        else:
            used_fallback = True
            goal = max(rooms, key=lambda room: dist[room])  # Farthest room
    else:
        raise ValueError(f"unknown goal_mode: {goal_mode!r}")
    
    grid.setflags(write=False)  # Make the grid read-only
    return Maze(
        int(seed),
        grid,
        start,
        goal,
        _path_to(parent, goal),
        used_fallback
    )

def maze_from_config(seed: int , config:dict) -> Maze:
    """Role: build a maze from the parsed `maze:` section of base.yaml."""
    maze = config["maze"]
    return generate_maze(
        seed,
        grid_size=int(maze["grid_size"]) ,
        start=tuple(maze["start"]) ,
        goal_mode=maze.get("goal_mode", "random"),
        min_goal_path_length=int(maze.get("min_goal_path_length", 20)),
        fixed_goal=tuple(maze["goal"]) if maze.get("goal") is not None else None
    )

def split_seeds(config:dict , split : str) -> range :
    """Role: return the inclusive maze-seed range of 'train', 'val' or 'test'."""
    s = config["splits"][split]
    return range(int(s["start"]), int(s["end"]) + 1)

def is_perfect(maze : Maze) -> bool:
    """Role: test helper. True if the floor is one connected tree (no loops, no islands).
 
    Also implies the maze is solvable, since every floor cell (the goal included)
    is reachable from the start. Tree check: number of floor links = floor cells - 1.
    """
    floor = maze.grid == FLOOR
    dist , _ = _bfs(maze.grid, maze.start)
    links = (floor[:-1] & floor[1:]).sum() + (floor[:, :-1] & floor[:, 1:]).sum()
    return bool((dist[floor]>=0).all() and links == floor.sum() - 1)

def render(maze : Maze , show_path: bool = False) -> str:
     """Role: debugging view as text. # wall, space floor, S start, G goal, . path."""
     marks = {cell : "." for cell in (maze.shortest_path if show_path else ())}
     marks.update({maze.start: "S", maze.goal: "G"})
     n = maze.grid_size
     return "\n".join(
         "".join(marks.get((r, c), "#" if maze.grid[r, c] == WALL else " ") for c in range(n))
         for r in range(n)
     )

if __name__ == "__main__":
    for s in (0, 1, 2):
        mz = generate_maze(s)
        print(f"seed={s} goal={mz.goal} path={mz.shortest_path_length} perfect={is_perfect(mz)}")
        print(render(mz, show_path=True), end="\n\n")
    
    for name, seeds in (("train", range(0, 10000)), ("val", range(10000, 10100)),
                    ("test", range(20000, 20100))):
        mazes = [generate_maze(s) for s in seeds]
        lens = np.array([m.shortest_path_length for m in mazes])
        print(f"{name:5s} n={len(lens):5d} min={lens.min()} mean={lens.mean():.1f} "
            f"max={lens.max()} fallbacks={sum(m.used_fallback for m in mazes)}")