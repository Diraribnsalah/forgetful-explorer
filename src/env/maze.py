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
    if any(c % 2 == 0 or not (1 <= c < grid_size - 2) for c in start):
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
                   if (r + 2*dr , c + 2*dc) not in visited 
                   and (1 <= r + 2*dr < last and 1 <= c + 2*dc < last)]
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