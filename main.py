"""Fastest-maze solver: shortest path length from S to E for each maze.

Reads the single .in file in /input (MAKEFUN_INPUT_DIR overrides the
directory for local testing) and writes one answer per maze to the matching
.out file in /output (MAKEFUN_OUTPUT_DIR overrides).  With no .in file it
falls back to stdin/stdout, which only the local preflight harness uses.

Algorithm: a hybrid chosen per maze from its wall density, size and the
Manhattan distance between S and E, because no single search wins on every
maze shape:

* Bitset level BFS -- the whole frontier is one Python int (one bit per
  cell, newline bytes become wall bits so rows cannot wrap).  A level is a
  handful of big-int shifts/ands done in C, so it is fastest when the
  frontier is dense (open grids, sparse random walls, pillars).  Its cost
  per level grows with the grid size regardless of the frontier, so it is
  abandoned (frontier popcount checks at levels 32/64/128 and then every
  64 levels) when the frontier turns out sparse, which is the
  long-corridor / perfect-maze regime where it would otherwise crawl.
  Abandoning is always safe: the caller falls back to the exact
  cell-by-cell searches.
* Bidirectional level BFS over a wall-padded bytearray, always expanding
  the smaller frontier.  Best when one side is constrained (doors between
  rooms, a shut-in exit, dense walls).  No distance array is needed: the
  first time an expanding frontier cell touches a cell marked by the other
  side, that other cell is necessarily still in the other frontier (had it
  already been expanded, it would either have discovered this cell itself
  or detected the meeting then), so the answer is exactly
  depth_here + 1 + depth_other.  This was also verified exhaustively on
  all small grids against a plain BFS.
* Plain level BFS, used when the bidirectional frontiers stay tiny for
  many levels (a unique winding corridor): both searches then visit the
  same cells and the plain one has less per-cell overhead.

Cheap exact shortcuts first: adjacent S/E, no walls at all (Manhattan
distance), an isolated S or E, and a clear straight row/column between
them.
"""

import os
import sys

# Grid states after translation: 0 open, 1 wall/newline, 2 visited from S,
# 3 visited from E (or the target marker in the plain search).
_GRID_TABLE = bytes(1 if i in (35, 10) else 0 for i in range(256))
# Bitset form: '#' and '\n' become '0', everything else '1' (open).
_BIT_TABLE = bytes(48 if i in (35, 10) else 49 for i in range(256))


def _plain_bfs(maze, width, start, target):
    """Level BFS from start to target (indices into the maze bytes)."""
    grid = bytearray(b"\n" * width + maze + b"\n" * width).translate(_GRID_TABLE)
    grid[start + width] = 2
    grid[target + width] = 3
    frontier = [start + width]
    depth = 0
    while frontier:
        depth += 1
        nxt = []
        append = nxt.append
        for u in frontier:
            v = u - 1
            g = grid[v]
            if not g:
                grid[v] = 2
                append(v)
            elif g == 3:
                return depth
            v = u + 1
            g = grid[v]
            if not g:
                grid[v] = 2
                append(v)
            elif g == 3:
                return depth
            v = u - width
            g = grid[v]
            if not g:
                grid[v] = 2
                append(v)
            elif g == 3:
                return depth
            v = u + width
            g = grid[v]
            if not g:
                grid[v] = 2
                append(v)
            elif g == 3:
                return depth
        frontier = nxt
    return -1


def _bidirectional_bfs(maze, width, start, target):
    """Bidirectional level BFS expanding the smaller frontier.

    Returns None instead of an answer when both frontiers have stayed
    tiny for 128 levels: that is a winding corridor, where the plain
    search is cheaper per cell and almost nothing has been visited yet,
    so restarting plain loses little.
    """
    grid = bytearray(b"\n" * width + maze + b"\n" * width).translate(_GRID_TABLE)
    grid[start + width] = 2
    grid[target + width] = 3
    frontier_a = [start + width]
    frontier_b = [target + width]
    depth_a = 0
    depth_b = 0
    while frontier_a and frontier_b:
        if depth_a + depth_b >= 128 and len(frontier_a) <= 3 and len(frontier_b) <= 3:
            return None
        if len(frontier_a) <= len(frontier_b):
            frontier = frontier_a
            frontier_a = []
            nxt = frontier_a
            depth_a += 1
            own = 2
            other = 3
        else:
            frontier = frontier_b
            frontier_b = []
            nxt = frontier_b
            depth_b += 1
            own = 3
            other = 2
        append = nxt.append
        for u in frontier:
            v = u - 1
            g = grid[v]
            if not g:
                grid[v] = own
                append(v)
            elif g == other:
                return depth_a + depth_b
            v = u + 1
            g = grid[v]
            if not g:
                grid[v] = own
                append(v)
            elif g == other:
                return depth_a + depth_b
            v = u - width
            g = grid[v]
            if not g:
                grid[v] = own
                append(v)
            elif g == other:
                return depth_a + depth_b
            v = u + width
            g = grid[v]
            if not g:
                grid[v] = own
                append(v)
            elif g == other:
                return depth_a + depth_b
    return -1


def _bitset_bfs(maze, width, cells, manhattan, density, start, target):
    """Level BFS with the frontier as a bitset in one Python int.

    Returns None when the frontier is too sparse for the grid size (the
    caller then falls back to the cell-by-cell searches); the checks at
    levels 32/64 catch corridor-like mazes whatever the Manhattan
    distance, the level-128 check catches low-density mazes whose
    frontier is throttled by doors, and periodic checks every 64 levels
    after that catch a frontier that only collapses later (an open room
    followed by a long corridor).  The periodic check has no density
    restriction, but it only fires once the depth is well past the
    Manhattan distance: before that, a sparse frontier is usually just
    the wavefront shrinking as it closes on the target, and abandoning
    would waste a nearly finished search.  The delay is bounded by the
    Manhattan distance, while a corridor that matters runs far past it.
    """
    total = len(maze)
    remaining = int(maze.translate(_BIT_TABLE), 2)
    target_mask = 1 << (total - 1 - target)
    frontier = 1 << (total - 1 - start)
    remaining ^= frontier
    depth = 0
    while frontier:
        frontier = (
            (frontier << 1)
            | (frontier >> 1)
            | (frontier << width)
            | (frontier >> width)
        ) & remaining
        depth += 1
        if frontier & target_mask:
            return depth
        remaining ^= frontier
        if depth in (32, 64, 128) or (depth > 128 and not depth & 63):
            if depth == 32:
                if frontier.bit_count() < max(8, cells // 20000):
                    return None
            elif depth == 64:
                if frontier.bit_count() < max(20, cells // 10000):
                    return None
            elif depth == 128:
                if (
                    manhattan > 320
                    and density < 0.22
                    and frontier.bit_count() < cells // 3500
                ):
                    return None
            elif depth > manhattan + 128 and frontier.bit_count() < max(
                20, cells // 10000
            ):
                return None
    return -1


def _degree(maze, index, row, col, rows, cols, width):
    degree = 0
    if col > 0 and maze[index - 1] != 35:
        degree += 1
    if col + 1 < cols and maze[index + 1] != 35:
        degree += 1
    if row > 0 and maze[index - width] != 35:
        degree += 1
    if row + 1 < rows and maze[index + width] != 35:
        degree += 1
    return degree


def solve_maze(maze):
    """Shortest S->E path length for one maze (bytes, rows joined by LF)."""
    newline = maze.find(10)
    cols = newline if newline >= 0 else len(maze)
    width = cols + 1  # row stride in the maze bytes, newline included
    rows = (len(maze) + 1) // width
    cells = rows * cols
    start = maze.find(83)  # 'S'
    target = maze.find(69)  # 'E'
    start_row, start_col = divmod(start, width)
    target_row, target_col = divmod(target, width)
    manhattan = abs(start_row - target_row) + abs(start_col - target_col)
    if manhattan == 1:
        return 1
    walls = maze.count(35)  # '#'
    if walls == 0:
        return manhattan
    degree_start = _degree(maze, start, start_row, start_col, rows, cols, width)
    degree_target = _degree(maze, target, target_row, target_col, rows, cols, width)
    if degree_start == 0 or degree_target == 0:
        return -1
    if start_row == target_row or start_col == target_col:
        lo, hi = (start, target) if start < target else (target, start)
        step = 1 if start_row == target_row else width
        if maze[lo:hi:step].count(35) == 0:
            return manhattan
    density = walls / cells

    def cell_search():
        answer = _bidirectional_bfs(maze, width, start, target)
        if answer is None:  # winding corridor: plain search is cheaper
            if degree_target < degree_start:
                return _plain_bfs(maze, width, target, start)
            return _plain_bfs(maze, width, start, target)
        return answer

    # Dense mazes (perfect mazes, serpentines, dense random walls), tiny
    # corridor-like mazes and close S/E pairs in a big grid all favour the
    # cell searches; the bitset search would pay grid-size cost per level
    # for a sparse frontier or a very long path.
    if (
        density >= 0.42
        or (cells <= 2500 and manhattan > cells // 3)
        or (manhattan <= 64 and cells > 5000)
    ):
        return cell_search()
    # Start the bitset search from the more constrained end: with no path
    # it then exhausts the smaller region.
    if degree_target < degree_start:
        answer = _bitset_bfs(maze, width, cells, manhattan, density, target, start)
    else:
        answer = _bitset_bfs(maze, width, cells, manhattan, density, start, target)
    if answer is None:
        return cell_search()
    return answer


def solve(data):
    """Answers for a whole input file, one integer per maze."""
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    if b"\r" in data:
        data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if data.endswith(b"\n"):
        data = data[:-1]
    if not data:
        return b""
    answers = [str(solve_maze(maze)) for maze in data.split(b"\n\n") if maze]
    return ("\n".join(answers) + "\n").encode()


def _write_output(path, data):
    """Write data so the grader (a different user) can read the file.

    The entry process may run under a restrictive umask (e.g. 0o007,
    giving mode 0o660), so clear the umask before creating the file and
    chmod it to 0o644 afterwards; chmod failure must not fail the run.
    """
    os.umask(0)
    with open(path, "wb") as handle:
        handle.write(data)
    try:
        os.chmod(path, 0o644)
    except OSError:
        pass


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(input_dir, name), "rb") as handle:
            data = handle.read()
        os.makedirs(output_dir, exist_ok=True)
        _write_output(os.path.join(output_dir, name[:-3] + ".out"), solve(data))
    else:
        # No input file: stdin/stdout fallback for local preflight only.
        result = solve(sys.stdin.buffer.read())
        if "MAKEFUN_OUTPUT_DIR" in os.environ:
            os.makedirs(output_dir, exist_ok=True)
            _write_output(os.path.join(output_dir, "output.out"), result)
        else:
            sys.stdout.buffer.write(result)


if __name__ == "__main__":
    main()
