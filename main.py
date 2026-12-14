"""Minimum vertex cover size, exact, for batches of up to 64 graphs.

make.fun entry for "Minimum Vertex Cover: Fast Exact Graph Kernel"
(u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd).
Pure standard library; reads the one case file in the input
directory and writes one answer line per graph.

Method: a minimum vertex cover is the complement of a maximum
independent set. Each connected component is solved on its own,
by whichever exact search fits its density:

* Sparse components (average degree at most 4): branch-and-reduce
  on bitmasks. Isolated vertices join the independent set, a leaf
  joins it and removes its neighbour, otherwise branch on a
  vertex of most neighbours (take it, or leave it), with
  memoisation on the remaining mask and component splitting.
* Denser components: maximum clique on the complement graph by
  bitset branch and bound with greedy colouring bounds (Tomita
  style), seeded by a greedy clique.

Both searches are exact; no randomness, so repeated runs agree.
Repeated edge lines collapse naturally into the adjacency bitmasks.
"""

import os
import sys

sys.setrecursionlimit(10000)


def mis_branch_reduce(mask, adj, memo):
    """Size of a maximum independent set inside mask (bitmask)."""
    total = 0
    # Reductions: isolated vertex is taken; a leaf is taken and its
    # only neighbour is dropped. Repeat until neither applies.
    while True:
        scan = mask
        found = False
        while scan:
            bit = scan & -scan
            vertex = bit.bit_length() - 1
            scan ^= bit
            if not bit & mask:
                continue
            neighbours = adj[vertex] & mask
            if neighbours == 0:
                total += 1
                mask ^= bit
                found = True
            elif neighbours & (neighbours - 1) == 0:
                total += 1
                mask &= ~(bit | neighbours)
                found = True
        if not found or not mask:
            break
    if not mask:
        return total
    if mask in memo:
        return total + memo[mask]

    # Split off one connected component and solve the parts apart.
    bit = mask & -mask
    component = bit
    frontier = bit
    while frontier:
        reached = 0
        walk = frontier
        while walk:
            step = walk & -walk
            reached |= adj[step.bit_length() - 1]
            walk ^= step
        frontier = reached & mask & ~component
        component |= frontier
    if component != mask:
        result = (mis_branch_reduce(component, adj, memo)
                  + mis_branch_reduce(mask ^ component, adj, memo))
        memo[mask] = result
        return total + result

    # Branch on a vertex of most neighbours: take it (dropping its
    # neighbours) or leave it.
    best_vertex = -1
    best_degree = -1
    scan = mask
    while scan:
        bit = scan & -scan
        vertex = bit.bit_length() - 1
        scan ^= bit
        degree = (adj[vertex] & mask).bit_count()
        if degree > best_degree:
            best_degree = degree
            best_vertex = vertex
    vertex = best_vertex
    take = 1 + mis_branch_reduce(mask & ~((1 << vertex) | adj[vertex]),
                                 adj, memo)
    leave = mis_branch_reduce(mask ^ (1 << vertex), adj, memo)
    result = take if take > leave else leave
    memo[mask] = result
    return total + result


def max_clique(mask, adj):
    """Size of a maximum clique inside mask (bitmask adjacency)."""
    # Greedy clique seed: repeatedly take a vertex of most
    # neighbours among the candidates.
    candidates = mask
    best = 0
    while candidates:
        best_vertex = -1
        best_degree = -1
        scan = candidates
        while scan:
            bit = scan & -scan
            vertex = bit.bit_length() - 1
            scan ^= bit
            degree = (adj[vertex] & candidates).bit_count()
            if degree > best_degree:
                best_degree = degree
                best_vertex = vertex
        best += 1
        candidates &= adj[best_vertex]

    def expand(candidates, depth):
        nonlocal best
        # Greedy colouring: order vertices so colours are
        # non-decreasing; a vertex coloured c can extend the
        # current clique by at most c.
        order = []
        colour = 0
        uncoloured = candidates
        while uncoloured:
            colour += 1
            available = uncoloured
            while available:
                bit = available & -available
                vertex = bit.bit_length() - 1
                order.append((vertex, colour))
                uncoloured ^= bit
                available &= ~bit & ~adj[vertex]
        for index in range(len(order) - 1, -1, -1):
            vertex, colour = order[index]
            if depth + colour <= best:
                return
            narrowed = candidates & adj[vertex]
            if narrowed:
                expand(narrowed, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            candidates ^= 1 << vertex

    expand(mask, 0)
    return best


def cover_size(vertex_count, adj):
    """Minimum vertex cover size of one graph given as bitmasks."""
    if vertex_count == 0:
        return 0
    rest = (1 << vertex_count) - 1
    independent = 0
    memo = {}
    while rest:
        bit = rest & -rest
        component = bit
        frontier = bit
        while frontier:
            reached = 0
            walk = frontier
            while walk:
                step = walk & -walk
                reached |= adj[step.bit_length() - 1]
                walk ^= step
            frontier = reached & rest & ~component
            component |= frontier
        rest ^= component

        size = component.bit_count()
        if size == 1:
            independent += 1
            continue
        degree_sum = 0
        scan = component
        while scan:
            bit = scan & -scan
            degree_sum += (adj[bit.bit_length() - 1] & component).bit_count()
            scan ^= bit
        if degree_sum <= 4 * size:
            independent += mis_branch_reduce(component, adj, memo)
        else:
            complement = [
                component & ~adj[vertex] & ~(1 << vertex)
                for vertex in range(vertex_count)
            ]
            independent += max_clique(component, complement)
    return vertex_count - independent


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    case_name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, case_name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))

    answers = []
    index = 1
    for _ in range(numbers[0]):
        vertex_count, edge_count = numbers[index], numbers[index + 1]
        index += 2
        adj = [0] * vertex_count
        for _ in range(edge_count):
            u, v = numbers[index], numbers[index + 1]
            index += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(cover_size(vertex_count, adj)))

    if case_name.endswith(".in"):
        output_name = case_name[:-3] + ".out"
    else:
        output_name = case_name + ".out"
    with open(os.path.join(output_dir, output_name), "w") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
