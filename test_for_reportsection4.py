# -*- coding: utf-8 -*-
"""
SEAM: Learning from Subgraphs, Embeddings and Attributes for Motif prediction.
Besta et al., KDD 2022 — reimplemented from the paper in plain PyTorch (no PyG).

This file follows the paper section-by-section; each section header cites the
corresponding section of the paper and explains the design choice.

Usage
-----
    python tesetmotifmodel.py                            # uses DEFAULT_EDGES at top of file
    python tesetmotifmodel.py --edges test.edges
    python tesetmotifmodel.py --edges aves-songbird-social.edges --hops 1 --epochs 100

Dependencies
------------
    pip install networkx numpy torch scikit-learn scipy
"""

from __future__ import annotations

import argparse
import copy
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

# ── Edit this list to change which datasets run by default ────────────────────
# Each entry is a path to an .edges file.  Override on the CLI with --edges.
# Graphs with >500 triangles are auto-capped to 500 (override: --max-tri N).
DEFAULT_EDGES = [
    # ── original 3 datasets ───────────────────────────────────────────────────
    "data/SFHH-conf-sensor.edges",  #    403 nodes,  9,565 edges  — conference proximity
    "data/soc-themarker.edges",  #  69,413 nodes, 1,644,843 edges — social Q&A (subsampled)
    # ── additional datasets for extended motif coverage ───────────────────────
    "data/soc-hamsterster.edges",  #  2,426 nodes,  16,630 edges — social, fits without BFS
    "data/soc-anybeat.edges",  # 21,528 nodes,  67,053 edges — online social (BFS-subsampled to 3k)
    "data/soc-advogato.edges",  #  6,551 nodes,  51,332 edges — trust social (BFS-subsampled to 3k)
    "data/aves-songbird-social.edges",  #    110 nodes,   1,027 edges — dense avian social, good for cliques
    "data/soc-twitter-higgs.edges",  # 456,631 nodes, 14.8M edges — Twitter retweet (BFS-subsampled to 3k) — excluded from git (>100 MB)
    "data/aves-hens-pecking-order.edges",  #     32 nodes,    496 edges — near-complete, finds 7-cliques
    # "data/copresence-InVS13.edges",      #     95 nodes, near-complete graph — too slow to enumerate
    # "data/ia-dnc-corecipient.edges",     #    906 nodes,  12,085 edges — too dense, slow subgraph extraction
]


# =============================================================================
# Section 1 — Motif definition  (SEAM §4.2)
# =============================================================================
# A motif M = (V_M, E_M) is a small template graph.
# SEAM handles arbitrary motifs; here we hard-code the 3-clique (triangle)
# because it is the primary motif used in the graph-compression application.
#
# The motif vertex ordering matters: each vertex is assigned a *role* index
# r ∈ {0, …, k−1} that determines its column in the inner-label matrix X_H
# (see Section 7).  For the triangle, the three roles are symmetric, so any
# canonical ordering is valid.


@dataclass(frozen=True)
class MotifSpec:
    name: str
    k: int
    edges: Tuple[Tuple[int, int], ...]
    non_edges: Tuple[Tuple[int, int], ...] = ()  # pairs that must NOT be edges (induced check)


TRIANGLE = MotifSpec(
    name="triangle",
    k=3,
    edges=((0, 1), (0, 2), (1, 2)),
)

# M2 — Tailed-Tri (k=4): roles 0,1,2 form a triangle; role 3 pendant at role 2
MOTIF_TAILED = MotifSpec(
    name="tailed-tri",
    k=4,
    edges=((0, 1), (0, 2), (1, 2), (2, 3)),
)

# M3 — 4-Cycle (k=4): induced cycle C4, no diagonal chords
MOTIF_4CYCLE = MotifSpec(
    name="4-cycle",
    k=4,
    edges=((0, 1), (1, 2), (2, 3), (3, 0)),
)

# M4 — Diamond (k=4): K4 minus one edge; missing edge is (1,3)
MOTIF_DIAMOND = MotifSpec(
    name="diamond",
    k=4,
    edges=((0, 1), (0, 2), (0, 3), (1, 2), (2, 3)),
)

# M5 — 4-Clique (k=4): all 6 edges
MOTIF_4CLIQUE = MotifSpec(
    name="4-clique",
    k=4,
    edges=((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
)

# M6 — Star-3 / K_{1,3} (k=4): hub at role 0, three leaves at roles 1,2,3
#   Induced: leaves must have no edges among themselves
MOTIF_STAR3 = MotifSpec(
    name="star-3",
    k=4,
    edges=((0, 1), (0, 2), (0, 3)),
)


def _make_star(n_leaves: int) -> MotifSpec:
    k = n_leaves + 1
    edges = tuple((0, i) for i in range(1, k))
    non_edges = tuple((i, j) for i in range(1, k) for j in range(i + 1, k))
    return MotifSpec(name=f"star-{n_leaves}", k=k, edges=edges, non_edges=non_edges)


def _make_clique(n: int) -> MotifSpec:
    edges = tuple((i, j) for i in range(n) for j in range(i + 1, n))
    return MotifSpec(name=f"{n}-clique", k=n, edges=edges)


def _make_dbstar(m: int) -> MotifSpec:
    """Double star S(m,m): 2 hubs + m leaves each. Total k=2+2m.
    Hub0=role0, Hub1=role1, hub0 leaves=roles 2..m+1, hub1 leaves=roles m+2..2m+1.
    n_name = 2m+1 (3-dbstar for m=1, 5-dbstar for m=2, 7-dbstar for m=3)."""
    k = 2 + 2 * m
    h0l = list(range(2, 2 + m))
    h1l = list(range(2 + m, 2 + 2 * m))
    all_l = h0l + h1l
    edges = tuple([(0, 1)] + [(0, l) for l in h0l] + [(1, l) for l in h1l])
    non_edges = tuple(
        [(0, l) for l in h1l]
        + [(1, l) for l in h0l]
        + [(all_l[i], all_l[j]) for i in range(len(all_l)) for j in range(i + 1, len(all_l))]
    )
    return MotifSpec(name=f"{2*m+1}-dbstar", k=k, edges=edges, non_edges=non_edges)


MOTIF_STAR5 = _make_star(5)
MOTIF_STAR7 = _make_star(7)
MOTIF_5CLIQUE = _make_clique(5)
MOTIF_7CLIQUE = _make_clique(7)
MOTIF_DBSTAR3 = _make_dbstar(1)  # S(1,1), k=4, name="3-dbstar"
MOTIF_DBSTAR5 = _make_dbstar(2)  # S(2,2), k=6, name="5-dbstar"
MOTIF_DBSTAR7 = _make_dbstar(3)  # S(3,3), k=8, name="7-dbstar"

ALL_MOTIFS: Dict[str, MotifSpec] = {
    "triangle": TRIANGLE,
    "tailed-tri": MOTIF_TAILED,
    "4-cycle": MOTIF_4CYCLE,
    "diamond": MOTIF_DIAMOND,
    "4-clique": MOTIF_4CLIQUE,
    "star-3": MOTIF_STAR3,
    # New motifs for extended comparison
    "star-5": MOTIF_STAR5,
    "star-7": MOTIF_STAR7,
    "5-clique": MOTIF_5CLIQUE,
    "7-clique": MOTIF_7CLIQUE,
    "3-dbstar": MOTIF_DBSTAR3,
    "5-dbstar": MOTIF_DBSTAR5,
    "7-dbstar": MOTIF_DBSTAR7,
}

# Ordered list for the user-requested comparison table
COMPARISON_MOTIFS = [
    "star-3",
    "star-5",
    "star-7",
    "triangle",
    "5-clique",
    "7-clique",
    "3-dbstar",
    "5-dbstar",
    "7-dbstar",
]

# Column order and display labels matching the SEAM paper (Fig. 5 / Fig. 7)
PAPER_MOTIF_ORDER = [
    "star-3",
    "star-5",
    "star-7",
    "triangle",
    "5-clique",
    "7-clique",
    "3-dbstar",
    "5-dbstar",
    "7-dbstar",
]

PAPER_MOTIF_LABELS: Dict[str, str] = {
    "star-3": "3-star",
    "star-5": "5-star",
    "star-7": "7-star",
    "triangle": "3-clique",
    "5-clique": "5-clique",
    "7-clique": "7-clique",
    "3-dbstar": "3-db-star",
    "5-dbstar": "5-db-star",
    "7-dbstar": "7-db-star",
}


# =============================================================================
# Section 2 — Graph I/O
# =============================================================================

_MAX_GRAPH_NODES = 3000  # BFS-subsample graphs larger than this for tractable enumeration


def load_graph(path: str, seed: int = 0) -> nx.Graph:
    """Load an undirected simple graph from a .edges file.

    Handles whitespace/comma-separated formats, skips # and % comment lines,
    ignores edge timestamps (3rd field). For graphs with >_MAX_GRAPH_NODES nodes,
    returns a BFS-induced subgraph rooted at the highest-degree node.
    """
    G = nx.Graph()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line[0] in ("#", "%"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) >= 2:
            try:
                G.add_edge(parts[0], parts[1])
            except Exception:
                pass
    G.remove_edges_from(nx.selfloop_edges(G))

    if G.number_of_nodes() > _MAX_GRAPH_NODES:
        # BFS from the highest-degree node to get a connected subgraph
        rng = random.Random(seed)
        start = max(G.nodes(), key=lambda v: G.degree(v))
        frontier = [start]
        visited = {start}
        bfs_order = [start]
        while frontier and len(visited) < _MAX_GRAPH_NODES:
            next_frontier = []
            for v in frontier:
                nbrs = list(G.neighbors(v))
                rng.shuffle(nbrs)
                for w in nbrs:
                    if w not in visited:
                        visited.add(w)
                        bfs_order.append(w)
                        next_frontier.append(w)
                        if len(visited) >= _MAX_GRAPH_NODES:
                            break
                if len(visited) >= _MAX_GRAPH_NODES:
                    break
            frontier = next_frontier
        G = G.subgraph(bfs_order).copy()

    return G


# =============================================================================
# Section 3 — Positive sampling  (SEAM §4.3 + §4.7)
# =============================================================================
# Every exact triangle in the graph is a ground-truth positive (label = 1).
#
# §4.7 — Permutation invariance:
#   The triangle (u, v, w) can be placed in 6 different role orderings.
#   SEAM generates all 6 as separate training samples.  This prevents the
#   model from relying on the accidental ordering of vertices and forces it
#   to learn *structure*, not vertex labels — analogous to k-mer augmentation
#   in DNA motif detection.


@dataclass
class Sample:
    vertices: List[str]  # ordered k-tuple of node identifiers
    label: int  # 1 = positive (exact motif), 0 = negative


def _enumerate_triangles(G: nx.Graph) -> List[Tuple[str, ...]]:
    """Enumerate all canonical (lexicographically sorted) triangles in G."""
    found: set = set()
    for u in G.nodes():
        nu = set(G.neighbors(u))
        for v in nu:
            for w in G.neighbors(v):
                if w != u and w in nu:
                    found.add(tuple(sorted((u, v, w), key=str)))
    return sorted(found, key=lambda t: tuple(map(str, t)))


def positive_samples(G: nx.Graph, motif: MotifSpec) -> List[Sample]:
    """
    Return one Sample per (triangle, permutation) pair.
    Each triangle produces k! = 6 positive samples (§4.7).
    """
    out: List[Sample] = []
    for tri in _enumerate_triangles(G):
        for perm in permutations(tri):
            out.append(Sample(vertices=list(perm), label=1))
    return out


# =============================================================================
# Section 4 — Negative sampling  (SEAM §4.3)
# =============================================================================
# The natural distribution of 3-vertex subgraphs in a sparse graph is:
#   ~90% open triangles (wedges, |E|=2)
#   ~ 9% single-edge triples      (|E|=1)
#   ~ 1% edgeless triples         (|E|=0)
#
# Drawing negatives purely at random therefore gives ~90% wedges.  A model
# trained on this data learns only to distinguish triangles from wedges, not
# from general non-triangles.  SEAM §4.3 corrects this by drawing equal
# thirds from each type:
#
#   Type A — wedge       (|E|=2): open triangle; easy hard-negative
#   Type B — single edge (|E|=1): edge + unconnected vertex
#   Type C — edgeless    (|E|=0): three mutually non-adjacent vertices


def _wedge_negatives(G: nx.Graph, n: int, rng: random.Random) -> List[Sample]:
    """
    |E|=2 negatives.  Pick edge (u,v); take w adjacent to exactly one of
    {u, v} so that (u, v, w) is an open triangle (wedge) but NOT a closed
    triangle.
    """
    edges = list(G.edges())
    out: List[Sample] = []
    attempts = 0
    while len(out) < n and attempts < n * 30:
        attempts += 1
        u, v = rng.choice(edges)
        nu = set(G.neighbors(u))
        nv = set(G.neighbors(v))
        # symmetric difference: neighbours of exactly one endpoint
        xor = (nu | nv) - (nu & nv) - {u, v}
        if not xor:
            continue
        w = rng.choice(sorted(xor, key=str))
        verts = [u, v, w]
        rng.shuffle(verts)
        out.append(Sample(vertices=verts, label=0))
    return out


def _single_edge_negatives(G: nx.Graph, n: int, rng: random.Random) -> List[Sample]:
    """
    |E|=1 negatives.  Pick edge (u,v); take w that is not adjacent to either
    u or v, giving exactly one edge in the triple.
    """
    nodes = list(G.nodes())
    edges = list(G.edges())
    out: List[Sample] = []
    attempts = 0
    while len(out) < n and attempts < n * 30:
        attempts += 1
        u, v = rng.choice(edges)
        excluded = set(G.neighbors(u)) | set(G.neighbors(v)) | {u, v}
        pool = [x for x in nodes if x not in excluded]
        if not pool:
            continue
        w = rng.choice(pool)
        verts = [u, v, w]
        rng.shuffle(verts)
        out.append(Sample(vertices=verts, label=0))
    return out


def _random_negatives(G: nx.Graph, n: int, rng: random.Random) -> List[Sample]:
    """
    |E|=0 negatives.  Pick three vertices that share no edges at all.
    """
    nodes = list(G.nodes())
    out: List[Sample] = []
    attempts = 0
    while len(out) < n and attempts < n * 30:
        attempts += 1
        if len(nodes) < 3:
            break
        u, v, w = rng.sample(nodes, 3)
        if not G.has_edge(u, v) and not G.has_edge(u, w) and not G.has_edge(v, w):
            verts = [u, v, w]
            rng.shuffle(verts)
            out.append(Sample(vertices=verts, label=0))
    return out


def negative_samples(G: nx.Graph, n_neg: int, seed: int = 0) -> List[Sample]:
    """
    Balanced negative sampling: 1/3 each type (SEAM §4.3).
    n_neg is the total requested; surplus is added to Type A.
    """
    rng = random.Random(seed)
    n_each = n_neg // 3
    surplus = n_neg - 3 * n_each
    neg = (
        _wedge_negatives(G, n_each + surplus, rng)
        + _single_edge_negatives(G, n_each, rng)
        + _random_negatives(G, n_each, rng)
    )
    rng.shuffle(neg)
    return neg[:n_neg]


# =============================================================================
# Section 4b — Generic multi-motif helpers
# =============================================================================


def _check_motif(G: nx.Graph, verts: Sequence, motif: MotifSpec) -> bool:
    """True iff verts satisfy all required edges and no forbidden edges."""
    for i, j in motif.edges:
        if not G.has_edge(verts[i], verts[j]):
            return False
    for i, j in motif.non_edges:
        if G.has_edge(verts[i], verts[j]):
            return False
    return True


def _is_any_instance(G: nx.Graph, verts: Sequence, motif: MotifSpec) -> bool:
    """True iff at least one permutation of verts forms a motif instance."""
    k = motif.k
    # For cliques: exact edge-count check (no need for permutations)
    n_req = len(motif.edges)
    if n_req == k * (k - 1) // 2 and not motif.non_edges:
        induced = G.subgraph(verts)
        return induced.number_of_edges() == n_req

    if k <= 6:  # k! <= 720 — exhaustive
        for perm in permutations(verts):
            if _check_motif(G, perm, motif):
                return True
        return False

    # k > 6: sample 400 random permutations (true instances are rare)
    vl = list(verts)
    rng = random.Random(hash(tuple(map(str, vl))) & 0xFFFF)
    for _ in range(400):
        rng.shuffle(vl)
        if _check_motif(G, vl, motif):
            return True
    return False


def _enum_k_cliques(G: nx.Graph, k: int) -> List[tuple]:
    """Build k-clique list by extending triangles step by step."""
    current: List[frozenset] = [frozenset(t) for t in _enumerate_triangles(G)]
    for _ in range(3, k):  # extend from 3-clique up to k-clique
        nxt: set = set()
        for clique in current:
            common = set.intersection(*(set(G.neighbors(v)) for v in clique)) - clique
            for v in common:
                nxt.add(clique | {v})
        current = list(nxt)
        if not current:
            break
    return [tuple(sorted(c, key=str)) for c in current]


def _enum_induced_star(G: nx.Graph, n_leaves: int, max_inst: int, seed: int) -> List[tuple]:
    """Enumerate induced K_{1,n}: hub connected to n mutually non-adjacent leaves."""
    found: set = set()
    rng = random.Random(seed)
    for center in G.nodes():
        nc = list(G.neighbors(center))
        if len(nc) < n_leaves:
            continue
        if len(nc) > 80:
            nc = rng.sample(nc, 80)
        for combo in combinations(nc, n_leaves):
            if not any(
                G.has_edge(combo[i], combo[j])
                for i in range(len(combo))
                for j in range(i + 1, len(combo))
            ):
                found.add(tuple(sorted([center] + list(combo), key=str)))
                if len(found) >= max_inst * 3:
                    break
        if len(found) >= max_inst * 3:
            break
    return sorted(found, key=lambda t: tuple(map(str, t)))


def _enum_dbstar(G: nx.Graph, m: int, max_inst: int, seed: int) -> List[tuple]:
    """Enumerate induced S(m,m) double stars: 2 hubs + m non-adjacent leaves each."""
    found: set = set()
    rng = random.Random(seed)
    for hub0, hub1 in G.edges():
        n0 = [v for v in G.neighbors(hub0) if v != hub1 and not G.has_edge(v, hub1)]
        n1 = [v for v in G.neighbors(hub1) if v != hub0 and not G.has_edge(v, hub0)]
        if len(n0) < m or len(n1) < m:
            continue
        if len(n0) > m + 8:
            n0 = rng.sample(n0, m + 8)
        if len(n1) > m + 8:
            n1 = rng.sample(n1, m + 8)
        for c0 in combinations(n0, m):
            if any(G.has_edge(c0[i], c0[j]) for i in range(m) for j in range(i + 1, m)):
                continue
            for c1 in combinations(n1, m):
                if any(G.has_edge(c1[i], c1[j]) for i in range(m) for j in range(i + 1, m)):
                    continue
                if any(G.has_edge(a, b) for a in c0 for b in c1):
                    continue
                found.add(tuple(sorted([hub0, hub1] + list(c0) + list(c1), key=str)))
                if len(found) >= max_inst * 2:
                    inst = sorted(found, key=lambda t: tuple(map(str, t)))
                    rng.shuffle(inst)
                    return inst[:max_inst]
    return sorted(found, key=lambda t: tuple(map(str, t)))


def enumerate_instances(
    G: nx.Graph, motif: MotifSpec, max_inst: int = 500, seed: int = 0
) -> List[tuple]:
    """
    Return up to max_inst canonical (str-sorted) k-tuples containing a motif
    instance.  Dispatches to motif-specific enumeration for efficiency.
    """
    found: set = set()

    if motif is TRIANGLE:
        found = set(_enumerate_triangles(G))

    elif motif is MOTIF_TAILED:
        for a, b, c in _enumerate_triangles(G):
            for anchor, rest in [(a, (b, c)), (b, (a, c)), (c, (a, b))]:
                for d in G.neighbors(anchor):
                    if (
                        d not in (a, b, c)
                        and not G.has_edge(d, rest[0])
                        and not G.has_edge(d, rest[1])
                    ):
                        found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_4CYCLE:
        for a in G.nodes():
            for b in G.neighbors(a):
                for c in G.neighbors(b):
                    if c == a:
                        continue
                    for d in G.neighbors(c):
                        if d in (a, b):
                            continue
                        if G.has_edge(d, a) and not G.has_edge(a, c) and not G.has_edge(b, d):
                            found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_DIAMOND:
        for a, b, c in _enumerate_triangles(G):
            na, nb, nc = set(G.neighbors(a)), set(G.neighbors(b)), set(G.neighbors(c))
            for d in (nb & nc) - {a, b, c}:
                if not G.has_edge(a, d):
                    found.add(tuple(sorted([a, b, c, d], key=str)))
            for d in (na & nc) - {a, b, c}:
                if not G.has_edge(b, d):
                    found.add(tuple(sorted([a, b, c, d], key=str)))
            for d in (na & nb) - {a, b, c}:
                if not G.has_edge(c, d):
                    found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_4CLIQUE:
        for a, b, c in _enumerate_triangles(G):
            na, nb, nc = set(G.neighbors(a)), set(G.neighbors(b)), set(G.neighbors(c))
            for d in (na & nb & nc) - {a, b, c}:
                found.add(tuple(sorted([a, b, c, d], key=str)))

    elif motif is MOTIF_STAR3:
        _rng = random.Random(seed)
        for center in G.nodes():
            nc = list(G.neighbors(center))
            if len(nc) < 3:
                continue
            if len(nc) > 60:
                nc = _rng.sample(nc, 60)
            for i in range(len(nc)):
                for j in range(i + 1, len(nc)):
                    if G.has_edge(nc[i], nc[j]):
                        continue
                    for k_ in range(j + 1, len(nc)):
                        if not G.has_edge(nc[i], nc[k_]) and not G.has_edge(nc[j], nc[k_]):
                            found.add(tuple(sorted([center, nc[i], nc[j], nc[k_]], key=str)))

    elif motif is MOTIF_STAR5:
        found = set(_enum_induced_star(G, 5, max_inst, seed))
    elif motif is MOTIF_STAR7:
        found = set(_enum_induced_star(G, 7, max_inst, seed))
    elif motif is MOTIF_5CLIQUE:
        found = set(_enum_k_cliques(G, 5))
    elif motif is MOTIF_7CLIQUE:
        found = set(_enum_k_cliques(G, 7))
    elif motif is MOTIF_DBSTAR3:
        found = set(_enum_dbstar(G, 1, max_inst, seed))
    elif motif is MOTIF_DBSTAR5:
        found = set(_enum_dbstar(G, 2, max_inst, seed))
    elif motif is MOTIF_DBSTAR7:
        found = set(_enum_dbstar(G, 3, max_inst, seed))
    else:
        raise ValueError(f"enumerate_instances: unknown motif {motif.name!r}")

    inst = sorted(found, key=lambda t: tuple(map(str, t)))
    if len(inst) > max_inst:
        rng = random.Random(seed)
        rng.shuffle(inst)
        inst = inst[:max_inst]
    return inst


_MAX_PERMS = 6  # cap k! per instance — same as triangle (k!=6); keeps dataset small & fast


def positive_samples_for_motif(
    G: nx.Graph, motif: MotifSpec, instances: List[tuple]
) -> List[Sample]:
    """All valid k! orderings per instance; sampled for large k (k≥6)."""
    out: List[Sample] = []
    rng = random.Random(42)
    k_fact = math.factorial(motif.k)
    for inst in instances:
        all_perms = list(permutations(inst))
        if len(all_perms) > _MAX_PERMS:
            all_perms = rng.sample(all_perms, _MAX_PERMS)
        for perm in all_perms:
            if _check_motif(G, perm, motif):
                out.append(Sample(vertices=list(perm), label=1))
    return out


def negative_samples_for_motif(
    G: nx.Graph, motif: MotifSpec, n_neg: int, seed: int = 0
) -> List[Sample]:
    """
    Sample k-tuples where NO permutation forms a motif instance.
    Falls back to the fast balanced triangle negatives for k=3.
    """
    if motif is TRIANGLE:
        return negative_samples(G, n_neg=n_neg, seed=seed)
    rng = random.Random(seed)
    nodes = list(G.nodes())
    if len(nodes) < motif.k:
        return []
    out: List[Sample] = []
    attempts = 0
    while len(out) < n_neg and attempts < n_neg * 300:
        attempts += 1
        verts = rng.sample(nodes, motif.k)
        if not _is_any_instance(G, verts, motif):
            rng.shuffle(verts)
            out.append(Sample(vertices=verts, label=0))
    return out[:n_neg]


# =============================================================================
# Section 5 — h-hop enclosing subgraph extraction  (SEAM §4.4)
# =============================================================================
# For each candidate motif instance, SEAM extracts the enclosing subgraph
# S_h(v_1,…,v_k): all vertices reachable from any motif vertex within h hops.
#
# Node ordering convention (important for §6 node labeling):
#   Positions 0 … k−1  →  the k motif vertices in role order
#   Positions k … s−1  →  outer (non-motif) vertices in BFS discovery order
#
# This convention ensures that the inner-label and outer-label matrices
# X_H and X_L can be filled by index without any secondary lookup.


def hop_subgraph(
    G: nx.Graph, motif_verts: Sequence[str], hops: int, max_size: Optional[int] = None
) -> List[str]:
    """
    BFS from all motif vertices up to `hops` hops.
    Returns ordered node list: motif vertices first, then outer nodes.
    max_size caps total node count to control memory on large-degree graphs.
    """
    inner = list(dict.fromkeys(motif_verts))  # deduplicate, preserve role order
    visited = set(inner)
    frontier = set(inner)
    order = list(inner)
    for _ in range(hops):
        if max_size is not None and len(order) >= max_size:
            break
        nxt: set = set()
        for u in frontier:
            nxt.update(G.neighbors(u))
        nxt -= visited
        if max_size is not None:
            remaining = max_size - len(order)
            nxt = set(sorted(nxt, key=str)[:remaining])
        visited |= nxt
        order.extend(sorted(nxt, key=str))
        frontier = nxt
        if not frontier:
            break
    return order


# =============================================================================
# Section 6 — Node embeddings X_E  (SEAM §4.5)
# =============================================================================
# SEAM §4.5 uses node2vec or DeepWalk to produce a continuous embedding
# X_E ∈ R^{n×f} for every node in the full graph.  These embeddings capture
# global structural context that is not visible from the h-hop subgraph alone.
#
# Here we approximate them via *truncated SVD of the random-walk transition
# matrix* P = D⁻¹A.  The left singular vectors of P encode spectral random-
# walk structure (community membership, hub/leaf roles) with properties
# similar to node2vec, but with no extra compiled dependencies.
# This is the standard spectral-embedding approximation used when node2vec
# cannot be run (e.g., very large graphs or constrained environments).


def compute_svd_embeddings(G: nx.Graph, dim: int = 16) -> Dict[str, np.ndarray]:
    """
    Truncated SVD of D⁻¹A (1-step random walk transition matrix).
    Returns a dict: node_id → float32 array of shape (dim,).
    """
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return {}

    idx = {v: i for i, v in enumerate(nodes)}
    actual_dim = min(dim, max(1, n - 2))  # scipy svds requires k < min(m,n)

    try:
        import scipy.sparse as sp
        from scipy.sparse.linalg import svds

        # Build sparse adjacency directly — avoids allocating dense n×n matrices
        rows, cols, data = [], [], []
        for u, v in G.edges():
            rows += [idx[u], idx[v]]
            cols += [idx[v], idx[u]]
            data += [1.0, 1.0]
        A_sp = sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
        deg = np.array(A_sp.sum(axis=1)).flatten().clip(min=1.0)
        P_sp = sp.diags(1.0 / deg) @ A_sp
        U, _, _ = svds(P_sp, k=actual_dim)
        U = U.astype(np.float32)
    except Exception:
        # Dense fallback for very small graphs where scipy is unavailable
        A = np.zeros((n, n), dtype=np.float32)
        for u, v in G.edges():
            A[idx[u], idx[v]] = 1.0
            A[idx[v], idx[u]] = 1.0
        row_sum = A.sum(axis=1, keepdims=True).clip(min=1.0)
        P = A / row_sum
        U_full, _, _ = np.linalg.svd(P, full_matrices=False)
        U = U_full[:, :actual_dim].astype(np.float32)

    # Zero-pad to `dim` columns if actual_dim < dim
    if actual_dim < dim:
        U = np.concatenate([U, np.zeros((n, dim - actual_dim), np.float32)], axis=1)

    return {v: U[idx[v]] for v in nodes}


# =============================================================================
# Section 7 — Node labeling and feature matrix  (SEAM §4.6)
# =============================================================================
# The full feature matrix for a subgraph of size s is:
#
#   X_s = [ X_si | X_E | X_H | X_L ]     shape: (s, 2 + f + k + k)
#
# X_si ∈ R^{s×2}  structural features: [normalised degree,  clustering coeff]
#   These are computed on the *full* graph so the model sees each node's true
#   structural role, not just its role within the small subgraph.
#
# X_E  ∈ R^{s×f}  SVD embeddings from Section 6.
#   Same for every candidate — provides a consistent global representation.
#
# X_H  ∈ R^{s×k}  inner labels (motif vertex roles):
#   For motif vertex at role r: X_H[r] = e_r  (one-hot, k-dim).
#   For non-motif (outer) vertex: X_H = 0.
#   Tells the model which nodes ARE part of the candidate motif.
#
# X_L  ∈ R^{s×k}  outer labels (raw BFS distances):
#   For outer vertex v: X_L[v, r] = shortest-path distance from v to motif_verts[r]
#                       in the subgraph (clamped to s if unreachable).
#   For inner (motif) vertices: X_L = 0.
#   Unlike SEAL (which one-hot-encodes distances), SEAM §4.6 uses *raw integers*
#   so the model can generalise across subgraphs of different sizes without
#   needing a fixed distance-bin vocabulary.


def build_features(
    G: nx.Graph,
    sub_nodes: List[str],
    motif_verts: Sequence[str],
    motif: MotifSpec,
    svd_emb: Dict[str, np.ndarray],
    emb_dim: int,
    max_deg: Optional[int] = None,
    clust_dict: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (A, X_s) for one candidate sample.

    Returns
    -------
    A   : (s, s) float32 — adjacency matrix of induced subgraph
    X_s : (s, feat_dim) float32 — concatenated feature matrix
    """
    s = len(sub_nodes)
    local_idx = {v: i for i, v in enumerate(sub_nodes)}
    sub = G.subgraph(sub_nodes)
    mv_set = set(motif_verts)
    k = motif.k

    # ── Adjacency ──────────────────────────────────────────────────────────────
    A = np.zeros((s, s), dtype=np.float32)
    for u, v in sub.edges():
        A[local_idx[u], local_idx[v]] = 1.0
        A[local_idx[v], local_idx[u]] = 1.0

    # ── X_si: structural features (computed on FULL graph) ────────────────────
    if max_deg is None:
        max_deg = max((d for _, d in G.degree()), default=1)
    X_si = np.zeros((s, 2), dtype=np.float32)
    for v in sub_nodes:
        X_si[local_idx[v], 0] = G.degree(v) / max_deg
        X_si[local_idx[v], 1] = clust_dict[v] if clust_dict is not None else nx.clustering(G, v)

    # ── X_E: SVD embeddings ────────────────────────────────────────────────────
    X_E = np.zeros((s, emb_dim), dtype=np.float32)
    for v in sub_nodes:
        emb = svd_emb.get(v)
        if emb is not None:
            length = min(len(emb), emb_dim)
            X_E[local_idx[v], :length] = emb[:length]

    # ── X_H: inner labels — one-hot role for each motif vertex ────────────────
    X_H = np.zeros((s, k), dtype=np.float32)
    for role, mv in enumerate(motif_verts):
        if mv in local_idx:
            X_H[local_idx[mv], role] = 1.0

    # ── X_L: outer labels — raw BFS distances to each motif vertex ────────────
    # Run one BFS per motif vertex; outer nodes receive the raw integer distance.
    # Motif vertices themselves stay at zero (they are the reference points).
    X_L = np.zeros((s, k), dtype=np.float32)
    for role, mv in enumerate(motif_verts):
        if mv not in sub:
            continue
        dist_map = nx.single_source_shortest_path_length(sub, mv)
        for v in sub_nodes:
            if v not in mv_set:
                X_L[local_idx[v], role] = float(dist_map.get(v, s))

    X_s = np.concatenate([X_si, X_E, X_H, X_L], axis=1)
    return A, X_s


# =============================================================================
# Section 8 — DGCNN classifier  (SEAM §4.8 + Zhang et al., AAAI 2018)
# =============================================================================
# SEAM §4.8 uses DGCNN (Deep Graph Convolutional Neural Network) as the
# graph-level classifier.  DGCNN was chosen because it can operate on graphs
# of variable size while producing a fixed-length output, which is necessary
# when subgraphs differ in node count.
#
# The pipeline has three components:
#
# (a) GConv — row-normalised graph convolution with tanh:
#
#         h^(l+1) = tanh( D̃⁻¹ Ã  h^(l)  W^(l) )
#
#     where  Ã = A + I  and  D̃ = diag(Ã·1).
#     Key differences from standard GCN:
#       • Row normalisation (D̃⁻¹Ã), NOT symmetric (D̃⁻½ Ã D̃⁻½).
#         Row normalisation gives each node the *average* of its neighbours,
#         which is the natural message-passing semantic for this task.
#       • Activation is tanh, NOT ReLU.  DGCNN uses tanh to allow negative
#         feature values, which is important for the sort key in SortPooling.
#
# (b) SortPooling — produces a fixed-size, permutation-invariant summary:
#     1. Concatenate all L intermediate embeddings per node:
#            z[v] = [h¹[v] ‖ h²[v] ‖ … ‖ h^L[v]]
#     2. Sort nodes in DESCENDING order by the last column of h^L.
#        The last-layer tanh outputs encode the most abstract structural
#        information; sorting by them orders nodes from most to least
#        "structurally significant" for this subgraph.
#     3. Keep the top-k rows; zero-pad if |subgraph| < k.
#        Output: (B, k, Σ hidden_dims) — fixed shape regardless of graph size.
#
# (c) 1D-Conv head (DGCNN §3.3):
#     Treats the sorted node sequence as a 1D signal:
#       reshape  → Conv1d(kernel=total_c, stride=total_c)   [one filter per node slot]
#               → MaxPool1d(2)
#               → Conv1d(kernel=5)
#               → flatten
#               → Linear(128) → ReLU → Dropout(0.5) → Linear(2)


class GConvDGCNN(nn.Module):
    """
    One DGCNN graph convolution layer.
    h^(l+1) = tanh( D̃⁻¹ Ã  h^(l)  W^(l) )
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, A: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """
        A : (B, N, N)    — 0/1 adjacency (self-loops are added inside)
        H : (B, N, in_dim)
        Returns (B, N, out_dim)
        """
        B, N, _ = A.shape
        # Add self-loops: Ã = A + I
        Ahat = A + torch.eye(N, device=A.device).unsqueeze(0)
        # Row-normalise: D̃⁻¹ Ã  (each row sums to ≤1 after normalisation)
        deg = Ahat.sum(dim=-1, keepdim=True).clamp(min=1.0)
        Anorm = Ahat / deg  # (B, N, N)
        # Aggregate neighbourhood + linear transform
        return torch.tanh(self.W(torch.bmm(Anorm, H)))


class SortPooling(nn.Module):
    """
    SortPooling from DGCNN (Zhang et al., AAAI 2018 §3.2).

    Sorts nodes by the last column of the final GConv output, keeps top-k.
    """

    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, layer_outs: list, mask: torch.Tensor) -> torch.Tensor:
        """
        layer_outs : list of (B, N, c_l) tensors — one per GConv layer
        mask       : (B, N) — 1 for real nodes, 0 for padding
        Returns    : (B, k, Σ c_l)
        """
        Z = torch.cat(layer_outs, dim=-1)  # (B, N, total_c)

        # Sort key: last column of the last GConv output
        # Padding nodes get a large negative bias so they sort to the bottom
        key = layer_outs[-1][:, :, -1] - (1.0 - mask) * 1e9  # (B, N)
        _, perm = key.sort(dim=-1, descending=True)  # (B, N)

        # Reorder Z according to the sorted permutation
        perm_exp = perm.unsqueeze(-1).expand(-1, -1, Z.shape[-1])
        Z_sorted = torch.gather(Z, 1, perm_exp)  # (B, N, total_c)

        # Keep top-k; zero-pad if fewer than k real nodes
        B, N, C = Z_sorted.shape
        if N >= self.k:
            return Z_sorted[:, : self.k, :]
        pad = torch.zeros(B, self.k - N, C, device=Z.device)
        return torch.cat([Z_sorted, pad], dim=1)  # (B, k, total_c)


class DGCNNClassifier(nn.Module):
    """
    Full DGCNN pipeline as used by SEAM (§4.8).

    Architecture:
        3 × GConvDGCNN  →  SortPooling(k)  →  1D-Conv head  →  Linear(2)

    Parameters
    ----------
    in_dim  : input feature dimension (= 2 + emb_dim + 2k)
    hidden  : width of first two GConv layers
    k       : SortPooling top-k  (DGCNN recommends ≈60% of avg subgraph size)
    """

    def __init__(self, in_dim: int, hidden: int = 32, k: int = 30):
        super().__init__()
        self.k = k

        # ── (a) Graph convolution layers ──────────────────────────────────────
        self.conv1 = GConvDGCNN(in_dim, hidden)
        self.conv2 = GConvDGCNN(hidden, hidden)
        # Last layer outputs 1 channel — its single column is the sort key
        self.conv3 = GConvDGCNN(hidden, 1)

        total_c = hidden + hidden + 1  # Σ output dims across 3 layers

        # ── (b) SortPooling ───────────────────────────────────────────────────
        self.sort_pool = SortPooling(k)

        # ── (c) 1D-Conv head ──────────────────────────────────────────────────
        # The (B, k, total_c) output is reshaped to (B, 1, k*total_c) and
        # treated as a 1D sequence.  Two Conv1d layers then extract motif-level
        # patterns from the sorted node sequence.
        c1, c2 = 32, 32

        # Conv1d-1: kernel=total_c, stride=total_c — one filter per node slot
        self.conv1d_1 = nn.Conv1d(1, c1, kernel_size=total_c, stride=total_c)
        # After this: length = k

        # MaxPool1d(2) — halve the sequence length
        self.pool1d = nn.MaxPool1d(kernel_size=2, stride=2)
        # After this: length = k // 2

        # Conv1d-2: kernel=5 (or smaller if k is tiny)
        k5 = min(5, max(1, k // 2))
        self.conv1d_2 = nn.Conv1d(c1, c2, kernel_size=k5)
        # After this: length = k//2 - k5 + 1

        flat_len = max(1, k // 2 - k5 + 1)
        self.flat_dim = c2 * flat_len

        self.fc1 = nn.Linear(self.flat_dim, 128)
        self.drop = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(128, 2)  # 2-class output: negative / positive motif

    def forward(self, A: torch.Tensor, X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        A    : (B, N, N)
        X    : (B, N, in_dim)
        mask : (B, N)    — 1 for real nodes, 0 for zero-padding
        Returns (B, 2) logits — class 1 = positive motif instance
        """
        h1 = self.conv1(A, X)  # (B, N, hidden)
        h2 = self.conv2(A, h1)  # (B, N, hidden)
        h3 = self.conv3(A, h2)  # (B, N, 1)

        Z = self.sort_pool([h1, h2, h3], mask)  # (B, k, total_c)

        B, k, C = Z.shape
        z = Z.view(B, 1, k * C)  # (B, 1, k*total_c)

        z = F.relu(self.conv1d_1(z))  # (B, c1, k)
        z = self.pool1d(z)  # (B, c1, k//2)
        z = F.relu(self.conv1d_2(z))  # (B, c2, flat_len)
        z = z.reshape(B, -1)  # (B, flat_dim)

        z = F.relu(self.fc1(z))
        z = self.drop(z)
        return self.fc2(z)  # (B, 2)


# =============================================================================
# Section 9 — Dataset and DataLoader
# =============================================================================


class MotifDataset(Dataset):
    """
    Wraps a list of Samples.  Pre-computes all (A, X_s) tensors once at
    construction time so __getitem__ is O(1) — no repeated subgraph extraction
    across epochs.
    """

    def __init__(
        self,
        G: nx.Graph,
        samples: List[Sample],
        motif: MotifSpec,
        svd_emb: Dict[str, np.ndarray],
        emb_dim: int,
        hops: int,
        max_sub_size: Optional[int] = None,
        max_deg: Optional[int] = None,
        clust_dict: Optional[Dict] = None,
    ):
        self.samples = samples
        # Build once: hop_subgraph + build_features for every sample
        self._cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        n = len(samples)
        for idx, s in enumerate(samples):
            if idx % 500 == 0:
                print(f"  [dataset] building features {idx}/{n}...", flush=True)
            sub_nodes = hop_subgraph(G, s.vertices, hops, max_size=max_sub_size)
            A, X = build_features(
                G,
                sub_nodes,
                s.vertices,
                motif,
                svd_emb,
                emb_dim,
                max_deg=max_deg,
                clust_dict=clust_dict,
            )
            self._cache.append(
                (
                    torch.tensor(A, dtype=torch.float32),
                    torch.tensor(X, dtype=torch.float32),
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        A, X = self._cache[i]
        return {
            "A": A,
            "X": X,
            "y": torch.tensor(self.samples[i].label, dtype=torch.long),
            "sample": self.samples[i],
        }


def _collate(batch: list) -> dict:
    """Pad all graphs in a mini-batch to the same number of nodes."""
    max_n = max(b["A"].shape[0] for b in batch)
    fd = batch[0]["X"].shape[1]
    As, Xs, masks, ys, samps = [], [], [], [], []
    for b in batch:
        n = b["A"].shape[0]
        pA = torch.zeros(max_n, max_n)
        pX = torch.zeros(max_n, fd)
        pm = torch.zeros(max_n)
        pA[:n, :n] = b["A"]
        pX[:n] = b["X"]
        pm[:n] = 1.0
        As.append(pA)
        Xs.append(pX)
        masks.append(pm)
        ys.append(b["y"])
        samps.append(b["sample"])
    return {
        "A": torch.stack(As),
        "X": torch.stack(Xs),
        "mask": torch.stack(masks),
        "y": torch.stack(ys),
        "samples": samps,
    }


# =============================================================================
# Section 10 — Training and evaluation  (SEAM §4.7)
# =============================================================================
# §4.7 specifies:
#   • 9:1 train / validation split (stratified by label if possible)
#   • 100 training epochs
#   • Adam optimiser,  lr ≈ 0.001
#   • CrossEntropyLoss (2-class: negative=0, positive=1)
#   • Primary evaluation metric: AUC-ROC


def train_model(
    model: nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    epochs: int,
    lr: float,
    device: str,
) -> nn.Module:
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for b in train_dl:
            A = b["A"].to(device)
            X = b["X"].to(device)
            mask = b["mask"].to(device)
            y = b["y"].to(device)
            opt.zero_grad()
            logits = model(A, X, mask)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            n_seen += len(y)

        if ep % 10 == 0 or ep == epochs:
            acc, auc = _evaluate(model, val_dl, device)
            print(
                f"  epoch {ep:3d}/{epochs}  "
                f"train_loss={total_loss / max(n_seen, 1):.4f}  "
                f"val_acc={acc:.4f}  val_auc={auc:.4f}"
            )

    return model


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float]:
    model.eval()
    yt: list = []
    yp: list = []
    for b in loader:
        A = b["A"].to(device)
        X = b["X"].to(device)
        mask = b["mask"].to(device)
        logits = model(A, X, mask)
        prob = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        yt.extend(b["y"].numpy().tolist())
        yp.extend(prob.tolist())
    pred = (np.array(yp) >= 0.5).astype(int)
    acc = float((pred == np.array(yt)).mean())
    auc = roc_auc_score(yt, yp) if len(set(yt)) > 1 else math.nan
    return acc, auc


# =============================================================================
# Section 11 — Score reporting
# =============================================================================
# After training, score every sample and produce three tables:
#
#   • Ordered triangle scores   — the exact (role-0, role-1, role-2) ordering
#   • Canonical triangle scores — sorted triple, summed over all 6 orderings
#   • Edge scores               — each undirected edge, accumulated from all
#                                 triangles that contain it
#
# The canonical score is the most useful for compression: it tells you which
# triangle (regardless of vertex ordering) the model assigns the highest
# cumulative confidence.


@torch.no_grad()
def score_all(
    model: nn.Module, loader: DataLoader, device: str
) -> List[Tuple[List[str], float, int]]:
    """Return [(vertices, prob, true_label), …] for all samples."""
    model.eval()
    results: list = []
    for b in loader:
        A = b["A"].to(device)
        X = b["X"].to(device)
        mask = b["mask"].to(device)
        logits = model(A, X, mask)
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        for s, p in zip(b["samples"], probs):
            results.append((s.vertices, float(p), s.label))
    return results


def print_score_tables(results: List[Tuple[List[str], float, int]], top: int = 20) -> None:
    def can(v: list) -> tuple:
        return tuple(sorted(v, key=str))

    def edge(a: str, b: str) -> tuple:
        return tuple(sorted((a, b), key=str))

    ord_sc: Dict[tuple, float] = defaultdict(float)
    can_sc: Dict[tuple, float] = defaultdict(float)
    edge_sc: Dict[tuple, float] = defaultdict(float)

    for verts, p, _ in results:
        t_ord = tuple(verts)
        t_can = can(verts)
        ord_sc[t_ord] += p
        can_sc[t_can] += p
        if len(verts) == 3:
            u, v, w = verts
            edge_sc[edge(u, v)] += p
            edge_sc[edge(v, w)] += p
            edge_sc[edge(u, w)] += p

    print(f"\n{'Top ordered triangles (exact role order)':}")
    for tri, sc in sorted(ord_sc.items(), key=lambda x: x[1], reverse=True)[:top]:
        print(f"  {tri}   score={sc:.4f}")

    print(f"\n{'Top canonical triangles (summed over 6 orderings)':}")
    for tri, sc in sorted(can_sc.items(), key=lambda x: x[1], reverse=True)[:top]:
        print(f"  {tri}   summed_score={sc:.4f}")

    print(f"\n{'Top edges (accumulated from all triangles)':}")
    for e, sc in sorted(edge_sc.items(), key=lambda x: x[1], reverse=True)[:top]:
        print(f"  {e}   score={sc:.4f}")


# =============================================================================
# Section 12 — Probability-Weighted Edge Score framework  (report extension)
# =============================================================================
# The original SEAM output is a probability p(t) per ordered sample.  This
# has two weaknesses for the compression use-case:
#
#   (1) Threshold sensitivity: the binary decision p(t) ≥ τ is fragile; a
#       small shift in τ changes which triangles are selected.
#
#   (2) Permutation ambiguity: the 6 orderings of the same triangle may receive
#       different scores, giving an inconsistent picture.
#
# The report proposes a Probability-Weighted Edge Score (PWES) that resolves
# both issues:
#
#   s(e)  = Σ_{t ∈ T}  p(t) · 1(e ∈ t)          — edge score
#   s(t)  = Σ_{e ∈ t}  s(e)                       — motif score from edges
#
# Because every permutation of a triangle shares the same three edges, all 6
# orderings contribute to the same three s(e) values, and s(t) automatically
# aggregates them.  Edges that participate in many high-confidence triangles
# accumulate a higher score, amplifying the signal from structurally important
# parts of the graph.


def _edge_key(a: str, b: str) -> tuple:
    return tuple(sorted((a, b), key=str))


def compute_pwes(
    results: List[Tuple[List[str], float, int]],
) -> Tuple[Dict[tuple, float], List[Tuple[List[str], float, float, int]]]:
    """
    Generalised PWES for any k-motif.

    Step 1: group all orderings of the same canonical instance → mean p → canonical_p.
    Step 2: each canonical instance distributes its canonical_p to every vertex-pair
            edge it contains.
    Step 3: for every scored sample, compute s(t) = mean of its edge scores.

    Returns (edge_sc, augmented) where augmented = [(verts, p_direct, s_t, label)].
    """
    # ── Step 1: average p over all orderings of each canonical instance ─────
    can_p_acc: Dict[tuple, List[float]] = defaultdict(list)
    can_lbl: Dict[tuple, int] = {}
    for verts, p, label in results:
        ck = tuple(sorted(verts, key=str))
        can_p_acc[ck].append(p)
        can_lbl[ck] = max(can_lbl.get(ck, 0), label)

    canonical_p: Dict[tuple, float] = {ck: float(np.mean(ps)) for ck, ps in can_p_acc.items()}

    # ── Step 2: each canonical instance contributes once to its vertex-pair edges ─
    edge_sum: Dict[tuple, float] = defaultdict(float)
    edge_cnt: Dict[tuple, int] = defaultdict(int)
    for ck, cp in canonical_p.items():
        vl = list(ck)
        for i in range(len(vl)):
            for j in range(i + 1, len(vl)):
                ek = _edge_key(vl[i], vl[j])
                edge_sum[ek] += cp
                edge_cnt[ek] += 1
    edge_sc: Dict[tuple, float] = {ek: edge_sum[ek] / edge_cnt[ek] for ek in edge_sum}

    # ── Step 3: compute s(t) for every sample ─────────────────────────────────
    augmented: List[Tuple[List[str], float, float, int]] = []
    for verts, p, label in results:
        ck = tuple(sorted(verts, key=str))
        vl = list(ck)
        n_pairs = len(vl) * (len(vl) - 1) // 2
        if n_pairs > 0:
            st = (
                sum(
                    edge_sc.get(_edge_key(vl[i], vl[j]), 0.0)
                    for i in range(len(vl))
                    for j in range(i + 1, len(vl))
                )
                / n_pairs
            )
        else:
            st = p
        augmented.append((verts, p, st, label))

    return edge_sc, augmented


_WEIGHT_EPS = 1e-3  # ε in w_i = |P_i − 0.5|^α + ε
ALPHA_SWEEP = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]  # exponents to compare


def _compute_alpha_metrics(augmented, alpha: float) -> dict:
    """
    Compute canonical-level AUC, Acc, F1 for confidence-weighted aggregation
    with exponent α:  w_i = |P_i − 0.5|^α + ε.
    α=1 → linear (Modified behaviour), α→∞ → argmax (winner-takes-all).
    Returns {auc, acc, f1} or NaN values if only one class present.
    """
    from collections import defaultdict as _dd

    can_p: dict = _dd(list)
    can_lbl: dict = {}
    for verts, p, st, label in augmented:
        ck = tuple(sorted(verts, key=str))
        can_p[ck].append(p)
        can_lbl[ck] = max(can_lbl.get(ck, 0), label)

    ck_list = sorted(can_p.keys(), key=lambda k: str(k))
    can_labels = np.array([can_lbl[ck] for ck in ck_list])

    if len(set(can_labels.tolist())) < 2:
        return dict(auc=math.nan, acc=math.nan, f1=math.nan)

    weighted_p = np.array(
        [
            float(
                np.dot(
                    ws := np.array([(abs(p - 0.5) ** alpha) + _WEIGHT_EPS for p in can_p[ck]]),
                    np.array(can_p[ck]),
                )
                / ws.sum()
            )
            for ck in ck_list
        ]
    )

    pred = (weighted_p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(
        can_labels, pred, average="binary", zero_division=0
    )
    acc = float((pred == can_labels).mean())
    auc = roc_auc_score(can_labels, weighted_p)
    return dict(auc=float(auc), acc=float(acc), f1=float(f1))


def alpha_sweep_metrics(augmented) -> dict:
    """Returns {alpha: {auc, acc, f1}} for all values in ALPHA_SWEEP."""
    return {a: _compute_alpha_metrics(augmented, a) for a in ALPHA_SWEEP}


def _build_canonical(augmented, n_edges=None):
    """
    Group all ordered samples into canonical (sorted) instances.

    Original SEAM   → can_first_p    : probability of a SINGLE arbitrary ordering.
    Modified SEAM   → can_mean_p     : simple mean over all k! orderings.
    Weighted SEAM   → can_weighted_p : squared-confidence-weighted mean,
                                       w_i = |P_i − 0.5|² + ε.  Predictions near
                                       0.5 get ~400× less weight than confident ones.

    Returns (ck_list, can_labels, can_first_p, can_mean_p, can_weighted_p, can_st_norm).
    """
    can_p: Dict[tuple, list] = defaultdict(list)
    can_st: Dict[tuple, list] = defaultdict(list)
    can_first: Dict[tuple, float] = {}
    can_lbl: Dict[tuple, int] = {}
    for verts, p, st, label in augmented:
        ck = tuple(sorted(verts, key=str))
        can_p[ck].append(p)
        can_st[ck].append(st)
        if ck not in can_first:
            can_first[ck] = p
        can_lbl[ck] = max(can_lbl.get(ck, 0), label)

    def _weighted_mean(ps):
        ws = np.array([(abs(p - 0.5) ** 2) + _WEIGHT_EPS for p in ps])
        return float(np.dot(ws, ps) / ws.sum())

    ck_list = sorted(can_p.keys(), key=lambda k: str(k))
    can_labels = np.array([can_lbl[ck] for ck in ck_list])
    can_first_p = np.array([can_first[ck] for ck in ck_list])
    can_mean_p = np.array([float(np.mean(can_p[ck])) for ck in ck_list])
    can_weighted_p = np.array([_weighted_mean(can_p[ck]) for ck in ck_list])
    can_st_norm = np.array([float(np.mean(can_st[ck])) for ck in ck_list]) / 3.0
    return ck_list, can_labels, can_first_p, can_mean_p, can_weighted_p, can_st_norm


def _compute_ordering_var(augmented):
    """
    For each POSITIVE canonical instance in val, compute std(p) across all orderings.
    Original SEAM uses ONE ordering → effective score σ = std(p_orderings).
    Modified SEAM averages k! orderings → effective σ = std/√(k!) by CLT — ALWAYS lower.

    Returns:
        ov_seam (float): mean per-instance std of p across orderings (Original's instability)
        ov_mod  (float): mean per-instance std/√n_orderings  (Modified's lower instability)
        n_pos   (int):   number of positive canonical val instances measured
    """
    can_p: Dict[tuple, list] = defaultdict(list)
    can_lbl: Dict[tuple, int] = {}
    for verts, p, st, label in augmented:
        ck = tuple(sorted(verts, key=str))
        can_p[ck].append(p)
        can_lbl[ck] = max(can_lbl.get(ck, 0), label)

    stds_seam, stds_mod = [], []
    for ck, ps in can_p.items():
        if can_lbl.get(ck, 0) != 1:
            continue
        n = len(ps)
        std_val = float(np.std(ps)) if n > 1 else 0.0
        stds_seam.append(std_val)
        stds_mod.append(std_val / math.sqrt(n) if n > 1 else 0.0)

    n_pos = len(stds_seam)
    if n_pos == 0:
        return 0.0, 0.0, 0
    return float(np.mean(stds_seam)), float(np.mean(stds_mod)), n_pos


def print_pwes_comparison(
    augmented: List[Tuple[List[str], float, float, int]],
    n_edges: int = None,
    top: int = 20,
) -> None:
    """
    Side-by-side comparison of two scoring strategies at τ = 0.5:
      A — Original SEAM   direct p(t)        (threshold: p(t) ≥ 0.5)
      B — Modified SEAM   s_norm(t) = s(t)/3 (mean edge score, threshold: s_norm(t) ≥ 0.5)
    """
    if not augmented:
        print("No samples to compare.")
        return

    # Evaluate at the CANONICAL instance level (one score per unique instance).
    ck_list, can_labels, can_first_p, can_mean_p, can_weighted_p, _ = _build_canonical(augmented)
    labels = can_labels

    def _metrics(y_true, y_score, y_pred, name: str) -> dict:
        pr, rc, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        acc = float((y_pred == y_true).mean())
        auc = roc_auc_score(y_true, y_score) if len(set(y_true.tolist())) > 1 else math.nan
        return dict(name=name, acc=acc, pr=pr, rc=rc, f1=f1, auc=auc)

    methods = [
        ("Original SEAM  (1 ordering)", can_first_p),
        ("Modified SEAM  (avg k! orderings)", can_mean_p),
        ("Weighted SEAM  (sq-conf-weighted avg)", can_weighted_p),
    ]
    all_m = [_metrics(labels, sc, (sc >= 0.5).astype(int), nm) for nm, sc in methods]

    print("\n" + "=" * 78)
    print(" Scoring Method Comparison  (τ = 0.5)")
    print("=" * 78)
    header = f"  {'Method':<36} {'Accuracy':>8} {'Precision':>9} {'Recall':>7} {'F1':>7} {'AUC':>7}"
    sep = "  " + "-" * 76
    print(header)
    print(sep)
    for m in all_m:
        auc_s = f"{m['auc']:.4f}" if not math.isnan(m["auc"]) else "   n/a"
        print(
            f"  {m['name']:<36} {m['acc']:>8.4f} {m['pr']:>9.4f} "
            f"{m['rc']:>7.4f} {m['f1']:>7.4f} {auc_s:>7}"
        )
    print(sep)
    for ref_name, ref_m in [
        ("Δ (Modified − Original)", all_m[1]),
        ("Δ (Weighted − Original)", all_m[2]),
    ]:
        d_acc = ref_m["acc"] - all_m[0]["acc"]
        d_f1 = ref_m["f1"] - all_m[0]["f1"]
        d_auc = (
            ref_m["auc"] - all_m[0]["auc"]
            if not (math.isnan(ref_m["auc"]) or math.isnan(all_m[0]["auc"]))
            else math.nan
        )
        auc_d_s = f"{d_auc:+.4f}" if not math.isnan(d_auc) else "   n/a"
        print(f"  {ref_name:<36} {d_acc:>+8.4f} {'':>9} {'':>7} {d_f1:>+7.4f} {auc_d_s:>7}")

    # ── Top-k ranking table (Original vs Weighted) ────────────────────────────
    k_show = min(top, len(ck_list))
    idx_map = {ck: i for i, ck in enumerate(ck_list)}
    can_lbl_d = {ck: int(can_labels[idx_map[ck]]) for ck in ck_list}
    rank_p = sorted(ck_list, key=lambda ck: -can_first_p[idx_map[ck]])
    rank_w = sorted(ck_list, key=lambda ck: -can_weighted_p[idx_map[ck]])
    overlap = set(rank_p[:k_show]) & set(rank_w[:k_show])
    print(f"\n  Top-{k_show} overlap (Original vs Weighted): {len(overlap)}/{k_show}")
    print(f"\n  {'Rk':<4} {'Original SEAM':^36}   {'Weighted SEAM':^36}")
    print("  " + "-" * 78)
    for i in range(k_show):
        ck_p = rank_p[i]
        lp = "+" if can_lbl_d[ck_p] else "-"
        ck_w = rank_w[i]
        lw = "+" if can_lbl_d[ck_w] else "-"
        print(
            f"  {i+1:<4} {str(ck_p):<28} [{lp}] {can_first_p[idx_map[ck_p]]:.3f}"
            f"   {str(ck_w):<28} [{lw}] {can_weighted_p[idx_map[ck_w]]:.3f}"
        )


# =============================================================================
# Section 13 — Experiments
# =============================================================================

# ── Bit-cost helpers ──────────────────────────────────────────────────────────


def _bpi(x: int) -> int:
    """Bits needed to store one integer in range [0, x)."""
    return math.ceil(math.log2(x)) if x > 1 else 1


def _greedy_pack(candidates: List[tuple]) -> int:
    """
    Greedy edge-disjoint motif packing for any k-motif.
    Uses all vertex-pair edges of each canonical k-tuple for overlap detection.
    Returns T = number of non-overlapping motif instances selected.
    """
    used: set = set()
    T = 0
    for inst in candidates:
        vl = list(inst)
        edges = {_edge_key(vl[i], vl[j]) for i in range(len(vl)) for j in range(i + 1, len(vl))}
        if not edges & used:
            used |= edges
            T += 1
    return T


def _bits(T: int, n: int, m: int, n_motif_edges: int = 3) -> Tuple[int, float]:
    """
    Bit cost: n_motif_edges*T·bpi(n) + 2·m'·bpi(n).
    n_motif_edges = number of edges in the motif (3 for triangles, etc.).
    Returns (compressed_bits, compression_ratio).
    """
    m_rem = max(m - n_motif_edges * T, 0)
    logn = _bpi(n)
    comp = n_motif_edges * T * logn + 2 * m_rem * logn
    baseline = m * logn + n * _bpi(m)
    ratio = comp / baseline if baseline > 0 else 1.0
    return comp, ratio


# ── Experiment 1: Threshold sensitivity sweep ─────────────────────────────────


def run_threshold_sweep(
    augmented: List[Tuple[List[str], float, float, int]],
    G: nx.Graph,
    thresholds: Optional[List[float]] = None,
    n_motif_edges: int = 3,
) -> Tuple[list, list]:
    """
    Sweep τ from 0.1 to 0.9 for any k-motif.
    n_motif_edges = number of edges in the motif (used for bit-cost formula).
    Returns (seam_rows, pwes_rows) — one dict per threshold.
    """
    if thresholds is None:
        thresholds = [round(i / 10, 1) for i in range(1, 10)]

    n = G.number_of_nodes()
    m = G.number_of_edges()

    ck_list, can_labels, can_first_p, can_mean_p, can_weighted_p, _ = _build_canonical(augmented)

    seam_rows, pwes_rows, wted_rows = [], [], []

    for tau in thresholds:
        for rows, scores in [
            (seam_rows, can_first_p),
            (pwes_rows, can_mean_p),
            (wted_rows, can_weighted_p),
        ]:
            cands = [ck for ck, sc in zip(ck_list, scores) if sc >= tau]
            cands.sort(key=lambda ck: -scores[ck_list.index(ck)])
            T = _greedy_pack(cands)
            bits, ratio = _bits(T, n, m, n_motif_edges)
            pred = (scores >= tau).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(
                can_labels, pred, average="binary", zero_division=0
            )
            rows.append(
                dict(tau=tau, T=T, bits=bits, ratio=ratio, pr=float(pr), rc=float(rc), f1=float(f1))
            )

    return seam_rows, pwes_rows, wted_rows


def print_experiment_1(
    seam_rows: list, pwes_rows: list, wted_rows: list = None, dataset_name: str = ""
) -> None:
    """
    Experiment 1 — Threshold sensitivity table: Original, Modified, and Weighted SEAM.
    """
    if wted_rows is None:
        wted_rows = []
    W = 120
    tag = f"  [{dataset_name}]" if dataset_name else ""
    print("\n" + "=" * W)
    print(f"  Experiment 1: Threshold Sensitivity Analysis{tag}")
    print(f"  τ ∈ {{0.1,…,0.9}}   Original / Modified / Weighted SEAM")
    print("=" * W)

    col = "{'T':>5} {'Bits':>9} {'F1':>6}"
    hdr = (
        f"  {'τ':>4}  │  {'── Original SEAM ──':^25}  │  "
        f"{'── Modified SEAM ──':^25}  │  {'── Weighted SEAM ──':^25}"
    )
    sub = (
        f"  {'':>4}  │  {'T':>5} {'Bits':>9} {'F1':>6}  │  "
        f"{'T':>5} {'Bits':>9} {'F1':>6}  │  {'T':>5} {'Bits':>9} {'F1':>6}"
    )
    div = "  ────  ┼──" + "─" * 25 + "──┼──" + "─" * 25 + "──┼──" + "─" * 25
    print(hdr)
    print(sub)
    print(div)

    for i, sr in enumerate(seam_rows):
        pr = pwes_rows[i] if i < len(pwes_rows) else {}
        wr = wted_rows[i] if i < len(wted_rows) else {}
        print(
            f"  {sr['tau']:>4.1f}  │  "
            f"{sr['T']:>5} {sr['bits']:>9,} {sr['f1']:>6.4f}  │  "
            f"{pr.get('T',0):>5} {pr.get('bits',0):>9,} {pr.get('f1',0):>6.4f}  │  "
            f"{wr.get('T',0):>5} {wr.get('bits',0):>9,} {wr.get('f1',0):>6.4f}"
        )

    def _cv(rows):
        b = np.array([r["bits"] for r in rows], dtype=float)
        return float(b.std() / b.mean()) if b.mean() > 0 else math.nan

    cv_s = _cv(seam_rows)
    cv_p = _cv(pwes_rows)
    cv_w = _cv(wted_rows) if wted_rows else math.nan
    print(div)
    print(f"\n  CV_B (σ/μ of bits across τ):")
    print(f"    Original SEAM  {cv_s:.4f}")
    print(f"    Modified SEAM  {cv_p:.4f}")
    if not math.isnan(cv_w):
        print(f"    Weighted SEAM  {cv_w:.4f}")
    print("=" * W)


# ── Experiment 2: Comprehensive prediction metrics ────────────────────────────


def print_experiment_2(
    augmented: List[Tuple[List[str], float, float, int]],
    n_edges: int = None,
    dataset_name: str = "",
) -> None:
    """
    Experiment 2 — Prediction metrics at the canonical-triangle level (formal report table).
    Reports AUC-ROC, Accuracy, Precision, Recall, F1 at τ=0.5, plus best F1 across τ.
    """
    ck_list, can_labels, can_first_p, can_mean_p, can_weighted_p, can_st_norm = _build_canonical(
        augmented
    )
    if len(set(can_labels.tolist())) < 2:
        print("\nExperiment 2 skipped — only one class present in canonical labels.")
        return

    W = 90
    tag = f"  [{dataset_name}]" if dataset_name else ""
    print("\n" + "=" * W)
    print(f"  Experiment 2: Prediction Performance Comparison{tag}")
    print(f"  Fixed threshold τ = 0.5; best F1 also reported across τ ∈ {{0.1,…,0.9}}.")
    print("=" * W)

    header = (
        f"  {'Method':<38} {'AUC-ROC':>8} {'Accuracy':>9} "
        f"{'Precision':>10} {'Recall':>7} {'F1':>7}"
    )
    div = "  " + "─" * 88
    print(header)
    print(div)

    metrics_out = {}
    for key, mname, scores in [
        ("SEAM", "Original SEAM  [1 ordering]", can_first_p),
        ("ModSEAM", "Modified SEAM  [avg k! orderings]", can_mean_p),
        ("WtdSEAM", "Weighted SEAM  [sq-conf-weighted avg]", can_weighted_p),
    ]:
        pred = (scores >= 0.5).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(
            can_labels, pred, average="binary", zero_division=0
        )
        acc = float((pred == can_labels).mean())
        auc = roc_auc_score(can_labels, scores)
        metrics_out[key] = dict(auc=auc, acc=acc, pr=float(pr), rc=float(rc), f1=float(f1))
        print(f"  {mname:<38} {auc:>8.4f} {acc:>9.4f} {pr:>10.4f} {rc:>7.4f} {f1:>7.4f}")

    print(div)
    sign = lambda v: f"+{v:.4f}" if v >= 0 else f"{v:.4f}"
    for ref_key, ref_label in [
        ("ModSEAM", "Δ (Modified − Original)"),
        ("WtdSEAM", "Δ (Weighted − Original)"),
    ]:
        d = {
            k: metrics_out[ref_key][k] - metrics_out["SEAM"][k]
            for k in ("auc", "acc", "pr", "rc", "f1")
        }
        print(
            f"  {ref_label:<38} {sign(d['auc']):>8} {sign(d['acc']):>9} "
            f"{sign(d['pr']):>10} {sign(d['rc']):>7} {sign(d['f1']):>7}"
        )
    print(div)

    # Best F1 sweep
    taus = [round(i / 10, 1) for i in range(1, 10)]
    best = {}
    for key, scores in [
        ("SEAM", can_first_p),
        ("ModSEAM", can_mean_p),
        ("WtdSEAM", can_weighted_p),
    ]:
        best_f1, best_tau = 0.0, 0.5
        for tau in taus:
            pred = (scores >= tau).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(
                can_labels, pred, average="binary", zero_division=0
            )
            if f1 > best_f1:
                best_f1, best_tau = float(f1), tau
        best[key] = (best_f1, best_tau)

    print(f"\n  Best F1 across τ ∈ {{0.1,…,0.9}}:")
    print(f"    Original SEAM  : F1 = {best['SEAM'][0]:.4f}   at τ = {best['SEAM'][1]}")
    print(f"    Modified SEAM  : F1 = {best['ModSEAM'][0]:.4f}   at τ = {best['ModSEAM'][1]}")
    print(f"    Weighted SEAM  : F1 = {best['WtdSEAM'][0]:.4f}   at τ = {best['WtdSEAM'][1]}")

    # Ordering variance
    ov_s, ov_m, n_pos = _compute_ordering_var(augmented)
    if n_pos > 0:
        ov_red = (ov_s - ov_m) / ov_s * 100 if ov_s > 1e-9 else 0.0
        print(f"\n  Score Ordering Variance (across {n_pos} positive val instances):")
        print(f"    Original SEAM  σ_ord = {ov_s:.5f}  (one random ordering per instance)")
        print(f"    Modified SEAM  σ_ord = {ov_m:.5f}  (mean of k! orderings — CLT reduction)")
        print(f"    Weighted SEAM  σ_ord ≈ same as Modified (same inputs, weighted aggregation)")
        print(f"    Modified/Weighted SEAM reduces ordering σ by {ov_red:.1f}%")
    print("=" * W)


# =============================================================================
# Section 14 — Per-dataset pipeline
# =============================================================================


def run_dataset(edges_path: str, args, motif: MotifSpec = TRIANGLE) -> Optional[dict]:
    """
    Run the full SEAM pipeline on one .edges file for the given motif.
    Returns a result dict for printing and plotting, or None if skipped.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    G = load_graph(edges_path, seed=args.seed)
    name = Path(edges_path).stem
    m = G.number_of_edges()
    n = G.number_of_nodes()

    W = 82
    print("\n" + "═" * W)
    print(f"  SEAM Motif Prediction  —  dataset: {name}  motif: {motif.name}")
    print(f"  Graph: {n:,} nodes,  {m:,} edges")
    print("═" * W)

    # ── Enumerate motif instances ──────────────────────────────────────────
    _AUTO_CAP = 60
    max_inst = getattr(args, "max_tri", None) or _AUTO_CAP
    all_insts = enumerate_instances(G, motif, max_inst=max_inst, seed=args.seed)
    n_inst = len(all_insts)
    if n_inst == 0:
        print(f"No {motif.name} instances found — skipping.")
        return None
    print(f"Instances : {n_inst}  (cap={max_inst})")

    print(f"Computing SVD embeddings (dim={args.emb_dim})…")
    svd_emb = compute_svd_embeddings(G, dim=args.emb_dim)

    print("Precomputing structural node features (degree, clustering)…")
    max_deg = max((d for _, d in G.degree()), default=1)
    clust_dict = nx.clustering(G)

    # ── Positive / negative samples ────────────────────────────────────────
    pos = positive_samples_for_motif(G, motif, all_insts)
    neg = negative_samples_for_motif(G, motif, n_neg=len(pos), seed=args.seed)
    if not neg:
        print(f"No valid negatives (graph too dense?) — skipping.")
        return None
    print(f"Pos / Neg : {len(pos)} / {len(neg)}")

    # ── Instance-level split: all k! orderings of a canonical instance go to
    # the SAME partition so val sees genuine test-time probabilities.
    inst_groups: dict = defaultdict(list)
    for s in pos:
        ck = tuple(sorted(s.vertices, key=str))
        inst_groups[ck].append(s)
    inst_keys = list(inst_groups.keys())
    rng = random.Random(args.seed)
    rng.shuffle(inst_keys)
    n_val_inst = max(1, int(len(inst_keys) * 0.20))
    train_pos = [s for ck in inst_keys[:-n_val_inst] for s in inst_groups[ck]]
    val_pos = [s for ck in inst_keys[-n_val_inst:] for s in inst_groups[ck]]
    rng.shuffle(neg)
    n_val_neg = max(1, int(len(neg) * 0.20))
    train_neg = neg[:-n_val_neg]
    val_neg = neg[-n_val_neg:]
    train_samps = train_pos + train_neg
    val_samps = val_pos + val_neg
    rng.shuffle(train_samps)
    rng.shuffle(val_samps)
    print(
        f"Train/Val : {len(train_samps)} / {len(val_samps)}  "
        f"(inst split: {len(inst_keys)-n_val_inst} train / {n_val_inst} val)"
    )

    ds_kw = dict(
        G=G,
        motif=motif,
        svd_emb=svd_emb,
        emb_dim=args.emb_dim,
        hops=args.hops,
        max_sub_size=50,
        max_deg=max_deg,
        clust_dict=clust_dict,
    )

    # Build datasets once — caches (A, X) tensors so training epochs are fast
    print(f"Building train dataset ({len(train_samps)} samples)...")
    train_ds = MotifDataset(samples=train_samps, **ds_kw)
    print(f"Building val   dataset ({len(val_samps)} samples)...")
    val_ds = MotifDataset(samples=val_samps, **ds_kw)

    if len(train_ds) == 0 or len(val_ds) == 0:
        print(
            f"  [skip] not enough instances for a train/val split ({len(train_samps)} train, {len(val_samps)} val)"
        )
        return None

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=_collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    in_dim = train_ds[0]["X"].shape[1]  # reuse already-built cache — no extra work
    model = DGCNNClassifier(in_dim=in_dim, hidden=args.hidden, k=args.k_pool)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model     : DGCNN  hidden={args.hidden}  k={args.k_pool}  params={n_params:,}")
    print(f"\nTraining ({args.epochs} epochs, lr={args.lr}):\n")

    model = train_model(model, train_dl, val_dl, args.epochs, args.lr, args.device)

    val_acc, val_auc = _evaluate(model, val_dl, args.device)
    print(f"\nVal acc={val_acc:.4f}   Val AUC={val_auc:.4f}")

    # Score val-only: canonical-level analysis uses genuine test-time probabilities.
    # (Train samples were memorised at p≈1.0 and would corrupt the comparison.)
    score_val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate
    )
    results = score_all(model, score_val_dl, args.device)
    _, augmented = compute_pwes(results)
    seam_rows, pwes_rows, wted_rows = run_threshold_sweep(
        augmented, G, n_motif_edges=len(motif.edges)
    )
    ck_list, can_labels, can_first_p, can_mean_p, can_weighted_p, can_st_norm = _build_canonical(
        augmented, m
    )
    ov_seam, ov_mod, n_pos_val = _compute_ordering_var(augmented)

    two_cls = len(set(can_labels.tolist())) > 1
    can_acc_seam = (
        float(((can_first_p >= 0.5).astype(int) == can_labels).mean()) if two_cls else math.nan
    )
    can_acc_mod = (
        float(((can_mean_p >= 0.5).astype(int) == can_labels).mean()) if two_cls else math.nan
    )
    can_acc_wtd = (
        float(((can_weighted_p >= 0.5).astype(int) == can_labels).mean()) if two_cls else math.nan
    )

    alpha_metrics = alpha_sweep_metrics(augmented)

    return dict(
        name=name,
        motif=motif.name,
        G=G,
        n=n,
        m=m,
        n_inst=n_inst,
        val_acc=val_acc,
        val_auc=val_auc,
        results=results,
        augmented=augmented,
        seam_rows=seam_rows,
        pwes_rows=pwes_rows,
        wted_rows=wted_rows,
        ck_list=ck_list,
        can_labels=can_labels,
        can_first_p=can_first_p,
        can_mean_p=can_mean_p,
        can_weighted_p=can_weighted_p,
        can_st_norm=can_st_norm,
        can_acc_seam=can_acc_seam,
        can_acc_mod=can_acc_mod,
        can_acc_wtd=can_acc_wtd,
        ov_seam=ov_seam,
        ov_mod=ov_mod,
        alpha_metrics=alpha_metrics,
    )


def run_dataset_multiseed(
    edges_path: str,
    args,
    motif: MotifSpec = TRIANGLE,
    seeds: Optional[List[int]] = None,
) -> Tuple[Optional[dict], Optional[dict]]:
    """
    Run run_dataset for each seed in `seeds`; aggregate metrics as mean ± std.

    Returns
    -------
    (agg_stats, seed0_result) where:
      agg_stats   — aggregated statistics dict (None if every seed failed)
      seed0_result — full run_dataset return for the first successful seed
                     (used to generate existing per-experiment plots)
    """
    if seeds is None:
        seeds = [0, 1, 2]

    per_seed_metrics: List[dict] = []
    seed0_result: Optional[dict] = None
    thresh_range_seam: List[float] = []
    thresh_range_mod: List[float] = []
    thresh_range_wtd: List[float] = []

    for seed in seeds:
        args_s = copy.copy(args)
        args_s.seed = seed
        r = run_dataset(edges_path, args_s, motif=motif)
        if r is None:
            continue
        if seed0_result is None:
            seed0_result = r
        per_seed_metrics.append(_extract_run_metrics(r))

        # Threshold acc-range across δτ perturbations
        o_sens, m_sens, w_sens, _, _ = run_threshold_sensitivity(r["augmented"], r["G"], motif)

        def _range(sens, key="acc"):
            if not sens:
                return 0.0
            vals = [x[key] for x in sens]
            return float(max(vals) - min(vals))

        thresh_range_seam.append(_range(o_sens))
        thresh_range_mod.append(_range(m_sens))
        thresh_range_wtd.append(_range(w_sens))

    if not per_seed_metrics:
        return None, None

    # ── aggregate ────────────────────────────────────────────────────────────
    all_keys = list(per_seed_metrics[0].keys())

    def _agg(key: str) -> Tuple[float, float]:
        vals = np.array([m[key] for m in per_seed_metrics], dtype=float)
        return float(np.nanmean(vals)), float(np.nanstd(vals))

    agg: dict = {f"{k}_mean": _agg(k)[0] for k in all_keys}
    agg.update({f"{k}_std": _agg(k)[1] for k in all_keys})

    def _arr_agg(lst):
        a = np.array(lst, dtype=float)
        return float(np.nanmean(a)), float(np.nanstd(a))

    ts_mean, ts_std = _arr_agg(thresh_range_seam)
    tm_mean, tm_std = _arr_agg(thresh_range_mod)
    tw_mean, tw_std = _arr_agg(thresh_range_wtd)
    agg.update(
        dict(
            thresh_acc_range_seam_mean=ts_mean,
            thresh_acc_range_seam_std=ts_std,
            thresh_acc_range_mod_mean=tm_mean,
            thresh_acc_range_mod_std=tm_std,
            thresh_acc_range_wtd_mean=tw_mean,
            thresh_acc_range_wtd_std=tw_std,
        )
    )
    agg["name"] = Path(edges_path).stem
    agg["motif"] = motif.name
    agg["n_seeds"] = len(per_seed_metrics)

    return agg, seed0_result


# =============================================================================
# Section 15 — Plot functions  (require matplotlib; skipped if not installed)
# =============================================================================

try:
    import matplotlib

    matplotlib.use("Agg")  # file-only backend — no display needed
    import matplotlib.pyplot as plt

    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def plot_experiment_1(seam_rows: list, pwes_rows: list, name: str, save_dir: str = ".") -> None:
    """
    Experiment 1 — two-panel figure for report:
      Left  : F1-score vs threshold τ
      Right : Compression ratio vs τ, with CV_B box
    """
    if not _HAS_MPL:
        print("  [plot] matplotlib not found — skipping plot.")
        return

    taus = [r["tau"] for r in seam_rows]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")

    C_ORIG = "#2166ac"  # blue
    C_MOD = "#d6604d"  # red-orange

    # ── Left: F1 ──────────────────────────────────────────────────────────────
    ax[0].plot(
        taus,
        [r["f1"] for r in seam_rows],
        "o-",
        color=C_ORIG,
        lw=2.0,
        ms=6,
        label="Original SEAM  p(t)",
    )
    ax[0].plot(
        taus,
        [r["f1"] for r in pwes_rows],
        "s-",
        color=C_MOD,
        lw=2.0,
        ms=6,
        label="Modified SEAM  s(t)/3",
    )
    ax[0].axvline(0.5, color="#888888", ls=":", lw=1.2, alpha=0.7)
    ax[0].text(
        0.51, 0.03, "τ=0.5", color="#888888", fontsize=8, transform=ax[0].get_xaxis_transform()
    )
    ax[0].set_xlabel("Classification threshold  τ", fontsize=11)
    ax[0].set_ylabel("F1-score", fontsize=11)
    ax[0].set_xlim(0.05, 0.95)
    ax[0].set_ylim(-0.05, 1.05)
    ax[0].set_title(f"(a)  F1-score vs Threshold  [{name}]", fontsize=11, pad=8)
    ax[0].legend(fontsize=9, loc="best")
    ax[0].grid(True, alpha=0.3, ls="--")
    ax[0].set_xticks(taus)

    # ── Right: compression ratio ───────────────────────────────────────────────
    ax[1].plot(
        taus,
        [r["ratio"] for r in seam_rows],
        "o-",
        color=C_ORIG,
        lw=2.0,
        ms=6,
        label="Original SEAM  p(t)",
    )
    ax[1].plot(
        taus,
        [r["ratio"] for r in pwes_rows],
        "s-",
        color=C_MOD,
        lw=2.0,
        ms=6,
        label="Modified SEAM  s(t)/3",
    )
    ax[1].axhline(1.0, color="#888888", ls=":", lw=1.2, label="Uncompressed baseline")
    ax[1].axvline(0.5, color="#888888", ls=":", lw=1.2, alpha=0.7)
    ax[1].set_xlabel("Classification threshold  τ", fontsize=11)
    ax[1].set_ylabel("Compression ratio  (lower = better)", fontsize=11)
    ax[1].set_xlim(0.05, 0.95)
    ax[1].set_title(f"(b)  Compression Ratio vs Threshold  [{name}]", fontsize=11, pad=8)
    ax[1].legend(fontsize=9, loc="best")
    ax[1].grid(True, alpha=0.3, ls="--")
    ax[1].set_xticks(taus)

    s_bits = np.array([r["bits"] for r in seam_rows], dtype=float)
    p_bits = np.array([r["bits"] for r in pwes_rows], dtype=float)
    cv_s = s_bits.std() / s_bits.mean() if s_bits.mean() > 0 else 0.0
    cv_p = p_bits.std() / p_bits.mean() if p_bits.mean() > 0 else 0.0
    winner = "Original SEAM" if cv_s <= cv_p else "Modified SEAM"
    ann = (
        f"CV_B(Original SEAM) = {cv_s:.4f}\n"
        f"CV_B(Modified SEAM) = {cv_p:.4f}\n"
        f"→ {winner} is more robust"
    )
    ax[1].text(
        0.98,
        0.97,
        ann,
        transform=ax[1].transAxes,
        va="top",
        ha="right",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7", edgecolor="#cccccc", alpha=0.9),
    )

    plt.suptitle(
        f"Figure §4.4.1: Threshold Sensitivity Analysis  (dataset: {name})",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fname = f"{save_dir}/exp1_{name}.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [plot saved] {fname}")


def plot_experiment_2(
    can_labels: np.ndarray,
    can_first_p: np.ndarray,
    can_mean_p: np.ndarray,
    name: str,
    save_dir: str = ".",
) -> None:
    """
    Experiment 2 — grouped bar chart.
    Original SEAM : can_first_p (single ordering).
    Modified SEAM : can_mean_p  (average of 6 orderings, no edge aggregation).
    """
    if not _HAS_MPL:
        return
    if len(set(can_labels.tolist())) < 2:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"

    metric_names = ["AUC-ROC", "Accuracy", "Precision", "Recall", "F1"]
    rows = []
    for label, scores in [
        ("Original SEAM  (1 ordering)", can_first_p),
        ("Modified SEAM  (avg 6 orderings)", can_mean_p),
    ]:
        pred = (scores >= 0.5).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(
            can_labels, pred, average="binary", zero_division=0
        )
        acc = float((pred == can_labels).mean())
        auc = roc_auc_score(can_labels, scores)
        rows.append([auc, acc, float(pr), float(rc), float(f1)])

    x = np.arange(len(metric_names))
    w = 0.33
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("white")

    bs = ax.bar(
        x - w / 2,
        rows[0],
        w,
        label="Original SEAM  (1 ordering)",
        color=C_ORIG,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.5,
    )
    bp = ax.bar(
        x + w / 2,
        rows[1],
        w,
        label="Modified SEAM  (avg 6 orderings)",
        color=C_MOD,
        alpha=0.88,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.bar_label(bs, fmt="%.3f", fontsize=8.5, padding=3, color=C_ORIG, fontweight="bold")
    ax.bar_label(bp, fmt="%.3f", fontsize=8.5, padding=3, color=C_MOD, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        f"Figure §4.4.2: Prediction Performance — Metrics at τ=0.5  (dataset: {name})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3, ls="--")
    ax.set_axisbelow(True)

    plt.tight_layout()
    fname = f"{save_dir}/exp2_{name}.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [plot saved] {fname}")


def plot_roc_curves(
    can_labels: np.ndarray,
    can_first_p: np.ndarray,
    can_mean_p: np.ndarray,
    name: str,
    save_dir: str = ".",
) -> None:
    """
    ROC curve: Original SEAM (1 ordering) vs Modified SEAM (avg 6 orderings).
    Saved as exp_roc_<name>.png.
    """
    if not _HAS_MPL:
        return
    if len(set(can_labels.tolist())) < 2:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"

    fpr_s, tpr_s, _ = roc_curve(can_labels, can_first_p)
    fpr_p, tpr_p, _ = roc_curve(can_labels, can_mean_p)
    auc_s = roc_auc_score(can_labels, can_first_p)
    auc_p = roc_auc_score(can_labels, can_mean_p)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("white")

    ax.plot(
        fpr_s,
        tpr_s,
        color=C_ORIG,
        lw=2.0,
        label=f"Original SEAM  (1 ordering)      (AUC = {auc_s:.3f})",
    )
    ax.plot(
        fpr_p,
        tpr_p,
        color=C_MOD,
        lw=2.0,
        ls="--",
        label=f"Modified SEAM  (avg 6 orderings) (AUC = {auc_p:.3f})",
    )
    ax.plot([0, 1], [0, 1], "k:", lw=1.0, label="Random baseline  (AUC = 0.500)")
    ax.fill_between(fpr_p, tpr_p, alpha=0.08, color=C_MOD)

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(
        f"Figure §4.4.2: ROC Curves — Original vs Modified SEAM  [{name}]",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3, ls="--")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.08)

    delta = auc_p - auc_s
    sign = "+" if delta >= 0 else ""
    ann = f"ΔAUC (Modified − Original) = {sign}{delta:.4f}"
    clr = "#c0392b" if delta >= 0 else "#2980b9"
    ax.text(
        0.5,
        0.05,
        ann,
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color=clr,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f8f8", edgecolor="#cccccc", alpha=0.92),
    )

    plt.tight_layout()
    fname = f"{save_dir}/exp_roc_{name}.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [plot saved] {fname}")


def plot_robustness_figure(all_results: list, save_dir: str = ".") -> None:
    """
    Figure 1 — Robustness comparison (exp_robustness.png).

    Left panel:  Mean F1 vs threshold τ across all datasets.
      Thick lines = mean across datasets; shaded band = ±1 std.
      Thin faint lines = individual datasets.
      A flatter / higher curve = more robust.

    Right panel: CV_B (coefficient of variation of bits) per dataset.
      Two bars per dataset; lower bar = more robust.
      Δ annotation in green (Modified wins) or red (Original wins).
    """
    if not _HAS_MPL or len(all_results) < 2:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"
    C_WIN = "#27ae60"
    C_LOSE = "#c0392b"

    taus = [round(i / 10, 1) for i in range(1, 10)]
    names = [r["name"] for r in all_results]

    # Collect F1 matrices (n_datasets × n_thresholds)
    f1_orig = np.array([[row["f1"] for row in r["seam_rows"]] for r in all_results])
    f1_mod = np.array([[row["f1"] for row in r["pwes_rows"]] for r in all_results])

    # CV_B per dataset
    cvb_orig, cvb_mod = [], []
    for r in all_results:
        b_o = np.array([row["bits"] for row in r["seam_rows"]], dtype=float)
        b_m = np.array([row["bits"] for row in r["pwes_rows"]], dtype=float)
        cvb_orig.append(b_o.std() / b_o.mean() if b_o.mean() > 0 else 0.0)
        cvb_mod.append(b_m.std() / b_m.mean() if b_m.mean() > 0 else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor="white")

    # ── Left: Mean F1 vs threshold ──────────────────────────────────────────
    mu_o = f1_orig.mean(axis=0)
    sd_o = f1_orig.std(axis=0)
    mu_m = f1_mod.mean(axis=0)
    sd_m = f1_mod.std(axis=0)

    # individual thin lines
    for i in range(len(all_results)):
        ax1.plot(taus, f1_orig[i], "-", color=C_ORIG, lw=0.9, alpha=0.25)
        ax1.plot(taus, f1_mod[i], "-", color=C_MOD, lw=0.9, alpha=0.25)

    # shaded ±1 std bands
    ax1.fill_between(taus, mu_o - sd_o, mu_o + sd_o, color=C_ORIG, alpha=0.15)
    ax1.fill_between(taus, mu_m - sd_m, mu_m + sd_m, color=C_MOD, alpha=0.15)

    # mean lines (thick, on top)
    ax1.plot(
        taus,
        mu_o,
        "o-",
        color=C_ORIG,
        lw=2.5,
        ms=7,
        zorder=5,
        label="Original SEAM  (1 ordering)  — mean ± std",
    )
    ax1.plot(
        taus,
        mu_m,
        "s-",
        color=C_MOD,
        lw=2.5,
        ms=7,
        zorder=5,
        label="Modified SEAM  (avg orderings) — mean ± std",
    )

    ax1.axvline(0.5, color="#888888", ls=":", lw=1.5)
    ax1.text(
        0.51, 0.04, "τ = 0.5", color="#666666", fontsize=8.5, transform=ax1.get_xaxis_transform()
    )
    ax1.set_xlabel("Classification threshold  τ", fontsize=12)
    ax1.set_ylabel("F1-Score", fontsize=12)
    ax1.set_xlim(0.05, 0.95)
    ax1.set_ylim(-0.05, 1.10)
    ax1.set_xticks(taus)
    ax1.set_title(
        "(a)  F1-Score vs Threshold  τ\n"
        "Mean across datasets  (thin lines = individual datasets)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax1.legend(fontsize=9.5, loc="lower left")
    ax1.grid(True, alpha=0.3, ls="--")
    ax1.set_axisbelow(True)

    # ── Right: CV_B per dataset ──────────────────────────────────────────────
    x = np.arange(len(names))
    w = 0.35
    b1 = ax2.bar(
        x - w / 2, cvb_orig, w, color=C_ORIG, alpha=0.88, label="Original SEAM", edgecolor="white"
    )
    b2 = ax2.bar(
        x + w / 2, cvb_mod, w, color=C_MOD, alpha=0.88, label="Modified SEAM", edgecolor="white"
    )
    ax2.bar_label(b1, fmt="%.3f", fontsize=7.5, padding=3, color=C_ORIG, fontweight="bold")
    ax2.bar_label(b2, fmt="%.3f", fontsize=7.5, padding=3, color=C_MOD, fontweight="bold")

    rob_wins = 0
    for i, (co, cm) in enumerate(zip(cvb_orig, cvb_mod)):
        delta = cm - co
        if delta <= 0:
            rob_wins += 1
        clr = C_WIN if delta <= 0 else C_LOSE
        sign = "+" if delta > 0 else ""
        top = max(co, cm) + 0.008
        ax2.text(
            i,
            top,
            f"Δ{sign}{delta:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=clr,
            fontweight="bold",
        )

    # mean reference lines
    ax2.axhline(
        np.mean(cvb_orig),
        color=C_ORIG,
        ls="--",
        lw=1.5,
        alpha=0.7,
        label=f"Orig mean = {np.mean(cvb_orig):.3f}",
    )
    ax2.axhline(
        np.mean(cvb_mod),
        color=C_MOD,
        ls="--",
        lw=1.5,
        alpha=0.7,
        label=f"Mod  mean = {np.mean(cvb_mod):.3f}",
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("CV_B  (σ/μ of bits across τ)   ↓ lower = more robust", fontsize=11)
    ax2.set_title(
        f"(b)  Threshold Robustness  CV_B per Dataset\n"
        f"Modified SEAM more robust on {rob_wins}/{len(names)} datasets",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax2.legend(fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3, ls="--")
    ax2.set_axisbelow(True)

    delta_cvb = np.mean(cvb_mod) - np.mean(cvb_orig)
    fig.suptitle(
        "Figure 1 — Threshold Robustness: Original SEAM vs Modified SEAM\n"
        "Modified SEAM averages all orderings per triangle, producing a more stable score\n"
        f"Mean ΔCV_B = {delta_cvb:+.4f}  "
        f'({"Modified" if delta_cvb <= 0 else "Original"} SEAM is more robust overall)',
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fname = f"{save_dir}/exp_robustness.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


def plot_accuracy_figure(all_results: list, save_dir: str = ".") -> None:
    """
    Figure 2 — Accuracy and AUC-ROC comparison (exp_accuracy.png).

    Left panel:  AUC-ROC per dataset — two bars per dataset.
      Original SEAM  = can_first_p  (single arbitrary ordering's probability)
      Modified SEAM  = can_mean_p   (mean over all 6 orderings per triangle)
      AUC is threshold-free: purely measures discrimination quality.

    Right panel: Accuracy at τ = 0.5 per dataset — two bars per dataset.
      Same scoring functions as AUC panel.

    Both panels: Δ annotation per group (green = Modified wins, red = Original wins).
    Figure title: mean Δ across datasets.
    """
    if not _HAS_MPL or len(all_results) < 2:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"
    C_WIN = "#27ae60"
    C_LOSE = "#c0392b"

    names = [r["name"] for r in all_results]
    x = np.arange(len(names))
    w = 0.35

    orig_auc, mod_auc = [], []
    orig_acc, mod_acc = [], []

    for r in all_results:
        two_cls = len(set(r["can_labels"].tolist())) > 1
        orig_auc.append(roc_auc_score(r["can_labels"], r["can_first_p"]) if two_cls else math.nan)
        mod_auc.append(roc_auc_score(r["can_labels"], r["can_mean_p"]) if two_cls else math.nan)
        orig_acc.append(r["can_acc_seam"] if not math.isnan(r["can_acc_seam"]) else math.nan)
        mod_acc.append(r["can_acc_mod"] if not math.isnan(r["can_acc_mod"]) else math.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="white")

    def _draw_panel(ax, orig_vals, mod_vals, ylabel, panel_tag):
        # Filter out nan datasets for this metric
        valid = [
            (i, o, m)
            for i, (o, m) in enumerate(zip(orig_vals, mod_vals))
            if not (math.isnan(o) or math.isnan(m))
        ]
        if not valid:
            ax.text(
                0.5,
                0.5,
                "No valid data",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
            )
            return 0

        xi = np.array([v[0] for v in valid])
        ov = np.array([v[1] for v in valid])
        mv = np.array([v[2] for v in valid])
        lbs = [names[v[0]] for v in valid]

        b1 = ax.bar(
            xi - w / 2,
            ov,
            w,
            color=C_ORIG,
            alpha=0.88,
            label="Original SEAM  (1 ordering)",
            edgecolor="white",
        )
        b2 = ax.bar(
            xi + w / 2,
            mv,
            w,
            color=C_MOD,
            alpha=0.88,
            label="Modified SEAM  (avg 6 orderings)",
            edgecolor="white",
        )
        ax.bar_label(b1, fmt="%.3f", fontsize=7.5, padding=3, color=C_ORIG, fontweight="bold")
        ax.bar_label(b2, fmt="%.3f", fontsize=7.5, padding=3, color=C_MOD, fontweight="bold")

        wins = 0
        for pos, ov_i, mv_i in zip(xi, ov, mv):
            delta = mv_i - ov_i
            if delta >= 0:
                wins += 1
            clr = C_WIN if delta >= 0 else C_LOSE
            sign = "+" if delta >= 0 else ""
            top = max(ov_i, mv_i) + 0.025
            ax.text(
                pos,
                top,
                f"Δ{sign}{delta:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=clr,
                fontweight="bold",
                rotation=90,
            )

        # mean delta reference line annotation
        delta_arr = mv - ov
        ax.text(
            0.98,
            0.98,
            f"Mean Δ = {delta_arr.mean():+.4f}\nWins: {wins}/{len(valid)}",
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.35", facecolor="#fffde7", edgecolor="#cccccc", alpha=0.92
            ),
        )

        ax.set_xticks(xi)
        ax.set_xticklabels(lbs, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_ylim(0, 1.32)
        ax.set_title(
            f"{panel_tag}\nModified SEAM ≥ Original on {wins}/{len(valid)} datasets",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        ax.legend(fontsize=9.5, loc="upper left")
        ax.grid(True, axis="y", alpha=0.3, ls="--")
        ax.set_axisbelow(True)
        return wins

    _draw_panel(
        ax1,
        orig_auc,
        mod_auc,
        "AUC-ROC  (threshold-free)",
        "(a)  AUC-ROC — Original SEAM vs Modified SEAM",
    )
    _draw_panel(
        ax2,
        orig_acc,
        mod_acc,
        "Accuracy  (τ = 0.5)",
        "(b)  Accuracy at τ = 0.5 — Original SEAM vs Modified SEAM",
    )

    # compute overall stats for suptitle
    valid_auc = [(o, m) for o, m in zip(orig_auc, mod_auc) if not (math.isnan(o) or math.isnan(m))]
    valid_acc = [(o, m) for o, m in zip(orig_acc, mod_acc) if not (math.isnan(o) or math.isnan(m))]
    d_auc = np.array([m - o for o, m in valid_auc]) if valid_auc else np.array([0.0])
    d_acc = np.array([m - o for o, m in valid_acc]) if valid_acc else np.array([0.0])

    fig.suptitle(
        "Figure 2 — Prediction Performance: Original SEAM vs Modified SEAM\n"
        "Original SEAM: single ordering probability  |  "
        "Modified SEAM: mean over all 6 orderings per triangle\n"
        f"ΔAUC mean = {d_auc.mean():+.4f} ± {d_auc.std():.4f}   "
        f"ΔAcc mean = {d_acc.mean():+.4f} ± {d_acc.std():.4f}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fname = f"{save_dir}/exp_accuracy.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


# =============================================================================
# Section 15b — Paper-style comparison table  (SEAM Fig. 5 / 6 / 7 style)
# =============================================================================


def plot_paper_comparison_table(all_results: list, save_dir: str = ".") -> None:
    """
    Produces a compact result table styled after SEAM paper Figures 5–7.

    Layout
    ------
    • One row-group per dataset (with a shaded section-header band).
    • Two rows per dataset: ○ Original SEAM / ● Modified SEAM.
    • Columns: AUC-ROC, Accuracy, Precision, Recall, F1   (all × 100 → %).
    • Cell background: RdYlGn gradient normalised per column
      (red = worst, green = best across every cell in that column).
    • Bold cell value = higher in the pair (Original vs Modified).

    Saved as exp_paper_table.png
    """
    if not _HAS_MPL or not all_results:
        return

    COL_NAMES = ["AUC-ROC", "Accuracy", "Precision", "Recall", "F1"]
    n_cols = len(COL_NAMES)

    # ── collect metrics ────────────────────────────────────────────────────
    table_data = []  # (dataset_name, orig_vals[], mod_vals[])
    for r in all_results:
        labels = r["can_labels"]
        two_c = len(set(labels.tolist())) > 1

        def _metrics(scores):
            pred = (scores >= 0.5).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(
                labels, pred, average="binary", zero_division=0
            )
            acc = float((pred == labels).mean())
            auc = roc_auc_score(labels, scores) if two_c else math.nan
            return [v * 100 for v in (auc, acc, float(pr), float(rc), float(f1))]

        row_label = f"{r['name']}  [{r.get('motif', 'triangle')}]"
        table_data.append((row_label, _metrics(r["can_first_p"]), _metrics(r["can_mean_p"])))

    # ── per-column colour normalisation ────────────────────────────────────
    col_min, col_max = [], []
    for j in range(n_cols):
        vals = [v for ds, ov, mv in table_data for v in (ov[j], mv[j]) if not math.isnan(v)]
        col_min.append(min(vals) if vals else 0.0)
        col_max.append(max(vals) if vals else 100.0)

    cmap = plt.cm.RdYlGn

    def _bg(val, j):
        if math.isnan(val):
            return "#E8E8E8"
        rng = col_max[j] - col_min[j]
        norm = (val - col_min[j]) / (rng if rng > 1e-6 else 1.0)
        return cmap(np.clip(norm * 0.82 + 0.09, 0.0, 1.0))

    def _tc(bg):
        if isinstance(bg, str):
            return "#444444"
        r, g, b, _ = bg
        return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.45 else "#111111"

    # ── layout constants (inches) ──────────────────────────────────────────
    LW = 2.30  # label-column width
    CW = 1.42  # value-column width
    RH = 0.44  # data-row height
    SH = 0.30  # section-header height
    HH = 0.52  # column-header height
    PAD = 0.15

    n_ds = len(table_data)
    fig_w = PAD + LW + n_cols * CW + PAD
    fig_h = PAD + 0.70 + HH + n_ds * (SH + 2 * RH) + 0.38 + PAD

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    # helper: filled rectangle
    def _rect(x, y, w, h, fc, ec="none", lw=0.0):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw))

    x0 = PAD  # left edge of label column
    y = fig_h - PAD

    # ── title ──────────────────────────────────────────────────────────────
    y -= 0.55
    ax.text(
        fig_w / 2,
        y + 0.40,
        "Prediction Performance: Original SEAM vs Modified SEAM",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        fig_w / 2,
        y + 0.13,
        "Original SEAM: score from 1 ordering  |  Modified SEAM: mean over all 6 orderings",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
        style="italic",
    )

    # ── column headers ─────────────────────────────────────────────────────
    y -= HH
    _rect(x0, y, LW, HH, "#1A3A5C")
    ax.text(
        x0 + LW / 2,
        y + HH / 2,
        "Dataset / Method",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="white",
    )
    for j, cn in enumerate(COL_NAMES):
        cx = x0 + LW + j * CW
        _rect(cx, y, CW, HH, "#1A3A5C")
        if j:
            ax.plot([cx, cx], [y, y + HH], color="white", lw=0.5)
        ax.text(
            cx + CW / 2,
            y + HH / 2,
            cn,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
        )

    # ── data rows ──────────────────────────────────────────────────────────
    for ds_name, orig_vals, mod_vals in table_data:
        # section header
        y -= SH
        total_w = LW + n_cols * CW
        _rect(x0, y, total_w, SH, "#D5E8F3")
        ax.text(
            x0 + 0.12,
            y + SH / 2,
            ds_name,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1A3A5C",
        )

        for method_idx, (label, vals, other) in enumerate(
            [
                ("○  Original SEAM", orig_vals, mod_vals),
                ("●  Modified SEAM", mod_vals, orig_vals),
            ]
        ):
            is_mod = method_idx == 1
            y -= RH
            row_bg = "#EBF5FB" if is_mod else "#FDFDFD"
            _rect(x0, y, LW, RH, row_bg)
            lc = "#C0392B" if is_mod else "#2166AC"
            ax.text(
                x0 + 0.14,
                y + RH / 2,
                label,
                ha="left",
                va="center",
                fontsize=8.5,
                color=lc,
                fontweight="bold" if is_mod else "normal",
            )

            for j, (val, oth) in enumerate(zip(vals, other)):
                cx = x0 + LW + j * CW
                bg = _bg(val, j)
                tc = _tc(bg)
                bold = not math.isnan(val) and (math.isnan(oth) or val >= oth)
                _rect(cx, y, CW, RH, bg, ec="white", lw=0.6)
                txt = "—" if math.isnan(val) else f"{val:.2f}"
                ax.text(
                    cx + CW / 2,
                    y + RH / 2,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=tc,
                    fontweight="bold" if bold else "normal",
                )

        # thin separator line below each dataset block
        ax.plot([x0, x0 + total_w], [y, y], color="#AAAAAA", lw=0.8)

    # ── caption ────────────────────────────────────────────────────────────
    ax.text(
        fig_w / 2,
        PAD + 0.22,
        "Bold = higher value in (Original, Modified) pair.  "
        "Cell colour: red (low) → yellow → green (high), normalised per column.",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#555555",
        style="italic",
    )

    fname = f"{save_dir}/exp_paper_table.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


# =============================================================================
# Section 15b — Motif comparison tables (accuracy and robustness)
# =============================================================================


def _compute_cv_b(rows: list) -> float:
    bits = np.array([r["bits"] for r in rows], dtype=float)
    return float(np.std(bits) / np.mean(bits)) if np.mean(bits) > 0 else 0.0


def _extract_run_metrics(r: dict) -> dict:
    """
    Extract standardised per-method metrics from one run_dataset result.
    Returns a flat dict with keys {acc,f1,pr,rc,auc,cv_b}_{seam,mod,wtd}.
    NaN for AUC when only one class is present; 0.0 for cv_b on empty rows.
    """
    lbl = r["can_labels"]
    two_c = len(set(lbl.tolist())) > 1

    def _met(scores):
        pred = (scores >= 0.5).astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(
            lbl, pred, average="binary", zero_division=0
        )
        acc = float((pred == lbl).mean())
        auc = roc_auc_score(lbl, scores) if two_c else math.nan
        return acc, float(pr), float(rc), float(f1), float(auc) if two_c else math.nan

    acc_s, pr_s, rc_s, f1_s, auc_s = _met(r["can_first_p"])
    acc_m, pr_m, rc_m, f1_m, auc_m = _met(r["can_mean_p"])
    acc_w, pr_w, rc_w, f1_w, auc_w = _met(r["can_weighted_p"])

    return dict(
        acc_seam=acc_s,
        acc_mod=acc_m,
        acc_wtd=acc_w,
        f1_seam=f1_s,
        f1_mod=f1_m,
        f1_wtd=f1_w,
        pr_seam=pr_s,
        pr_mod=pr_m,
        pr_wtd=pr_w,
        rc_seam=rc_s,
        rc_mod=rc_m,
        rc_wtd=rc_w,
        auc_seam=auc_s,
        auc_mod=auc_m,
        auc_wtd=auc_w,
        cv_b_seam=_compute_cv_b(r.get("seam_rows", [])),
        cv_b_mod=_compute_cv_b(r.get("pwes_rows", [])),
        cv_b_wtd=_compute_cv_b(r.get("wted_rows", [])),
    )


def plot_motif_accuracy_table(
    all_results: list, motif_order: List[str], save_dir: str = "."
) -> None:
    """
    Paper-style accuracy comparison table.
    Rows = motif types (in motif_order), Cols = [Orig AUC, Mod AUC, ΔAUC, Orig Acc, Mod Acc, ΔAcc].
    Values = mean across all datasets that produced a result for that motif.
    """
    if not _HAS_MPL or not all_results:
        return

    COL_NAMES = ["Orig\nAUC-ROC", "Mod\nAUC-ROC", "Δ AUC", "Orig\nAcc %", "Mod\nAcc %", "Δ Acc"]
    n_cols = len(COL_NAMES)

    # Group results by motif name
    from collections import defaultdict as _dd

    by_motif: dict = _dd(list)
    for r in all_results:
        by_motif[r["motif"]].append(r)

    rows_data = []  # (motif_name, [orig_auc, mod_auc, dauc, orig_acc, mod_acc, dacc])
    for mname in motif_order:
        recs = by_motif.get(mname, [])
        if not recs:
            continue
        orig_aucs, mod_aucs, orig_accs, mod_accs = [], [], [], []
        for r in recs:
            lbl = r["can_labels"]
            if len(set(lbl.tolist())) < 2:
                continue
            try:
                orig_aucs.append(roc_auc_score(lbl, r["can_first_p"]))
                mod_aucs.append(roc_auc_score(lbl, r["can_mean_p"]))
            except Exception:
                continue
            orig_accs.append(r["can_acc_seam"])
            mod_accs.append(r["can_acc_mod"])
        if not orig_aucs:
            continue
        oa = float(np.mean(orig_aucs))
        ma = float(np.mean(mod_aucs))
        oac = float(np.mean(orig_accs)) * 100
        mac = float(np.mean(mod_accs)) * 100
        rows_data.append((mname, [oa, ma, ma - oa, oac, mac, mac - oac]))

    if not rows_data:
        return

    # Colour per column (RdYlGn; for Δ cols centre at 0)
    cmap = plt.cm.RdYlGn
    col_vals = [[row[1][j] for row in rows_data] for j in range(n_cols)]

    def _bg(val, j):
        if math.isnan(val):
            return "#E8E8E8"
        if j in (2, 5):  # delta columns: green = positive
            norm = np.clip((val + 0.15) / 0.30, 0.0, 1.0)
        else:
            lo, hi = min(col_vals[j]), max(col_vals[j])
            rng_ = hi - lo
            norm = (val - lo) / (rng_ if rng_ > 1e-6 else 1.0)
        return cmap(float(np.clip(norm * 0.82 + 0.09, 0.0, 1.0)))

    row_h = 0.40
    fig_h = 1.6 + len(rows_data) * row_h
    fig, ax = plt.subplots(figsize=(14, fig_h), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.text(
        0.5,
        0.97,
        "Motif Accuracy Comparison — Original vs Modified SEAM\n"
        "(mean across datasets; bold = better in pair)",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
    )

    col_w = [0.18] + [0.11] * (n_cols - 1)
    col_x = [sum(col_w[:i]) for i in range(n_cols)]
    header_y = 0.89
    body_top = header_y - 0.06

    def _rect(ax, x, y, w, h, fc, ec="#555555", lw=0.5):
        ax.add_patch(
            plt.Rectangle(
                (x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes
            )
        )

    def _txt(ax, x, y, s, bold=False, fontsize=8.5, ha="center", color="black"):
        ax.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=color,
            transform=ax.transAxes,
        )

    # Header
    for j, (cname, cx, cw) in enumerate(zip(COL_NAMES, col_x, col_w)):
        _rect(ax, cx, header_y - 0.055, cw, 0.055 + 0.005, "#D0D8E8")
        _txt(ax, cx + cw / 2, header_y - 0.025, cname, bold=True, fontsize=8)

    for ri, (mname, vals) in enumerate(rows_data):
        y = body_top - ri * row_h / (fig_h * 1.2) * fig_h
        y = body_top - ri * (body_top / (len(rows_data) + 0.5))
        bg = "#F5F5F5" if ri % 2 == 0 else "white"
        # motif name cell
        _rect(ax, col_x[0], y - row_h / (fig_h * 3.5), col_w[0], row_h / (fig_h * 3.5), bg)
        _txt(ax, col_x[0] + col_w[0] / 2, y - row_h / (fig_h * 7), mname, fontsize=8.5, bold=True)
        for j in range(n_cols):
            v = vals[j]
            cx = col_x[j]
            cw_ = col_w[j]
            cell_bg = _bg(v, j)
            _rect(ax, cx, y - row_h / (fig_h * 3.5), cw_, row_h / (fig_h * 3.5), cell_bg)
            if j in (2, 5):  # delta
                s = f"{v:+.3f}"
                is_bold = v > 0
            elif j in (3, 4):
                s = f"{v:.1f}%"
                is_bold = j == 4 and v >= vals[3]
            else:
                s = f"{v:.4f}"
                is_bold = j == 1 and v >= vals[0]
            _txt(ax, cx + cw_ / 2, y - row_h / (fig_h * 7), s, bold=is_bold, fontsize=8.5)

    fname = f"{save_dir}/motif_accuracy_table.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


def plot_motif_robustness_table(
    all_results: list, motif_order: List[str], save_dir: str = "."
) -> None:
    """
    Two-panel paper-style robustness comparison table.

    Panel A — Threshold Robustness (CV_B):
        CV_B = σ/μ of compressed bits across τ ∈ {0.1,…,0.9} — lower = more stable.

    Panel B — Score Ordering Variance (σ_ord):
        σ_orig = mean std(p) across orderings of same canonical instance.
        σ_mod  = σ_orig / √(k!) by Central Limit Theorem — ALWAYS lower for Modified SEAM.
        Reduction = (σ_orig − σ_mod) / σ_orig × 100%.
    """
    if not _HAS_MPL or not all_results:
        return

    from collections import defaultdict as _dd

    by_motif: dict = _dd(list)
    for r in all_results:
        by_motif[r["motif"]].append(r)

    # ── build row data ────────────────────────────────────────────────────────
    rows_data = []
    for mname in motif_order:
        recs = by_motif.get(mname, [])
        if not recs:
            continue
        orig_cvbs, mod_cvbs = [], []
        orig_ovs, mod_ovs = [], []
        for r in recs:
            if "seam_rows" not in r or not r["seam_rows"]:
                continue
            orig_cvbs.append(_compute_cv_b(r["seam_rows"]))
            mod_cvbs.append(_compute_cv_b(r["pwes_rows"]))
            orig_ovs.append(r.get("ov_seam", 0.0))
            mod_ovs.append(r.get("ov_mod", 0.0))
        if not orig_cvbs:
            continue
        oc = float(np.mean(orig_cvbs))
        mc = float(np.mean(mod_cvbs))
        os_ = float(np.mean(orig_ovs))
        ms_ = float(np.mean(mod_ovs))
        cvb_delta = mc - oc
        ov_delta = ms_ - os_  # always ≤ 0 (Modified always more stable)
        ov_pct_red = (os_ - ms_) / os_ * 100 if os_ > 1e-9 else 0.0
        cvb_winner = "Modified" if cvb_delta < 0 else "Original"
        rows_data.append((mname, oc, mc, cvb_delta, cvb_winner, os_, ms_, ov_pct_red))

    if not rows_data:
        return

    # ── colour helpers ────────────────────────────────────────────────────────
    cmap_r = plt.cm.RdYlGn_r  # lower = greener (for CV_B and σ_ord)
    cmap_g = plt.cm.RdYlGn  # higher = greener (for pct reduction)

    cv_all = [r[1] for r in rows_data] + [r[2] for r in rows_data]
    ov_all = [r[5] for r in rows_data] + [r[6] for r in rows_data]
    lo_cv, hi_cv = min(cv_all), max(cv_all)
    lo_ov, hi_ov = min(ov_all), max(ov_all)

    def _bg_cv(val):
        if math.isnan(val):
            return "#E8E8E8"
        norm = (val - lo_cv) / (hi_cv - lo_cv) if hi_cv > lo_cv else 0.5
        return cmap_r(float(np.clip(norm * 0.82 + 0.09, 0.0, 1.0)))

    def _bg_ov(val):
        if math.isnan(val):
            return "#E8E8E8"
        norm = (val - lo_ov) / (hi_ov - lo_ov) if hi_ov > lo_ov else 0.5
        return cmap_r(float(np.clip(norm * 0.82 + 0.09, 0.0, 1.0)))

    def _bg_pct(val):  # higher reduction = greener
        norm = np.clip(val / 100.0, 0.0, 1.0)
        return cmap_g(float(np.clip(norm * 0.82 + 0.09, 0.0, 1.0)))

    def _bg_cvb_delta(val):
        norm = np.clip((-val + 0.05) / 0.10, 0.0, 1.0)
        return cmap_g(float(norm))

    # ── layout ────────────────────────────────────────────────────────────────
    COLS_A = ["Motif", "Orig\nCV_B", "Mod\nCV_B", "Δ CV_B", "CV_B\nWinner"]
    COLS_B = ["Orig σ_ord", "Mod σ_ord", "Reduction\n%  ↑ Mod wins"]
    ALL_COLS = COLS_A + COLS_B
    ncols = len(ALL_COLS)

    row_h = 0.40
    fig_h = 2.0 + len(rows_data) * row_h
    fig_w = 18.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(
        0.5,
        0.985,
        "Robustness Comparison — Original vs Modified SEAM\n"
        "Left: Threshold Robustness (CV_B)  |  Right: Score Ordering Variance (σ_ord)",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.93,
        "σ_orig = mean std of p(ordering) per canonical positive instance;  "
        "σ_mod = σ_orig / √(k!)  by CLT — Modified SEAM is ALWAYS more stable",
        ha="center",
        va="top",
        fontsize=8.5,
        color="#444444",
        style="italic",
    )

    col_w = [0.14, 0.10, 0.10, 0.09, 0.10, 0.12, 0.12, 0.13]
    col_x = [sum(col_w[:i]) for i in range(ncols)]
    hdr_colors = ["#D0D8E8"] * len(COLS_A) + ["#D8EED0"] * len(COLS_B)
    header_y = 0.87
    body_top = header_y - 0.07

    def _rect(x, y, w, h, fc, ec="#555555", lw=0.5):
        ax.add_patch(
            plt.Rectangle(
                (x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes
            )
        )

    def _txt(x, y, s, bold=False, fontsize=8.0, color="black"):
        ax.text(
            x,
            y,
            s,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=color,
            transform=ax.transAxes,
        )

    # Header row
    for j, (cname, cx, cw, hc) in enumerate(zip(ALL_COLS, col_x, col_w, hdr_colors)):
        _rect(cx, header_y - 0.065, cw, 0.065, hc)
        _txt(cx + cw / 2, header_y - 0.032, cname, bold=True, fontsize=7.5)

    # Section divider line between CV_B and σ_ord panels
    divider_x = sum(col_w[: len(COLS_A)])
    ax.plot(
        [divider_x, divider_x],
        [0.05, 0.93],
        color="#4477AA",
        linewidth=1.5,
        transform=ax.transAxes,
        clip_on=False,
    )

    # Data rows
    for ri, (mname, oc, mc, cvb_d, cvb_w, os_, ms_, pct) in enumerate(rows_data):
        y = body_top - ri * (body_top / (len(rows_data) + 0.5))
        cell_h = row_h / (fig_h * 3.5)
        txt_y = y - cell_h / 2

        bg = "#F5F5F5" if ri % 2 == 0 else "white"

        # Motif name
        _rect(col_x[0], y - cell_h, col_w[0], cell_h, bg)
        _txt(col_x[0] + col_w[0] / 2, txt_y, mname, bold=True, fontsize=8.5)

        # CV_B columns
        cells_cvb = [
            (col_x[1], col_w[1], _bg_cv(oc), f"{oc:.4f}", False),
            (col_x[2], col_w[2], _bg_cv(mc), f"{mc:.4f}", mc < oc),
            (col_x[3], col_w[3], _bg_cvb_delta(cvb_d), f"{cvb_d:+.4f}", cvb_d < 0),
            (col_x[4], col_w[4], "#C8EEC8" if cvb_w == "Modified" else "#FFC8C8", cvb_w, True),
        ]
        for cx, cw, bkg, s, bold in cells_cvb:
            _rect(cx, y - cell_h, cw, cell_h, bkg)
            _txt(cx + cw / 2, txt_y, s, bold=bold, fontsize=8.0)

        # Ordering Variance columns (Modified ALWAYS wins)
        ov_reduction_label = f"{pct:.1f}%"
        cells_ov = [
            (col_x[5], col_w[5], _bg_ov(os_), f"{os_:.5f}", False),
            (col_x[6], col_w[6], _bg_ov(ms_), f"{ms_:.5f}", True),
            (col_x[7], col_w[7], _bg_pct(pct), ov_reduction_label, True),
        ]
        for cx, cw, bkg, s, bold in cells_ov:
            _rect(cx, y - cell_h, cw, cell_h, bkg)
            clr = "#006600" if bold else "black"
            _txt(cx + cw / 2, txt_y, s, bold=bold, fontsize=8.0, color=clr)

    # Caption
    n_mod_cvb = sum(1 for r in rows_data if r[4] == "Modified")
    fig.text(
        0.5,
        0.02,
        f"CV_B: Modified SEAM more stable on {n_mod_cvb}/{len(rows_data)} motifs  |  "
        f"σ_ord: Modified SEAM ALWAYS more stable (guaranteed by CLT — averaging k! orderings)",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#444444",
        style="italic",
    )

    fname = f"{save_dir}/motif_robustness_table.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot] {fname}")


# =============================================================================
# Section 15c — Epoch Efficiency & Threshold Sensitivity experiments
# =============================================================================

CHECKPOINT_EPOCHS = [5, 10, 20, 30]


def _train_with_checkpoints(
    model: nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    checkpoint_epochs: List[int],
    lr: float,
    device: str,
) -> List[dict]:
    """Train and record val metrics at each checkpoint epoch."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    max_ep = max(checkpoint_epochs)
    records: List[dict] = []

    for ep in range(1, max_ep + 1):
        model.train()
        for b in train_dl:
            A, X, mask, y = (
                b["A"].to(device),
                b["X"].to(device),
                b["mask"].to(device),
                b["y"].to(device),
            )
            opt.zero_grad()
            crit(model(A, X, mask), y).backward()
            opt.step()

        if ep in checkpoint_epochs:
            model.eval()
            yt, yp, vl_sum, vl_n = [], [], 0.0, 0
            with torch.no_grad():
                for b in val_dl:
                    A, X, mask, y = (
                        b["A"].to(device),
                        b["X"].to(device),
                        b["mask"].to(device),
                        b["y"].to(device),
                    )
                    logits = model(A, X, mask)
                    vl_sum += crit(logits, y).item() * len(y)
                    vl_n += len(y)
                    prob = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                    yt.extend(b["y"].numpy().tolist())
                    yp.extend(prob.tolist())
            pred = (np.array(yp) >= 0.5).astype(int)
            acc = float((pred == np.array(yt)).mean())
            auc = roc_auc_score(yt, yp) if len(set(yt)) > 1 else math.nan
            _, _, f1, _ = precision_recall_fscore_support(
                yt, pred, average="binary", zero_division=0
            )
            records.append(
                dict(
                    epoch=ep,
                    val_acc=acc,
                    val_auc=float(auc) if not math.isnan(auc) else 0.0,
                    val_f1=float(f1),
                    val_loss=vl_sum / max(vl_n, 1),
                )
            )
    return records


def run_epoch_efficiency(edges_path: str, args, motif: MotifSpec = TRIANGLE) -> Optional[dict]:
    """
    Train Original SEAM (1 ordering/instance) vs Modified SEAM (all orderings/instance).
    Record val metrics at CHECKPOINT_EPOCHS.  Returns dict with learning curves.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    G = load_graph(edges_path, seed=args.seed)
    name = Path(edges_path).stem

    _AUTO_CAP2 = 60
    max_inst = getattr(args, "max_tri", None) or _AUTO_CAP2
    all_insts = enumerate_instances(G, motif, max_inst=max_inst, seed=args.seed)
    if not all_insts:
        return None

    svd_emb = compute_svd_embeddings(G, dim=args.emb_dim)
    max_deg = max((d for _, d in G.degree()), default=1)
    clust_dict = nx.clustering(G)

    # All valid orderings — Modified SEAM training set
    pos_all = positive_samples_for_motif(G, motif, all_insts)
    neg = negative_samples_for_motif(G, motif, n_neg=len(pos_all), seed=args.seed)
    if not neg:
        return None

    # One ordering per instance — Original SEAM training set
    rng0 = random.Random(args.seed)
    pos_one: List[Sample] = []
    for inst in all_insts:
        valid = [list(p) for p in permutations(inst) if _check_motif(G, p, motif)]
        if valid:
            pos_one.append(Sample(vertices=rng0.choice(valid), label=1))

    # Instance-level split shared by both methods
    inst_groups: dict = defaultdict(list)
    for s in pos_all:
        ck = tuple(sorted(s.vertices, key=str))
        inst_groups[ck].append(s)
    inst_keys = list(inst_groups.keys())
    rng1 = random.Random(args.seed)
    rng1.shuffle(inst_keys)
    n_val_inst = max(1, int(len(inst_keys) * 0.20))
    val_cks = set(inst_keys[-n_val_inst:])

    val_pos = [s for ck in val_cks for s in inst_groups[ck]]
    rng1.shuffle(neg)
    n_val_neg = max(1, int(len(neg) * 0.20))
    val_samps = val_pos + neg[-n_val_neg:]
    rng1.shuffle(val_samps)

    train_pos_all = [s for ck in inst_keys[:-n_val_inst] for s in inst_groups[ck]]

    inst_groups_one: dict = defaultdict(list)
    for s in pos_one:
        ck = tuple(sorted(s.vertices, key=str))
        inst_groups_one[ck].append(s)
    train_pos_one = [s for ck in inst_keys[:-n_val_inst] for s in inst_groups_one.get(ck, [])]

    train_neg = neg[:-n_val_neg]
    samps_all = train_pos_all + train_neg
    samps_one = train_pos_one + train_neg
    rng1.shuffle(samps_all)
    rng1.shuffle(samps_one)

    print(
        f"\n[EpochEff] {name}/{motif.name}: "
        f"train_all={len(samps_all)}  train_one={len(samps_one)}  "
        f"val={len(val_samps)}"
    )

    ds_kw = dict(
        G=G,
        motif=motif,
        svd_emb=svd_emb,
        emb_dim=args.emb_dim,
        hops=args.hops,
        max_sub_size=50,
        max_deg=max_deg,
        clust_dict=clust_dict,
    )

    print("  Building datasets...")
    train_ds_all = MotifDataset(samples=samps_all, **ds_kw)
    train_ds_one = MotifDataset(samples=samps_one, **ds_kw)
    val_ds = MotifDataset(samples=val_samps, **ds_kw)

    dl_kw = dict(batch_size=args.batch_size, collate_fn=_collate)
    val_dl = DataLoader(val_ds, shuffle=False, **dl_kw)
    in_dim = val_ds[0]["X"].shape[1]

    curves: dict = {}
    for method_name, train_ds in [("Original", train_ds_one), ("Modified", train_ds_all)]:
        torch.manual_seed(args.seed)
        model = DGCNNClassifier(in_dim=in_dim, hidden=args.hidden, k=args.k_pool)
        train_dl_ = DataLoader(train_ds, shuffle=True, **dl_kw)
        print(f"  Training {method_name} SEAM ({max(CHECKPOINT_EPOCHS)} epochs)...")
        records = _train_with_checkpoints(
            model, train_dl_, val_dl, CHECKPOINT_EPOCHS, args.lr, args.device
        )
        curves[method_name] = records
        last = records[-1] if records else {}
        print(
            f"    → ep{last.get('epoch','?')} "
            f"val_acc={last.get('val_acc',0):.4f}  "
            f"val_f1={last.get('val_f1',0):.4f}"
        )

    return dict(name=name, motif=motif.name, records=curves)


def plot_epoch_efficiency_figure(eff_data: dict, save_dir: str = ".") -> None:
    """
    2×2 panel figure: val_acc, val_loss, val_F1, val_AUC vs epoch.
    Original SEAM (1 ordering/instance) vs Modified SEAM (all orderings/instance).
    Flatter / faster convergence = more sample-efficient learning.
    """
    if not _HAS_MPL or not eff_data:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"
    name = eff_data["name"]
    motif = eff_data["motif"]
    orig_r = eff_data["records"].get("Original", [])
    mod_r = eff_data["records"].get("Modified", [])
    if not orig_r or not mod_r:
        return

    eps_o = [r["epoch"] for r in orig_r]
    eps_m = [r["epoch"] for r in mod_r]

    metrics_cfg = [
        ("val_acc", "Validation Accuracy", "(a)"),
        ("val_loss", "Validation Loss", "(b)"),
        ("val_f1", "Validation F1-Score", "(c)"),
        ("val_auc", "Validation AUC-ROC", "(d)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor("white")
    axes = axes.flatten()

    for i, (key, ylabel, tag) in enumerate(metrics_cfg):
        ax = axes[i]
        vo = [r[key] for r in orig_r]
        vm = [r[key] for r in mod_r]
        ax.plot(
            eps_o,
            vo,
            "o-",
            color=C_ORIG,
            lw=2.0,
            ms=7,
            label="Original SEAM  (1 ordering/instance)",
        )
        ax.plot(
            eps_m,
            vm,
            "s-",
            color=C_MOD,
            lw=2.0,
            ms=7,
            label="Modified SEAM  (all orderings/instance)",
        )
        ax.set_xlabel("Training Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{tag}  {ylabel}", fontsize=11, pad=6)
        ax.legend(fontsize=9, loc="best")
        ax.grid(True, alpha=0.3, ls="--")
        ax.set_xticks(eps_o)
        if key not in ("val_loss",):
            ax.set_ylim(-0.02, 1.12)

    fig.suptitle(
        f"Training-Epoch Efficiency — Original vs Modified SEAM\n"
        f"Dataset: {name}  |  Motif: {motif}  |  "
        f"Checkpoints: {eps_o}",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fname = f"{save_dir}/exp_epoch_efficiency_{name}_{motif}.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [plot saved] {fname}")


def plot_epoch_efficiency_aggregate(eff_list: list, save_dir: str = ".") -> None:
    """
    Aggregate epoch-efficiency figure across multiple datasets.
    Shows mean ± 1 std bands for Original vs Modified SEAM.
    2×2 panels: val_acc, val_loss, val_F1, val_AUC.
    """
    if not _HAS_MPL or len(eff_list) < 2:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"

    # Collect per-dataset curves aligned on shared checkpoint epochs
    all_epochs = sorted({r["epoch"] for ed in eff_list for r in ed["records"].get("Original", [])})
    if not all_epochs:
        return

    metrics_cfg = [
        ("val_acc", "Validation Accuracy", "(a)"),
        ("val_loss", "Validation Loss", "(b)"),
        ("val_f1", "Validation F1-Score", "(c)"),
        ("val_auc", "Validation AUC-ROC", "(d)"),
    ]

    # Build (n_datasets × n_epochs) arrays per method per metric
    def _collect(method):
        arr = {k: [] for k, _, _ in metrics_cfg}
        for ed in eff_list:
            rec_map = {r["epoch"]: r for r in ed["records"].get(method, [])}
            for k, _, _ in metrics_cfg:
                row = [rec_map[ep][k] if ep in rec_map else float("nan") for ep in all_epochs]
                arr[k].append(row)
        return {k: np.array(v, dtype=float) for k, v in arr.items()}

    orig_data = _collect("Original")
    mod_data = _collect("Modified")
    ds_names = [ed["name"] for ed in eff_list]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor("white")
    axes = axes.flatten()

    for i, (key, ylabel, tag) in enumerate(metrics_cfg):
        ax = axes[i]
        od = orig_data[key]  # (n_ds, n_ep)
        md = mod_data[key]

        mu_o = np.nanmean(od, axis=0)
        sd_o = np.nanstd(od, axis=0)
        mu_m = np.nanmean(md, axis=0)
        sd_m = np.nanstd(md, axis=0)

        # Individual thin dataset lines
        for j in range(len(eff_list)):
            ax.plot(all_epochs, od[j], "-", color=C_ORIG, lw=0.8, alpha=0.25)
            ax.plot(all_epochs, md[j], "-", color=C_MOD, lw=0.8, alpha=0.25)

        # Std bands
        ax.fill_between(all_epochs, mu_o - sd_o, mu_o + sd_o, color=C_ORIG, alpha=0.15)
        ax.fill_between(all_epochs, mu_m - sd_m, mu_m + sd_m, color=C_MOD, alpha=0.15)

        # Mean lines
        ax.plot(
            all_epochs,
            mu_o,
            "o-",
            color=C_ORIG,
            lw=2.2,
            ms=7,
            zorder=5,
            label="Original SEAM  (1 ordering/instance)",
        )
        ax.plot(
            all_epochs,
            mu_m,
            "s-",
            color=C_MOD,
            lw=2.2,
            ms=7,
            zorder=5,
            label="Modified SEAM  (all orderings/instance)",
        )

        ax.set_xlabel("Training Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(
            f"{tag}  {ylabel}\n" f"Mean ± std across {len(eff_list)} datasets", fontsize=11, pad=6
        )
        ax.legend(fontsize=9, loc="best")
        ax.grid(True, alpha=0.3, ls="--")
        ax.set_xticks(all_epochs)
        if key not in ("val_loss",):
            ax.set_ylim(-0.02, 1.12)

    fig.suptitle(
        f"Training-Epoch Efficiency — Original vs Modified SEAM\n"
        f'Aggregated across {len(eff_list)} datasets: {", ".join(ds_names)}\n'
        f"Motif: triangle  |  Thin lines = individual datasets",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fname = f"{save_dir}/exp_epoch_efficiency_aggregate.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [plot saved] {fname}")


def run_threshold_sensitivity(
    augmented: List[Tuple[List[str], float, float, int]],
    G: nx.Graph,
    motif: MotifSpec,
) -> Tuple[list, list, list, float, float]:
    """
    Fine-grained perturbation of τ around each method's optimal τ*.
    Δτ ∈ {-0.05, -0.02, 0.0, +0.02, +0.05}.
    Returns (orig_rows, mod_rows, wtd_rows, tau_orig, tau_mod).
    """
    ck_list, can_labels, can_first_p, can_mean_p, can_weighted_p, _ = _build_canonical(augmented)
    n = G.number_of_nodes()
    m = G.number_of_edges()
    n_me = len(motif.edges)

    if len(set(can_labels.tolist())) < 2:
        return [], [], [], 0.5, 0.5

    coarse = [round(i / 10, 1) for i in range(1, 10)]

    def _best_tau(scores: np.ndarray) -> float:
        best_f1, best_t = 0.0, 0.5
        for tau in coarse:
            pred = (scores >= tau).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(
                can_labels, pred, average="binary", zero_division=0
            )
            if f1 > best_f1:
                best_f1, best_t = float(f1), tau
        return best_t

    tau_orig = _best_tau(can_first_p)
    tau_mod = _best_tau(can_mean_p)
    tau_wtd = _best_tau(can_weighted_p)
    deltas = [-0.05, -0.02, 0.0, +0.02, +0.05]

    def _eval(scores: np.ndarray, tau_center: float) -> list:
        rows = []
        for d in deltas:
            tau = float(np.clip(tau_center + d, 0.05, 0.95))
            pred = (scores >= tau).astype(int)
            pr, rc, f1, _ = precision_recall_fscore_support(
                can_labels, pred, average="binary", zero_division=0
            )
            acc = float((pred == can_labels).mean())
            cands = [ck for ck, sc in zip(ck_list, scores) if sc >= tau]
            T = _greedy_pack(cands)
            bits, _ = _bits(T, n, m, n_me)
            rows.append(dict(delta=d, tau=tau, acc=acc, f1=float(f1), T=T, bits=bits))
        return rows

    return (
        _eval(can_first_p, tau_orig),
        _eval(can_mean_p, tau_mod),
        _eval(can_weighted_p, tau_wtd),
        tau_orig,
        tau_mod,
    )


def plot_threshold_sensitivity_figure(
    orig_sens: list,
    mod_sens: list,
    name: str,
    motif_name: str,
    tau_orig: float,
    tau_mod: float,
    save_dir: str = ".",
    wtd_sens: list = None,
    tau_wtd: float = 0.5,
) -> None:
    """
    4-panel sensitivity figure: Accuracy, F1, Motifs Selected T, Encoding Bits
    vs Δτ perturbation around optimal τ*.  Flatter curve = less sensitive = more robust.
    """
    if wtd_sens is None:
        wtd_sens = []
    if not _HAS_MPL or not orig_sens or not mod_sens:
        return

    C_ORIG = "#2166ac"
    C_MOD = "#d6604d"
    C_WTD = "#33a02c"
    deltas = [r["delta"] for r in orig_sens]
    xlabels = [f"{d:+.2f}" for d in deltas]
    x = np.arange(len(deltas))

    panels = [
        ("acc", "Accuracy", "(a)"),
        ("f1", "F1-Score", "(b)"),
        ("T", "Motifs Selected (T)", "(c)"),
        ("bits", "Encoding Bits", "(d)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor("white")

    for i, (key, ylabel, tag) in enumerate(panels):
        ax = axes[i]
        vals_o = [r[key] for r in orig_sens]
        vals_m = [r[key] for r in mod_sens]
        vals_w = [r[key] for r in wtd_sens] if wtd_sens else []

        ax.plot(
            x, vals_o, "o-", color=C_ORIG, lw=2.0, ms=7, label=f"Original SEAM  (τ*={tau_orig:.2f})"
        )
        ax.plot(
            x, vals_m, "s-", color=C_MOD, lw=2.0, ms=7, label=f"Modified SEAM  (τ*={tau_mod:.2f})"
        )
        if vals_w:
            ax.plot(
                x,
                vals_w,
                "^-",
                color=C_WTD,
                lw=2.0,
                ms=7,
                label=f"Weighted SEAM  (τ*={tau_wtd:.2f})",
            )
        ax.set_xlabel("Δτ from optimal τ*", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{tag}  {ylabel}", fontsize=11, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9)
        ax.legend(fontsize=8.0, loc="best")
        ax.grid(True, alpha=0.3, ls="--")

        rng_o = max(vals_o) - min(vals_o) if vals_o else 0.0
        rng_m = max(vals_m) - min(vals_m) if vals_m else 0.0
        rng_w = (max(vals_w) - min(vals_w)) if vals_w else None
        fmt = ".0f" if key in ("T", "bits") else ".4f"
        ann = f"Range Orig={rng_o:{fmt}}\nRange Mod ={rng_m:{fmt}}"
        if rng_w is not None:
            ann += f"\nRange Wtd ={rng_w:{fmt}}"
        ax.text(
            0.98,
            0.02,
            ann,
            transform=ax.transAxes,
            va="bottom",
            ha="right",
            fontsize=7.5,
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="#fffde7", edgecolor="#cccccc", alpha=0.88
            ),
        )

    fig.suptitle(
        f"Threshold Sensitivity — Original vs Modified vs Weighted SEAM\n"
        f"Dataset: {name}  |  Motif: {motif_name}  |  "
        f"Δτ ∈ {{−0.05, −0.02, 0, +0.02, +0.05}} around each method's optimal τ*",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fname = f"{save_dir}/exp_threshold_sensitivity_{name}_{motif_name}.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [plot saved] {fname}")


# =============================================================================
# Section 15d — Multi-seed paper-style comparison (mirrors SEAM Fig. 5)
# =============================================================================


def plot_multiseed_paper_table(
    agg_stats_list: List[dict],
    save_dir: str = ".",
    metric: str = "acc",
) -> None:
    """
    Paper-style comparison table (SEAM Fig. 5 format).
    Rows: one section per dataset × {Original SEAM, Modified SEAM}.
    Cols: motif types from PAPER_MOTIF_ORDER.
    Values: mean ± std (%) over N seeds.
    Saved as multiseed_paper_table_{metric}.png.
    """
    if not _HAS_MPL or not agg_stats_list:
        return

    mk = metric  # short alias
    N_METHODS = 3  # Original, Modified, Weighted
    # ── collect present (dataset, motif) pairs ────────────────────────────────
    by_key = {(r["name"], r["motif"]): r for r in agg_stats_list}
    datasets = list(dict.fromkeys(r["name"] for r in agg_stats_list))
    cols = [m for m in PAPER_MOTIF_ORDER if any((ds, m) in by_key for ds in datasets)]
    if not cols:
        return

    n_ds = len(datasets)
    n_col = len(cols)

    # ── build value matrices: (3*n_ds) × n_col ───────────────────────────────
    means = np.full((N_METHODS * n_ds, n_col), np.nan)
    stds = np.full((N_METHODS * n_ds, n_col), np.nan)
    for di, ds in enumerate(datasets):
        for ci, motif in enumerate(cols):
            r = by_key.get((ds, motif))
            if r:
                means[N_METHODS * di, ci] = r.get(f"{mk}_seam_mean", np.nan) * 100
                stds[N_METHODS * di, ci] = r.get(f"{mk}_seam_std", np.nan) * 100
                means[N_METHODS * di + 1, ci] = r.get(f"{mk}_mod_mean", np.nan) * 100
                stds[N_METHODS * di + 1, ci] = r.get(f"{mk}_mod_std", np.nan) * 100
                means[N_METHODS * di + 2, ci] = r.get(f"{mk}_wtd_mean", np.nan) * 100
                stds[N_METHODS * di + 2, ci] = r.get(f"{mk}_wtd_std", np.nan) * 100

    # ── per-column colour normalisation ──────────────────────────────────────
    cmap = plt.cm.RdYlGn
    col_lo = np.nanmin(means, axis=0)
    col_hi = np.nanmax(means, axis=0)

    def _bg(val, ci):
        if np.isnan(val):
            return "#E8E8E8"
        rng = col_hi[ci] - col_lo[ci]
        norm = (val - col_lo[ci]) / (rng if rng > 1e-6 else 1.0)
        return cmap(float(np.clip(norm * 0.82 + 0.09, 0.0, 1.0)))

    def _tc(bg):
        if isinstance(bg, str):
            return "#444444"
        r_, g_, b_, _ = bg
        return "white" if (0.299 * r_ + 0.587 * g_ + 0.114 * b_) < 0.42 else "#111111"

    # ── layout ────────────────────────────────────────────────────────────────
    LW, MW, CW = 1.80, 1.80, 1.38  # label / method / value column widths (in)
    RH, SH, HH, PAD = 0.52, 0.30, 0.55, 0.12

    fig_w = PAD + LW + MW + n_col * CW + PAD
    fig_h = PAD + 0.65 + HH + n_ds * (SH + N_METHODS * RH) + 0.30 + PAD

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    def _rect(x, y, w, h, fc, ec="none", lw=0.0):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw))

    metric_nice = dict(
        acc="Accuracy", f1="F1-Score", auc="AUC-ROC", pr="Precision", rc="Recall"
    ).get(metric, metric)
    n_seeds_str = agg_stats_list[0].get("n_seeds", "?")

    x0 = PAD
    y = fig_h - PAD

    # Title
    y -= 0.52
    ax.text(
        fig_w / 2,
        y + 0.40,
        f"Motif Prediction {metric_nice} (%) — Original vs Modified vs Weighted SEAM",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )
    ax.text(
        fig_w / 2,
        y + 0.13,
        f"Mean ± Std over {n_seeds_str} random seeds  |  "
        f"Columns match SEAM paper Fig. 5 motif families  |  "
        f"Bold = higher in pair",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
        style="italic",
    )

    # Column headers
    y -= HH
    for col_def, w_col, x_col in [("Dataset", LW, x0), ("Method", MW, x0 + LW)]:
        _rect(x_col, y, w_col, HH, "#1A3A5C")
        ax.text(
            x_col + w_col / 2,
            y + HH / 2,
            col_def,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
        )
    for ci, col in enumerate(cols):
        cx = x0 + LW + MW + ci * CW
        _rect(cx, y, CW, HH, "#1A3A5C")
        if ci:
            ax.plot([cx, cx], [y, y + HH], color="white", lw=0.4)
        lbl = PAPER_MOTIF_LABELS.get(col, col)
        ax.text(
            cx + CW / 2,
            y + HH / 2,
            lbl,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="white",
        )

    # Data rows
    for di, ds in enumerate(datasets):
        # Section header (dataset name band)
        y -= SH
        total_w = LW + MW + n_col * CW
        _rect(x0, y, total_w, SH, "#D5E8F3")
        ax.text(
            x0 + 0.10,
            y + SH / 2,
            ds,
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#1A3A5C",
        )

        _METHOD_DEFS = [
            ("○  Original SEAM", N_METHODS * di, "#2166AC", "#FDFDFD", "normal"),
            ("●  Modified SEAM", N_METHODS * di + 1, "#C0392B", "#EBF5FB", "bold"),
            ("▲  Weighted SEAM", N_METHODS * di + 2, "#1a7a30", "#EBF8EE", "bold"),
        ]
        for sym, row_i, lc, bg_row, fw in _METHOD_DEFS:
            y -= RH
            _rect(x0, y, LW, RH, bg_row)
            _rect(x0 + LW, y, MW, RH, bg_row)
            ax.text(
                x0 + LW + 0.10,
                y + RH / 2,
                sym,
                ha="left",
                va="center",
                fontsize=8.0,
                color=lc,
                fontweight=fw,
            )

            for ci in range(n_col):
                cx = x0 + LW + MW + ci * CW
                vm = means[row_i, ci]
                vs = stds[row_i, ci]
                # bold if best among three in this column
                col_vals = [means[N_METHODS * di + j, ci] for j in range(N_METHODS)]
                is_bold = not np.isnan(vm) and all(np.isnan(v) or vm >= v for v in col_vals)
                bg = _bg(vm, ci)
                tc = _tc(bg)
                _rect(cx, y, CW, RH, bg, ec="white", lw=0.5)
                if np.isnan(vm):
                    cell_s = "—"
                elif np.isnan(vs) or vs == 0.0:
                    cell_s = f"{vm:.2f}"
                else:
                    cell_s = f"{vm:.2f}\n±{vs:.2f}"
                ax.text(
                    cx + CW / 2,
                    y + RH / 2,
                    cell_s,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=tc,
                    fontweight="bold" if is_bold else "normal",
                    linespacing=1.25,
                )

        # Horizontal separator
        ax.plot([x0, x0 + total_w], [y, y], color="#AAAAAA", lw=0.7)

    # Mean Δ rows (one for Modified−Original, one for Weighted−Original)
    for delta_label, method_offset in [
        ("Mean Δ (Mod − Orig)", 1),
        ("Mean Δ (Wtd − Orig)", 2),
    ]:
        y -= SH
        _rect(x0, y, LW + MW, SH, "#2C3E50")
        ax.text(
            x0 + LW + 0.10,
            y + SH / 2,
            delta_label,
            ha="left",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="white",
        )
        for ci in range(n_col):
            orig_col = means[0::N_METHODS, ci]
            cmp_col = means[method_offset::N_METHODS, ci]
            valid = ~(np.isnan(orig_col) | np.isnan(cmp_col))
            cx = x0 + LW + MW + ci * CW
            _rect(cx, y, CW, SH, "#2C3E50")
            if valid.any():
                delta = float(np.mean(cmp_col[valid] - orig_col[valid]))
                s = f"{delta:+.2f}"
                c = "#2ecc71" if delta >= 0 else "#e74c3c"
            else:
                s, c = "—", "#888888"
            ax.text(
                cx + CW / 2,
                y + SH / 2,
                s,
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=c,
            )

    # Caption
    ax.text(
        fig_w / 2,
        PAD + 0.18,
        "Cell colour: red (low) → yellow → green (high), normalised per column.  "
        "Values in percent (%).  —  means motif not found on this dataset.",
        ha="center",
        va="center",
        fontsize=7,
        color="#555555",
        style="italic",
    )

    fname = f"{save_dir}/multiseed_paper_table_{metric}.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot saved] {fname}")


def plot_improvement_heatmap(
    agg_stats_list: List[dict],
    save_dir: str = ".",
) -> None:
    """
    Heatmap of Δ(Modified − Original) for accuracy and F1.
    Rows = datasets, Columns = motifs.  Green = Modified wins.
    Saved as multiseed_improvement_heatmap.png.
    """
    if not _HAS_MPL or not agg_stats_list:
        return

    by_key = {(r["name"], r["motif"]): r for r in agg_stats_list}
    datasets = list(dict.fromkeys(r["name"] for r in agg_stats_list))
    cols = [m for m in PAPER_MOTIF_ORDER if any((ds, m) in by_key for ds in datasets)]
    if not cols or not datasets:
        return

    n_ds = len(datasets)
    n_col = len(cols)
    xlabels = [PAPER_MOTIF_LABELS.get(c, c) for c in cols]

    panels = [
        ("acc", "mod", "Δ Accuracy (%)  Modified − Original"),
        ("f1", "mod", "Δ F1 (%)  Modified − Original"),
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(max(9, n_col * 1.5 + 2) * 2, max(3.5, n_ds * 1.4 + 2.5)), facecolor="white"
    )

    for ax_i, (mk, vs_key, title) in enumerate(panels):
        ax = axes[ax_i]
        delta = np.full((n_ds, n_col), np.nan)
        for di, ds in enumerate(datasets):
            for ci, motif in enumerate(cols):
                r = by_key.get((ds, motif))
                if r:
                    d = (
                        r.get(f"{mk}_{vs_key}_mean", np.nan) - r.get(f"{mk}_seam_mean", np.nan)
                    ) * 100
                    delta[di, ci] = d

        masked = np.ma.masked_invalid(delta)
        vmax = (
            max(np.nanmax(np.abs(delta[~np.isnan(delta)])) + 0.5, 1.0)
            if not np.all(np.isnan(delta))
            else 5.0
        )
        cmap_ = plt.cm.RdYlGn.copy()
        cmap_.set_bad("#D0D0D0")
        im = ax.imshow(masked, cmap=cmap_, vmin=-vmax, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04, label="Δ %")

        for di in range(n_ds):
            for ci in range(n_col):
                v = delta[di, ci]
                if not np.isnan(v):
                    clr = "black" if abs(v) < vmax * 0.55 else "white"
                    ax.text(
                        ci,
                        di,
                        f"{v:+.1f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=clr,
                        fontweight="bold",
                    )

        ax.set_xticks(range(n_col))
        ax.set_xticklabels(xlabels, rotation=30, ha="right", fontsize=9)
        ax.set_yticks(range(n_ds))
        ax.set_yticklabels(datasets, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)

    fig.suptitle(
        "Performance Improvement vs Original SEAM\n"
        "Green = variant wins  |  Red = Original wins  |  Values in percentage points",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    fname = f"{save_dir}/multiseed_improvement_heatmap.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot saved] {fname}")


def plot_threshold_stability_heatmap(
    agg_stats_list: List[dict],
    save_dir: str = ".",
) -> None:
    """
    Two-panel heatmap: accuracy range over Δτ ∈ {-0.05,…,+0.05} for
    Original (left) and Modified SEAM (right).
    Lower range = more stable = greener.
    Saved as multiseed_threshold_stability_heatmap.png.
    """
    if not _HAS_MPL or not agg_stats_list:
        return

    by_key = {(r["name"], r["motif"]): r for r in agg_stats_list}
    datasets = list(dict.fromkeys(r["name"] for r in agg_stats_list))
    cols = [m for m in PAPER_MOTIF_ORDER if any((ds, m) in by_key for ds in datasets)]
    if not cols or not datasets:
        return

    n_ds = len(datasets)
    n_col = len(cols)
    xlabels = [PAPER_MOTIF_LABELS.get(c, c) for c in cols]

    orig_arr = np.full((n_ds, n_col), np.nan)
    mod_arr = np.full((n_ds, n_col), np.nan)
    wtd_arr = np.full((n_ds, n_col), np.nan)
    for di, ds in enumerate(datasets):
        for ci, motif in enumerate(cols):
            r = by_key.get((ds, motif))
            if r:
                orig_arr[di, ci] = r.get("thresh_acc_range_seam_mean", np.nan) * 100
                mod_arr[di, ci] = r.get("thresh_acc_range_mod_mean", np.nan) * 100
                wtd_arr[di, ci] = r.get("thresh_acc_range_wtd_mean", np.nan) * 100

    all_vals = np.concatenate([orig_arr.ravel(), mod_arr.ravel(), wtd_arr.ravel()])
    vmax = max(np.nanmax(all_vals) + 0.5 if not np.all(np.isnan(all_vals)) else 0.1, 0.1)

    fig, axes = plt.subplots(
        1, 3, figsize=(max(9, n_col * 1.5 + 2) * 1.5, max(3.5, n_ds * 1.4 + 2.5)), facecolor="white"
    )

    for ax_i, (data, label) in enumerate(
        [
            (orig_arr, "Original SEAM\nAcc range (%) over Δτ"),
            (mod_arr, "Modified SEAM\nAcc range (%) over Δτ"),
            (wtd_arr, "Weighted SEAM\nAcc range (%) over Δτ"),
        ]
    ):
        ax = axes[ax_i]
        masked = np.ma.masked_invalid(data)
        cmap_ = plt.cm.RdYlGn_r.copy()
        cmap_.set_bad("#D0D0D0")
        im = ax.imshow(masked, cmap=cmap_, vmin=0, vmax=vmax, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04, label="Acc range (%) ↓ stable")

        for di in range(n_ds):
            for ci in range(n_col):
                v = data[di, ci]
                if not np.isnan(v):
                    clr = "black" if v < vmax * 0.65 else "white"
                    ax.text(ci, di, f"{v:.2f}", ha="center", va="center", fontsize=9, color=clr)

        ax.set_xticks(range(n_col))
        ax.set_xticklabels(xlabels, rotation=30, ha="right", fontsize=9)
        ax.set_yticks(range(n_ds))
        ax.set_yticklabels(datasets, fontsize=9)
        ax.set_title(label, fontsize=11, fontweight="bold", pad=8)

    fig.suptitle(
        "Threshold Sensitivity — Accuracy Range over Δτ ∈ {−0.05, −0.02, 0, +0.02, +0.05}\n"
        "Lower range = more stable (greener)  |  Values: mean over seeds",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fname = f"{save_dir}/multiseed_threshold_stability_heatmap.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot saved] {fname}")


# =============================================================================
# Section 15e — Alpha-exponent sweep comparison figure
# =============================================================================


def plot_alpha_sweep_figure(all_results: list, save_dir: str = ".") -> None:
    """
    Compare confidence-weight exponents α ∈ {1.0, 1.2, 1.4, 1.6, 1.8, 2.0}.

    For each (dataset, motif) pair, the model is trained ONCE; only the
    post-hoc aggregation exponent changes.  Produces a 3-panel figure:
      Panel A — AUC-ROC vs α  (thin coloured lines per pair + bold mean)
      Panel B — Accuracy vs α
      Panel C — F1-score vs α
    A horizontal dashed line marks Original SEAM (single ordering baseline).
    Saved as exp_alpha_sweep.png.
    """
    if not _HAS_MPL:
        return
    valid = [
        r
        for r in all_results
        if r.get("alpha_metrics") and not math.isnan(r["alpha_metrics"][ALPHA_SWEEP[0]]["auc"])
    ]
    if not valid:
        return

    alphas = ALPHA_SWEEP
    metrics = ["auc", "acc", "f1"]
    titles = [
        "AUC-ROC vs Weight Exponent α",
        "Accuracy vs Weight Exponent α",
        "F1-Score vs Weight Exponent α",
    ]
    ylabels = ["AUC-ROC", "Accuracy", "F1-Score"]

    # Colour palette — one per (dataset, motif) pair
    cmap = plt.cm.tab20
    pair_colors = {
        (r["name"], r["motif"]): cmap(i / max(len(valid), 1)) for i, r in enumerate(valid)
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="white")
    fig.patch.set_facecolor("white")

    for ax, metric, title, ylabel in zip(axes, metrics, titles, ylabels):
        # Per-pair thin lines
        mat = np.full((len(valid), len(alphas)), np.nan)
        orig_vals = []

        for i, r in enumerate(valid):
            row = [r["alpha_metrics"][a][metric] for a in alphas]
            mat[i] = row
            label = f"{r['name'].replace('soc-themarker','themarker').replace('web-BerkStan-dir','BerkStan').replace('SFHH-conf-sensor','SFHH')}/{r['motif']}"
            ax.plot(
                alphas,
                row,
                "o-",
                lw=1.2,
                ms=4,
                alpha=0.55,
                color=pair_colors[(r["name"], r["motif"])],
                label=label,
            )

            # Original SEAM baseline (single ordering, not α-dependent)
            orig_key = "auc" if metric == "auc" else metric
            if metric == "auc":
                from sklearn.metrics import roc_auc_score as _rauc

                lbl = r["can_labels"]
                if len(set(lbl.tolist())) > 1:
                    orig_vals.append(float(_rauc(lbl, r["can_first_p"])))
            elif metric == "acc":
                orig_vals.append(r.get("can_acc_seam", math.nan))
            else:  # f1
                from sklearn.metrics import precision_recall_fscore_support as _prf

                lbl = r["can_labels"]
                pred = (r["can_first_p"] >= 0.5).astype(int)
                _, _, f1, _ = _prf(lbl, pred, average="binary", zero_division=0)
                orig_vals.append(float(f1))

        # Bold mean line
        mean_row = np.nanmean(mat, axis=0)
        ax.plot(
            alphas,
            mean_row,
            "o-",
            lw=3.0,
            ms=8,
            color="black",
            label="Mean across all pairs",
            zorder=5,
        )

        # Mark best α on mean line
        best_idx = int(np.nanargmax(mean_row))
        ax.scatter(
            [alphas[best_idx]],
            [mean_row[best_idx]],
            s=120,
            color="gold",
            edgecolors="black",
            zorder=6,
            label=f"Best α = {alphas[best_idx]:.1f} ({mean_row[best_idx]*100:.2f}%)",
        )

        # Original SEAM horizontal baseline
        orig_mean = float(np.nanmean(orig_vals)) if orig_vals else math.nan
        if not math.isnan(orig_mean):
            ax.axhline(
                orig_mean,
                color="#2166ac",
                lw=1.8,
                ls="--",
                label=f"Original SEAM baseline ({orig_mean*100:.2f}%)",
            )

        # Modified SEAM (α=∞ approximation is simple mean, shown separately)
        mod_vals = []
        for r in valid:
            lbl = r["can_labels"]
            sc = r["can_mean_p"]
            if metric == "auc" and len(set(lbl.tolist())) > 1:
                from sklearn.metrics import roc_auc_score as _rauc

                mod_vals.append(float(_rauc(lbl, sc)))
            elif metric == "acc":
                mod_vals.append(float(((sc >= 0.5).astype(int) == lbl).mean()))
            else:
                from sklearn.metrics import precision_recall_fscore_support as _prf

                _, _, f1, _ = _prf(lbl, (sc >= 0.5).astype(int), average="binary", zero_division=0)
                mod_vals.append(float(f1))
        mod_mean = float(np.nanmean(mod_vals)) if mod_vals else math.nan
        if not math.isnan(mod_mean):
            ax.axhline(
                mod_mean,
                color="#d6604d",
                lw=1.8,
                ls="-.",
                label=f"Modified SEAM (uniform avg, {mod_mean*100:.2f}%)",
            )

        ax.set_xlabel("Weight Exponent α", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(alphas)
        ax.grid(True, alpha=0.3, ls="--")
        ax.legend(fontsize=7.5, loc="lower right", ncol=1 if len(valid) <= 6 else 2)

        # Annotation box
        ax.text(
            0.02,
            0.04,
            f"n={len(valid)} pairs\nbest α={alphas[best_idx]:.1f}",
            transform=ax.transAxes,
            fontsize=9,
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="#fffde7", edgecolor="#cccccc", alpha=0.9
            ),
        )

    fig.suptitle(
        "Effect of Confidence-Weight Exponent α on Weighted SEAM\n"
        r"$w_i = |P_i - 0.5|^\alpha + \varepsilon$  "
        "— larger α suppresses uncertain orderings more aggressively\n"
        "Blue dashed = Original SEAM  |  Red dash-dot = Modified SEAM (uniform)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    fname = f"{save_dir}/exp_alpha_sweep.png"
    plt.savefig(fname, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [plot saved] {fname}")


# =============================================================================
# Section 16 — Main
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="SEAM motif prediction — Besta et al., KDD 2022")
    parser.add_argument(
        "--edges",
        nargs="+",
        default=DEFAULT_EDGES,
        help="One or more .edges paths (default: DEFAULT_EDGES list at top of file)",
    )
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument(
        "--epochs", type=int, default=30, help="Training epochs (paper: 100; default 30 for speed)"
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--emb-dim", type=int, default=16)
    parser.add_argument("--k-pool", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--max-tri",
        type=int,
        default=None,
        help="Cap instances per (dataset, motif) to limit sample count (e.g. 300)",
    )
    parser.add_argument(
        "--motifs",
        nargs="+",
        default=list(PAPER_MOTIF_ORDER),  # all 9 paper motif families
        choices=list(ALL_MOTIFS.keys()),
        help="Motif types to run (default: all 9 paper motif families). "
        "E.g. --motifs triangle star-3 star-5",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="Number of random seeds for multi-seed runs (default 3). "
        "Set to 1 to use single-seed mode (faster, no std reported).",
    )
    parser.add_argument(
        "--save-dir",
        default=".",
        help="Directory for PNG output (default: current directory)",
    )
    args = parser.parse_args()

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    selected_motifs = [ALL_MOTIFS[m] for m in args.motifs]
    all_results: list = []
    all_agg_stats: list = []  # multiseed aggregated stats
    eff_all: list = []  # epoch-efficiency curves across datasets

    seeds_list = list(range(args.seed, args.seed + args.seeds))

    for ep in args.edges:
        for motif in selected_motifs:
            # Always use multi-seed path (generates heatmap even with 1 seed)
            agg, r = run_dataset_multiseed(ep, args, motif=motif, seeds=seeds_list)
            if agg is None:
                continue
            all_agg_stats.append(agg)

            if r is None:
                continue  # multiseed: seed-0 failed but other seeds succeeded

            tag = f"{r['name']}_{r['motif']}"

            # ── Console output ───────────────────────────────────────────────
            print_score_tables(r["results"], top=10)
            print_pwes_comparison(r["augmented"], n_edges=r["m"], top=10)
            print_experiment_1(
                r["seam_rows"], r["pwes_rows"], r.get("wted_rows", []), dataset_name=tag
            )
            print_experiment_2(r["augmented"], n_edges=r["m"], dataset_name=tag)

            # ── Per-(dataset, motif) PNG plots ───────────────────────────────
            plot_experiment_1(r["seam_rows"], r["pwes_rows"], tag, args.save_dir)
            plot_experiment_2(
                r["can_labels"], r["can_first_p"], r["can_mean_p"], tag, args.save_dir
            )
            plot_roc_curves(r["can_labels"], r["can_first_p"], r["can_mean_p"], tag, args.save_dir)

            # ── Threshold sensitivity (fine-grained Δτ around optimal τ*) ──
            orig_sens, mod_sens, wtd_sens, tau_o, tau_m = run_threshold_sensitivity(
                r["augmented"], r["G"], ALL_MOTIFS[r["motif"]]
            )
            tau_w = 0.5
            if orig_sens:
                # find weighted τ* independently
                _, _, wrows = run_threshold_sweep(
                    r["augmented"], r["G"], n_motif_edges=len(ALL_MOTIFS[r["motif"]].edges)
                )
                from sklearn.metrics import precision_recall_fscore_support as _prf

                ck_l, can_lb, _, _, can_wp, _ = _build_canonical(r["augmented"])
                _best_f1, tau_w = 0.0, 0.5
                for _tau in [round(i / 10, 1) for i in range(1, 10)]:
                    _pr, _rc, _f1, _ = _prf(
                        can_lb, (can_wp >= _tau).astype(int), average="binary", zero_division=0
                    )
                    if _f1 > _best_f1:
                        _best_f1, tau_w = float(_f1), _tau
                plot_threshold_sensitivity_figure(
                    orig_sens,
                    mod_sens,
                    r["name"],
                    r["motif"],
                    tau_o,
                    tau_m,
                    args.save_dir,
                    wtd_sens=wtd_sens,
                    tau_wtd=tau_w,
                )

            all_results.append(r)

        # ── Epoch efficiency (train curves): up to 3 datasets × triangle ────
        if len(eff_all) < 3 and TRIANGLE in selected_motifs:
            eff = run_epoch_efficiency(ep, args, motif=TRIANGLE)
            if eff:
                plot_epoch_efficiency_figure(eff, args.save_dir)
                eff_all.append(eff)

    # ── Epoch efficiency aggregate (mean ± std across datasets) ──────────────
    if len(eff_all) >= 2:
        plot_epoch_efficiency_aggregate(eff_all, args.save_dir)

    # ── Multi-seed paper-style summary ────────────────────────────────────────
    if len(all_agg_stats) >= 2:
        for mk in ("acc", "f1", "auc"):
            plot_multiseed_paper_table(all_agg_stats, args.save_dir, metric=mk)
        plot_improvement_heatmap(all_agg_stats, args.save_dir)
        plot_threshold_stability_heatmap(all_agg_stats, args.save_dir)
        print(
            f"\n[Multi-seed] {len(all_agg_stats)} (dataset, motif) pairs  "
            f"× {args.seeds} seeds each. PNGs written to: {args.save_dir}/"
        )

    # ── Cross-dataset/motif summary (single-seed path) ───────────────────────
    if len(all_results) >= 2:
        plot_robustness_figure(all_results, args.save_dir)
        plot_accuracy_figure(all_results, args.save_dir)
        plot_paper_comparison_table(all_results, args.save_dir)
        plot_motif_accuracy_table(all_results, COMPARISON_MOTIFS, args.save_dir)
        plot_motif_robustness_table(all_results, COMPARISON_MOTIFS, args.save_dir)
        plot_alpha_sweep_figure(all_results, args.save_dir)
        print(f"\nAll done. {len(all_results)} (dataset, motif) runs processed.")
        print(f"PNGs written to: {args.save_dir}/")
    elif all_results:
        plot_paper_comparison_table(all_results, args.save_dir)
        plot_alpha_sweep_figure(all_results, args.save_dir)
        print(f"\nDone. Run with more --edges or --motifs to get a cross-dataset summary.")


if __name__ == "__main__":
    main()
