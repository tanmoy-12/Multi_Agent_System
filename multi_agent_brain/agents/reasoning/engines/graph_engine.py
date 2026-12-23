"""Graph reasoning through NetworkX."""

from __future__ import annotations

from typing import Any

import networkx as nx


class GraphError(ValueError):
    pass


def _build_graph(
    nodes: list[Any] | None,
    edges: list[Any],
    directed: bool,
    weight_attr: str = "weight",
) -> nx.Graph:
    if not isinstance(edges, list):
        raise GraphError("edges must be a list")
    graph: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    if nodes:
        graph.add_nodes_from(nodes)
    for edge in edges:
        if isinstance(edge, dict):
            source = edge.get("source", edge.get("from"))
            target = edge.get("target", edge.get("to"))
            weight = edge.get(weight_attr, 1)
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            source, target = edge[0], edge[1]
            weight = edge[2] if len(edge) > 2 else 1
        else:
            raise GraphError(f"invalid edge: {edge!r}")
        if source is None or target is None:
            raise GraphError(f"edge missing endpoint: {edge!r}")
        graph.add_edge(source, target, **{weight_attr: weight})
    return graph


def analyze(
    edges: list[Any],
    operation: str = "summary",
    nodes: list[Any] | None = None,
    directed: bool = False,
    source: Any | None = None,
    target: Any | None = None,
    weight_attr: str = "weight",
    top_k: int = 5,
) -> dict[str, Any]:
    """Run a real graph algorithm and return structured results."""

    graph = _build_graph(nodes, edges, directed, weight_attr)
    base = {
        "operation": operation,
        "directed": directed,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "nodes": [str(n) for n in graph.nodes],
    }

    if operation == "summary":
        base["is_dag"] = nx.is_directed_acyclic_graph(graph) if directed else not nx.cycle_basis(graph)
        base["degree"] = {str(n): int(d) for n, d in graph.degree()}
        return base

    if operation == "shortest_path":
        if source is None or target is None:
            raise GraphError("shortest_path requires source and target")
        if source not in graph or target not in graph:
            raise GraphError(f"unknown node in {source!r} -> {target!r}")
        if directed:
            path = nx.dijkstra_path(graph, source, target, weight=weight_attr)
            length = nx.dijkstra_path_length(graph, source, target, weight=weight_attr)
        else:
            path = nx.dijkstra_path(graph, source, target, weight=weight_attr)
            length = nx.dijkstra_path_length(graph, source, target, weight=weight_attr)
        base.update({"path": [str(n) for n in path], "total_weight": length})
        return base

    if operation == "topological_sort":
        if not directed:
            raise GraphError("topological_sort requires directed=True")
        if not nx.is_directed_acyclic_graph(graph):
            cycle = nx.find_cycle(graph)
            base.update({"is_dag": False, "cycle": [list(map(str, edge)) for edge in cycle]})
            return base
        base.update({"is_dag": True, "order": list(nx.topological_sort(graph))})
        return base

    if operation == "connected_components":
        components = list(nx.connected_components(graph.to_undirected()))
        base.update(
            {
                "component_count": len(components),
                "components": [sorted(map(str, c)) for c in components],
            }
        )
        return base

    if operation == "pagerank":
        scores = nx.pagerank(graph) if directed else nx.pagerank(graph.to_directed())
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        base["pagerank"] = [{"node": str(n), "score": round(score, 8)} for n, score in ranked]
        return base

    if operation in {"bfs", "dfs"}:
        if source is None:
            raise GraphError(f"{operation} requires source")
        if source not in graph:
            raise GraphError(f"unknown source {source!r}")
        if operation == "bfs":
            order = list(nx.bfs_tree(graph, source))
        else:
            order = list(nx.dfs_tree(graph, source))
        base.update({"source": str(source), "order": [str(n) for n in order]})
        return base

    if operation == "cycle_detection":
        if directed:
            is_cyclic = not nx.is_directed_acyclic_graph(graph)
            cycle = None if not is_cyclic else [list(map(str, e)) for e in nx.find_cycle(graph)]
        else:
            basis = nx.cycle_basis(graph)
            is_cyclic = bool(basis)
            cycle = [list(map(str, c)) for c in basis]
        base.update({"cyclic": is_cyclic, "cycles": cycle})
        return base

    raise GraphError(f"unsupported operation: {operation!r}")
