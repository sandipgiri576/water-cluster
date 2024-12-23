import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import community
from networkx.algorithms.community.quality import modularity
from collections import defaultdict
from collections import Counter
import compute_analytics, graph_loader, projected_graph

def molecular_role_distribution(graph):
    """
    Function that computes a donor-acceptor profile for each water molecule.
    """
    atomic_roles = defaultdict(Counter)
    node_labels = nx.get_node_attributes(graph, 'label')
    # Iterate over all hydrogen bonds
    for edge in list(graph.edges(data=True)):
        if edge[2]['label'] == 'hydrogen':
            role = 'd' if node_labels[edge[0]] == 'H' else 'a'
            atomic_roles[edge[0]][role] += 1
            role = 'd' if node_labels[edge[1]] == 'H' else 'a'
            atomic_roles[edge[1]][role] += 1

    molecular_roles = dict()
    molecular_role_distribution = Counter()
    for node in list(graph.nodes(data=True)):
        node_id = node[0]
        node_label = node[1]['label']
        if node_label != 'O':
            continue
        neighbors = graph[node_id]
        for n in neighbors:
            if neighbors[n]['label'] == 'covalent':
                roles = atomic_roles[n]
                atomic_roles[node_id] += roles
        tmp_list = []
        for k in sorted(atomic_roles[node_id].keys()):
            tmp_list.append('%s%d' % (k, atomic_roles[node_id][k]))
        role_key = ''.join(tmp_list)
        molecular_roles[node_id] = role_key
        molecular_role_distribution[role_key] += 1
    return molecular_roles, molecular_role_distribution

def projected_oxygen_graph_metrics(projected_graph):
    """Calculate metrics for oxygen projected graph with error handling"""
    try:
        if projected_graph.number_of_edges() == 0:
            return -1, -1, 0, [], 0.0
            
        communities = list(community.greedy_modularity_communities(projected_graph))
        mod_score = modularity(projected_graph, communities)
        aspl = nx.average_shortest_path_length(projected_graph)
        wiener = nx.wiener_index(projected_graph)
        return aspl, wiener, len(communities), communities, mod_score
    except:
        return -1, -1, 0, [], 0.0

def graph_analytics(struct):
    '''loads the graph for a single structure and returns metrics'''
    graph, node_labels, edges = graph_loader.load_graph(struct)
    vals = [x for (y,x) in graph.degree]
    degree1 = [x for x in vals if x==1]
    _, mrd_dict = molecular_role_distribution(graph)
    
    # Handle disconnected graph case
    try:
        dia = nx.diameter(graph)
    except:
        dia = -1

    # Get donor/acceptor counts with default 0
    daa = mrd_dict.get('a2d1', 0)
    dda = mrd_dict.get('a1d2', 0)
    da = mrd_dict.get('a1d1', 0)
    aa = mrd_dict.get('a2', 0)
    dd = mrd_dict.get('d2', 0)
    ddaaa = mrd_dict.get('a3d2', 0)
    ddaa = mrd_dict.get('a2d2', 0)
    a = mrd_dict.get('a1', 0)
    d = mrd_dict.get('d1', 0)

    # Get projected graph metrics
    proj_graph = projected_graph.project_oxygen_role_based_graph(graph)
    avg_short_path_length, w_index_O, n_communities, _, mod_score = projected_oxygen_graph_metrics(proj_graph)

    return (len(node_labels), len(edges), dia, len(degree1), avg_short_path_length,
            daa, dda, da, aa, dd, ddaaa, ddaa, a, d, w_index_O, n_communities, mod_score)

def calculate_similarity(G_base, G_variable):
    """Calculate graph similarity with error handling"""
    try:
        if G_base.number_of_edges() == 0 or G_variable.number_of_edges() == 0:
            return -1
            
        laplacian1 = nx.spectrum.laplacian_spectrum(G_base)
        laplacian2 = nx.spectrum.laplacian_spectrum(G_variable)

        k1 = select_k(laplacian1)
        k2 = select_k(laplacian2)
        k = min(k1, k2)

        similarity = sum((laplacian1[:k] - laplacian2[:k])**2)
        return similarity
    except:
        return -1

def select_k(spectrum, minimum_energy=0.9):
    total = sum(spectrum)
    if total == 0.0:
        return len(spectrum)
    running_total = 0.0
    for i in range(len(spectrum)):
        running_total += spectrum[i]
        if running_total / total >= minimum_energy:
            return i + 1
    return len(spectrum)
