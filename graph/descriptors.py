#!/usr/bin/env python3
"""
Molecular Graph Descriptors
Collection of functions for calculating molecular graph descriptors
"""

import numpy as np
import networkx as nx
from collections import Counter, defaultdict
from graph_loader import create_molecular_graph, create_oxygen_graph

def get_donor_acceptor_distribution(graph):
    """Calculate donor/acceptor counts for each water molecule"""
    atomic_roles = defaultdict(Counter)
    
    # First pass: assign roles based on hydrogen bonds
    for u, v, data in graph.edges(data=True):
        if data['label'] == 'hydrogen':
            u_data = graph.nodes[u]
            v_data = graph.nodes[v]
            
            # Assign donor/acceptor roles
            if u_data['label'] == 'O' and v_data['label'] == 'H':
                atomic_roles[v]['d'] += 1  # H is donor
                atomic_roles[u]['a'] += 1  # O is acceptor
            elif u_data['label'] == 'H' and v_data['label'] == 'O':
                atomic_roles[u]['d'] += 1  # H is donor
                atomic_roles[v]['a'] += 1  # O is acceptor

    # Second pass: aggregate roles for each water molecule
    molecular_roles = Counter()
    
    for node, data in graph.nodes(data=True):
        if data['label'] == 'O':
            # Get roles of hydrogens covalently bonded to this oxygen
            h_roles = Counter()
            for neighbor in graph.neighbors(node):
                if graph.get_edge_data(node, neighbor)['label'] == 'covalent':
                    h_roles.update(atomic_roles[neighbor])
            
            # Combine oxygen and hydrogen roles
            total_roles = atomic_roles[node] + h_roles
            
            # Create role key (e.g., 'a2d1')
            role_parts = []
            if total_roles['a'] > 0:
                role_parts.append(f'a{total_roles["a"]}')
            if total_roles['d'] > 0:
                role_parts.append(f'd{total_roles["d"]}')
            role_key = ''.join(role_parts) if role_parts else 'none'
            
            molecular_roles[role_key] += 1
            
    return molecular_roles

def calculate_ring_stats(graph):
    """Count different ring sizes in the oxygen graph"""
    cycles = nx.cycle_basis(graph)
    sizes = Counter(len(c) for c in cycles)
    return {
        'Trimers': sizes[3],
        'Tetramers': sizes[4],
        'Pentamers': sizes[5],
        'Hexamers': sizes[6]
    }

def calculate_descriptors(coord_list):
    """Calculate all descriptors for a molecular structure"""
    # Create graphs
    mol_graph = create_molecular_graph(coord_list)
    oxy_graph = create_oxygen_graph(mol_graph)
    
    # Basic graph properties
    n_atoms = mol_graph.number_of_nodes()
    n_edges = mol_graph.number_of_edges()
    
    # Get diameter of largest connected component
    if nx.is_connected(mol_graph):
        diameter = nx.diameter(mol_graph)
    else:
        # Find largest connected component
        largest_cc = max(nx.connected_components(mol_graph), key=len)
        subgraph = mol_graph.subgraph(largest_cc)
        diameter = nx.diameter(subgraph)
    
    # Dangling hydrogens (degree 1)
    dangling_h = sum(1 for n, d in mol_graph.nodes(data=True) 
                    if d['label'] == 'H' and mol_graph.degree(n) == 1)
    
    # Donor-acceptor distribution
    da_dist = get_donor_acceptor_distribution(mol_graph)
    
    # Oxygen graph properties
    try:
        aspl = nx.average_shortest_path_length(oxy_graph)
        wiener = nx.wiener_index(oxy_graph)
    except:
        aspl = -1
        wiener = -1
    
    try:
        communities = list(nx.community.greedy_modularity_communities(oxy_graph))
        n_communities = len(communities)
        mod_score = nx.community.modularity(oxy_graph, communities)
    except:
        n_communities = 0
        mod_score = 0
    
    # Ring statistics
    ring_stats = calculate_ring_stats(oxy_graph)
    
    # Average degree in oxygen graph
    if oxy_graph.number_of_nodes() > 0:
        avg_degree = np.mean([d for _, d in oxy_graph.degree()])
    else:
        avg_degree = 0
    
    # Basic descriptors
    descriptors = {
        'Nodes': n_atoms,
        'Edges': n_edges,
        'Diameter': diameter,
        'Dangling Hydrogens': dangling_h,
        'Average Shortest Path Length': aspl,
        'Wiener Index': wiener,
        'N Communities': n_communities,
        'Modularity': mod_score,
        'Degree': avg_degree
    }
    
    # Donor-acceptor counts
    descriptors.update({
        'daa': da_dist['a2d1'],
        'dda': da_dist['a1d2'],
        'da': da_dist['a1d1'],
        'aa': da_dist['a2'],
        'dd': da_dist['d2'],
        'ddaaa': da_dist['a3d2'],
        'ddaa': da_dist['a2d2'],
        'a': da_dist['a1'],
        'd': da_dist['d1']
    })
    
    # Ring statistics
    descriptors.update(ring_stats)
    
    # Derived properties
    cluster_size = n_atoms / 3
    h_bonds = n_edges - (cluster_size * 2)
    
    derived = {
        'Cluster Size': cluster_size,
        'H-bonds': h_bonds,
        'H-bond Percent': h_bonds / n_edges if n_edges > 0 else 0,
        'Unsaturation': h_bonds / dangling_h if dangling_h > 0 else 0,
        'daa Percent': da_dist['a2d1'] / n_atoms if n_atoms > 0 else 0,
        'dda Percent': da_dist['a1d2'] / n_atoms if n_atoms > 0 else 0,
        'H-bond Saturation': (h_bonds / (cluster_size * 4)) * 2 if cluster_size > 0 else 0
    }
    
    descriptors.update(derived)
    
    return descriptors
