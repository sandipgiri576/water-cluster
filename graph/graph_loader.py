#!/usr/bin/env python3
"""
Graph Loader Module
Handles loading and parsing XYZ files into molecular graphs
"""

import numpy as np
import networkx as nx

def load_structure_from_xyz(filename):
    """
    Load molecular structure from XYZ file
    Returns: (coordinates_list, energy)
    """
    with open(filename) as f:
        # Read number of atoms
        n_atoms = int(f.readline())
        
        # Read energy from comment line
        comment = f.readline().strip()
        energy = float(comment.split(':')[1]) if ':' in comment else float(comment)
        
        # Read coordinates
        coords = []
        for _ in range(n_atoms):
            line = f.readline().strip()
            if line:  # Skip empty lines
                coords.append(line)
    
    return coords, energy

def create_molecular_graph(coord_list):
    """Convert coordinate list to NetworkX graph with bonds"""
    # Parse coordinates
    atoms = []
    coords = []
    for line in coord_list:
        parts = line.split()
        atoms.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    coords = np.array(coords)
    
    # Create graph
    graph = nx.Graph()
    
    # Add nodes
    for i, (atom, pos) in enumerate(zip(atoms, coords)):
        graph.add_node(str(i+1), label=atom, coords=pos.tolist())
    
    # Add covalent bonds
    for i in range(len(atoms)):
        if atoms[i] == 'O' and i+2 < len(atoms):
            if atoms[i+1] == 'H' and atoms[i+2] == 'H':
                graph.add_edge(str(i+1), str(i+2), label='covalent')
                graph.add_edge(str(i+1), str(i+3), label='covalent')
    
    # Add hydrogen bonds
    for i in range(len(atoms)):
        if atoms[i] == 'O':
            o_pos = coords[i]
            for j in range(len(atoms)):
                if atoms[j] == 'H':
                    h_pos = coords[j]
                    dist = np.linalg.norm(o_pos - h_pos)
                    
                    if 1.0 < dist < 2.8:
                        # Find oxygen this H is bonded to
                        if j > 0 and atoms[j-1] == 'O':
                            o_idx = j-1
                        elif j > 1 and atoms[j-2] == 'O':
                            o_idx = j-2
                        else:
                            continue
                            
                        if o_idx != i:  # Different molecules
                            other_o_pos = coords[o_idx]
                            o_h_vec = h_pos - other_o_pos
                            h_o_vec = o_pos - h_pos
                            
                            # Calculate O-H...O angle
                            cos_angle = np.dot(o_h_vec, -h_o_vec) / (np.linalg.norm(o_h_vec) * np.linalg.norm(h_o_vec))
                            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
                            angle_deg = np.degrees(angle)
                            
                            # H-bond criterion
                            N = np.exp(-dist/0.343) * (7.1 - 0.05*angle_deg + 0.00021*angle_deg**2)
                            
                            if N >= 0.0085:
                                graph.add_edge(str(i+1), str(j+1), label='hydrogen')
    
    return graph

def create_oxygen_graph(graph):
    """Project full molecular graph to oxygen-only graph"""
    oxygen_graph = nx.Graph()
    
    # Add oxygen nodes
    for node, data in graph.nodes(data=True):
        if data['label'] == 'O':
            oxygen_graph.add_node(node, **data)
    
    # Add edges between oxygens connected by hydrogen bonds
    for u, v, data in graph.edges(data=True):
        if data['label'] == 'hydrogen':
            u_data = graph.nodes[u]
            v_data = graph.nodes[v]
            if u_data['label'] == 'O' and v_data['label'] == 'H':
                # Find oxygen this H is bonded to
                for n in graph.neighbors(v):
                    if n != u and graph.nodes[n]['label'] == 'O':
                        oxygen_graph.add_edge(u, n)
            elif u_data['label'] == 'H' and v_data['label'] == 'O':
                for n in graph.neighbors(u):
                    if n != v and graph.nodes[n]['label'] == 'O':
                        oxygen_graph.add_edge(v, n)
    
    return oxygen_graph
