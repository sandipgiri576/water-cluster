import numpy as np
import pandas as pd
import networkx as nx

def read_lines(file_name):
    '''parse the output from the SchNet evalutation'''
    coordinates_list = []
    predicted_energies = []
    atoms_list = []
    current_coords = []
    
    with open(file_name) as file:
        lines = file.readlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.isdigit():  # Number of atoms
                if current_coords:
                    coordinates_list.append(current_coords)
                    current_coords = []
                atoms_list.append(int(line))
                i += 1
                
                # Energy line should follow
                if i < len(lines):
                    energy_line = lines[i].strip()
                    if ':' in energy_line:
                        energy = float(energy_line.split(':')[1])
                        predicted_energies.append(energy)
                    i += 1
            elif 'O' in line or 'H' in line:
                current_coords.append(line)
            i += 1
    
    if current_coords:
        coordinates_list.append(current_coords)
    
    print(f"Found {len(coordinates_list)} structures")
    print(f"First structure has {len(coordinates_list[0])} atoms")
    print("First few coordinates of first structure:")
    for i in range(min(6, len(coordinates_list[0]))):
        print(coordinates_list[0][i])
    
    return coordinates_list, [0] * len(predicted_energies), predicted_energies

def read_lines_base(file_name):
    '''parse the database xyz files'''
    with open(file_name) as f:
        n_atoms = int(f.readline())
        energy_line = f.readline().strip()
        if ':' in energy_line:
            energy = float(energy_line.split(':')[1])
        else:
            energy = float(energy_line)
        
        # Read coordinates
        coords = []
        for _ in range(n_atoms):
            coords.append(f.readline().strip())
            
    print(f"Reference structure has {len(coords)} atoms")
    print("First few coordinates of reference:")
    for i in range(min(6, len(coords))):
        print(coords[i])
    
    return [[str(n_atoms), energy_line] + coords], [energy]

def adjacency_list(coord_list):
    '''Creates adjacency list to form graph in graph_analytics.'''
    print("\nProcessing coordinate list with {} atoms".format(len(coord_list)))
    
    # Create arrays for coordinates and atom types
    coords = []
    atoms = []
    for line in coord_list:
        parts = line.split()
        atoms.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    coords = np.array(coords)
    
    print(f"Found {sum(1 for a in atoms if a == 'O')} oxygen atoms")
    print(f"Found {sum(1 for a in atoms if a == 'H')} hydrogen atoms")
    
    cov_bonds = []
    h_bonds = []
    labels = []
    
    # Create labels first
    for i in range(len(atoms)):
        labels.append([str(i+1), atoms[i]])
    
    # Add covalent bonds
    for i in range(len(atoms)):
        if atoms[i] == 'O' and i+2 < len(atoms):
            if atoms[i+1] == 'H' and atoms[i+2] == 'H':
                cov_bonds.append([str(i+1), str(i+2), 'covalent'])
                cov_bonds.append([str(i+1), str(i+3), 'covalent'])
                print(f"Added covalent bonds for oxygen at position {i+1}")
    
    print(f"Created {len(cov_bonds)} covalent bonds")
    
    # Check for hydrogen bonds
    for i in range(len(atoms)):
        if atoms[i] == 'O':
            o_pos = coords[i]
            
            # Look for H atoms
            for j in range(len(atoms)):
                if atoms[j] == 'H':
                    h_pos = coords[j]
                    dist = np.linalg.norm(o_pos - h_pos)
                    
                    if 1.0 < dist < 2.8:  # Standard H-bond distance criterion
                        # Find the O atom this H is bonded to
                        h_idx = j
                        o_idx = -1
                        if j > 0 and atoms[j-1] == 'O':
                            o_idx = j-1
                        elif j > 1 and atoms[j-2] == 'O':
                            o_idx = j-2
                        
                        if o_idx >= 0 and o_idx != i:  # Don't make H-bonds within same molecule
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
                                h_bonds.append([str(i+1), str(h_idx+1), 'hydrogen'])
                                print(f"Added H-bond between O{i+1} and H{h_idx+1} (dist={dist:.2f}, angle={angle_deg:.1f})")
    
    print(f"Created {len(h_bonds)} hydrogen bonds")
    return labels, cov_bonds, h_bonds, coords.tolist()

def load_graph(struct):
    '''loads the graph for a single structure and returns the graph'''
    l, c, h, coords = adjacency_list(struct)
    
    # Create graph
    graph = nx.Graph()
    
    # Add nodes
    for i, (node_id, label) in enumerate(l):
        graph.add_node(node_id, label=label, coords=coords[i])
    
    # Add edges
    edges = c + h
    for edge in edges:
        node1, node2, edge_type = edge
        coord1 = coords[int(node1)-1]
        coord2 = coords[int(node2)-1]
        distance = np.linalg.norm(np.array(coord2) - np.array(coord1))
        graph.add_edge(node1, node2, label=edge_type, length=distance)
    
    print(f"\nCreated graph with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")
    print(f"Node labels: {[d['label'] for n, d in graph.nodes(data=True)][:6]}...")
    print(f"Edge types: {[d['label'] for u, v, d in graph.edges(data=True)][:6]}...")
    
    return graph, dict(l), edges
