import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import community
from networkx.algorithms.community.quality import modularity
from collections import defaultdict
from collections import Counter
import compute_analytics, graph_loader, projected_graph, rings, metrics
import sys
import argparse
import os
import os.path as op
import glob
import re

def find_reference_file(min_dir, cluster_size):
    """Find reference file with matching cluster size in the directory"""
    pattern = f"result_*_{cluster_size:03d}.xyz"
    matching_files = glob.glob(os.path.join(min_dir, pattern))
    if matching_files:
        return matching_files[0]
    return None

p = argparse.ArgumentParser()
p.add_argument("--data_path", type=str, required=True, help="Path to xyz file to analyze.")
p.add_argument("--output", type=str, required=True, help="Path + file name for output df (end in csv).")
p.add_argument("--min_dir", type=str, required=True, help="Path to xyz files of lowest energy structures.")
args = p.parse_args()

cluster_list, _, predicted_energy = graph_loader.read_lines(args.data_path)
print(str(len(cluster_list))+' clusters found')

a = [compute_analytics.graph_analytics(x) for x in cluster_list]
a = np.swapaxes(a, 0, 1)

similarity_list, projected_similarity_list = [], []
trimers, tetramers, pentamers, hexamers = [], [], [], []
degrees = []

for i, cluster in enumerate(cluster_list):
    cluster_size = int(int(len(cluster))/3)
    ref_file = find_reference_file(args.min_dir, cluster_size)
    
    if ref_file is None:
        print(f"Warning: No reference file found for cluster size {cluster_size}")
        projected_similarity_list.append(-1)
        similarity_list.append(-1)
        trimers.append(0)
        tetramers.append(0)
        pentamers.append(0)
        hexamers.append(0)
        degrees.append(0)
        continue
    
    try:
        base_cluster_list, _ = graph_loader.read_lines_base(ref_file)
        G_base, _, _ = graph_loader.load_graph(base_cluster_list[0][2:])
        proj_G_base = projected_graph.project_oxygen_role_based_graph(G_base)
        
        G_variable, _, _ = graph_loader.load_graph(cluster)
        similarity_list.append(compute_analytics.calculate_similarity(G_base, G_variable))
        
        proj_G_variable = projected_graph.project_oxygen_role_based_graph(G_variable)
        projected_similarity_list.append(compute_analytics.calculate_similarity(proj_G_base, proj_G_variable))
        
        tri, tet, pent, hexa = rings.enumerate_rings(proj_G_variable)
        trimers.append(tri)
        tetramers.append(tet)
        pentamers.append(pent)
        hexamers.append(hexa)
        
        degs = [v for k, v in proj_G_variable.degree()]
        degrees.append(np.mean(degs))
    except Exception as e:
        print(f"Warning: Error processing cluster {i} with size {cluster_size}: {str(e)}")
        projected_similarity_list.append(-1)
        similarity_list.append(-1)
        trimers.append(0)
        tetramers.append(0)
        pentamers.append(0)
        hexamers.append(0)
        degrees.append(0)

d = {'Nodes': a[0], 'Edges': a[1], 'Diameter': a[2],
     'Dangling Hydrogens': a[3], 'Average Shortest Path Length': a[4],
     'daa': a[5], 'dda': a[6], 'da': a[7], 'aa': a[8], 'dd': a[9], 
     'ddaaa': a[10], 'ddaa': a[11], 'a': a[12], 'd': a[13],
     'Wiener Index': a[14], 'N Communities': a[15], 'Modularity': a[16], 
     'Predicted Energy': predicted_energy,
     'Similarity': similarity_list, 'Projected Similarity': projected_similarity_list,
     'Trimers': trimers, 'Tetramers': tetramers, 'Pentamers': pentamers,
     'Hexamers': hexamers, 'Degree': degrees}

df = pd.DataFrame(d)

# Calculate derived metrics
df['Cluster Size'] = df['Nodes']/3
df['H-bonds'] = df['Edges']-(df['Cluster Size']*2)
df['H-bond Percent'] = df['H-bonds']/df['Edges']
df['Unsaturation'] = df['H-bonds']/df['Dangling Hydrogens']
df['daa Percent'] = df['daa']/df['Nodes']
df['dda Percent'] = df['dda']/df['Nodes']
df['H-bond Saturation'] = (df['H-bonds']/df['Cluster Size'].apply(lambda x: x*4)).apply(lambda x: x*2)

df.to_csv(args.output, index=False)
