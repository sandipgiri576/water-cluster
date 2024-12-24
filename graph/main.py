#!/usr/bin/env python3
"""
Molecular Graph Descriptor Generator
Process XYZ files to generate structural and topological descriptors
"""

import numpy as np
import pandas as pd
import glob 
import os
from descriptors import calculate_descriptors
from graph_loader import load_structure_from_xyz

def process_xyz_files(pattern):
    """Process all XYZ files matching the given pattern"""
    all_descriptors = []
    files = glob.glob(pattern)
    
    if not files:
        raise ValueError(f"No files found matching pattern: {pattern}")
        
    print(f"Found {len(files)} files to process")
    
    for xyz_file in files:
        print(f"\nProcessing {xyz_file}...")
        try:
            # Load structure and energy
            coords, energy = load_structure_from_xyz(xyz_file)
            
            # Calculate descriptors
            descriptors = calculate_descriptors(coords)
            descriptors['Predicted Energy'] = energy
            descriptors['File'] = os.path.basename(xyz_file)
            
            all_descriptors.append(descriptors)
            
        except Exception as e:
            print(f"Error processing {xyz_file}: {str(e)}")
            continue
    
    # Create DataFrame
    df = pd.DataFrame(all_descriptors)
    
    # Reorder columns to put filename first
    cols = df.columns.tolist()
    cols = ['File'] + [col for col in cols if col != 'File']
    df = df[cols]
    
    return df

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate molecular graph descriptors from XYZ files")
    parser.add_argument("pattern", help="Glob pattern for XYZ files (e.g. '*.xyz')")
    parser.add_argument("--output", "-o", default="descriptors.csv", 
                       help="Output CSV file (default: descriptors.csv)")
    
    args = parser.parse_args()
    
    try:
        df = process_xyz_files(args.pattern)
        df.to_csv(args.output, index=False)
        print(f"\nSuccessfully wrote descriptors for {len(df)} structures to {args.output}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
        
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
