#!/usr/bin/env python3
"""
Simple SCARR SNR Script
Run SNR analysis and print results to console
"""

import argparse
import zarr
from scarr.engines.snr import SNR as snr
from scarr.file_handling.trace_handler import TraceHandler as th
from scarr.container.container import Container, ContainerOptions


def main():
    parser = argparse.ArgumentParser(
        description="Run SCARR SNR analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--dataset", required=True, 
                        help="Path to .zarr dataset")
    parser.add_argument("--byte", type=int, default=0,
                        help="Byte position to analyze (0-15)")
    
    args = parser.parse_args()
    
    # Validate byte position
    if args.byte < 0 or args.byte > 15:
        print(f"ERROR: Byte position must be in [0,15]")
        return 1
    
    print(f"Dataset: {args.dataset}")
    print(f"Analyzing byte position: {args.byte}")
    print("Warning: This will use 100% CPU\n")
    
    # Create SCARR handler and engine
    handler = th(fileName=args.dataset)
    engine = snr()
    
    # Create container
    container = Container(
        options=ContainerOptions(engine=engine, handler=handler),
        model_positions=[args.byte]
    )
    
    # Run SNR analysis
    print("Running SCARR SNR analysis...")
    container.run()
    
    # Get results
    results = engine.get_result()
    
    # Results shape: (tile, byte_position, sample)
    snr_values = results[0, 0, :]
    
    # Print results
    print(f"\n[SCARR SNR Results - Byte {args.byte}]")
    print(f"  Shape: {snr_values.shape}")
    print(f"  Min:   {snr_values.min():.6f}")
    print(f"  Max:   {snr_values.max():.6f}")
    print(f"  Mean:  {snr_values.mean():.6f}")
    print(f"  Max SNR at sample: {snr_values.argmax()}")
    print(f"\nSNR values (first 20 samples):")
    print(snr_values[:20])
    
    return 0


if __name__ == "__main__":
    exit(main())
