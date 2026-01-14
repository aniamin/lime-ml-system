"""
Job to create vehicle rebalancing tasks from demand forecasts.

This script reads demand forecasts and current vehicle states,
runs the rebalancing heuristic to determine how many vehicles
should be moved from surplus zones to shortage zones, and writes
the resulting tasks to a destination for dispatch.

In this sample implementation the actual logistics (vehicle
assignments, routing, constraints) are simplified.  Extend the
logic or integrate with OR‑Tools as needed for real deployments.
"""

from typing import Optional

import pandas as pd

from models.optimization.rebalancing_heuristics import generate_rebalancing_plan


def generate_rebalancing_tasks(forecasts_path: str, vehicle_state_path: str, dest_path: Optional[str] = None) -> pd.DataFrame:
    """
    Generate rebalancing tasks.

    Args:
        forecasts_path: path to forecasts data
        vehicle_state_path: path to current vehicle state data
        dest_path: optional path to write tasks

    Returns:
        DataFrame of rebalancing tasks
    """
    forecasts = pd.read_parquet(forecasts_path)
    vehicles = pd.read_parquet(vehicle_state_path)

    tasks = generate_rebalancing_plan(forecasts, vehicles)
    if dest_path:
        tasks.to_parquet(dest_path, index=False)
    return tasks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate rebalancing tasks from forecasts")
    parser.add_argument("--forecasts")
    parser.add_argument("--vehicles")
    parser.add_argument("--dest")
    args = parser.parse_args()

    tasks = generate_rebalancing_tasks(args.forecasts, args.vehicles, args.dest)
    print(f"Generated {len(tasks)} tasks")