"""
Interface to external routing/dispatch systems.

This module defines stub functions that would interact with
operations or routing systems to assign rebalancing tasks to
vehicles or workers.  In this sample we simply print the tasks.
"""

from typing import List, Dict


def dispatch_tasks(tasks: List[Dict[str, str]]) -> None:
    """
    Dispatch rebalancing tasks to the operations system.

    Args:
        tasks: list of task dicts with keys [vehicle_id, src_zone, dst_zone, deadline]
    """
    # In a real system this would call an API or write to a queue.
    for task in tasks:
        print(f"Dispatching vehicle {task['vehicle_id']} from {task['src_zone']} to {task['dst_zone']} by {task['deadline']}")