"""
Heuristic methods for vehicle rebalancing.

These functions take demand forecasts and current vehicle states
and produce a list of relocation tasks.  The implementation here
is a simplified example that calculates supply/demand imbalance per
zone and suggests moving vehicles accordingly.
"""

import pandas as pd


def generate_rebalancing_plan(forecasts: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a rebalancing plan from forecasts and vehicle states.

    Args:
        forecasts: DataFrame with columns [city_id, zone_id, time_bucket, y_pred]
        vehicles: DataFrame with columns [vehicle_id, zone_id, battery_level, status]

    Returns:
        DataFrame with rebalancing tasks: [vehicle_id, src_zone, dst_zone, deadline]
    """
    # For demonstration we compute a simple supply minus demand metric at
    # the current time and propose moving vehicles from zones with
    # surplus to zones with shortage.  In practice you will need to
    # consider constraints and routing.
    current_time = forecasts["time_bucket"].min()
    # Compute aggregate predicted demand per zone at current_time
    demand_now = forecasts[forecasts["time_bucket"] == current_time]
    demand_now = demand_now.groupby("zone_id")["y_pred"].sum().reset_index(name="predicted_demand")
    # Count available vehicles per zone
    supply_now = vehicles.groupby("zone_id").size().reset_index(name="available_vehicles")
    df = pd.merge(demand_now, supply_now, on="zone_id", how="outer").fillna(0)
    df["supply_minus_demand"] = df["available_vehicles"] - df["predicted_demand"]
    shortage_zones = df[df["supply_minus_demand"] < 0].sort_values("supply_minus_demand")
    surplus_zones = df[df["supply_minus_demand"] > 0].sort_values("supply_minus_demand", ascending=False)

    tasks = []
    for _, shortage_row in shortage_zones.iterrows():
        shortage = int(abs(shortage_row["supply_minus_demand"]))
        shortage_zone = shortage_row["zone_id"]
        for _, surplus_row in surplus_zones.iterrows():
            surplus = int(surplus_row["supply_minus_demand"])
            if surplus <= 0 or shortage <= 0:
                continue
            # number of vehicles to move from this surplus zone
            n_move = min(surplus, shortage)
            # pick first n_move vehicles from that zone
            vehicles_in_zone = vehicles[vehicles["zone_id"] == surplus_row["zone_id"]].head(n_move)
            for _, veh in vehicles_in_zone.iterrows():
                tasks.append({
                    "vehicle_id": veh["vehicle_id"],
                    "src_zone": surplus_row["zone_id"],
                    "dst_zone": shortage_zone,
                    "deadline": current_time,
                })
            shortage -= n_move
            surplus_row["supply_minus_demand"] -= n_move
            if shortage <= 0:
                break

    return pd.DataFrame(tasks)