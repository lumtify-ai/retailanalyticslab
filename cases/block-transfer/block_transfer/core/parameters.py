from dataclasses import dataclass


@dataclass(frozen=True)
class Parameters:
    """Every numeric constant in one place (spec §4). The reasons are in the package README."""
    rate_window_weeks: int = 8
    horizon_weeks: int = 8
    cooling_weeks: int = 2
    min_route_units: int = 6
    unit_cost_try: float = 25.0
    route_fixed_cost_try: float = 500.0
    large_cover: float = 999.0
    peak_weeks: int = 52          # peak-stock horizon (weeks): capacity = peak stock of the last 52 weeks
    measure_weeks: int = 8        # measurement window after the decision date (weeks)
    mip_time_limit_s: int = 3600
    mip_node_limit: int | None = 10_000  # a safety net; binds before the time limit (task 5 measurement)
    # MIP stopping rule: relative gap. Status "optimal" = CBC stopped within this
    # tolerance, not a proven optimum: the plan is at most this far from the optimum.
    mip_gap_rel: float = 5e-3            # 0.5%; task 5 measurement (decision log, ruling)
    donor_cover_floor: float = 6.0     # scenario parameter: minimum cover at the sending store
    receiver_cover_cap: float = 0.0    # scenario parameter: maximum cover at the receiver; 0 = off
    min_rate: float = 1.0              # scenario parameter: minimum weekly rate of sale
