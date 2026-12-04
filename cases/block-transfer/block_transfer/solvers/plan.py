from dataclasses import dataclass

import pandas as pd

MOVE_COLUMNS = ["donor", "receiver", "option_id", "units", "w"]


@dataclass
class Plan:
    moves: pd.DataFrame            # MOVE_COLUMNS
    # 'optimal'    MIP: CBC stopped within the `mip_gap_rel` tolerance; NOT a proven optimum
    # 'limit'      MIP: stopped at the node or time limit with a feasible solution (gap from `bound`)
    # 'heuristic'  greedy: the solver claims no optimality
    # 'error'      no solution
    status: str
    seconds: float
    counters: dict[str, int] | None = None   # filled by greedy only; report.py reads it
    objective: float | None = None  # Σw − route fixed cost × open routes; None when status is 'error'
    bound: float | None = None      # MIP: CBC's last upper bound (TRY); None for greedy or if unreadable


def empty_moves() -> pd.DataFrame:
    return pd.DataFrame(columns=MOVE_COLUMNS)
