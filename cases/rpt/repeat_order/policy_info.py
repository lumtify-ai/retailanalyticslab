"""The data type of the constants a policy sees (`PolicyInfo`).

A neutral module: it imports nothing (apart from pandas). The decision modules take
the type from here; `repeat_order.engine.policy_view` fills the object. The decision
modules do not import the engine (`tests/test_leak.py`).
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class PolicyInfo:
    """The constants Lumoda's policies see (the public face of the `world`; the view
    contract). The decision modules get this instead of the engine.

    options      per option (in `world.options` order): id and product fields,
                 `markdown_start`; `season_plan` = the chain plan λ over
                 [launch, markdown) (the basis of the initial buy, ×0.93),
                 `exit_plan` = over [launch, exit); `initial_buy` (CONTINUITY 0);
                 supplier fields (`origin`, `country`, `initial_order_weeks`,
                 `repeat_order_weeks`, `moq_per_option`, `specialism`)
    plan_week    seasonal option × week h since launch: the plan λ over
                 [launch + 7h, launch + 7h + 7) ∩ [., exit), `store_plan`,
                 `online_plan`, `plan` (total)
    plan_tables  the published `mfp_plan`, `range_plan`, `store_plan`

    The plan λ is Lumoda's plan (it knows neither the surprise nor the true
    elasticity; after markdown it carries the planned markdown belief), not the true
    demand. Not read: `lam`, the hidden `gizli_*` fields, the elasticities, the
    deviations, the initial orders (actual delivery, defective units), `gercek()`.
    """

    options: pd.DataFrame
    plan_week: pd.DataFrame
    plan_tables: dict = field(repr=False)
