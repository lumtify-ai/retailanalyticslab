"""The case's constants (spec §2, §4; plan Global Constraints).

    GAME_SEASONS         the game's seasons; the scope is only these seasons' Collection options
    ARMS                 the arms compared (Lumoda's current plan, the rule, the model, two oracles)
    PATHS                demand paths; path 0 is the published world (`initial_allocation.game.demand_seed`)
    RULE_DEPTH           the share of options the `rule` arm cuts (a fraction of the season's Collection
                         options)
    DEPTH_SWEEP          the depth sensitivity sweep
    TRANSFER_MIN_EVENTS  the fewest stock-out events a subcategory needs to take its own share in the
                         demand-transfer estimate; a subcategory below it takes the chain's pooled share
    DEMAND_RATIO_MIN     the `model`'s demand uncertainty: the fewest closed past options a subcategory
                         needs to take its own realised ÷ plan distribution; below it the chain's
    MARGIN_MIN           the `model`'s margin: the fewest past options a (subcategory, price segment) group
                         needs to take its own unit gross profit; below it the chain's price realisation

A decision module: it imports neither `perakende_veri` nor the measurement modules.
"""

GAME_SEASONS = ("AW24", "SS25")
ARMS = ("lumoda", "rule", "model", "oracle_demand", "oracle_share")
PATHS = (0, 1, 2, 3, 4)
RULE_DEPTH = 0.10
DEPTH_SWEEP = (0.05, 0.10, 0.20)
TRANSFER_MIN_EVENTS = 200
DEMAND_RATIO_MIN = 10
MARGIN_MIN = 3
