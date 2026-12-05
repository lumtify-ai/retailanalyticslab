"""The case's fixed constants (arms, test seasons, paths, exposure bins)."""

# The two test seasons measured (as in the Markdown calendar case)
TEST_SEASONS = ("AW24", "SS25")

# The arms compared (E0 the baseline; E2a/E2b the two exposure arms)
ARMS = ("E0", "E1", "E2a", "E2b", "E3")
# The money arms (spec §8 R5): the two correction candidates run **together**, because the accuracy
# measures do not rank them the same way (E2b on the symmetric measure, E2a in the late phase and the
# tail); only money says which one improves the decision. This is the single source: `metrics.ARMS`
# re-exports it, `game.money_grid` runs it. E0 is not a money arm (the naive path, not a recommendation).
MONEY_ARMS = ("E1", "E2a", "E2b", "E3")

CONSUMER = "opt"      # the markdown arm that consumes the curve
CONTROL = "rule"      # the baseline markdown arm

PATHS = (0, 1, 2, 3, 4)

EXPOSURE_BINS = 4     # the number of exposure bins; E2a uses the lowest bin
# The minimum matched in-stock cell-days for a bin link. The same value as Markdown calendar's
# `LIFE_THRESHOLD`, on purpose a separate constant: if Markdown calendar's changes, this case's
# measurement does not move with it.
EXPOSURE_THRESHOLD = 200
