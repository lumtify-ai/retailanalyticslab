"""English Lumoda dataset.

Builds Lumoda v4 with the pinned Turkish generator (`perakende_veri`) and relabels
tables, columns and category values through `glossary/`. Relabelling never changes a
number; the tests compare every numeric column before and after.
"""
