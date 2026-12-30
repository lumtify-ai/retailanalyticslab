---
title: Block Transfer
area: transfer
algorithms: [block-transfer]
summary: >-
  Should all of an option's stock in a store be taken out, or none of it? The
  most basic algorithm in the transfer family; the decision is binary and the
  input is sales performance.
demo: true
demoDescription: >-
  Which store's stock should be taken, and which store should get it? Set the
  cover limits of the sending and the receiving store and the solution method;
  see the units moved and the net gain.
---

Block Transfer is a binary decision problem whose decision unit is the
**option** (model × colour): either all the stock in the store is taken, or
none of it is touched. There is no decision on a partial quantity.

This series builds the problem from start to finish: from what is in the
store to the mathematical model, from there to the SQL and Python solution,
and on to the results.
