---
title: Warehouse Picking
area: warehousing
summary: >-
  In the Gebze warehouse a picker sets out for every online order, takes the
  goods from the shelf and comes back. Deniz wants to pick the same orders in
  fewer picker hours, with no more work late than today. The series tries, one
  at a time, the sequence within a tour, which orders share a cart and how long
  a batch should wait, and measures each method together with the orders that
  are late.
algorithms: [warehouse-picking]
demo: true
demoDescription: >-
  Should orders be picked one by one or in batches? Choose how the orders are
  picked; see the distance walked and the time per order.
---

This series asks how the pickers in the warehouse spend their day. In Deniz's
warehouse online orders are picked one by one. The picker takes a cart, walks
to the product's place on the shelf, its slot, takes the goods and returns to
the dispatch area; then goes back into the same aisles for the next order.
Deniz is thinking of asking for more pickers. Pars suggests first looking at
how the tours are built.

The series first splits the time of a tour into its parts: walking, finding
the slot, taking the goods, and sorting the orders on the same cart from one
another. It then adds the methods one by one: the sequence in which a tour
visits its slots, batching the orders, putting nearby slots on the same cart,
how long to hold a batch. Waiting has a price. Every order has a cutoff time,
the latest moment it has to be picked to leave that day, and an order that
waits can miss it. So every method is measured on the same days against a
single condition: it may not make more work late than Lumoda's arrangement
does today. In the last article the series asks when the hours saved turn
into money.
