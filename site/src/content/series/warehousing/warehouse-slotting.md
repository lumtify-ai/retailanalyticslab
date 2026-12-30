---
title: Warehouse Slotting
area: warehousing
summary: >-
  In Lumoda's warehouse the products are laid out on the shelves by category;
  nobody looks at which of them is wanted more. Deniz wants to bring the
  products that are wanted a lot next to the dispatch area. The series asks
  which product should stand in which slot, whether the answer changes with the
  way the orders are picked, and whether moving a product is worth the hours it
  saves.
algorithms: [warehouse-layout]
demo: true
demoDescription: >-
  What is gained by moving the most wanted products next to dispatch? Choose how
  the orders are picked and where the products stand; see the picking time and
  the late orders.
---

Which product should stand where in a warehouse? Lumoda's answer today is a
short one: at the start of every season the products are laid out on the
shelves by category and product code. So the slot of a T-shirt that is wanted
a lot, its place on the shelf, may end up on the top level or far from the
dispatch area, the place where goods leave the warehouse. Every time the
T-shirt is wanted the picker, the person who takes the order from the shelves,
goes to that slot and back to the dispatch area. Deniz wants to bring the
products that are wanted a lot next to the dispatch area. Pars first asks how
the orders are picked. Is a slot that is good for a picker who sets out with a
single order also good for one who takes twenty orders on a cart at once?

The series first works out what a slot costs: how long does it take to walk
there, and how long to find the product at that height? Then it tries the
slottings one by one: putting a product that is wanted a lot near, putting it
both near and low, moving only the products worth moving, moving during the
season as well, putting products that are wanted together side by side. Every
slotting is measured separately with two picking methods. Moving a product
from one slot to another takes time too, and those hours are taken off the
saving. The condition is the same as in the
[Warehouse Picking](/warehousing/warehouse-picking/) series: a slotting that
makes more work late than the one Lumoda has today does not count as a win.
The last article asks whether a warehouse should first fix the way it picks or
its slotting.
