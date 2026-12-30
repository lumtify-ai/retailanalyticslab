---
term: ABC analysis
short: Ranking items by one measure, largest first, and splitting them into three classes, A, B and C. It brings out the few items that carry most of the total.
aliases:
  - ABC classification
  - ABC inventory analysis
  - Pareto analysis
  - 80/20 rule
page: true
searchTitle: What is ABC analysis? How to do it, with an example and the Pareto rule
---

ABC analysis ranks the items on a list by one measure, largest first, and
splits them into three classes. A is the small number of items that carry
most of the total. C is the rest: many in number, small in the total. In
inventory management it is products that are classified this way; in
retail, stores and customers too. The ABC of behaviour analysis (antecedent,
behaviour, consequence) is something else. This page is about the one used
in business.

## How is an ABC analysis done?

1. Choose what you are classifying and by which measure: products by annual
   turnover, stores by turnover, customers by the profit they leave.
2. Rank the items by that measure, largest first.
3. Work out each item's share of the total, and the cumulative share.
4. Set the boundaries.

There are two ways to set them. By share: the items up to the first 80% of
cumulative turnover are A, the next 15% B and the last 5% C. By count: the
top 20% of the items are A, the next 30% B and the remaining half C. These
proportions are convention, not a rule.

An example. Say ten products have the annual turnover below, TRY 1 million
in all. The boundaries are set by share.

| Product | Turnover, TRY thousand | Cumulative share | Class |
|---|---:|---:|---|
| 1 | 400 | 40% | A |
| 2 | 250 | 65% | A |
| 3 | 120 | 77% | A |
| 4 | 80 | 85% | B |
| 5 | 50 | 90% | B |
| 6 | 40 | 94% | B |
| 7 | 25 | 96.5% | C |
| 8 | 15 | 98% | C |
| 9 | 12 | 99.2% | C |
| 10 | 8 | 100% | C |

Three products bring in 77% of the turnover. The last four bring in 6%.

## How it differs from Pareto

The Pareto principle is an observation: most of the result comes from a
small number of items. It is known as the 80/20 rule. ABC analysis is a way
of classifying items that rests on that observation. A Pareto analysis splits
the list in two, ABC in three.

80 and 20 are not fixed numbers; every data set gives its own. At
[Lumoda](/dataset/), the example chain of this site, the most valuable tenth
of new customers bring in 42% of the contribution those customers leave in
their first two years
([What is a customer worth?](/crm/lifetime-value/what-is-a-customer-worth/)).
And the tenth of the collection's options with the smallest plans were
planned, in the winter season, at 20,350 units of a plan of 937,950: about
2%.

## The example on this site: sales volume grade

Lumoda classifies its stores this way. It ranks them by net turnover over the
last twelve months and calls the top 20% A, the next 30% B and the rest C.
Of the 67 stores that are grouped, 13 are A, 20 are B and 34 are C. The
lower bound of grade A is TRY 116.4 million, B's TRY 53.4 million. On this
site it goes by the name of
[sales volume grade](/glossary/#sales-volume-grade).

The grade is easy to calculate and hardly changes from season to season.
But the [Store Grouping](/store-clustering/store-grouping/) series measured
one more thing: the grade says almost nothing about a store's customer. Its
agreement with the stores' true customer profile, which only a synthetic
chain knows, came out at 0.035. On that measure 1 is perfect agreement and 0
is what grouping the stores by lot would give.

In a warehouse the same idea is applied to slotting: the product wanted most
goes into the slot nearest the dispatch area. In Lumoda's warehouse this
rule saved 28.6% of the hours spent picking and moving when orders were
picked one by one. With up to twenty orders picked on the same tour the saving stayed
at 6.9%. Both numbers are after taking off the hours spent moving the
products to their new slots. The measurement is in
[Best sellers to the door](/warehousing/warehouse-slotting/best-sellers-to-the-door/).

## What is it confused with?

**XYZ analysis.** ABC looks at how big an item is. XYZ looks at how steady
its demand is: X steady, Z erratic. The two are also used together.

**Sales volume grade.** It is ABC analysis applied to stores, by turnover.

**Inventory turnover.** ABC measures share;
[inventory turnover](/glossary/inventory-turnover/) measures how fast the
stock turns. A best-selling A product can turn slowly if its stock is large.

**Activity-based costing.** In accounting, ABC is also short for
activity-based costing, a way of spreading overheads across products. It has
nothing to do with the three classes.

## When does it mislead?

**One measure sees one thing.** A product that is A by turnover can be B by
profit. Lumoda's sales volume grade carries the scale of a store, not its
customer. A large store and a small store may be selling the same things.

**Cutting C may gain nothing.** The bottom of the list looks small, and it
is easy to cut. At Lumoda, a rule that cut the 10% of options with the
smallest plans lowered the chain's contribution by TRY 14.53 million over
two seasons. The options it cut were planned small, but they were also
planned low for their demand: their demand in total was more than twice
their plan in total. That sum does not count the samples, the catalogue
pages and the warehouse work that fall away when there are fewer options.
The detail is in
[Cutting the tail](/collection/sku-rationalisation/cutting-the-tail/), in
the Narrowing the Collection series.

**A new item looks like a C.** An item with a short history has a small
total. At Lumoda a new store without half a year of sales stays out of the
ranking and gets C. The turnover of one of them, scaled up to a year, was
above the A boundary.

**The two sides of a boundary are alike.** There is usually no real
difference between the last A and the first B. A rule that treats the
classes very differently is unfair to those two.
