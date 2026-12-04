---
term: Rate of sale
short: A product's average speed of sale over a period, usually in units per day or per week. Measured properly, it is divided by the days the product was on the shelf.
aliases:
  - ROS
  - sales rate
# The page (written, 450+ words) is switched on when a published English article
# cites the term: the term-page rule in src/lib/glossaryPage.ts. Turkish: page: true.
page: false
searchTitle: What is ROS? How to calculate rate of sale in retail
---

ROS (rate of sale) is how fast, on average, a product sells over a given
period. It is usually stated in units per day or per week: "this product
sells so many a week in this store."

In finance the same abbreviation means return on sales. In retail planning,
ROS always means rate of sale.

## How is it calculated?

The simplest form is:

ROS = units sold in the period ÷ days in the period

This misses something. If the product was off the shelf for part of the
period, sales on those days are zero, but demand is not. Keeping the empty
days in the denominator makes the rate look lower than it is. So the right
denominator is not calendar days but days with stock:

ROS = units sold in the period ÷ days the product was on the shelf

In the Warehouse to Store series the weekly rate is measured by this rule:
the last seven days' sales are divided by the days with stock in the last
seven days and multiplied by seven. A day with stock, for a store and an
option, is a day on which at least one of the option's sizes was on the
shelf or made a sale.

The length of the window is a decision too. A short window responds quickly
but is noisy: a single good day inflates the rate. A long window is calm but
late: when the product slows down, the rate shows it weeks afterwards.

## Where is ROS used?

ROS is one of the most widely used inputs in planning:

- **Safety stock:** ROS × safety days. The same series tried three different
  floors, with 14, 21 and 28 safety days.
- **Cover:** stock on hand ÷ ROS. It says how many days or weeks of stock are
  left.
- **Transfer:** when choosing the store that will receive the stock, the
  stores that sell the product fastest come first.
- **Repeat order:** the product's chain-wide rate is the first sign of whether
  it is worth having made again.

## What is it confused with?

**Sell-through rate (STR).** STR is a ratio that says what percentage of the
stock received has sold. ROS is units per unit of time. A large store can
have a high ROS and a low STR: it sells a lot, but it was sent even more.

**Total sales.** Two products that sell the same number of units in a month
look the same in a report. But if one sat on the shelf all month to reach
that number, while the other sold out in the first week and was off the shelf
for the rest of the month, the second has a much higher rate. The difference
only shows when you look at days with stock.

**Demand.** ROS is the rate of observed sales. It does not include the units
customers wanted but could not buy while the shelf was empty. Dividing by
days with stock narrows that gap, but does not close it. If one of a
product's sizes has run out, the product still counts as on the shelf, and
that size's demand is still lost.
