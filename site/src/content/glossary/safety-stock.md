---
term: Safety stock
short: Extra stock held so the shelf is not left empty when sales speed up or stock arrives late. It is added to the forecast as a buffer, or set as a floor for the target.
aliases:
  - buffer stock
# The page (written, 450+ words) is switched on when a published English article
# cites the term: the term-page rule in src/lib/glossaryPage.ts. Turkish: page: true.
page: false
searchTitle: What is safety stock, and how is it calculated?
---

Safety stock is extra stock held for the days when sales run faster than
expected or stock arrives late. Its purpose is to keep the shelf from going
empty even when the forecast is wrong. It is also called buffer stock.

## How is it calculated?

Three approaches are used in practice, and each has its defenders.

**Fixed quantity.** A floor for each store and product: "keep at least this
many of this product on the shelf." This is the simplest approach and the
easiest to understand.

**By rate of sale.** Daily rate of sale (ROS) × safety days. Safety stock
rises for a product that sells fast, and does not rise for one that is not
selling.

**Statistical.** Derived from the volatility of demand:

safety stock = Z × σ × √time

Z comes from the service level you want; for 95% it is 1.65. σ is the
standard deviation of weekly sales. Time is how long it takes the next
delivery to arrive, written in the same unit as σ. In Excel,
`NORM.S.INV(0.95)` gives the Z value and `STDEV.S` gives σ. That is the
textbook answer.

## Buffer or floor?

The number you calculate can be used in two ways, and the difference is
large.

- **Buffer:** target = forecast + safety stock. Every product gets extra
  stock on top of the forecast.
- **Floor:** target = max(forecast, safety stock). If the forecast is big
  enough, safety stock never comes into play.

The Warehouse to Store series uses it as a floor. There, over the first 17
Mondays of the season, safety stock comes out larger than the forecast for
an average of 42.7% of the pairs on sale, and it is safety stock that sets
the target. So in more than two out of five decisions, it is the floor that
has the say, not the forecast. Safety stock is taken for a minor setting. In
fact it is one of the biggest levers in replenishment.

## What is it confused with?

**Target stock.** Safety stock is part of the target, not the target itself.
The target is built together with the sales expected over the coming period.

**Minimum display.** The quantity set so that the shelf looks full. It
resembles the fixed-quantity approach, but its purpose is different. Safety
stock is held so as not to miss sales; minimum display, to show the product.

**Warehouse stock.** Stock waiting in the warehouse is a buffer too, but it
serves the whole chain and does not yet belong to any store. Safety stock is
calculated separately for each store and product, and it sits on the shelf.

## Why is it hard in fashion retail?

The textbook formula assumes that demand comes from the same distribution
every week. For a seasonal product it does not. The product moves along its
life cycle curve, and there is usually no history from which to measure a new
product's σ.

The second trap is the empty shelf. While the product is off the shelf,
sales show as zero and the measured rate comes out lower than real demand.
That is why the rate should be measured by dividing not by calendar days but
by the days the product was on the shelf. Otherwise safety stock comes out
lowest for the product that needs it most.
