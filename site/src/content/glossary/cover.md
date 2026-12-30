---
term: Cover
short: Current stock divided by the rate of sale; it says how many weeks of sales the stock will last.
aliases:
  - weeks of cover
  - weeks of supply
  - stock cover
  - weeks of stock
  - coverage
page: true
searchTitle: What is weeks of supply? Weeks of cover, stock cover and the formula
---

Cover is the number of weeks the stock on hand will last at today's rate of
sale. It is the stock divided by the rate of sale. Eight weeks' cover means
the stock will meet eight weeks of sales. British retailers say weeks of
cover or stock cover; American retailers say weeks of supply. It is the same
number.

## How is cover calculated?

Cover (weeks) = stock on hand ÷ weekly sales

An example from [Lumoda](/dataset/), the example chain of this site. A
store in Malatya has 103 units of a jumper and sells 9.60 a week. Its cover
is 10.7 weeks. A store in Adana has 104 units of the same jumper and sells
18 a week. Its cover is 5.8 weeks. The stock is almost the same; how long it
will last is not.

Three things are decided before the sum.

**Which stock?** Only what is in the store, or what is in transit and in the
warehouse as well? For a decision about a store, count the store's stock.
For a decision about the product as a whole, add the stock in the warehouse
and on the road.

**Which rate?** The sales of how many past weeks? A short period is jumpy, a
long one is out of date. The last two to four weeks are the usual choice.

**Which days?** A day when the rail is empty cannot make a sale. The rate
should be measured only on days with stock on the shelf.

## Where is it used?

**In transfers.** The store that gives is chosen by cover, not by units of
stock. Two separate thresholds are used. In the trade the sentence goes:
stock is pulled from 14 weeks' cover to 6 weeks' cover. 14 is the threshold
for plenty at the sending store; 6 is the ceiling for scarcity at the
receiving store. The stores in between are not touched. The reasoning is in
[How the decision is made](/transfer/block-transfer/how-the-decision-is-made/),
in the Block Transfer series.

**In markdowns.** The question is this: at this rate, will the stock I have
sell out before the day it is collected from the stores? If cover is longer
than the weeks left to that day, the stock will not sell out, and the price
comes down one step.
[The coverage rule](/markdown/markdown-calendar/the-coverage-rule/), in the
[Markdown Calendar](/markdown/markdown-calendar/) series, builds this rule.
There the sum counts all of the product's stock, on the shelf, in transit,
in the warehouse and still to come from the supplier, and the rate is
measured over the last two weeks.

**In replenishment from the warehouse.** When the warehouse does not have
enough for everyone, the stores have to be ranked. One rule serves
first the store whose stock, even after the delivery, will last the shortest
time. At Lumoda this rule was raced against serving the biggest need first
and against sharing equally. In availability, the share of the days with demand
for a size on which that size was on the rail, the gap between the three
stayed under half a point. With the warehouse deliberately left short it still did not pass one
point. The measurement is in
[Ten units, ten stores](/replenishment/warehouse-to-store/packs-or-eaches/).

**In the buying plan.** How much stock should be left at the end of a period
is usually said in cover: "leave eight weeks of sales in stock at the end of
the month". That target is an input of the
[open to buy](/glossary/open-to-buy/) sum.

## What is it confused with?

**Sell-through rate.** Cover looks forward from today: how many weeks will
this stock last? [Sell-through rate](/glossary/sell-through-rate/) looks
from the past to today: how much of what I sent has sold? The store in
Malatya was sent 154 of that jumper and had sold 51: 33.1%.

**Inventory turnover.**
[Inventory turnover](/glossary/inventory-turnover/) sums up a past period,
usually for the whole company. The two are two sides of the same sum:
stock that turns four times a year is roughly 13 weeks' cover.

**Safety stock.** [Safety stock](/glossary/safety-stock/) is a number of
units held as a buffer. Cover is a length of time.

**Coverage, days of supply, forward cover.** Coverage is the same number
under another name. Days of supply is the same sum in days. Forward cover
divides the stock by the sales forecast for the coming weeks, not by the
sales of the past ones; ask which of the two a report means.

## When does it mislead?

**Cover grows on a broken size set.** When the sizes people ask for run out,
sales fall, and as sales fall cover grows. In Lumoda's example a store in
Istanbul had 21 units of the same jumper left on the rail, with S and M sold
out. Someone who looks only at cover may take that store for overstocked.
Yet when this jumper was on its rail the store was selling 33.60 a week;
at that rate 21 jumpers would not last even a week. Read cover
together with the [broken size set](/glossary/broken-size-set/).

**With no sales the division cannot be done.** A product that sits on the
shelf and never sells has infinite cover. Handle that case separately when
you write the sum.

**The rate of the past is not the rate of the future.** Towards the end of
the season demand melts away; in a promotion week it swells. Cover worked
out on the last two weeks assumes the coming weeks will go the same way.

**Total cover hides the store.** Stock that looks enough for the chain as a
whole can be too much in one store and too little in another. Malatya and
Adana show it.

**Raising the thresholds is not being cautious.** At Lumoda two sets of
thresholds were tried on the same stock. The plan that gives from 18 and
receives to 14 moved a little more stock than the plan that gives from 14
and receives to 6, and on paper earned 2.3% more. But it rescued fewer of
the customers who would have found the rail empty. A store with 14 weeks of
stock was not short of anything in the first place.
