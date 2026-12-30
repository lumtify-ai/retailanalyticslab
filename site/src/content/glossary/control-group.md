---
term: Control group
short: Customers chosen at random and left out of a campaign on purpose. The answer to "what would have happened without the campaign?" lies with them.
aliases:
  - holdout group
  - holdout
  - comparison group
page: true
searchTitle: What is a control group? Control and treatment groups, with a retail example
---

A control group is the group in an experiment that is deliberately not given
the thing being tested. The group that is given it is called the treatment
group, or the experimental group. The difference between the results of the
two groups is the effect of the thing being tested. In retail it is used
most for measuring campaigns: the customers drawn by lot and left out of the
campaign on purpose are the control group.

## The difference between a control group and a treatment group

The only thing that separates the two groups should be the treatment itself.
Drawing lots sees to that. Chance, not you, decides who falls into which
group.

An example. Say a thousand people are set aside by lot from a list of ten
thousand. The other nine thousand are sent a voucher; the thousand are sent
nothing. After a while, say 43% of those who got the voucher and 40% of
those who did not have come in to shop. The effect of the campaign is not
43%; it is three points. Whether those three points can be told from chance
depends on the size of the group, and we come to that below.

## Why is it needed?

Counting those who came back does not measure the campaign. You also need to
know how many would have come had there been no campaign.

[Lumoda](/dataset/), the example chain of this site, shows it. A list of
fifty thousand customers to be won back was built, and then nothing was
done. The next year 19,794 of them came on their own and spent TRY 192
million. Had a voucher been sent to the same list and the same share come
back, the report would have said "we won back two fifths of the list". And
the voucher's share would have been zero.

You cannot find that share any other way. You cannot compare with last year,
because last year's list was a different one. Nor can you compare those who
got a voucher with those who did not, because you gave the voucher to the
ones you chose. The detail is in
[How a churn list's success is measured](/crm/customer-churn/how-success-is-measured/),
in the [Customer Churn Prediction](/crm/customer-churn/) series.

## How big should a control group be?

Even if the campaign did nothing at all, the two groups would not come out
exactly the same. The same article tried it: lots were drawn a thousand
times from the same list, and the two groups were compared with nothing sent
to anyone. The table shows the range the difference stayed in for nineteen
draws out of twenty.

| Control group | The difference chance moves on its own |
|---|---|
| 1,000 people | up to about three points |
| 5,000 people | between −1.3 and +1.5 points |
| 10,000 people | up to one point |

So a campaign that does nothing, measured with a small control group, can
look as if it gained two or three points. Just as easily it can look as if
it lost two or three.

The size you need depends on the effect you are looking for. In that
article's sum, a TRY 200 voucher pays for itself if it raises the share
of the list that comes back by 1.4 points. A group of a thousand will not
show that. With five thousand it is on the edge; with ten thousand it can
just be made out. The voucher is that sum's assumption; Lumoda's data has no
personal voucher.

It gets no easier when the thing measured is money, because customers spend
so differently from one another. In the [Lifetime Value](/crm/lifetime-value/) series it takes about ten
thousand people in each group, twenty thousand in all, to tell from chance
the effect a TRY 200 gift needs to pay for itself
([How a value estimate's success is measured](/crm/lifetime-value/how-success-is-measured/)).

## Beyond customers

A control group is not made only of customers. When a new stock or pricing
rule is tested, the decision is deliberately not applied in some of the
stores or to some of the products.

Sometimes the group forms of its own accord. At Lumoda promotions run in a
group of stores. The stores without the promotion become a comparison group,
and [price elasticity](/glossary/price-elasticity/) is measured that way.

## What is it confused with?

**Before and after.** Comparing the same group before and after the campaign
is not a control group. The season, the weather and the calendar change in
between as well.

**Those who did not take part.** A customer who did not use the voucher is
not the control group. That customer made their own choice; they were not
set aside by lot.

**A/B test.** It is the same idea with two options. The control group is
usually the option where nothing is changed.

**Holdout group.** In marketing it is another name for the same thing. A
universal holdout is a group kept out of every campaign for a period, to
measure what all of them together add.

## When does it mislead?

**When the group is not drawn by lot.** If you set aside the worst customers because
"there's no hope anyway", the campaign looks better than it is. If you set
aside all the customers of one store, you measure the fate of that store,
not the campaign.

**When the group is small.** The table above. In a small group the result
that comes out well goes into the presentation, and the one that comes out
badly is called "measurement error".

**When the groups affect each other.** If price is the same across the chain
and products sell in each other's place, the decision made in the treatment
group moves the control group's sales as well. The warning is from
[Without a referee](/business-intelligence/algorithm-success/without-a-referee/).

**When nobody will pay its price.** A control group means deliberately not
doing something that might work, for some customers or stores. You have to
accept losing sales. When that is not accepted the group is made smaller,
and the measurement says nothing.

**When the measure is chosen afterwards.** Write down what you will look at,
and for how long, before you start. A measure chosen after the result is in
is the measure that looks good.
