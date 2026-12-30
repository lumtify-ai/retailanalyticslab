---
term: Customer churn
short: A customer leaving for good. In retail nobody announces it; it can only be estimated from the customer's silence.
aliases:
  - churn
  - customer attrition
  - churn rate
page: true
searchTitle: What is customer churn? Churn rate and how to measure it in retail
---

Customer churn is a customer leaving for good. On a phone line or a
subscription the customer cancels the contract, and the day they left is
known. A store has no such day. The customer simply does not come, and the
chain has to work out from the outside whether they have left.

## How is churn rate calculated?

Churn rate = customers who did not come in the following period ÷ customers
of the period

The [Customer Churn Prediction](/crm/customer-churn/who-counts-as-gone/)
series measures it this way for Lumoda. It fixes a decision day and takes
the customers who shopped at least once in the year before it. A customer
who does not shop once in the year after "did not come". Of the 971 thousand
customers of the year before, 43% did not come.

That is a large crowd, but one that spends less than average: those
customers had accounted for 30% of the money. And 48% of them had called in
exactly once that year.

The series says "did not come" on purpose. Saying "gone" would be claiming
to know what was in the customer's mind.

## Does a silence rule work?

The usual rule is a threshold: everyone silent for more than so many days
counts as gone. The series tests 180 days.

On the decision day 298 thousand customers have not come for six months. In
the year after, 30% of them come back on their own. Nobody called them: the
data set holds no message sent to a customer. The rule also labels only half
of the customers who will not come the next year. The other half had not
reached six months yet.

Moving the threshold does not put this right. At 60 days the rule catches
82% of those who will not come, but it labels 625 thousand customers, and
45% of those come later. Whatever is gained on one side is given away on the
other.

## The same silence, two meanings

The trouble is that everyone gets the same threshold. Of the customers
silent for six months who had come once in the year, 41% come the next year.
Of those who had come ten times or more, 4% do. The most loyal customer,
once silent, is the one most certainly gone. For a customer who comes once a
year, six months of silence is no news at all.

That is why the series goes on from the threshold to a probability, read
from three facts: how many times the customer came, how long it is between
the first and the last visit, and how long it is since the last one.

## What is it confused with?

**Not coming.** "Did not come" can be measured; "left" can only be estimated.
Lumoda is a synthetic chain, and the series opens its hidden record at the
end. Of the customers who did not come, 57% had already left by the decision
day and 27% left during the year. The remaining 16% never left.

**Retention rate.** Retention is the other side of the same count: the share
who do come again. Two people can measure it correctly and give two
different numbers. In the
[Lifetime Value](/crm/lifetime-value/the-second-year/) series, Lumoda's
retention rate is 66% by one ruler and 54% from calendar year to calendar
year.

**Subscription churn.** A subscriber who cancels has left on a known day. Most
of what is written about churn rate describes that case. A retailer has to
choose the period and the definition before it has a rate at all.

## When does it mislead?

**The card was not scanned.** 42% of Lumoda's store receipts carry no customer
number. Someone counted as not coming may have come and not scanned the
loyalty card.

**One-time buyers are in the base.** A rate that counts everyone who bought
once as a customer will always look high.

**A list is not a rescue.** A churn list says who is likely to be gone. It
does not say that a message would bring them back, and the series does not
claim it: its data has no message or voucher addressed to a customer.
