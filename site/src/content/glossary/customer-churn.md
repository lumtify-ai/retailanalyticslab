---
term: Customer churn
short: A customer leaving for good. In retail nobody announces it; it can only be estimated from the customer's silence.
aliases:
  - churn
  - customer attrition
  - churn rate
page: true
searchTitle: What is churn rate? Customer churn and how to measure it in retail
---

Customer churn is a customer giving up buying from a company. It is also
called customer attrition. Churn rate is the share of customers who leave in
a given period.

## How is churn rate calculated?

Churn rate = customers who left during the period ÷ customers at the start
of the period

An example: a service that has 1,000 subscribers at the start of the year
loses 150 of them during the year. Its annual churn rate is 15%. The 85% who
stay are its retention rate.

Write the period next to the rate. A churn of 2% a month looks small, but it
means roughly one customer in five gone within a year.

## What does "left" mean in retail?

On a phone line or a subscription the customer cancels the contract, and the
day they left is known. A store has no such day. The customer gives no
notice and simply stops coming. So the "customers who left" of the formula
cannot be counted in retail; they have to be defined.

What can be measured is that the customer did not come. The
[Customer Churn Prediction](/crm/customer-churn/) series defines it this
way. A decision day is fixed. The customers who shopped at least once in the
year before it are taken. A customer who does not shop once in the year
after "did not come". The series uses those words on purpose: saying "gone"
would be claiming to know what was in the customer's mind.

For [Lumoda](/dataset/), the example chain of this site, the result is this:
971 thousand customers shopped in the year before the decision day, and 43%
of them did not come in the year after. Of those who did not come, 48% had
called in exactly once that year.

## The "silent for six months" rule

The usual rule is a number of days: everyone who has not come for 180 days
counts as gone. At Lumoda that rule labels 298 thousand customers. In the
year after, 30% of them come back on their own. Nobody called them: the data
set holds no message sent to a customer. The rule also catches only half of
the customers who will not come.

Moving the threshold does not put this right. At 60 days the rule catches
82% of those who will not come, but the label sticks to 625 thousand
customers, and 45% of those come later.

The trouble is that everyone gets the same threshold. The table shows the
share of customers who came again in the following year.

| Away for | Came once last year | Came ten times or more last year |
|---|---:|---:|
| Less than a month | 68% | 93% |
| Six months | 41% | 4% |

Two customers who have been away for six months are not saying the same
thing. For someone who comes once a year, six months is an ordinary gap. A
frequent customer who has been away for six months has very probably gone.
The right question is not "how many days since the last visit" but "is this
long for this customer". The full table is in
[Who counts as gone?](/crm/customer-churn/who-counts-as-gone/).

That is why the series goes on from the threshold to a probability, read
chiefly from three facts: how many times the customer came, how long it is between
the first and the last visit, and how long it is since the last one.

## What is it confused with?

**Not coming and leaving.** The record shows only that the customer did not
come. Lumoda is a synthetic chain, so who really left is written down
separately, and the series opens that record at the end. Of the customers
who did not come, 57% had already left by the decision day and 27% left
during the year. The remaining 16% never left. They did not shop that year,
or they did and did not scan the card.

**Retention rate.** Retention is what is left when the churn rate is taken
from 100%. Both depend on how the period and the customer are defined. In
[The second year](/crm/lifetime-value/the-second-year/), an article of the
Lifetime Value series, Lumoda's retention rate is 66% by one definition and
54% from calendar year to calendar year. Both are measured correctly.

**Losing customers and losing revenue.** At Lumoda the customers who did not
come were 43% of the customers, but they had accounted for 30% of the money
spent the year before by the customers the chain knows by their card. They
are a large crowd, but a crowd that spends less than average.

**Churn analysis.** Churn analysis is the work of estimating ahead of time
who will leave. Churn rate counts what has happened; the analysis estimates
what will. The methods are compared in
[The probability of leaving](/crm/customer-churn/the-probability-of-leaving/).

**Subscription churn.** A subscriber who cancels has left on a known day.
Most of what is written about churn rate describes that case. A retailer has
to choose the period and the definition before it has a rate at all.

## When does it mislead?

**Shopping without the card looks like churn.** 42% of Lumoda's store
receipts carry no customer number, because no card was scanned at the till.
Someone counted as not coming may have come and simply not been seen.

**One person can have two records.** They change phones or get a new card.
The old record goes silent and a new one starts. It looks as if one customer
was lost and one was gained.

**The season.** It is easy to call a customer who only buys a coat in winter
"gone" in summer. Every measure taken over less than a year holds this trap.

**One-time buyers are in the base.** A rate that counts everyone who bought
once as a customer will look high.

**An accurate list is not a valuable list.** Rank Lumoda's 298 thousand
silent customers by how long they have been away and take the top fifty
thousand: 80% of them really did not come the next year. But the money those
who did not come had spent the year before adds up to TRY 53.8 million. Had
fifty thousand been drawn at random, it would have been TRY 60.6 million.
The customers away the longest were mostly the ones who hardly came anyway.
The detail is in [Who to call?](/crm/customer-churn/who-to-call/).

**Not everyone who comes back was brought by the campaign.** Some of them
were going to come anyway. Without a
[control group](/glossary/#control-group) the campaign's share is not known.
The series does not claim a rescue either: its data has no message or
voucher addressed to a customer.
