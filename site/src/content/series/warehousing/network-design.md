---
title: Network Design
area: warehousing
summary: >-
  The goods for all of Lumoda's stores leave from a single DC in Gebze. The
  series asks whether a second facility beside it would be worth opening: what
  does such a network cost, how many days sooner do the goods arrive, and how
  much does goods arriving sooner add to sales?
algorithms: [network-design]
demo: true
demoDescription: >-
  Is a second facility beside Gebze worth opening? Choose the network, the
  transport rule and which facility serves a store; see the annual bill and the
  mean delivery days.
---

Should Lumoda open a second facility beside its DC in Gebze? Levent looks at
the bills for the lorries that go to distant cities and wants a DC in Ankara.
Deniz does not want to split the stock between two DCs: the product you are
looking for, Deniz says, is always in the other one. Pars asks both of them the
same question: have we done the best that can be done with today's DC?

The series opens with this argument, then takes the cost of a network apart
line by line: the transport to the store, the [linehaul](/glossary/linehaul/)
from Gebze to the new facility, the goods being handled once more there, the
facility's own cost and the price of opening it. The second facility can be a
DC that holds stock; it can also be a [cross-dock](/glossary/cross-dock/),
which holds none and sends out in the morning the goods that came in at night.

Before a facility is opened, today's network comes under review: which goods
should go on Lumoda's own lorry, and which with a
[part-load](/glossary/#part-load) carrier, a haulier that carries the goods on
the same vehicle as other companies' loads? Then Izmir, Ankara and Adana are
tried one by one; the stores are assigned first to the facility that gets the
goods there soonest, then to the one that does it most cheaply. The last
article turns speed into money: what does it cost for the goods to arrive a day
sooner, and how much does that bring in sales?

The largest gain came without a facility. Looking at the price of the lorry and
of part load before every trip and choosing the cheaper one takes TRY 16.7
million off the annual bill. It has two conditions: the part-load carrier has
to bring the goods on the day it promised, and its tariff has to stay as it is
today. The cost of the lorries that fall idle also has to be really cut. The
rival of a second facility is not today's network but the network with its rule
corrected in this way. Eight set-ups with a second facility were tried, and all
eight have a larger bill than that network.

Under the data set's day rule, a facility opened in Izmir does not get the
goods there any sooner, and its case closes there. Ankara and Adana get them
there a little sooner. We looked for the sales this brings with three separate
measurements. In the measurement we planned before seeing the result, these
networks are a tie with the corrected network: we could not tell them apart. In
the two measurements we added later they are dearer. In none of the three does
a facility come out cheaper. So what the series suggests is a sequence: first
the rule, then a facility if one is still needed.

The [Route Optimisation](/warehousing/route-optimisation/) series draws the
lorries' road from a single DC; this one asks where that road should start.
