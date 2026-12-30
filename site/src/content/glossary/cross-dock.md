---
term: Cross-dock
short: A distribution point that holds no stock. The goods come from the main DC at night and go out to the region's stores in the morning; they never go onto a shelf.
aliases:
  - cross-docking
  - cross dock
  - cross docking
  - transhipment point
page: true
searchTitle: What is cross-docking? How a cross-dock differs from a DC
---

A cross-dock is a distribution point that holds no stock. Goods stop there
for a few hours between the main distribution centre (DC) and the store, and
never go onto a shelf. Cross-docking is the name for moving goods this way:
in at one dock door, across the floor, out at another.

## How does it work?

In retail it usually works like this. A large vehicle brings the goods of
many stores during the night. At the
cross-dock they are unloaded, split by store and loaded onto smaller
vehicles. In the morning those vehicles go out to the stores of the region.

Nothing is put away and nothing is picked from a shelf. The main DC has
already decided what goes to which store; the cross-dock only distributes.
The transport from the main DC to the cross-dock is called
[linehaul](/glossary/linehaul/).

The same name is used inside a DC, for goods that come in from a supplier
and are sorted straight onto the store vehicles without being put away.

## Cross-dock or DC?

What sets the two apart is stock. In a DC the product waits on a shelf, and
what a store asks for is met from there. In a cross-dock nothing is waiting.
So a smaller site and fewer people are enough.

The [Network Design](/warehousing/network-design/) series sets the two side
by side for [Lumoda](/dataset/), the example chain of this site, which
serves all its stores from one DC in Gebze. These are two of its candidates for a second
facility:

| Facility | Fixed cost, TRY million a year | Opening, TRY million | Handling, TRY per pallet |
|---|---:|---:|---:|
| Ankara, DC | 10.0 | 8.5 | 400 |
| Izmir, cross-dock | 4.2 | 2.8 | 150 |

The cross-dock is cheaper on all three. In return it is not independent. The
main DC decides what goes to the store, and if the vehicle from the main DC
does not come, there is nothing to send out. The lines of the bill are in
[What a network costs](/warehousing/network-design/what-a-network-costs/).

## What does it gain, and what does it cost?

The gain is the shorter road. The last vehicle to the store no longer
leaves from the distant main DC but from a site nearby. Against that stand
four lines: the linehaul, the handling of the goods at the site, the site's
fixed cost and the price of opening it.

In the same series a cross-dock is put in Izmir, and every store is assigned
to the facility that gets its goods there soonest. The yearly cost of the
last leg comes down from TRY 38.98 million to TRY 35.56 million. The artics
that carry the goods from Gebze to Izmir cost TRY 3.89 million a year. The
money gained on the shorter road does not cover them, and the handling and
the site's own cost come on top. The annual bill ends up TRY 5.4 million
larger. With every city assigned to the facility that takes its goods most
cheaply, it is still TRY 5.0 million larger. Either way the Izmir cross-dock
gains no days at all.

That result has its conditions. The comparison is with Lumoda's network
after its choice between lorry and [part load](/glossary/part-load/) has
been corrected, not with the network as it runs today. It assumes the
part-load carrier delivers on the day it promises and keeps today's tariff.
The sum is in
[Where should a second facility go?](/warehousing/network-design/where-should-a-second-facility-go/);
in all eight networks tried there, the bill grows.

The other return on a cross-dock is speed. In the same article a cross-dock
in Ankara, with the stores assigned to the fastest facility, gets the goods
that replace what a store has sold there 0.31 days sooner on average, and
costs TRY 9.0 million a year more than the corrected network. A DC in Ankara gains the same 0.31 days
and costs TRY 17.7 million more. The cross-dock in Ankara is not in the data
set; it is the article's own assumption.

## What is it confused with?

**Distribution centre.** A DC holds stock and can serve a store on its own. A
cross-dock passes on what another site has picked.

**Linehaul.** Linehaul is the journey to the cross-dock, not the building.

**Part load.** With part load a carrier takes your pallets through its own
hubs, together with other companies' goods. Those hubs work as cross-docks,
but they are the carrier's. You pay a tariff, not a rent.

**Transloading.** Transloading moves goods from one mode of transport to
another: from rail to road, say, or out of a sea container into a road
trailer. The goods may be stored in between. A cross-dock usually passes
goods between road vehicles, and stores nothing.

**Store-to-store transfer.** A transfer sends stock that is already in one
store to another store. A cross-dock is a stop on the way from the DC to the
store.

## When does it mislead?

**The shorter road is one line of the bill.** A shorter road is not a gain
in itself. A quote for a cross-dock that shows only the saving on the last
leg leaves out the other four lines; the question is whether the saving
pays for them.

**When the linehaul is costed on a full vehicle.** The artic also sets off
in a week when few goods go through, and the whole trip is paid for. At
Lumoda one artic trip from the main DC to Ankara is TRY 24,938.

**How many stores it serves changes the answer.** Assign few stores and few
pallets carry the fixed cost. Assign many and the linehaul grows. At Lumoda
the Ankara cross-dock costs TRY 9.0 million a year more than the corrected
network with the stores assigned to the fastest facility, and TRY 5.2 million more with each city
assigned to the cheapest.

**It has a ceiling.** The cross-docks in the series take 350 pallets a week.
With more than half of the stores assigned to a cross-dock in Ankara, which
the series added as its own assumption, more than that came in during 15 of
104 weeks. The series did not put a price on those weeks.

**The days gained depend on an assumption.** Lumoda's Izmir cross-dock gains
no days because of the data set's own day rule: Izmir counts as two days
from the main DC, and a cross-dock does not change that. The series says
that if your artic gets to Izmir in one night, a cross-dock there may gain
days. Take the delivery time from the hour your vehicle really arrives, not
from a line on the map.

**No stock, no buffer.** What is in a cross-dock is that day's goods. If
something goes wrong at the main DC or on the road, there is nothing to send
to the stores.
