---
term: Part load
short: Handing goods to a carrier that carries them on the same vehicle as other companies' loads. The charge is paid not per trip but per pallet, and by distance.
aliases:
  - part-load carrier
  - less than truckload
  - less-than-truckload (LTL)
  - LTL
  - groupage
page: true
searchTitle: What is less than truckload (LTL)? Part load and groupage explained
---

Less than truckload, LTL for short, is freight that does not fill a vehicle
on its own and travels on the same vehicle as other companies' loads. LTL is
the American name. In Britain and the rest of Europe the same service is
called part load or groupage, and this site says part load. The charge is
for the load carried, not for the whole vehicle. In Britain and Europe it is
mostly quoted per pallet and by distance; American LTL is mostly rated by
weight and freight class.

## How does part load work?

You hand the goods to a carrier. The carrier also collects the loads of
other companies going the same way and puts them all on one vehicle. The
vehicle, the driver and the route are the carrier's to manage. You pay only
for your own pallets.

## How it differs from a full load

When you carry goods on your own vehicle, or on one hired for you alone, you
pay for the vehicle's whole journey. [Lumoda](/dataset/), the example
chain of this site, pays TRY 700 for every trip of its 18-pallet lorry, TRY
17 for every kilometre there and back, and TRY 300 for every hour of the
driver.

A part-load bill has no kilometres, hours or trip charge. The number of
pallets and the distance decide it. Lumoda's tariff charges TRY 3,000 per
pallet for a store between 800 and 1,300 km away, and TRY 3,800 beyond that.
All of the lines are in
[What a trip costs](/warehousing/route-optimisation/what-a-trip-costs/).

## Part load or your own vehicle?

A rough sum goes like this. Take what a vehicle costs to go to a city and
back, and divide it by the part-load price of a pallet. The number you get
is the fewest pallets you have to put on that vehicle. If the vehicle does
not take that many, going there with it cannot be cheaper than part load.

Distance does not decide on its own. Two of Lumoda's cities show it. Both
are about the same distance from the warehouse.

| City | From the warehouse by road, km | Pallets a year | By lorry, TRY per pallet | By part load, TRY per pallet |
|---|---:|---:|---:|---:|
| Ankara | 413 | 1,529 | 2,012 | 2,200 |
| Denizli | 438 | 253 | 4,957 | 2,200 |

A trip to Ankara takes about eleven pallets, a trip to Denizli about three.
The road is almost the same length. In Denizli the cost of the road is
divided by three pallets, and the lorry comes out more than twice as dear as
part load. With part load you share that road with other companies' pallets.

For a very distant store the night comes into the sum as well. The planned
drive from Lumoda's warehouse to Erzurum is 19.9 hours. Because the driver
may drive nine hours a day, the lorry rests two nights on the road. The
planned bill for carrying a distant delivery on its own, on a separate trip,
is 3.82 times part load at the median delivery. The sum is in
[Vehicle and load](/warehousing/route-optimisation/vehicle-and-load/).

Today Lumoda gives the goods of every store more than 830 km away to part
load. Its transport bill is TRY 55.7 million a year, of which 19.9 million
is part load.
[Today's network first](/warehousing/network-design/todays-network-first/)
changes that rule: before every trip it looks at the price by lorry and the
price by part load, and chooses the cheaper. The annual bill falls to TRY
39.0 million. That gain depends on two conditions: the part-load carrier
must bring the goods on the day it promised, and its tariff must stay as it
is.

## What is it confused with?

**Full load.** The whole vehicle carries one consignor's goods. In American usage
this is full truckload, FTL, against less than truckload, LTL.

**Parcel carriers.** A parcel carrier moves cartons and parcels. Part load
moves pallets or bulky freight as a rule, and is mostly priced per pallet.

**[Cross-dock](/glossary/cross-dock/).** At a cross-dock, goods pass from
vehicle to vehicle without going onto a shelf. Using one is a decision the
chain makes in its own network. With part load, the carrier does that work in its
network.

## When does it mislead?

**When the goods arrive is in the carrier's hands.** You plan the hours of
your own lorry. How many days part-load goods took, and what time they
arrived, is mostly not in the chain's records. It is not in Lumoda's data
either. Before you compare the two, record the arrivals of the goods that go
by part load.

**The tariff changes.** Part load that is cheap at today's price can be dear
after a rise. In Lumoda's sum, if the carrier keeps its day and the plan is
never changed, the gain is gone when the tariff for the goods newly moved to
part load rises to 2.59 times what it is. If the carrier runs a day late,
that room narrows. A distance rule that never looks at the price does not
notice a rise. A rule that compares the two prices before every trip takes
the goods back onto the lorry.

**The pallet price may not be the whole bill.** Lumoda's tariff asks only for
pallets and distance. A real quote may have a minimum charge, a weight
limit, a fuel surcharge or a booking fee. Compare a quote not by its price
per pallet but by the total bill for your own deliveries.

**Count only the outward leg and the lorry looks cheap.** The lorry also
puts the return leg, the hours the driver waits and the night on the road on
the bill.

**A full vehicle is not a cheap vehicle.** 76.4% of the pallet spaces on the
vehicle to Denizli were taken, and its cost per pallet was still more than
twice Ankara's. Fill says how well the vehicle is loaded. It does not say
how many pallets share the cost of the road.
