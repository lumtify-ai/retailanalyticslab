---
title: Opening and Closing Transfers
area: transfer
algorithms: [opening-closing-transfer]
summary: >-
  When a store opens in the middle of the season, who should its stock come
  from, and when a store closes, where should its stock go? We remake
  the decisions for the stores Lumoda opened and closed, and count what the
  sending store loses as well.
demo: true
demoDescription: >-
  Where should a new store's stock come from, and where should a closing store's
  stock go? Choose a store and a decision; see the stock moved, the revenue and
  the transport cost.
---

Who should give a newly opened store its stock, and where should a closing
store's stock go? Veli opens a store in Antalya and nine days later closes
the one in Kars. Veli's first thought is to send one store's stock to the
other.
Pars says these are two separate questions.

The series looks at the opening first. A store that has never made a sale has
its need worked out from a similar store. Then that stock has to be found. If
the opening falls in the middle of the season, the warehouse no longer has
every size, and what is missing is on the shelves of other stores. Taking it
from them has a price: they could have sold that product themselves.

Then comes the closure. How much stock should go, in its last weeks, to a
store that is known to be closing? When the door shuts, should the seasonal
product left on the shelf go to another store, to the outlet, or to the
warehouse?

At the opening the gain turned out to be large, but it did not come from
where we expected. Setting a share aside at the warehouse in advance cost the
chain money. What paid off was collecting stock from the stores that held too
much of it, and looking, while doing so, to the end of the season and not to
the next few weeks. At the closure the gain is small: cutting replenishment
off loses money, and sending only as much as will sell before the closure
makes money.

[Block Transfer](/transfer/block-transfer/) moves stock that is not selling,
and [Broken-Size Transfer](/transfer/broken-size-transfer/) moves stock whose
size run has broken. This series moves stock when the store itself opens or
closes, and it rounds off the subject of transfers.