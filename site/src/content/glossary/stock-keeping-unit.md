---
term: SKU
short: Stock keeping unit; the smallest product unit counted separately in stock. In fashion retail, one size of an option.
aliases:
  - stock keeping unit
  - stock code
page: true
searchTitle: "SKU meaning: what is a stock keeping unit?"
---

An SKU (stock keeping unit) is the smallest product unit counted separately
in stock. Every row on which a company asks "how many of these have I got?"
is an SKU. In fashion retail it is one size of one colour of one model: the
black roll neck jumper in size M.

## How is an SKU code built?

A good SKU code is readable. In the example in the Foundations article on the
product hierarchy, the code has three parts:

MDL0012-BLK-M = product code – colour code – size

Anyone looking at a report row can see from the code itself which model,
which colour and which size it is. In systems that do not build their codes
this way, everyone works with a lookup table at their elbow.

## How many SKUs, how many decisions?

In the same article, Lumoda has 148 models, 370 options and 1,678 SKUs. Most
options come in five sizes; accessories are one size. Because stock sits in
the stores, the real table is stores times SKUs: 1,678 × 84 = 140,952 cells.
Each cell holds its own question: is there stock, is it selling, is it
sitting still?

That is why measurement happens at SKU level. Stock, sales, broken sizes and
slow-moving stock are counted at SKU level. The decision, though, is usually
made one level up, at option level. Moving a single size on its own builds
an incomplete set where it arrives and breaks the set where it came from.

## What is it confused with?

**Barcode.** A barcode (EAN, GTIN) is the number on the product that a
scanner reads, and it is usually tied to a national or international system.
An SKU is the company's own internal code. Usually one SKU has one barcode,
but the systems that set them up, and their purposes, are different.

**Model code.** A model code describes the design; an SKU describes the unit
that is counted. Under one model code there are as many SKUs as its colours
and sizes make.

**Marketplace stock code.** Marketplaces ask the seller for a stock code for
every product row. This is the seller's own SKU, and it usually describes the
variant in which colour and size are chosen together.

## Why does it matter in retail analytics?

The SKU is the bottom layer of sales data, but the meaningful question is
rarely asked there. The answer to "which SKU sold most?" usually tells the
story of one size. The question "which option should we send where?" needs
all the sizes to be thought about together. A good analysis measures at SKU
level, decides at option or model level, and does not mix the two up.

The number of SKUs is a cost as well. Every new colour and size means one
more bin in the warehouse, one more hanger in the store and one more row in
the report. As the collection widens, each SKU gets less depth and the
chance of broken sizes rises.

SKU rationalisation (also spelled SKU rationalization), despite its name, is
usually done at option level: we
take a colour out of the collection, not a size. The
[Narrowing the Collection](/collection/sku-rationalisation/) series measures
what that decision leads to.
