# Customer churn prediction

Has a customer who has not come for six months gone, and who belongs on a list of fifty thousand (stage "CRM and customer
analytics", series Customer Churn Prediction, 6 articles)? The case reads the published CRM tables of Lumoda v4; the generator is not
changed.

**Set-up.** Decision day 2024-12-31, a history of 365 days, a horizon of 365 days. The learning methods learn from a year earlier.
The methods read only the receipts up to the decision day (`tests/test_leakage.py`).

| term | what |
|---|---|
| did not come (`absent`) | no identified sales receipt in the horizon; read from the published data |
| left (`churned`) | the churn day in the generator's hidden record; only the referee reads it, the methods and the lists never do |

**Methods.** silence · own rhythm (silence ÷ mean gap) · the classic model (Pareto/NBD, which does not see the outcome) · logistic
regression · decision trees (HistGradientBoosting) · the ceiling (`informed`: the churn, the visit rate and the card probability in
the hidden record).

**Lists.** The baseline is `rule_spend` (the biggest spenders among those not seen for 180+ days), the headline is `silence_x`
(silence × the net spend of the last 365 days), and `tree_x` shows what machine learning adds. The headline and the baseline were
written in the design before the code; the 90- and 120-day thresholds are there to separate where the gain comes from.

**The referee.** `referee_build.py` runs the generator again with the same seed and checks that the identified receipts equal the
published ones at the level of (customer, day, channel, type); if they do not, the analysis stops. The online listings, the reviews
and the delivery steps are skipped; they do not touch the visits or the churn.

**Limits.** The data has no message or voucher addressed to a particular customer (it has campaigns open to everyone): the money a
list reaches is measured, the money won back is not. The voucher amount is an assumption, and a customer who is won back is assumed
to spend as much as one from the same list who came on their own. We set the 180-day rule; Lumoda's data has no such rule. The
generator's churn rule (a fixed probability at the start of each month, multiplied by triggers) is close to the assumption of
Pareto/NBD, which may have a part in the classic model doing well. The distribution of the churn rate (s, beta) cannot be
identified from this data: the likelihood is almost flat in that direction and beta sits at the search bound. It does not affect the
prediction (with s fixed at 1 the AUC is 0.756), but the parameters are not to be read as "customers leave at the same rate"; the
probability in the hidden record varies a great deal from customer to customer. `customer.home_store_id` carries the latest state
(where the same province has an open store, some of a closed store's customers have been moved), so it is not used; the store is
found from the receipts. The rare customer of the story was chosen knowing that they came later (the report's SCENE).

Ported from the Turkish edition's `vakalar/musteri-terk` (package `musteri_terk`, series "Müşteri Terk Tahmini").

## Where the numbers come from

There is **no English full run** (owner's decision, 2026-12-04; CLAUDE.md "Source of truth"); the Turkish one takes about an hour and
a quarter, of which the hidden record is 26 minutes and about 5 GB of memory. Instead:

1. **The Turkish full run's output is put in English.** `turkish_run.py` reads the Turkish case's `cikti/analiz.json` and writes it
   again with English keys, list, method and group names (glossary `library.tsv`, kinds `cc_key` and `cc_value`); no number is
   touched, and a name with no English stops it.
2. **`report.py` and `scenarios.py` read that run as they would read their own.** The English report has the numbers of the Turkish
   `rapor.txt` line by line (`tests/test_parity.py`).
3. **The articles** are checked against `rapor.txt` and, number for number, against their Turkish twins (`number_check.py`,
   `tests/test_articles.py`).
4. **The demo** (`site_demo.py`) is built from that run and then compared with the Turkish site's file: the same choices, cards, and
   numbers in every sentence.
5. **The code is shown equal to the Turkish code** (below, "Tests and parity").

## Reading order

1. **The report**: `turkish_run.py`, then `report.py --run output/turkish_run`.
2. **The articles** (`site/src/content/article/crm/customer-churn/`), in order: `no-one-came-from-kars`, `who-counts-as-gone`,
   `the-probability-of-leaving`, `who-to-call`, `why-they-leave`, `how-success-is-measured`.
3. **The code**, in the order of the data flow (`customer_churn/`):
   1. `constants.py`: the days, the horizon, the list size. `data.py`: one row a customer, from the receipts before the decision day.
   2. `pareto.py`: the classic model. `methods.py`: the five methods.
   3. `lists.py`: ranking, picking and measuring a list; break-even; the control-group draws.
   4. `referee.py`: the hidden record (the measuring modules only). `referee_build.py`: the case's one door to the generator.
   5. `reasons.py`: returns and store closures. `analysis.py`: the three steps `score`, `stability`, `measure`.
4. **Scripts:** `report.py`, `turkish_run.py`, `scenarios.py`, `site_demo.py`, `number_check.py`.

## Setup

Python 3.12, the repo venv (`C:\Claude\retailanalyticslab\.venv`), which already has the shared library, the pinned generator and the
glossary from `data/`. Then, in this folder:

    ..\..\.venv\Scripts\python -m pip install --no-deps -e .

scikit-learn has to stay below 1.8, as in the Turkish edition (1.7.2); the trees are compared exactly.

## Tests and parity

    ..\..\.venv\Scripts\python -m pytest -q             # small examples; about four minutes
    ..\..\.venv\Scripts\python -m pytest -q -m parity   # runs the Turkish case too (LUMODA_TR_CC_CASE); about 55 minutes

The Turkish case's unit tests are all ported. The parity tests build the SMALL world once with the generator (`tests/small_world.py`:
20 stores and the online channel, with Kars and the two Istanbul stores that close), publish it in Turkish and relabel it into
English, and take the hidden record of one simulation through both editions' extractors. Both editions then run the whole analysis,
each on its own tables, and the two results are the same record with no tolerance after the Turkish names are put in English; so are
the two reports, line by line by their numbers. The Turkish full run's report is compared the same way.

Both runs of the parity test use a DuckDB connection with **one thread**. With the six threads of `data.connect` (and of the Turkish
`veri.baglan`) DuckDB adds up a customer's receipts in an order that changes from run to run, so the last digit of the money columns
moves, in either edition against itself. That digit decides ties in a list's order and, through them, the third decimal of the
control-group band. On one thread the order is fixed and the two editions are equal exactly; a test holds the six-thread tables to a
millionth of a lira.

## Running (optional)

    ..\..\.venv\Scripts\python turkish_run.py                                  # the Turkish run in English, output/turkish_run/
    ..\..\.venv\Scripts\python report.py --run output/turkish_run > output\report.txt
    ..\..\.venv\Scripts\python site_demo.py                                    # the site's demo file
    ..\..\.venv\Scripts\python number_check.py

A full run of its own (`LUMODA_CRM` and `LUMODA_RETAIL` point at the English tables if they are elsewhere):

    ..\..\.venv\Scripts\python -m customer_churn.referee_build     # the hidden record (output/referee)
    ..\..\.venv\Scripts\python -m customer_churn.analysis          # score, stability, measure; a step name runs that step only
    ..\..\.venv\Scripts\python report.py > output\report.txt
    ..\..\.venv\Scripts\python scenarios.py

## Names

| English | Turkish |
|---|---|
| package `customer_churn` | `musteri_terk` |
| `constants`, `data`, `pareto`, `methods`, `lists`, `reasons` | `sabitler`, `veri`, `pareto`, `yontemler`, `listeler`, `nedenler` |
| `referee`, `referee_build`, `analysis` | `hakem`, `hakem_uret`, `analiz` |
| methods `silence`, `rhythm`, `classic`, `logistic`, `tree`; ceiling `informed` | `sessizlik`, `ritim`, `olasilik`, `lojistik`, `agac`; `bilgili` |
| lists `rule_longest`, `rule_spend`, `silence_x`, `tree_x`, `knowing_x` | `kural_uzun`, `kural_harcama`, `sessizlik_x`, `agac_x`, `bilen_x` |
| `absent` / `churned` | `gelmedi` / `birakti` |

All the names of the run's file, the tables and the code are in `glossary/library.tsv`, kinds `cc_*`. The site says "voucher" for the
Turkish "kupon" and "loyalty card" for the customer card, as the published data set does.
