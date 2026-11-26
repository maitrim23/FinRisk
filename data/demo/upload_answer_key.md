# Upload demo: answer key

Do not upload this file. It says what each CSV in `upload/` should score,
and what really happened to that company. Values are in $ millions.

| File | Real company id | Year scored | Years in file | Expected risk | Band | Flagged | Actually |
|---|---|---|---|---|---|---|---|
| `company_A.csv` | C_1709 | 2001 | 2 | 7.6% | high | yes | failed |
| `company_B.csv` | C_7935 | 2008 | 2 | 0.2% | low | no | survived |
| `company_C.csv` | C_6747 | 2007 | 2 | 7.6% | high | yes | failed |
| `company_D.csv` | C_3228 | 2008 | 2 | 3.8% | medium | no | survived |
| `company_E_single_year.csv` | C_5392 | 2018 | 1 | 0.6% | low | no | survived |

Suggested order in front of the professor: A (a failure the model catches), B (a very safe company),
D (survived, medium risk), then E to show the model still works with a single year (no trend features).
C is a spare failure in case you want a second example.

**Live what-if:** after uploading `company_A.csv`, change **Market Value** (this year) from 13.2969 to **100** and press
*Score company* again. The risk drops from **7.6% (high, flagged) to 1.3% (low)**, and the top red bar
(Market value / liabilities) shrinks. Avoid editing Net Income for this: company A's score stays at 7.6%,
because calibration maps scores to steps and that change is too small to cross one.
