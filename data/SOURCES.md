# Data sources

Raw files are downloaded by `src/data.py` into `data/raw/` (not committed).
Each download writes its date and SHA-256 hash to `data/raw/manifest.json`;
the combined hash is the data version recorded with every experiment.

| Variable | Source | Series ID | Frequency | Starts | Download date |
| --- | --- | --- | --- | --- | --- |
| US 10-year Treasury yield | FRED | DGS10 | daily | before 1999 (pulled from 1999-01-04) | 2026-12-18 |
| VIX | FRED | VIXCLS | daily | before 1999 (pulled from 1999-01-04) | 2026-12-18 |
| CPI (all items, not seasonally adjusted) | FRED | CPIAUCNS | monthly | before 1999 (pulled from 1999-01) | 2026-12-18 |
| S&P 500 (price index) | Yahoo Finance | ^GSPC | daily | before 1999 (pulled from 1999-01-04) | 2026-12-18 |
| US Dollar Index (ICE DXY) | Yahoo Finance | DX-Y.NYB | daily | before 1999 (pulled from 1999-01-01) | 2026-12-18 |
| Geopolitical Risk index | Caldara and Iacoviello, matteoiacoviello.com/gpr.htm | GPR column of data_gpr_export.xls | monthly | 1985-01 | 2026-12-18 |
| Gold | to be decided | | daily | | |

## Notes

- CPI uses the not seasonally adjusted series because it is essentially
  never revised, unlike the seasonally adjusted series whose seasonal
  factors are revised for five years. Year-on-year changes remove the
  seasonality.
- Daily series are reduced to the last valid observation of each calendar
  month.
- Data released after the month it describes (CPI, GPR) is moved one
  month later: the value for month m is used only from the end of month
  m + 1. CPI for month m is published around the middle of month m + 1.
- GPR is built from newspaper article counts and normalised to a
  benchmark period; the authors can revise past values. The downloaded
  file is the current vintage, not what was available at the time. This
  residual look-ahead cannot be removed and is listed as a limit.
- Yahoo Finance is an unofficial source and past values can change; the
  SHA-256 hash in the manifest pins the exact file used.
