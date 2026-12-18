# Data sources

Raw files are downloaded by `src/data.py` into `data/raw/` (not committed).
Each download writes its date and SHA-256 hash to `data/raw/manifest.json`;
the combined hash is the data version recorded with every experiment.

| Variable | Source | Series ID | Frequency | Starts | Download date |
| --- | --- | --- | --- | --- | --- |
| US 10-year Treasury yield | FRED | DGS10 | daily | | |
| VIX | FRED | VIXCLS | daily | | |
| CPI (all items, not seasonally adjusted) | FRED | CPIAUCNS | monthly | | |
| S&P 500 (price index) | Yahoo Finance | ^GSPC | daily | | |
| US Dollar Index (ICE DXY) | Yahoo Finance | DX-Y.NYB | daily | | |
| Geopolitical Risk index | Caldara and Iacoviello | GPR (monthly) | monthly | | |
| Gold | to be decided | | daily | | |

## Notes

- CPI uses the not seasonally adjusted series because it is essentially
  never revised, unlike the seasonally adjusted series whose seasonal
  factors are revised for five years. Year-on-year changes remove the
  seasonality.
- Daily series are reduced to the last valid observation of each calendar
  month.
