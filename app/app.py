"""Gold direction dashboard.

Reads files written by `python -m src.live` and `python -m src.evaluate`.
Run from the repository root:

    streamlit run app/app.py
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
LIVE = REP / "live"

MODEL_COLOR = "#257de0"     # categorical slot 1
BASE_COLOR = "#f47230"      # categorical slot 2
TEXT_2 = "#666666"
WINDOW = 24                 # months in the rolling hit rate

st.set_page_config(page_title="Gold direction forecast", layout="wide")


@st.cache_data
def load():
    info = json.loads((LIVE / "latest_forecast.json").read_text())
    rec = pd.read_csv(LIVE / "track_record.csv", index_col=0, parse_dates=True)
    dev = pd.read_csv(REP / "results_dev.csv")
    final = pd.read_csv(REP / "results_final.csv")
    return info, rec, dev, final


info, rec, dev, final = load()

st.title("Gold: next-month direction")
st.caption(
    "A walk-forward study of whether macro data and momentum predict gold's next-month "
    "direction. Short answer: not better than always calling 'up'. This page shows the "
    "pre-registered model's current forecast and every call it has made, next to that baseline. "
    "Not investment advice."
)

# ------------------------------------------------------------ headline
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"P(gold up in {info['target_month']})", f"{info['p_up']:.0%}")
c2.metric("Model's call", info["call"].upper(),
          help=f"Up if the probability is above the validation threshold ({info['threshold']:.2f}).")
c3.metric("Baseline P(up)", f"{info['baseline_p_up']:.0%}",
          help="Share of up months in the training history: the always-up baseline.")
c4.metric("Data as of", info["forecast_made_at_month_end"],
          help=f"Updated {info['updated_at'][:10]}, data version {info['data_version']}.")

d_m = dev.set_index(["model", "features"])
f_m = final.set_index(["model", "features"])
mk, bk = ("logit", "macro_mom"), ("majority", "none")
st.info(
    f"**Track record so far.** Development backtest ({int(d_m.loc[mk, 'dir_n'])} months): "
    f"model {d_m.loc[mk, 'dir_accuracy']:.1%} hit rate, log-loss {d_m.loc[mk, 'dir_log_loss']:.3f}; "
    f"always-up baseline {d_m.loc[bk, 'dir_accuracy']:.1%}, log-loss {d_m.loc[bk, 'dir_log_loss']:.3f}. "
    f"Final test (12 unseen months): model {f_m.loc[mk, 'dir_accuracy']:.0%}, "
    f"baseline {f_m.loc[bk, 'dir_accuracy']:.0%}. "
    "Lower log-loss is better; the model has not beaten the baseline."
)

# --------------------------------------------------- rolling hit rate
st.subheader(f"Rolling {WINDOW}-month hit rate")
done = rec[rec["hit"].notna()]
roll = pd.DataFrame({
    "Model (logistic regression)": done["hit"].rolling(WINDOW).mean(),
    "Always-up baseline": done["baseline_hit"].rolling(WINDOW).mean(),
}).dropna()
long = roll.reset_index().melt("month_end", var_name="series", value_name="hit_rate")
color = alt.Color("series:N", title=None,
                  scale=alt.Scale(domain=list(roll.columns), range=[MODEL_COLOR, BASE_COLOR]),
                  legend=alt.Legend(orient="top"))
x = alt.X("month_end:T", title=None, axis=alt.Axis(grid=False))
y = alt.Y("hit_rate:Q", title="share of calls right",
          scale=alt.Scale(domain=[0.2, 0.9], zero=False, clamp=True),
          axis=alt.Axis(format="%", gridColor="#eeeeee"))
hover = alt.selection_point(fields=["month_end"], nearest=True, on="pointerover", empty=False)
lines = alt.Chart(long).mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=TEXT_2, strokeDash=[4, 4],
                                                      strokeWidth=1).encode(
    y=alt.Y("y:Q", scale=alt.Scale(zero=False)))
final_start = rec.index[rec["source"] == "final test"].min()
marker = alt.Chart(pd.DataFrame({"t": [final_start], "label": ["final test →"]}))
rule = marker.mark_rule(color=TEXT_2, strokeWidth=1).encode(x="t:T")
rule_label = marker.mark_text(align="left", dx=4, color=TEXT_2, fontSize=11).encode(
    x="t:T", y=alt.value(8), text="label:N")
points = lines.mark_point(size=60, filled=True).encode(
    opacity=alt.condition(hover, alt.value(1), alt.value(0)),
    tooltip=[alt.Tooltip("month_end:T", title="month", format="%b %Y"),
             alt.Tooltip("series:N"), alt.Tooltip("hit_rate:Q", format=".0%")],
).add_params(hover)
crosshair = alt.Chart(long).mark_rule(color="#bbbbbb").encode(x="month_end:T").transform_filter(hover)
chart = (half + lines + crosshair + points + rule + rule_label).properties(
    height=320).configure_view(stroke=None)
st.altair_chart(chart, use_container_width=True)
st.caption(
    "Each point is the share of the previous 24 calls that were right. "
    "The dashed line is a coin flip. Before the final test these are backtest calls; "
    "from there on they are the held-out test and then live calls logged when they were made."
)
with st.expander("Table view"):
    st.dataframe(roll.round(3).sort_index(ascending=False), use_container_width=True)

# ------------------------------------------------------ probability
st.subheader("Forecast probability of an up month")
p = rec[["p_up", "y_up", "source"]].reset_index()
p["outcome"] = p["y_up"].map({1.0: "up", 0.0: "down"}).fillna("pending")
prob = alt.Chart(p).mark_line(strokeWidth=2, color=MODEL_COLOR).encode(
    x=alt.X("month_end:T", title=None, axis=alt.Axis(grid=False)),
    y=alt.Y("p_up:Q", title="P(up)", scale=alt.Scale(domain=[0.15, 0.85], zero=False, clamp=True),
            axis=alt.Axis(format="%", gridColor="#eeeeee")))
hover2 = alt.selection_point(fields=["month_end"], nearest=True, on="pointerover", empty=False)
prob_pts = prob.mark_point(size=60, filled=True, color=MODEL_COLOR).encode(
    opacity=alt.condition(hover2, alt.value(1), alt.value(0)),
    tooltip=[alt.Tooltip("month_end:T", title="forecast at", format="%b %Y"),
             alt.Tooltip("p_up:Q", title="P(up)", format=".1%"),
             alt.Tooltip("outcome:N", title="next month"), alt.Tooltip("source:N")],
).add_params(hover2)
st.altair_chart((half + prob + prob_pts).properties(height=240).configure_view(stroke=None),
                use_container_width=True)
st.caption("The model's probability stays close to the base rate of up months, "
           "which is what a model with little signal should do.")

# ------------------------------------------------------- calls table
st.subheader("Recent calls")
recent = rec.sort_index(ascending=False).head(24).copy()
recent["target month"] = (recent.index + pd.offsets.MonthEnd(1)).strftime("%b %Y")
recent["P(up)"] = recent["p_up"].map("{:.1%}".format)
recent["call"] = recent["call_up"].map({1: "up", 0: "down"})
recent["outcome"] = recent["y_up"].map({1.0: "up", 0.0: "down"}).fillna("pending")
recent["right?"] = recent["hit"].map({1.0: "yes", 0.0: "no"}).fillna("")
recent["gold return"] = recent["y_ret"].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}")
st.dataframe(recent[["target month", "source", "P(up)", "call", "outcome", "right?",
                     "gold return"]], hide_index=True, use_container_width=True)

# --------------------------------------------------------- results
with st.expander("All models: development results (242 months)"):
    st.markdown((REP / "results_dev.md").read_text())
with st.expander("All models: final test (12 months, run once)"):
    st.markdown((REP / "results_final.md").read_text())

st.caption("Update monthly with `python -m src.live --fetch`. Source code, data sources and "
           "method are in the repository README.")
