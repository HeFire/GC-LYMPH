import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import Calculator, encode

st.set_page_config(page_title="Gastric cancer | Survival estimates", layout="wide")
teal, red, navy = "#006D70", "#B54638", "#18334A"
names = {"OS": "Overall survival", "CSS": "Cancer-specific survival"}


@st.cache_resource
def load(key):
    return Calculator(key)


def clear():
    st.session_state.show = False


st.sidebar.markdown("### Prediction endpoint")
key = st.sidebar.radio("Endpoint", list(names), format_func=lambda k: f"{names[k]} ({k})",
                       label_visibility="collapsed", on_change=clear)
st.sidebar.divider()
st.sidebar.markdown("**Study population**\n\nNode-positive gastric cancer without distant metastasis.")
st.sidebar.caption("SEER retrospective cohort · 4,145 training cases · 1,776 internal validation cases")
st.sidebar.info("Research use only. Do not use for treatment decisions or enter patient identifiers.")
st.caption("GASTRIC CANCER   /   XGBOOST–COX   •   LOCAL RESEARCH BUILD")
st.title(names[key])
if key == "CSS":
    st.info("Net survival with other causes of death censored. The complement does not estimate the cumulative incidence of gastric cancer death under competing risks.")
else:
    st.write("Estimated survival at 1, 3 and 5 years, counting deaths from all causes.")
with st.expander("Study definitions and eligible histology codes"):
    st.markdown("""
- **Age** · Enter 90 for ages 90 and older. Use the largest tumor diameter in millimeters.
- **Race** · Other combines Asian or Pacific Islander and American Indian or Alaska Native.
- **Histology** · Other eligible types include only ICD-O-3 codes 8142, 8144, 8145, 8210, 8211, 8255, 8260, 8261, 8262, 8263, 8323, 8480, 8481, 8510, 8512, 8560, 8570 and 8574 (all /3). Do not use this calculator for other unlisted types.
- **Stage** · T1 includes T1a/b and T1 NOS. T4 includes T4a/b and T4 NOS. N3 includes N3a/b and N3 NOS.
- **Surgery** · Recorded surgery includes surgery of unspecified type (code 90).
- **Radiation** · Select Yes for documented radiation, including an unspecified modality. Refusal or a recommendation without confirmed delivery belongs to No / Unknown.
- **Chemotherapy** · No and unknown are grouped together in this study.
""")


def select(label, labels):
    return st.selectbox(label, list(labels), index=None, format_func=labels.get,
                        placeholder="Select…", on_change=clear)


v = {}
with st.container(border=True):
    a, b, c = st.columns(3)
    with a:
        st.markdown("#### Demographics")
        v["Age"] = st.number_input("Age (years, 90 for 90+)", 18, 90, None, placeholder="18–90", on_change=clear)
        v["Race"] = select("Race", {0:"White", 1:"Black", 2:"Other (see study definitions)"})
        if key == "OS":
            v["Gender"] = select("Gender", {0:"Female", 1:"Male"})
            v["Marital.status"] = select("Marital status", {1:"Married (including common law)", 2:"Single / Unmarried partner", 3:"Divorced / Separated / Widowed"})
    with b:
        st.markdown("#### Tumor")
        v["Tumor.size"] = st.number_input("Tumor size (mm)", 1, 290, None, placeholder="1–290", on_change=clear)
        v["Histology"] = select("Histology", {0:"Adenocarcinoma, NOS (8140/3)", 1:"Signet ring cell carcinoma (8490/3)", 2:"Other eligible type (see study definitions)"})
        v["T.stage"] = select("T stage", {i:f"T{i+1}" for i in range(4)})
        v["N.stage"] = select("N stage", {i:f"N{i+1}" for i in range(3)})
    with c:
        st.markdown("#### Treatment")
        for field in ["Surgery", "Radiation", "Chemotherapy"]:
            v[field] = select(field, {0:"No" if field == "Surgery" else "No / Unknown", 1:"Yes"})
        st.caption("Radiation refusals and unconfirmed delivery count as No / Unknown.")
        if st.button("Estimate survival", type="primary", width="stretch"):
            st.session_state.show = True

if not st.session_state.get("show"):
    st.stop()
if None in v.values():
    st.error("Complete every field for the selected endpoint.")
    st.stop()
calc = load(key)
row = encode(key, v)
targets = [12, 36, 60]
months = np.unique(np.r_[0, calc.times[calc.times <= 60], targets])
probs, contributions = calc.evaluate([row], months)
p = probs[0]
est = p[np.searchsorted(months, targets)]
st.subheader(f"{key} estimates")
for col, m, value in zip(st.columns(3), targets, est):
    col.metric(f"{m//12}-year {key}", f"{value:.1%}", border=True)
fig = go.Figure(go.Scatter(x=months, y=p, mode="lines", line=dict(shape="hv", width=3, color=teal),
                           fill="tozeroy", fillcolor="rgba(0,109,112,0.07)",
                           hovertemplate="%{x:g} months · %{y:.2%}<extra></extra>"))
fig.add_scatter(x=targets, y=est, mode="markers", marker=dict(size=10, color=navy),
                hovertemplate="%{x} months · %{y:.2%}<extra></extra>")
fig.update_layout(height=320, margin=dict(t=14,b=20,l=10,r=22), showlegend=False,
                  xaxis=dict(title="Time (months)", dtick=12), yaxis=dict(range=[0,1.02], tickformat=".0%", title=names[key]))
st.plotly_chart(fig, width="stretch")
st.subheader("Individual explanation")
st.caption("Exact Tree SHAP · Red increases log relative hazard and teal decreases it. Contributions describe model associations, not causal treatment effects.")
sh, base = contributions[0,:-1], contributions[0,-1]
order = np.argsort(abs(sh))
labels = [f"{calc.columns[i]} = {row[calc.columns[i]]}" for i in order]
margin = base + sh.sum()
st.write(f"Baseline {base:+.3f}   →   Predicted log relative hazard {margin:+.3f}")
water, force, table = st.tabs(["Waterfall", "Force", "Encoded features"])
with water:
    chart = go.Figure(go.Waterfall(orientation="h", y=labels, x=sh[order], base=base,
                     measure=["relative"]*len(sh), increasing=dict(marker_color=red),
                     decreasing=dict(marker_color=teal), text=[f"{z:+.3f}" for z in sh[order]],
                     textposition="outside", cliponaxis=False))
    chart.update_layout(height=480, margin=dict(t=20,b=10,r=65,l=60), xaxis_title="Log relative hazard",
                        yaxis=dict(autorange="reversed", automargin=True))
    chart.add_vline(x=base, line_dash="dot", line_color=navy)
    chart.add_vline(x=margin, line_color=navy)
    st.plotly_chart(chart, width="stretch")
with force:
    chart = go.Figure()
    for sign, color in [(1,red),(-1,teal)]:
        edge = margin
        for i in order[::-1]:
            if sign*sh[i] > 0:
                edge -= sh[i]
                chart.add_bar(y=["Log hazard"], x=[sh[i]], base=[edge], orientation="h",
                              marker=dict(color=color,line=dict(width=1,color="white")),
                              hovertemplate=calc.columns[i]+"  %{x:+.4f}<extra></extra>")
    chart.add_vline(x=base, line_dash="dot", annotation_text="Baseline", annotation_position="bottom")
    chart.add_vline(x=margin, annotation_text="Prediction")
    chart.update_layout(barmode="overlay", showlegend=False, height=210, margin=dict(t=40,b=40),
                        yaxis_visible=False)
    st.plotly_chart(chart, width="stretch")
    st.caption("Hover over a segment for its feature and contribution. Both groups point toward the prediction.")
with table:
    st.dataframe(pd.DataFrame({"Feature":calc.columns,"Input":[row[k] for k in calc.columns],"SHAP":sh}),
                 hide_index=True, width="stretch")
