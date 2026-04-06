import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.stats import skew, kurtosis


st.set_page_config(
    page_title="Plateforme d’Analyse Quantitative",
    layout="wide"
)

st.title(" Plateforme d’Analyse Quantitative des Marchés Financiers")
st.caption("Projet de mathématiques appliquées à la finance")


with st.sidebar:
    st.header(" Paramètres du marché")
    symbole = st.text_input("Actif financier", "AAPL")
    periode = st.selectbox("Période d’analyse", ["6mo", "1y", "2y", "5y"])
    capital_initial = st.number_input("Capital initial ($)", 1000)

    st.markdown("---")
    st.subheader(" Paramètres des indicateurs")
    sma_courte = st.slider("Moyenne mobile courte", 10, 30, 20)
    sma_longue = st.slider("Moyenne mobile longue", 40, 100, 50)


@st.cache_data
def charger_donnees(symbole, periode):
    return yf.download(symbole, period=periode)

df = charger_donnees(symbole, periode)

if df.empty:
    st.error("Aucune donnée trouvée")
    st.stop()


df["Rendement"] = df["Close"].pct_change()


df["SMA_COURTE"] = df["Close"].rolling(sma_courte).mean()
df["SMA_LONGUE"] = df["Close"].rolling(sma_longue).mean()

delta = df["Close"].diff()
gain = delta.clip(lower=0)
perte = -delta.clip(upper=0)
gain_moy = gain.rolling(14).mean()
perte_moy = perte.rolling(14).mean()
rs = gain_moy / perte_moy
df["RSI"] = 100 - (100 / (1 + rs))


df["Position"] = np.where(
    (df["SMA_COURTE"] > df["SMA_LONGUE"]) & (df["RSI"] < 70),
    1, 0
)


df["Rendement_Stratégie"] = df["Position"].shift(1) * df["Rendement"]


df["Capital_Stratégie"] = capital_initial * (1 + df["Rendement_Stratégie"]).cumprod()
df["Capital_Marché"] = capital_initial * (1 + df["Rendement"]).cumprod()


rendement_moyen = df["Rendement_Stratégie"].mean()
volatilite = df["Rendement_Stratégie"].std()
sharpe = (rendement_moyen / volatilite) * np.sqrt(252)

max_capital = df["Capital_Stratégie"].cummax()
drawdown = (df["Capital_Stratégie"] - max_capital) / max_capital
drawdown_max = drawdown.min()


signal = "VENTE"
if df["Position"].iloc[-1] == 1:
    signal = "ACHAT"

st.subheader(" Signal actuel")
st.success(signal)


st.subheader("Prix et indicateurs techniques")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Prix"))
fig.add_trace(go.Scatter(x=df.index, y=df["SMA_COURTE"], name="SMA courte"))
fig.add_trace(go.Scatter(x=df.index, y=df["SMA_LONGUE"], name="SMA longue"))
st.plotly_chart(fig, use_container_width=True)

st.subheader("RSI")
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI"))
fig2.add_hline(y=70, line_dash="dash")
fig2.add_hline(y=30, line_dash="dash")
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Comparaison des capitaux")
fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=df.index, y=df["Capital_Stratégie"], name="Stratégie"))
fig3.add_trace(go.Scatter(x=df.index, y=df["Capital_Marché"], name="Marché"))
st.plotly_chart(fig3, use_container_width=True)


stats = {
    "Rendement moyen": rendement_moyen,
    "Volatilité": volatilite,
    "Sharpe Ratio": sharpe,
    "Skewness": skew(df["Rendement"].dropna()),
    "Kurtosis": kurtosis(df["Rendement"].dropna()),
    "Drawdown maximum": drawdown_max
}

st.subheader("Résumé quantitatif")
st.table(pd.DataFrame(stats, index=["Valeur"]).T)

st.subheader(" Performance mensuelle de la stratégie")


rendements_mensuels = df["Rendement_Stratégie"].resample("M").sum()

couleurs = ["green" if x > 0 else "red" for x in rendements_mensuels]

fig_barres = go.Figure()
fig_barres.add_trace(go.Bar(
    x=rendements_mensuels.index.strftime("%Y-%m"),
    y=rendements_mensuels,
    marker_color=couleurs
))

fig_barres.update_layout(
    xaxis_title="Mois",
    yaxis_title="Rendement de la stratégie",
    height=400
)

st.plotly_chart(fig_barres, use_container_width=True)

  

  
st.subheader(" Distribution statistique des rendements")

moyenne = df["Rendement"].mean()
ecart_type = df["Rendement"].std()

fig_hist = go.Figure()
fig_hist.add_trace(
    go.Histogram(
        x=df["Rendement"].dropna(),
        nbinsx=60,
        name="Rendements"
    )
)

fig_hist.add_vline(
    x=moyenne,
    line_dash="dash",
    annotation_text="Moyenne"
)

fig_hist.add_vline(
    x=moyenne + ecart_type,
    line_dash="dot",
    annotation_text="+1σ"
)

fig_hist.add_vline(
    x=moyenne - ecart_type,
    line_dash="dot",
    annotation_text="-1σ"
)

fig_hist.update_layout(
    xaxis_title="Rendements",
    yaxis_title="Fréquence",
    height=400
)

st.plotly_chart(fig_hist, use_container_width=True)



st.subheader(" Drawdown (perte maximale par rapport au sommet)")

max_capital = df["Capital_Stratégie"].cummax()
drawdown = (df["Capital_Stratégie"] - max_capital) / max_capital

fig_dd = go.Figure()
fig_dd.add_trace(go.Scatter(x=df.index, y=drawdown, name="Drawdown"))
fig_dd.update_layout(
    yaxis_title="Perte relative",
    height=300
)

st.plotly_chart(fig_dd, use_container_width=True)



