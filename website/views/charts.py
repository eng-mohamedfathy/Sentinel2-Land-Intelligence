import plotly.graph_objects as go
import streamlit as st

MUTED = "#B0BFD0"
CYAN = "#66E6F4"
SECONDARY = "#B49AF1"
GRID = "#27384E"

def chart(figure, *, height=320, key=None):
    figure.update_layout(template="plotly_dark", height=height, margin=dict(l=8, r=16, t=14, b=12),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(color=MUTED, size=13),
                         legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    st.plotly_chart(figure, width="stretch", key=key, config={"displayModeBar": False, "scrollZoom": False})

def bars(items, values, colors, x_title, *, key, height=300, suffix="", hover="%{x:,.0f}"):
    fig = go.Figure(go.Bar(y=items, x=values, orientation="h", marker_color=colors,
                          hovertemplate="%{y}<br>" + hover + suffix + "<extra></extra>"))
    fig.update_layout(xaxis_title=x_title, yaxis=dict(autorange="reversed", showgrid=False))
    chart(fig, height=height, key=key)

def curves(history, key, show_f1):
    fig = go.Figure()
    fields = [("val_macro_f1", "Validation Macro F1", CYAN)] if show_f1 else [
        ("train_loss", "Training", CYAN), ("val_loss", "Validation", SECONDARY)]
    for field, label, color in fields:
        fig.add_scatter(x=history.epoch, y=history[field], name=label, mode="lines+markers",
                        line=dict(color=color, width=2.5), marker=dict(size=5),
                        hovertemplate="Epoch %{x}<br>%{y:.4f}<extra>%{fullData.name}</extra>")
    fig.update_layout(xaxis_title="Epoch", yaxis_title="Macro F1" if show_f1 else "Cross-entropy loss")
    fig.update_xaxes(dtick=1)
    if show_f1:
        fig.update_yaxes(tickformat=".1%")
    chart(fig, height=300, key=key)
