import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services.analytics_service import (
    METRICS, comparison_metrics, confusion_matrix, dataset_split, egypt_coordinates,
    learning_history, notebook_evidence, per_class, research_table,
)
from services.project import CLASS_INFO, EGYPT_CLASSES, EURO_CLASSES, MODELS, ROUTES, label_name
from views.charts import CYAN, SECONDARY, bars, chart, curves

DATASETS = ["Egyptian", "EuroSAT"]

def provenance(artifact):
    if artifact.notice:
        st.warning(artifact.notice)
    st.caption(f"Source: {artifact.source}.")

def dataset_analysis():
    dataset = st.radio("Dataset", DATASETS, horizontal=True, key="data_dataset")
    classes = EGYPT_CLASSES if dataset == "Egyptian" else EURO_CLASSES
    values = dataset_split(dataset)
    split = values.frame[list(classes)]
    total = int(split.to_numpy().sum())
    with st.container(border=True, key="data_summary"):
        columns = st.columns(3)
        columns[0].metric("Selected patches" if dataset == "Egyptian" else "Unique patches", f"{total:,}")
        columns[1].metric("Land classes", len(classes))
        if dataset == "Egyptian":
            columns[2].metric("Satellite scenes", int(values.frame.scenes.sum()))
        else:
            columns[2].metric("Multispectral bands", 13)
    st.subheader("Class distribution")
    counts = split.sum(axis=0)
    bars([label_name(name) for name in counts.index], counts.values,
         [CLASS_INFO[name][2] for name in counts.index], "Patches",
         key="class_distribution", height=245 if dataset == "Egyptian" else 365)
    if dataset == "Egyptian":
        st.caption(f"Desert accounts for {counts['Desert'] / total:.1%} of selected patches. "
                   "Accuracy alone can obscure errors on less common classes.")
    provenance(values)
    display = split.rename(columns=label_name, index=lambda name: name.capitalize())
    display["Total"] = display.sum(axis=1)
    if dataset == "Egyptian":
        display["Scenes"] = values.frame.scenes.to_numpy()
    with st.expander("Split counts, preprocessing and data quality"):
        st.dataframe(display, width="stretch")
        if dataset == "Egyptian":
            evidence = notebook_evidence()
            excluded = pd.DataFrame(evidence["egypt_exclusions"])
            excluded = excluded[excluded.reason.ne("Selected")]
            excluded_count = int(excluded.Patches.sum())
            st.write(f"The archive contained **{total + excluded_count:,} RGB PNG patches**. "
                     f"**{excluded_count:,}** were excluded. The retained patches are 64 × 64 pixels.")
            st.write("The approved split assigns each scene to one partition. The original split shared "
                     "21 scenes across partitions. The approved split shared zero scenes and no repeated "
                     "patch IDs or exact image digests.")
            st.write("The closest train-to-test patch centers were 1.206 km apart. The scene split "
                     "reduces leakage risk while leaving possible spatial correlation between nearby patches.")
            st.write("Automatic reference labels use ESA WorldCover and supporting sources. The archive "
                     "reported zero human-verified labels. RGB inputs are resized to 224 × 224 and "
                     "normalized with ImageNet statistics.")
            excluded["reason"] = excluded.reason.str.replace("_", " ").str.capitalize()
            st.dataframe(excluded.rename(columns={"reason": "Reason for exclusion"}), hide_index=True, width="stretch")
            quality = pd.DataFrame(evidence["egypt_quality"])
            quality["class"] = quality["class"].map(label_name)
            st.dataframe(quality.rename(columns={"class": "Land class", "dominance_mean": "Mean dominant fraction",
                                                "dominance_min": "Minimum dominant fraction",
                                                "invalid_scl_mean": "Mean invalid SCL fraction"}),
                         hide_index=True, width="stretch")
        else:
            st.write("Each of the 27,000 patches has two paired representations: RGB JPEG and a 13-band "
                     "unsigned 16-bit TIFF. Both use the same 64 × 64 patch identifiers and held-out split.")
            st.write("The class-stratified split used a fixed seed. Exact RGB image hashes and TIFF "
                     "sample pairing were checked. This split does not establish geographic independence.")
            st.write("RGB uses ImageNet normalization. Multispectral inputs use per-band statistics "
                     "from valid training pixels. Both input types are resized to 224 × 224.")
    if dataset == "Egyptian":
        coordinates = egypt_coordinates()
        if coordinates.notice:
            st.warning(coordinates.notice)
        if not coordinates.frame.empty:
            with st.expander("Verified patch locations"):
                fig = go.Figure()
                for name, group in coordinates.frame.groupby("egyptian_class"):
                    fig.add_scattergl(x=group.longitude, y=group.latitude, name=label_name(name), mode="markers",
                                      marker=dict(size=3, opacity=.55, color=CLASS_INFO[name][2]))
                fig.update_layout(xaxis_title="Longitude (degrees)", yaxis_title="Latitude (degrees)")
                chart(fig, height=400, key="egypt_coordinates")

def model_table(frame):
    selected = set(ROUTES.values())
    output = frame.copy()
    output["Model"] = output.experiment.map(lambda key: MODELS[key].title if key in MODELS else "Majority-class baseline")
    output["Automatic route"] = output.experiment.map(lambda key: (
        "13-band TIFF" if key == "U3" else "RGB" if key in selected else ""))
    output["Initialization"] = output.experiment.map(lambda key: MODELS[key].initialization if key in MODELS else "Training frequencies")
    output["Loss"] = output.experiment.map(lambda key: (
        "Weighted" if key in MODELS and MODELS[key].weighted else "Standard" if key in MODELS else ""))
    for metric in METRICS:
        output[metric] = output[metric].map(lambda value: f"{value:.2%}")
    output = output.rename(columns={"experiment": "ID", "test_samples": "Test patches",
                                    "checkpoint_mib": "Size (MiB)", "training_seconds": "Training (s)",
                                    "inference_median_ms": "Median forward (ms)", **METRICS})
    st.dataframe(output[["ID", "Model", "Initialization", "Loss", "Automatic route", "Test patches",
                         *METRICS.values(), "Size (MiB)", "Training (s)", "Median forward (ms)"]],
                 hide_index=True, width="stretch")
    st.caption("Forward latency and training time come from the recorded Colab run on Tesla T4. "
               "They are hardware dependent and exclude end-to-end website processing.")

def class_errors(experiment):
    frame = per_class(experiment)
    names = frame.frame["class"].map(label_name)
    display = frame.frame.assign(**{"class": names})
    for field in ("precision", "recall", "f1-score"):
        display[field] = display[field].map(lambda value: f"{value:.2%}")
    display.support = display.support.astype(int)
    st.dataframe(display.rename(columns={"class": "Land class", "precision": "Precision",
                                         "recall": "Recall", "f1-score": "F1", "support": "Test patches"}),
                 hide_index=True, width="stretch")
    provenance(frame)
    matrix = confusion_matrix(experiment)
    provenance(matrix)
    if matrix.frame.empty:
        st.info("A complete confusion matrix requires the V2 test_predictions.csv export for this experiment.")
        errors = notebook_evidence()["errors"].get(experiment)
        if errors:
            st.markdown("**Most frequent recorded errors**")
            table = pd.DataFrame(errors)
            for field in ("True class", "Predicted class"):
                table[field] = table[field].map(label_name)
            st.dataframe(table, hide_index=True, width="stretch")
        return
    labels = [label_name(name) for name in matrix.frame.index]
    normalized = st.checkbox("Show row percentages", key="normalized_confusion")
    values = matrix.frame.to_numpy()
    if normalized:
        values = 100 * values / values.sum(axis=1, keepdims=True)
    fmt = ".1f" if normalized else "d"
    figure = go.Figure(go.Heatmap(z=values, x=labels, y=labels, texttemplate="%{z:" + fmt + "}",
                                  colorscale=[[0, "#192b41"], [1, "#296171"]],
                                  zmin=0, showscale=False,
                                  hovertemplate="Reference: %{y}<br>Prediction: %{x}<br>%{z:" + fmt + "}<extra></extra>"))
    figure.update_layout(xaxis_title="Predicted class", yaxis_title="Reference class",
                         yaxis=dict(autorange="reversed"))
    st.markdown("**Confusion matrix**")
    chart(figure, height=430 if len(labels) < 5 else 560, key="confusion")

def performance():
    dataset = st.radio("Evaluation dataset", DATASETS, horizontal=True, key="performance_dataset")
    result = comparison_metrics(dataset)
    metrics = result.frame
    metric_name = st.selectbox("Compare by", ["macro_f1", "test_accuracy", "balanced_accuracy"],
                               format_func=METRICS.get, key="comparison_metric")
    chart_labels = [f"{key} · {MODELS[key].title}" if key in MODELS else "E0 · Majority-class baseline"
                    for key in metrics.experiment]
    bars(chart_labels, 100 * metrics[metric_name], [CYAN if key in ROUTES.values() else SECONDARY
                                                   if key != "E0" else "#8190a3" for key in metrics.experiment],
         METRICS[metric_name] + " (%)", key="metric_comparison", height=300,
         suffix="%", hover="%{x:.2f}")
    st.caption("Cyan marks the automatic routes. Accuracy counts overall correct predictions. Macro F1 "
               "gives each class equal weight. Balanced accuracy averages class recall.")
    provenance(result)
    with st.expander("Full metrics and resource measurements"):
        model_table(metrics)
    st.subheader("Per-class evaluation")
    choice = st.selectbox("Experiment to inspect", list(metrics.experiment),
                          index=1 if dataset == "Egyptian" else 0,
                          format_func=lambda key: f"{key} · {MODELS[key].title}" if key in MODELS else "E0 · Majority class")
    class_errors(choice)
    if dataset == "EuroSAT":
        with st.expander("Historical EuroSAT reference scores"):
            st.caption("Earlier source-notebook reference results. The V2 charts above use the completed v2_001 evaluation.")
            historical = pd.DataFrame(notebook_evidence()["historic"]).rename(columns={"model": "Historical model",
                                                                                       "accuracy": "Test accuracy"})
            historical["Test accuracy"] = historical["Test accuracy"].map(lambda value: f"{value:.2%}")
            st.dataframe(historical, hide_index=True, width="stretch")

def research():
    comparison = research_table("comparisons")
    df = comparison.frame
    st.subheader("Initialization and class weighting")
    bars(df.comparison, df.delta_test_macro_f1_pp, ["#F5BA75" if value < 0 else "#71D29E" for value in df.delta_test_macro_f1_pp],
         "Change in test Macro F1 (percentage points)", key="transfer_comparison",
         suffix=" pp", hover="%{x:+.2f}", height=290)
    provenance(comparison)
    st.write("In these paired runs, the tested EuroSAT initializations and weighted-loss variants had "
             "lower test Macro F1 than their respective references. Some class recalls increased. "
             "ResNet50 and EfficientNet-B0 should be compared within the same dataset and evaluation split.")
    with st.expander("Paired minority-class recall and validation selection"):
        changes = df.rename(columns={"comparison": "Experiment", "reference": "Reference", "variant": "Variant",
                      "delta_test_macro_f1_pp": "Macro F1 (pp)", "delta_AgriculturalLand_recall_pp": "Agricultural recall (pp)",
                      "delta_BuiltUp_recall_pp": "Built-up recall (pp)", "delta_WaterBodies_recall_pp": "Water recall (pp)"})
        st.dataframe(changes.round(3), hide_index=True, width="stretch")
        selection = research_table("selection")
        st.write("The Egyptian checkpoint was selected using validation Macro F1. Validation loss was the secondary criterion.")
        selected = selection.frame.sort_values(["validation_macro_f1", "validation_loss"], ascending=[False, True])
        selected = selected.rename(columns={"experiment": "Experiment", "validation_macro_f1": "Validation Macro F1",
                                            "validation_loss": "Validation loss"})
        st.dataframe(selected, hide_index=True, width="stretch")
        provenance(selection)
    st.subheader("Learning curves")
    experiment = st.selectbox("Training history", list(MODELS), index=list(MODELS).index("E1"),
                              format_func=lambda key: f"{key} · {MODELS[key].title}")
    history = learning_history(experiment)
    if history.frame.empty:
        st.info("Add this experiment's training_history.csv from the V2 run to inspect its learning curves.")
    else:
        selector = st.radio("Learning view", ["Train and validation loss", "Validation Macro F1"],
                            horizontal=True, key="curve_selection")
        curves(history.frame, key="learning_curve", show_f1=selector == "Validation Macro F1")
        if history.source == "Executed notebook":
            st.caption("The stored log shows the epochs visible in the executed notebook at its printed precision.")
    provenance(history)
    st.caption("Use the per-class evaluation under Model Performance to inspect error types and class support.")

def render():
    st.title("Analytics Dashboard")
    st.write("Explore dataset coverage, held-out model performance and controlled research experiments.")
    sections = dict(zip(("Dataset Analysis", "Model Performance", "Research Experiments"),
                        (dataset_analysis, performance, research), strict=True))
    for tab, view in zip(st.tabs(list(sections), key="analysis_subpage", on_change="rerun"), sections.values(), strict=True):
        if tab.open:
            with tab:
                view()
