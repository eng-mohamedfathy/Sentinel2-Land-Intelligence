import streamlit as st

TEAM = [
    "Mohamed Masoud Saleh Masoud",
    "Mohamed Nasser Elden Abdelfattah Ahmed Alam",
    "Mohamed Elshahat Rizk Jafar",
    "Menna Allah Mahmoud Ali Abdelrazek",
    "Ahmed Hossam Mohamed AlAnany",
]

def render():
    st.title("About the project")
    st.write("The **Sentinel-2 Land Intelligence Platform** helps users identify the dominant land cover "
             "in a satellite image patch and inspect how the corresponding models were evaluated.")
    overview, people = st.columns([1.45, 1], gap="large")
    with overview:
        st.subheader("Methodology")
        st.write("Land-cover maps help describe agriculture, water, natural surfaces and development. "
                 "The project trains and evaluates models on labeled Sentinel-2 patches, then routes an image "
                 "to a checkpoint based on the chosen class system and verified input type.")
        st.write("EuroSAT provides paired RGB and multispectral views. The Egyptian dataset adds a four-class task, "
                 "scene-disjoint splits and experiments on geographic transfer and class imbalance.")
        st.markdown("**Data sources**")
        st.markdown("[EuroSAT project](https://github.com/phelber/EuroSAT) · "
                    "[Copernicus Sentinel-2](https://dataspace.copernicus.eu/) · "
                    "[ESA WorldCover](https://esa-worldcover.org/)")
        st.markdown("**Technology**")
        st.write("Streamlit, PyTorch, Torchvision, Pillow, Rasterio, Pandas and Plotly.")
    with people:
        with st.container(border=True):
            st.subheader("DEPI · NHA-5-305")
            st.markdown("**Supervisor**  \nEng. Eslam Elready")
            st.markdown("**Project leader**  \nMohamed Fathy Elsayed Youssef")
            st.markdown("**Team members**")
            for name in TEAM:
                st.write(name)
    with st.expander("Scientific limitations and future work"):
        st.markdown("""
- The Egyptian reference labels were generated automatically. They lack comprehensive human verification.
- Desert dominates the Egyptian sample set. Minority classes have less test support.
- Reported metrics describe the evaluated test splits. Geographic and temporal generalization and independent external evaluation need further study.
- Predictions cover the classes of the selected system only. Uncalibrated scores do not guarantee correctness.
- RGB and multispectral inputs use distinct preprocessing. Multispectral use requires verified bands and encoding.
- Future work includes expert-verified reference labels, broader external validation and calibration.
""")
