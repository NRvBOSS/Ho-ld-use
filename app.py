"""Streamlit interfeysi: mənzil xüsusiyyətlərini daxil et, təxmini elan qiymətini gör.

İşə salmaq (əvvəlcə src/train.py işləməlidir):
    streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR = Path(__file__).resolve().parent / "models"

st.set_page_config(page_title="Bakı mənzil qiyməti proqnozu", page_icon="🏢")


@st.cache_resource
def load_artifacts():
    meta = json.loads((MODELS_DIR / "meta.json").read_text(encoding="utf-8"))
    models = {name: joblib.load(MODELS_DIR / file) for name, file in meta["model_files"].items()}
    return meta, models


if not (MODELS_DIR / "meta.json").exists():
    st.error("Model tapılmadı. Əvvəlcə terminalda `python src/train.py` əmrini işlət.")
    st.stop()

meta, models = load_artifacts()
opt = meta["options"]
rng = meta["ranges"]

st.title("🏢 Bakı mənzil qiyməti proqnozu")
st.caption(
    "Model bina.az elanlarının (9 noyabr 2023) üzərində öyrədilib. Nəticə təxmini "
    "**elan qiymətidir**, real satış qiyməti deyil."
)

model_names = list(models.keys())
model_name = st.sidebar.selectbox(
    "Model", model_names, index=model_names.index(meta["best_model"])
)
st.sidebar.caption(f"Test dəstində ən yaxşı model (RMSE): {meta['best_model']}")

col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Sahə (m²)", min_value=float(rng["area"][0]),
                           max_value=float(rng["area"][1]), value=65.0, step=1.0)
    rooms = st.number_input("Otaq sayı", min_value=int(rng["room_number"][0]),
                            max_value=int(rng["room_number"][1]), value=2, step=1)
    floor_no = st.number_input("Mənzilin mərtəbəsi", min_value=1, max_value=int(rng["total_floors"][1]),
                               value=5, step=1)
    total_floors = st.number_input("Binanın mərtəbə sayı", min_value=1,
                                   max_value=int(rng["total_floors"][1]), value=9, step=1)
with col2:
    category = st.selectbox("Tikili növü", opt["category"])
    location = st.selectbox("Məkan (metro / rayon / qəsəbə)", opt["location"])
    title_deed = st.selectbox("Çıxarış (kupça)", opt["title_deed"])
    repair = st.selectbox("Təmir", opt["repair"] + ["bilinmir"])
    mortgage = st.selectbox("İpoteka", opt["mortgage"])

if st.button("Qiyməti proqnozlaşdır", type="primary"):
    if floor_no > total_floors:
        st.error("Mənzilin mərtəbəsi binanın mərtəbə sayından çox ola bilməz.")
        st.stop()

    row = pd.DataFrame([{
        "area": float(area),
        "room_number": float(rooms),
        "floor_no": float(floor_no),
        "total_floors": float(total_floors),
        "category": category,
        "location": location,
        "title_deed": title_deed,
        "repair": np.nan if repair == "bilinmir" else repair,
        "mortgage": mortgage,
    }])[meta["features"]]
    for col in ["category", "location", "title_deed", "repair", "mortgage"]:
        row[col] = row[col].astype(object)

    price = float(models[model_name].predict(row)[0])
    if price <= 0:
        st.warning("Bu model bu parametrlər üçün məntiqli qiymət verə bilmədi (mənfi nəticə). "
                   "Başqa model seçməyi yoxla.")
    else:
        mae = next(m["MAE"] for m in meta["metrics"] if m["model"] == model_name)
        st.metric("Təxmini elan qiyməti", f"{price:,.0f} AZN".replace(",", " "))
        st.write(f"Təxmini 1 m² qiyməti: **{price / area:,.0f} AZN/m²**".replace(",", " "))
        st.caption(
            f"Seçilmiş modelin test dəstindəki orta mütləq xətası (MAE) təxminən "
            f"{mae:,.0f} AZN-dir. Nəticə yalnız orientir üçündür.".replace(",", " ")
        )
