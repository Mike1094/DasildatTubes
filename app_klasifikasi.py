import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import glob

st.set_page_config(
    page_title="Prediksi Kategori Harga (Klasifikasi)",
    page_icon="🏷️",
    layout="wide"
)

# =============================
# DEFINISI KATEGORI FITUR
# =============================

OPERATING_AIRLINES = [
    "ATA Airlines", "Aer Lingus", "Aeromexico", "Air Berlin", "Air Canada ",
    "Air Canada Jazz", "Air China", "Air France", "Air India Limited",
    "Air New Zealand", "AirTran Airways", "Alaska Airlines",
    "All Nippon Airways", "Allegiant Air", "American Airlines",
    "American Eagle Airlines", "Ameriflight", "Asiana Airlines",
    "Atlantic Southeast Airlines", "Atlas Air, Inc", "BelAir Airlines",
    "Boeing Company", "British Airways", "COPA Airlines, Inc.",
    "Cathay Pacific", "China Airlines", "China Eastern", "China Southern",
    "Compass Airlines", "Delta Air Lines", "EVA Airways", "Emirates ",
    "Etihad Airways", "Evergreen International Airlines",
    "ExpressJet Airlines", "Frontier Airlines", "Hawaiian Airlines",
    "Horizon Air ", "Icelandair", "Independence Air", "Japan Airlines",
    "Jet Airways", "JetBlue Airways ", "KLM Royal Dutch Airlines",
    "Korean Air Lines", "LAN Peru", "Lufthansa German Airlines",
    "Mesa Airlines", "Mesaba Airlines", "Mexicana Airlines",
    "Miami Air International", "Midwest Airlines", "Northwest Airlines",
    "Pacific Aviation", "Philippine Airlines", "Qantas Airways",
    "Republic Airlines", "SAS Airlines", "Servisair",
    "Singapore Airlines", "SkyWest Airlines", "Southwest Airlines",
    "Spirit Airlines", "Sun Country Airlines", "Swiss International",
    "Swissport USA", "TACA", "Turkish Airlines", "US Airways",
    "United Airlines", "United Airlines - Pre 07/01/2013",
    "Virgin America", "Virgin Atlantic", "WestJet Airlines",
    "World Airways", "XL Airways France", "Xtra Airways"
]

GEO_SUMMARIES = ["Domestic", "International"]

GEO_REGIONS = [
    "Asia", "Australia / Oceania", "Canada", "Central America",
    "Europe", "Mexico", "Middle East", "South America", "US"
]

TERMINALS = [
    "International", "Other", "Terminal 1", "Terminal 2", "Terminal 3"
]

# =============================
# FITUR ONE-HOT ENCODED
# =============================

# Semua kolom airline one-hot (77 airlines, terurut alfabetis)
ALL_AIRLINE_COLS = [f"Operating Airline_{a}" for a in OPERATING_AIRLINES]

# Versi drop_first=True (90 fitur) - untuk model NN (MLPClassifier)
# drop_first menghilangkan kategori pertama secara alfabet dari setiap fitur
FEATURE_NAMES_DROP_FIRST = (
    ALL_AIRLINE_COLS[1:]  # drop 'ATA Airlines' (pertama secara alfabet)
    + ["GEO Summary_International"]  # drop 'Domestic'
    + [f"GEO Region_{r}" for r in GEO_REGIONS[1:]]  # drop 'Asia'
    + [f"Terminal_{t}" for t in TERMINALS[1:]]  # drop 'International'
    + ["Passenger Count"]
)

# Versi tanpa drop_first (94 fitur) - untuk model SVM (BaggingClassifier)
FEATURE_NAMES_FULL = (
    ALL_AIRLINE_COLS
    + [f"GEO Summary_{g}" for g in GEO_SUMMARIES]
    + [f"GEO Region_{r}" for r in GEO_REGIONS]
    + [f"Terminal_{t}" for t in TERMINALS]
    + ["Passenger Count"]
)


def get_model_files():
    """Mencari semua file model .joblib dan .pkl di folder model."""
    model_folder = "model"
    joblib_files = glob.glob(os.path.join(model_folder, "*.joblib"))
    pkl_files = glob.glob(os.path.join(model_folder, "*.pkl"))
    return joblib_files + pkl_files


@st.cache_resource
def load_model(model_path):
    model = joblib.load(model_path)
    return model


def get_feature_list(model):
    """Menentukan daftar fitur berdasarkan jumlah fitur model."""
    n_features = getattr(model, "n_features_in_", None)
    if n_features == 90:
        return FEATURE_NAMES_DROP_FIRST, True
    elif n_features == 94:
        return FEATURE_NAMES_FULL, False
    else:
        # Default: coba full dulu, fallback ke drop_first
        return FEATURE_NAMES_FULL, False


def encode_input(airline, geo_summary, geo_region, terminal, passenger_count, drop_first=True):
    """Melakukan one-hot encoding manual."""
    feature_list = FEATURE_NAMES_DROP_FIRST if drop_first else FEATURE_NAMES_FULL
    data = {col: 0 for col in feature_list}

    # Operating Airline
    col_airline = f"Operating Airline_{airline}"
    if col_airline in data:
        data[col_airline] = 1

    # GEO Summary
    if drop_first:
        if geo_summary == "International":
            data["GEO Summary_International"] = 1
    else:
        col_geo = f"GEO Summary_{geo_summary}"
        if col_geo in data:
            data[col_geo] = 1

    # GEO Region
    col_region = f"GEO Region_{geo_region}"
    if col_region in data:
        data[col_region] = 1

    # Terminal
    col_terminal = f"Terminal_{terminal}"
    if col_terminal in data:
        data[col_terminal] = 1

    # Passenger Count (numerik)
    data["Passenger Count"] = passenger_count

    return pd.DataFrame([data])[feature_list]


def predict_label(prediction):
    """Mengembalikan label prediksi."""
    if prediction == "Low Fare":
        return "Low Fare (Harga Rendah)"
    elif prediction == "Other":
        return "Other (Lainnya)"
    else:
        return str(prediction)


def read_uploaded_file(uploaded_file):
    file_name = uploaded_file.name.lower()
    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Format file tidak didukung. Gunakan CSV atau Excel.")


def encode_batch(df, drop_first=True):
    """One-hot encoding untuk batch data dari CSV/Excel."""
    required_cols = ['Operating Airline', 'GEO Summary', 'GEO Region', 'Terminal',
                     'Passenger Count']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan: {missing}")

    encoded_rows = []
    for _, row in df.iterrows():
        encoded_row = encode_input(
            str(row['Operating Airline']),
            str(row['GEO Summary']),
            str(row['GEO Region']),
            str(row['Terminal']),
            float(row['Passenger Count']),
            drop_first=drop_first
        )
        encoded_rows.append(encoded_row)

    return pd.concat(encoded_rows, ignore_index=True)


# =============================
# UI
# =============================

st.title("🏷️ Prediksi Kategori Harga (Klasifikasi)")
st.write(
    "Aplikasi ini memprediksi **Price Category Code** (Low Fare / Other) "
    "berdasarkan informasi penerbangan menggunakan model klasifikasi."
)

# =============================
# PILIH MODEL DI SIDEBAR
# =============================

st.sidebar.header("⚙️ Pengaturan Model")

model_files = get_model_files()

if len(model_files) == 0:
    st.error("Belum ada file model di folder `model/`.")
    st.stop()

model_names = [os.path.basename(f) for f in model_files]

selected_model_name = st.sidebar.selectbox(
    "Pilih model machine learning",
    model_names
)

selected_model_path = model_files[model_names.index(selected_model_name)]

try:
    model = load_model(selected_model_path)
    model_type = type(model).__name__
    n_features = getattr(model, "n_features_in_", "N/A")
    feature_list, use_drop_first = get_feature_list(model)

    st.sidebar.success(f"✅ Model aktif: {selected_model_name}")
    st.sidebar.info(
        f"Tipe: {model_type}\n"
        f"Jumlah fitur: {n_features}\n"
        f"Encoding: {'drop_first' if use_drop_first else 'full one-hot'}"
    )
except Exception as e:
    st.sidebar.error(f"❌ Model gagal dimuat: {e}")
    st.stop()

# Sidebar menu
menu = st.sidebar.radio(
    "Pilih Menu",
    ["Prediksi Manual", "Prediksi CSV/Excel"]
)

# =============================
# MENU 1: PREDIKSI MANUAL
# =============================

if menu == "Prediksi Manual":
    st.header("📝 Input Data Manual")
    st.write("Masukkan informasi penerbangan di bawah ini.")

    col1, col2 = st.columns(2)

    with col1:
        airline = st.selectbox("Operating Airline", OPERATING_AIRLINES)
        geo_summary = st.selectbox("GEO Summary", GEO_SUMMARIES)
        geo_region = st.selectbox("GEO Region", GEO_REGIONS)

    with col2:
        terminal = st.selectbox("Terminal", TERMINALS)
        passenger_count = st.number_input(
            "Passenger Count",
            min_value=0,
            value=100,
            step=1
        )

    st.subheader("Data yang Dimasukkan")
    input_summary = pd.DataFrame([{
        "Operating Airline": airline,
        "GEO Summary": geo_summary,
        "GEO Region": geo_region,
        "Terminal": terminal,
        "Passenger Count": passenger_count
    }])
    st.dataframe(input_summary, use_container_width=True)

    if st.button("🔍 Prediksi Kategori Harga"):
        try:
            input_encoded = encode_input(airline, geo_summary, geo_region,
                                          terminal, passenger_count,
                                          drop_first=use_drop_first)
            prediction = model.predict(input_encoded)[0]
            prediction_label = predict_label(prediction)

            st.subheader("📊 Hasil Prediksi")
            st.success(f"Prediksi Kategori Harga: **{prediction_label}**")

            # Probabilitas
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_encoded)[0]

                if hasattr(model, "classes_"):
                    class_names = [predict_label(cls) for cls in model.classes_]
                else:
                    class_names = [f"Class {i}" for i in range(len(proba))]

                proba_df = pd.DataFrame({
                    "Kelas": class_names,
                    "Probabilitas": proba
                })

                st.subheader("📈 Probabilitas Prediksi")
                st.dataframe(proba_df, use_container_width=True)

                # Bar chart
                st.bar_chart(proba_df.set_index("Kelas"))

            st.info(
                f"Model: {selected_model_name} ({model_type})\n\n"
                f"Input: {airline} | {geo_summary} | {geo_region} | {terminal} | "
                f"Passenger Count: {passenger_count}"
            )

        except Exception as e:
            st.error(f"Terjadi error saat prediksi: {e}")


# =============================
# MENU 2: PREDIKSI CSV/EXCEL
# =============================

elif menu == "Prediksi CSV/Excel":
    st.header("📂 Prediksi Banyak Data dari CSV/Excel")
    st.write(
        "Upload file data uji dalam format CSV atau Excel. "
        "File harus memiliki kolom: **Operating Airline**, **GEO Summary**, "
        "**GEO Region**, **Terminal**, **Passenger Count**."
    )

    uploaded_file = st.file_uploader(
        "Upload file CSV atau Excel",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:
        try:
            df = read_uploaded_file(uploaded_file)

            st.subheader("Preview Data Uji")
            st.dataframe(df.head(), use_container_width=True)
            st.write(f"Jumlah data: {df.shape[0]} baris, {df.shape[1]} kolom")

            required_cols = ['Operating Airline', 'GEO Summary', 'GEO Region',
                             'Terminal', 'Passenger Count']
            missing_cols = [c for c in required_cols if c not in df.columns]

            if missing_cols:
                st.error("Kolom pada file belum sesuai dengan fitur yang dibutuhkan model.")
                st.write("Kolom yang belum ada:", missing_cols)
                st.write("Kolom yang harus ada:", required_cols)
            else:
                st.success("✅ Format data sudah sesuai. Data siap diprediksi.")

                if st.button("🔍 Prediksi Data CSV/Excel"):
                    try:
                        with st.spinner("Sedang memproses prediksi..."):
                            input_encoded = encode_batch(df, drop_first=use_drop_first)
                            predictions = model.predict(input_encoded)

                        result_df = df.copy()
                        result_df["Predicted Price Category"] = predictions
                        result_df["Predicted Label"] = [
                            predict_label(pred) for pred in predictions
                        ]

                        if hasattr(model, "predict_proba"):
                            probabilities = model.predict_proba(input_encoded)
                            if hasattr(model, "classes_"):
                                for i, cls in enumerate(model.classes_):
                                    result_df[f"Prob_{cls}"] = probabilities[:, i]

                        st.subheader("📊 Hasil Prediksi")
                        st.write(f"Model yang digunakan: **{selected_model_name}**")
                        st.dataframe(result_df, use_container_width=True)

                        # Statistik
                        pred_counts = pd.Series(predictions).value_counts()
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Low Fare",
                                      int(pred_counts.get("Low Fare", 0)))
                        with col2:
                            st.metric("Other",
                                      int(pred_counts.get("Other", 0)))

                        csv_result = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Hasil Prediksi",
                            data=csv_result,
                            file_name="hasil_prediksi_klasifikasi_harga.csv",
                            mime="text/csv"
                        )

                    except Exception as e:
                        st.error(f"Terjadi error saat prediksi: {e}")

        except Exception as e:
            st.error(f"File gagal dibaca: {e}")
