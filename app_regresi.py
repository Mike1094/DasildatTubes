import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import glob

st.set_page_config(
    page_title="Prediksi Jumlah Penumpang (Regresi)",
    page_icon="✈️",
    layout="wide"
)

# =============================
# DEFINISI KATEGORI FITUR
# =============================

OPERATING_AIRLINES = [
    "Aer Lingus", "Aeromexico", "Air Berlin", "Air Canada ",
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

ACTIVITY_TYPES = ["Deplaned", "Enplaned", "Thru / Transit"]

PRICE_CATEGORIES = ["Low Fare", "Other"]

# Nama kolom one-hot sesuai model (drop_first=True) - 92 fitur
FEATURE_NAMES_ENCODED = [
    "Operating Airline_Aer Lingus", "Operating Airline_Aeromexico",
    "Operating Airline_Air Berlin", "Operating Airline_Air Canada ",
    "Operating Airline_Air Canada Jazz", "Operating Airline_Air China",
    "Operating Airline_Air France", "Operating Airline_Air India Limited",
    "Operating Airline_Air New Zealand", "Operating Airline_AirTran Airways",
    "Operating Airline_Alaska Airlines", "Operating Airline_All Nippon Airways",
    "Operating Airline_Allegiant Air", "Operating Airline_American Airlines",
    "Operating Airline_American Eagle Airlines", "Operating Airline_Ameriflight",
    "Operating Airline_Asiana Airlines", "Operating Airline_Atlantic Southeast Airlines",
    "Operating Airline_Atlas Air, Inc", "Operating Airline_BelAir Airlines",
    "Operating Airline_Boeing Company", "Operating Airline_British Airways",
    "Operating Airline_COPA Airlines, Inc.", "Operating Airline_Cathay Pacific",
    "Operating Airline_China Airlines", "Operating Airline_China Eastern",
    "Operating Airline_China Southern", "Operating Airline_Compass Airlines",
    "Operating Airline_Delta Air Lines", "Operating Airline_EVA Airways",
    "Operating Airline_Emirates ", "Operating Airline_Etihad Airways",
    "Operating Airline_Evergreen International Airlines",
    "Operating Airline_ExpressJet Airlines", "Operating Airline_Frontier Airlines",
    "Operating Airline_Hawaiian Airlines", "Operating Airline_Horizon Air ",
    "Operating Airline_Icelandair", "Operating Airline_Independence Air",
    "Operating Airline_Japan Airlines", "Operating Airline_Jet Airways",
    "Operating Airline_JetBlue Airways ", "Operating Airline_KLM Royal Dutch Airlines",
    "Operating Airline_Korean Air Lines", "Operating Airline_LAN Peru",
    "Operating Airline_Lufthansa German Airlines", "Operating Airline_Mesa Airlines",
    "Operating Airline_Mesaba Airlines", "Operating Airline_Mexicana Airlines",
    "Operating Airline_Miami Air International", "Operating Airline_Midwest Airlines",
    "Operating Airline_Northwest Airlines", "Operating Airline_Pacific Aviation",
    "Operating Airline_Philippine Airlines", "Operating Airline_Qantas Airways",
    "Operating Airline_Republic Airlines", "Operating Airline_SAS Airlines",
    "Operating Airline_Servisair", "Operating Airline_Singapore Airlines",
    "Operating Airline_SkyWest Airlines", "Operating Airline_Southwest Airlines",
    "Operating Airline_Spirit Airlines", "Operating Airline_Sun Country Airlines",
    "Operating Airline_Swiss International", "Operating Airline_Swissport USA",
    "Operating Airline_TACA", "Operating Airline_Turkish Airlines",
    "Operating Airline_US Airways", "Operating Airline_United Airlines",
    "Operating Airline_United Airlines - Pre 07/01/2013",
    "Operating Airline_Virgin America", "Operating Airline_Virgin Atlantic",
    "Operating Airline_WestJet Airlines", "Operating Airline_World Airways",
    "Operating Airline_XL Airways France", "Operating Airline_Xtra Airways",
    "GEO Summary_International",
    "GEO Region_Australia / Oceania", "GEO Region_Canada",
    "GEO Region_Central America", "GEO Region_Europe",
    "GEO Region_Mexico", "GEO Region_Middle East",
    "GEO Region_South America", "GEO Region_US",
    "Terminal_Other", "Terminal_Terminal 1",
    "Terminal_Terminal 2", "Terminal_Terminal 3",
    "Activity Type Code_Enplaned", "Activity Type Code_Thru / Transit",
    "Price Category Code_Other"
]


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


def encode_input(airline, geo_summary, geo_region, terminal, activity_type, price_category):
    """Melakukan one-hot encoding manual sesuai format model (drop_first)."""
    data = {col: 0 for col in FEATURE_NAMES_ENCODED}

    # Operating Airline (drop_first: yang pertama secara alfabet tidak punya kolom)
    col_airline = f"Operating Airline_{airline}"
    if col_airline in data:
        data[col_airline] = 1

    # GEO Summary (drop_first: 'Domestic' di-drop)
    if geo_summary == "International":
        data["GEO Summary_International"] = 1

    # GEO Region (drop_first: 'Asia' di-drop)
    col_region = f"GEO Region_{geo_region}"
    if col_region in data:
        data[col_region] = 1

    # Terminal (drop_first: 'International' di-drop)
    col_terminal = f"Terminal_{terminal}"
    if col_terminal in data:
        data[col_terminal] = 1

    # Activity Type Code (drop_first: 'Deplaned' di-drop)
    col_activity = f"Activity Type Code_{activity_type}"
    if col_activity in data:
        data[col_activity] = 1

    # Price Category Code (drop_first: 'Low Fare' di-drop)
    col_price = f"Price Category Code_{price_category}"
    if col_price in data:
        data[col_price] = 1

    return pd.DataFrame([data])[FEATURE_NAMES_ENCODED]


def read_uploaded_file(uploaded_file):
    file_name = uploaded_file.name.lower()
    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Format file tidak didukung. Gunakan CSV atau Excel.")


def encode_batch(df):
    """One-hot encoding untuk batch data dari CSV/Excel."""
    required_cols = ['Operating Airline', 'GEO Summary', 'GEO Region', 'Terminal',
                     'Activity Type Code', 'Price Category Code']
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
            str(row['Activity Type Code']),
            str(row['Price Category Code'])
        )
        encoded_rows.append(encoded_row)

    return pd.concat(encoded_rows, ignore_index=True)


# =============================
# UI
# =============================

st.title("✈️ Prediksi Jumlah Penumpang (Regresi)")
st.write(
    "Aplikasi ini memprediksi **Jumlah Penumpang (Passenger Count)** "
    "berdasarkan informasi penerbangan menggunakan model regresi."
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
    st.sidebar.success(f"✅ Model aktif: {selected_model_name}")
    st.sidebar.info(f"Tipe: {model_type}\nJumlah fitur: {n_features}")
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
        activity_type = st.selectbox("Activity Type Code", ACTIVITY_TYPES)
        price_category = st.selectbox("Price Category Code", PRICE_CATEGORIES)

    st.subheader("Data yang Dimasukkan")
    input_summary = pd.DataFrame([{
        "Operating Airline": airline,
        "GEO Summary": geo_summary,
        "GEO Region": geo_region,
        "Terminal": terminal,
        "Activity Type Code": activity_type,
        "Price Category Code": price_category
    }])
    st.dataframe(input_summary, use_container_width=True)

    if st.button("🔍 Prediksi Jumlah Penumpang"):
        try:
            input_encoded = encode_input(airline, geo_summary, geo_region,
                                          terminal, activity_type, price_category)
            prediction = model.predict(input_encoded)[0]

            st.subheader("📊 Hasil Prediksi")
            st.success(f"Prediksi Jumlah Penumpang: **{prediction:,.2f}**")

            # Tampilkan detail
            st.info(
                f"Model: {selected_model_name} ({model_type})\n\n"
                f"Input: {airline} | {geo_summary} | {geo_region} | {terminal} | "
                f"{activity_type} | {price_category}"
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
        "**GEO Region**, **Terminal**, **Activity Type Code**, **Price Category Code**."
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
                             'Terminal', 'Activity Type Code', 'Price Category Code']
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
                            input_encoded = encode_batch(df)
                            predictions = model.predict(input_encoded)

                        result_df = df.copy()
                        result_df["Predicted Passenger Count"] = predictions

                        st.subheader("📊 Hasil Prediksi")
                        st.write(f"Model yang digunakan: **{selected_model_name}**")
                        st.dataframe(result_df, use_container_width=True)

                        # Statistik
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Rata-rata", f"{predictions.mean():,.2f}")
                        with col2:
                            st.metric("Minimum", f"{predictions.min():,.2f}")
                        with col3:
                            st.metric("Maksimum", f"{predictions.max():,.2f}")

                        csv_result = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download Hasil Prediksi",
                            data=csv_result,
                            file_name="hasil_prediksi_regresi_penumpang.csv",
                            mime="text/csv"
                        )

                    except Exception as e:
                        st.error(f"Terjadi error saat prediksi: {e}")

        except Exception as e:
            st.error(f"File gagal dibaca: {e}")
