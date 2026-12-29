
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO

# =====================================================
# FLOODGUARD 2.1
# Smart Campus Flood Monitoring System
# Euler | Heun | RK4 | Newton-Raphson
# =====================================================

st.set_page_config(
    page_title="FLOODGUARD",
    page_icon="🌊",
    layout="wide"
)

# ======================= DESIGN =======================

st.markdown("""
<style>
.stApp {
    background-color: #F7FBFF;
    color: #203653;
}
.block-container {
    max-width: 1400px;
    padding-top: 1.5rem;
}
section[data-testid="stSidebar"] {
    background-color: white;
    border-right: 1px solid #E2EDF7;
}
.hero {
    background: linear-gradient(120deg,#FFFFFF,#E7F5FF);
    border: 1px solid #DCEBFA;
    border-radius: 22px;
    padding: 25px;
    margin-bottom: 20px;
}
.hero h1 {
    color: #173B68;
    font-size: 38px;
    font-weight: 850;
}
.hero p {
    color: #64809C;
}
.status-safe {
    background: #E7F8EE;
    color: #167443;
    padding: 15px;
    border-radius: 13px;
    font-weight: bold;
}
.status-watch {
    background: #FFF5D9;
    color: #956200;
    padding: 15px;
    border-radius: 13px;
    font-weight: bold;
}
.status-alert {
    background: #FFF0E5;
    color: #B45309;
    padding: 15px;
    border-radius: 13px;
    font-weight: bold;
}
.status-danger {
    background: #FFE8E8;
    color: #B42318;
    padding: 15px;
    border-radius: 13px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ======================= SIDEBAR ======================

st.sidebar.markdown("# 🌊 FLOODGUARD")
st.sidebar.caption("Smart Campus Flood Monitoring System")

page = st.sidebar.radio(
    "MENU",
    [
        "Overview",
        "Input Data",
        "Simulation",
        "Analysis",
        "Export Excel",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Parameter DAS")

C = st.sidebar.number_input(
    "Koefisien Limpasan (C)",
    min_value=0.01,
    max_value=1.0,
    value=0.95
)

Ac = st.sidebar.number_input(
    "Luas DAS (m²)",
    min_value=1.0,
    value=1000.0
)

Ag = st.sidebar.number_input(
    "Luas Genangan (m²)",
    min_value=1.0,
    value=100.0
)

k_out = st.sidebar.number_input(
    "Parameter Drainase (m²/s)",
    min_value=0.0,
    value=0.0,
    format="%.7f"
)

h0_cm = st.sidebar.number_input(
    "Tinggi Awal Genangan (cm)",
    min_value=0.0,
    value=0.0
)

st.sidebar.divider()
st.sidebar.markdown("### 🚦 Batas Peringatan")

watch = st.sidebar.number_input(
    "Waspada (cm)", min_value=0.1, value=5.0
)

alert = st.sidebar.number_input(
    "Siaga (cm)", min_value=0.2, value=10.0
)

danger = st.sidebar.number_input(
    "Bahaya (cm)", min_value=0.3, value=15.0
)

dt = st.sidebar.selectbox(
    "Interval waktu (detik)",
    [10, 30, 60, 120],
    index=2
)

if not watch < alert < danger:
    st.error("Urutan batas harus Waspada < Siaga < Bahaya.")
    st.stop()

# ======================= HEADER ======================

st.markdown("""
<div class="hero">
    <h1>🌊 FLOODGUARD</h1>
    <p>Smart Campus Flood Monitoring System</p>
    <p>Simulasi dan Prediksi Genangan Area Parkir Kampus
    Berbasis Metode Numerik</p>
</div>
""", unsafe_allow_html=True)

# ======================= DATA HUJAN ===================

st.subheader("📥 Input Data Curah Hujan")

uploaded = st.file_uploader(
    "Upload file CSV curah hujan",
    type=["csv"]
)

if uploaded is not None:
    rain = pd.read_csv(uploaded)

    if not {"time_min", "rainfall_mm_h"}.issubset(rain.columns):
        st.error(
            "CSV harus memiliki kolom "
            "time_min dan rainfall_mm_h."
        )
        st.stop()

    rain = rain[
        ["time_min", "rainfall_mm_h"]
    ].dropna().sort_values("time_min")

else:
    st.info(
        "Menggunakan data latihan sementara. "
        "Ganti dengan data DAS kelompok setelah tersedia."
    )

    rain = pd.DataFrame({
        "time_min": [0, 5, 10, 15, 20, 25, 30],
        "rainfall_mm_h": [10, 20, 30, 30, 20, 10, 0]
    })

if len(rain) < 2:
    st.error("Data minimal harus memiliki dua baris.")
    st.stop()

rain = rain.astype(float)

if (
    not np.isfinite(rain.to_numpy()).all()
    or (rain["time_min"] < 0).any()
    or (rain["rainfall_mm_h"] < 0).any()
    or rain["time_min"].duplicated().any()
    or rain["time_min"].iloc[-1] <= 0
):
    st.error("Data hujan tidak valid. Periksa kembali CSV.")
    st.stop()

rain_time = rain["time_min"].to_numpy()
rain_value = rain["rainfall_mm_h"].to_numpy()
duration = rain_time[-1]

# ======================= MODEL MATEMATIKA =============

def rainfall(t):
    return np.interp(t / 60, rain_time, rain_value)


def f(t, h):
    intensity = rainfall(t) / (1000 * 3600)
    Qin = C * intensity * Ac
    Qout = k_out * max(h, 0)
    return (Qin - Qout) / Ag

# ======================= METODE EULER =================

def euler(t, h, step):
    return max(0, h + step * f(t, h))

# ======================= METODE HEUN ==================

def heun(t, h, step):
    k1 = f(t, h)
    predictor = max(0, h + step * k1)
    k2 = f(t + step, predictor)

    return max(
        0,
        h + step * (k1 + k2) / 2
    )

# ======================= METODE RK4 ===================

def rk4(t, h, step):
    k1 = f(t, h)

    k2 = f(
        t + step / 2,
        max(0, h + step * k1 / 2)
    )

    k3 = f(
        t + step / 2,
        max(0, h + step * k2 / 2)
    )

    k4 = f(
        t + step,
        max(0, h + step * k3)
    )

    result = h + step * (
        k1 + 2*k2 + 2*k3 + k4
    ) / 6

    return max(0, result)

# ======================= SIMULASI =====================

times = np.arange(
    0,
    duration * 60,
    dt,
    dtype=float
)

if len(times) == 0 or times[-1] < duration * 60:
    times = np.append(times, duration * 60)

times_min = times / 60

methods = {
    "Euler": euler,
    "Heun": heun,
    "RK4": rk4
}

results = {}

for name, method in methods.items():

    heights = [h0_cm / 100]

    for i in range(len(times) - 1):

        step = times[i + 1] - times[i]

        new_h = method(
            times[i],
            heights[-1],
            step
        )

        heights.append(new_h)

    results[name] = np.array(heights) * 100

# ======================= STATUS GENANGAN ==============

def get_status(h):

    if h < watch:
        return "AMAN", "status-safe"

    elif h < alert:
        return "WASPADA", "status-watch"

    elif h < danger:
        return "SIAGA", "status-alert"

    else:
        return "BAHAYA", "status-danger"


level = results["RK4"][-1]
status, status_class = get_status(level)

# ======================= NEWTON RAPHSON ===============

def newton_raphson(time, height, threshold):

    rows = []

    crossing = np.where(
        (height[:-1] < threshold) &
        (height[1:] >= threshold)
    )[0]

    if len(crossing) == 0:

        if height[0] >= threshold:
            return time[0], 0, pd.DataFrame()

        return None, 0, pd.DataFrame([{
            "Keterangan": "Ambang belum tercapai"
        }])

    i = crossing[0]

    t0 = time[i]
    t1 = time[i + 1]
    h0_local = height[i]
    h1 = height[i + 1]

    slope = (h1 - h0_local) / (t1 - t0)

    if abs(slope) < 1e-12:
        return None, 0, pd.DataFrame()

    def func(t):
        return h0_local + slope * (t - t0) - threshold

    t = (t0 + t1) / 2

    for n in range(1, 51):

        f_value = func(t)
        derivative = slope
        t_new = t - f_value / derivative
        error = abs(t_new - t)

        rows.append({
            "Iterasi": n,
            "x_n (menit)": t,
            "f(x_n) (cm)": f_value,
            "f'(x_n) (cm/menit)": derivative,
            "x_(n+1) (menit)": t_new,
            "Error": error
        })

        if error < 1e-8:
            return t_new, n, pd.DataFrame(rows)

        t = t_new

    return t, 50, pd.DataFrame(rows)


threshold_time, iteration, newton_table = newton_raphson(
    times_min,
    results["RK4"],
    watch
)

# ======================= DATA EXCEL ===================

def build_excel():

    output = BytesIO()

    input_data = pd.DataFrame({
        "Parameter": [
            "Koefisien Limpasan (C)",
            "Luas DAS (m2)",
            "Luas Genangan (m2)",
            "Parameter Drainase (m2/s)",
            "Tinggi Awal (cm)",
            "Batas Waspada (cm)",
            "Batas Siaga (cm)",
            "Batas Bahaya (cm)",
            "Interval Waktu (detik)",
            "Durasi Simulasi (menit)"
        ],
        "Nilai": [
            C, Ac, Ag, k_out, h0_cm,
            watch, alert, danger, dt, duration
        ]
    })

    comparison = pd.DataFrame({
        "Waktu (menit)": times_min,
        "Euler (cm)": results["Euler"],
        "Heun (cm)": results["Heun"],
        "RK4 (cm)": results["RK4"]
    })

    details = {}

    for name in ["Euler", "Heun", "RK4"]:

        height_cm = results[name]
        height_m = height_cm / 100

        rainfall_values = np.array([
            rainfall(t) for t in times
        ])

        intensity = rainfall_values / (1000 * 3600)
        Qin = C * intensity * Ac
        Qout = k_out * np.maximum(height_m, 0)
        rate = (Qin - Qout) / Ag

        details[name] = pd.DataFrame({
            "Waktu (menit)": times_min,
            "Waktu (detik)": times,
            "Curah Hujan (mm/jam)": rainfall_values,
            "Tinggi Genangan (cm)": height_cm,
            "Qin (m3/s)": Qin,
            "Qout (m3/s)": Qout,
            "dh/dt (m/s)": rate
        })

    summary = pd.DataFrame({
        "Indikator": [
            "Tinggi Akhir Genangan (cm)",
            "Status Akhir",
            "Ambang Waspada (cm)",
            "Ambang Siaga (cm)",
            "Ambang Bahaya (cm)",
            "Waktu Mencapai Waspada (menit)",
            "Jumlah Iterasi Newton-Raphson"
        ],
        "Hasil": [
            level,
            status,
            watch,
            alert,
            danger,
            threshold_time if threshold_time is not None else "Belum tercapai",
            iteration
        ]
    })

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        input_data.to_excel(
            writer,
            sheet_name="Input Parameter",
            index=False
        )

        rain.to_excel(
            writer,
            sheet_name="Data Hujan",
            index=False
        )

        for name in ["Euler", "Heun", "RK4"]:
            details[name].to_excel(
                writer,
                sheet_name=name,
                index=False
            )

        newton_table.to_excel(
            writer,
            sheet_name="Newton-Raphson",
            index=False
        )

        comparison.to_excel(
            writer,
            sheet_name="Perbandingan",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="Ringkasan",
            index=False
        )

        from openpyxl.styles import Font, PatternFill, Alignment

        for sheet in writer.book.worksheets:

            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions

            for cell in sheet[1]:
                cell.font = Font(
                    bold=True,
                    color="FFFFFF"
                )
                cell.fill = PatternFill(
                    "solid",
                    fgColor="176CB6"
                )
                cell.alignment = Alignment(
                    horizontal="center"
                )

            for column in sheet.columns:
                max_length = max(
                    len(str(cell.value))
                    if cell.value is not None else 0
                    for cell in column
                )

                sheet.column_dimensions[
                    column[0].column_letter
                ].width = min(max_length + 3, 32)

    output.seek(0)
    return output.getvalue()

# ======================= OVERVIEW =====================

if page == "Overview":

    st.subheader("👀 Overview Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("💧 Tinggi Genangan", f"{level:.2f} cm")
    c2.metric("🌧️ Curah Hujan", f"{rainfall(times[-1]):.1f} mm/jam")
    c3.metric("🚦 Batas Waspada", f"{watch:.1f} cm")
    c4.metric("📡 Status", status)

    st.markdown(
        f'<div class="{status_class}">Status genangan: {status}</div>',
        unsafe_allow_html=True
    )

    st.subheader("📈 Grafik Tinggi Genangan")

    fig, ax = plt.subplots(figsize=(10, 4))

    for name, height in results.items():
        ax.plot(
            times_min,
            height,
            label=name,
            linewidth=2
        )

    ax.axhline(
        watch,
        linestyle="--",
        color="orange",
        label="Waspada"
    )

    ax.axhline(
        alert,
        linestyle=":",
        color="darkorange",
        label="Siaga"
    )

    ax.axhline(
        danger,
        linestyle="-.",
        color="red",
        label="Bahaya"
    )

    ax.set_xlabel("Waktu (menit)")
    ax.set_ylabel("Tinggi Genangan (cm)")
    ax.legend()
    ax.grid(alpha=0.25)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("⏱️ Prediksi Batas Ambang")

    if threshold_time is None:
        st.info("Batas Waspada belum tercapai dalam simulasi.")
    else:
        st.success(
            f"Perkiraan waktu mencapai {watch} cm: "
            f"{threshold_time:.3f} menit"
        )
        st.caption(
            f"Newton-Raphson: {iteration} iterasi."
        )

# ======================= INPUT DATA ==================

elif page == "Input Data":

    st.subheader("🗂️ Input Data DAS")

    st.markdown("### Parameter DAS")
    st.write(f"Koefisien limpasan: {C}")
    st.write(f"Luas DAS: {Ac} m²")
    st.write(f"Luas genangan: {Ag} m²")
    st.write(f"Parameter drainase: {k_out} m²/s")

    st.markdown("### Data Curah Hujan")
    st.dataframe(rain, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(
        rain_time,
        rain_value,
        marker="o"
    )
    ax.set_xlabel("Waktu (menit)")
    ax.set_ylabel("Curah Hujan (mm/jam)")
    ax.grid(alpha=0.3)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.download_button(
        "⬇️ Download Data Curah Hujan CSV",
        rain.to_csv(index=False),
        "data_hujan.csv",
        "text/csv"
    )

# ======================= SIMULATION ==================

elif page == "Simulation":

    st.subheader("🧮 Numerical Simulation")

    comparison = pd.DataFrame({
        "Waktu (menit)": times_min,
        "Euler (cm)": results["Euler"],
        "Heun (cm)": results["Heun"],
        "RK4 (cm)": results["RK4"]
    })

    st.dataframe(
        comparison.round(5),
        use_container_width=True
    )

# ======================= ANALYSIS ====================

elif page == "Analysis":

    st.subheader("📊 Perbandingan Metode Numerik")

    comparison = pd.DataFrame({
        "Metode": ["Euler", "Heun", "RK4"],
        "Tinggi Akhir (cm)": [
            results["Euler"][-1],
            results["Heun"][-1],
            results["RK4"][-1]
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.subheader("🎯 Newton-Raphson")

    if threshold_time is None:
        st.warning("Ambang belum tercapai.")
    else:
        st.success(
            f"Waktu mencapai ambang: {threshold_time:.3f} menit"
        )
        st.write("Jumlah iterasi:", iteration)
        st.dataframe(newton_table, use_container_width=True)

# ======================= EXPORT EXCEL =================

elif page == "Export Excel":

    st.subheader("📊 Export Hasil Perhitungan")

    st.write(
        "Unduh seluruh input dan hasil perhitungan "
        "FLOODGUARD dalam format Microsoft Excel."
    )

    st.info(
        "File Excel berisi 8 sheet: Input Parameter, "
        "Data Hujan, Euler, Heun, RK4, Newton-Raphson, "
        "Perbandingan, dan Ringkasan."
    )

    excel_file = build_excel()

    st.download_button(
        label="📥 DOWNLOAD HASIL PERHITUNGAN EXCEL",
        data=excel_file,
        file_name="FLOODGUARD_Hasil_Perhitungan.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

# ======================= ABOUT =======================

elif page == "About":

    st.subheader("🌊 About FLOODGUARD")

    st.markdown("""
    **FLOODGUARD** merupakan prototype simulasi
    perubahan tinggi genangan pada area parkir kampus.

    ### Metode Numerik
    - Euler
    - Heun
    - Runge-Kutta Orde 4
    - Newton-Raphson

    ### Model Matematika

    Persamaan keseimbangan volume air:

    `dV/dt = Qin - Qout`

    Dengan asumsi luas genangan konstan:

    `dh/dt = (Qin - Qout)/Ag`

    ### Keterangan

    Website ini menggunakan simulasi numerik,
    bukan pembacaan sensor fisik secara langsung.
    """)

# ======================= FOOTER ======================

st.divider()

st.caption(
    "FLOODGUARD 2.1 | Smart Campus Flood Monitoring System "
    "| Academic Prototype"
)
