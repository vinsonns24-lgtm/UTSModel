"""
==============================================================
DTSC6012001 - Model Deployment | UTS Tugas 3
Monolithic Deployment — Streamlit App
==============================================================
Nama  : [Nama Kamu]
NIM   : [NIM Kamu]

Cara Menjalankan:
    pip install streamlit scikit-learn pandas numpy matplotlib
    streamlit run app_streamlit.py

Deploy ke Streamlit Cloud:
    1. Push semua file ke GitHub (app_streamlit.py, model_classification.pkl,
       model_regression.pkl, requirements.txt)
    2. Login ke https://share.streamlit.io
    3. New App → pilih repo → Main file: app_streamlit.py
    4. Deploy!
==============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

    .main { background-color: #0f1117; }

    .hero-box {
        background: linear-gradient(135deg, #1a1f2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid #2d3561;
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #e2e8f0;
        margin: 0;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 0.4rem;
    }

    .metric-card {
        background: #1e2333;
        border: 1px solid #2d3561;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
    .metric-value { font-size: 1.9rem; font-weight: 800; margin-top: 0.2rem; }
    .metric-green { color: #34d399; }
    .metric-blue  { color: #60a5fa; }
    .metric-amber { color: #fbbf24; }

    .result-placed {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 1px solid #34d399;
        border-radius: 14px;
        padding: 1.5rem 2rem;
        text-align: center;
    }
    .result-not-placed {
        background: linear-gradient(135deg, #450a0a, #7f1d1d);
        border: 1px solid #f87171;
        border-radius: 14px;
        padding: 1.5rem 2rem;
        text-align: center;
    }
    .result-title { font-size: 1.5rem; font-weight: 800; margin-bottom: 0.3rem; }
    .result-sub   { font-size: 0.95rem; opacity: 0.85; }

    .salary-box {
        background: linear-gradient(135deg, #1e3a5f, #1e40af);
        border: 1px solid #60a5fa;
        border-radius: 14px;
        padding: 1.5rem 2rem;
        text-align: center;
        margin-top: 1rem;
    }
    .salary-amount { font-size: 2.2rem; font-weight: 800; color: #93c5fd; }

    .section-header {
        font-size: 1rem;
        font-weight: 700;
        color: #60a5fa;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #2d3561;
        margin-bottom: 1rem;
    }

    div[data-testid="stSidebar"] { background: #0d111c; border-right: 1px solid #1e2333; }
    div[data-testid="stSidebar"] label { color: #cbd5e1 !important; }

    .stSlider > div > div { background: #2d3561; }
    .stSelectbox > div { background: #1e2333 !important; }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #2563eb, #4f46e5);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1rem;
        padding: 0.75rem;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.9; }

    .tip-box {
        background: #1a2332;
        border-left: 3px solid #60a5fa;
        border-radius: 0 8px 8px 0;
        padding: 0.7rem 1rem;
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Load models ───────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("model_classification.pkl", "rb") as f:
        clf = pickle.load(f)
    with open("model_regression.pkl", "rb") as f:
        reg = pickle.load(f)
    return clf, reg

try:
    clf_model, reg_model = load_models()
    models_loaded = True
except FileNotFoundError:
    models_loaded = False


# ── Sidebar — Input Form ──────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student Profile")
    st.markdown("---")

    st.markdown('<div class="section-header">📚 Academic</div>', unsafe_allow_html=True)
    ssc_pct     = st.slider("SSC Percentage (%)",       50, 95, 72)
    hsc_pct     = st.slider("HSC Percentage (%)",       50, 95, 72)
    degree_pct  = st.slider("Degree Percentage (%)",    50, 95, 70)
    cgpa        = st.slider("CGPA",                     4.0, 10.0, 7.5, step=0.1)
    backlogs    = st.slider("Number of Backlogs",       0, 10, 0)
    attendance  = st.slider("Attendance (%)",           50, 100, 85)

    st.markdown('<div class="section-header" style="margin-top:1.2rem">🛠️ Skills & Experience</div>', unsafe_allow_html=True)
    tech_score  = st.slider("Technical Skill Score",    0, 100, 65)
    soft_score  = st.slider("Soft Skill Score",         0, 100, 65)
    entrance    = st.slider("Entrance Exam Score",      0, 100, 60)
    internships = st.slider("Internship Count",         0, 5, 1)
    live_proj   = st.slider("Live Projects",            0, 10, 2)
    work_exp    = st.slider("Work Experience (months)", 0, 24, 3)
    certs       = st.slider("Certifications",           0, 10, 2)

    st.markdown('<div class="section-header" style="margin-top:1.2rem">👤 Personal</div>', unsafe_allow_html=True)
    gender      = st.selectbox("Gender",                   ["Male", "Female"])
    extracurr   = st.selectbox("Extracurricular Activities", ["Yes", "No"])

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Now", use_container_width=True)


# ── Main Panel ────────────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🎓 Student Placement Predictor</div>
    <div class="hero-sub">DTSC6012001 Model Deployment · Dataset B · Prediksi penempatan kerja & estimasi gaji</div>
</div>
""", unsafe_allow_html=True)

if not models_loaded:
    st.error("⚠️ File model tidak ditemukan. Pastikan `model_classification.pkl` dan `model_regression.pkl` ada di direktori yang sama.")
    st.stop()

# ── Build input dataframe ─────────────────────────────────────
input_data = pd.DataFrame([{
    "gender":                    gender,
    "ssc_percentage":            ssc_pct,
    "hsc_percentage":            hsc_pct,
    "degree_percentage":         degree_pct,
    "cgpa":                      cgpa,
    "entrance_exam_score":       entrance,
    "technical_skill_score":     tech_score,
    "soft_skill_score":          soft_score,
    "internship_count":          internships,
    "live_projects":             live_proj,
    "work_experience_months":    work_exp,
    "certifications":            certs,
    "attendance_percentage":     attendance,
    "backlogs":                  backlogs,
    "extracurricular_activities": extracurr,
}])

# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Profile Analysis", "ℹ️ About"])

# ════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ════════════════════════════════════════════════════════════
with tab1:
    if not predict_btn:
        st.markdown("""
        <div style="text-align:center; padding: 3rem; color: #475569;">
            <div style="font-size: 3rem;">👈</div>
            <div style="font-size: 1.1rem; margin-top: 0.5rem;">Isi profil mahasiswa di sidebar, lalu klik <strong>Predict Now</strong></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Classification ────────────────────────────────
        clf_pred = clf_model.predict(input_data)[0]
        clf_prob = clf_model.predict_proba(input_data)[0]
        prob_placed     = clf_prob[1]
        prob_not_placed = clf_prob[0]

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("#### 🏢 Placement Prediction")
            if clf_pred == 1:
                st.markdown(f"""
                <div class="result-placed">
                    <div class="result-title" style="color:#34d399">✅ LIKELY PLACED</div>
                    <div class="result-sub" style="color:#a7f3d0">Mahasiswa diprediksi berhasil mendapat pekerjaan</div>
                    <div style="font-size:2.5rem; font-weight:800; color:#6ee7b7; margin-top:0.5rem">{prob_placed*100:.1f}%</div>
                    <div style="color:#6ee7b7; font-size:0.85rem">Confidence</div>
                </div>
                """, unsafe_allow_html=True)

                # Salary prediction
                reg_pred = reg_model.predict(input_data)[0]
                st.markdown(f"""
                <div class="salary-box">
                    <div style="color:#93c5fd; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.1em">Estimated Salary</div>
                    <div class="salary-amount">₹ {reg_pred:.2f} LPA</div>
                    <div style="color:#93c5fd; font-size:0.85rem">Lakh Per Annum</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-not-placed">
                    <div class="result-title" style="color:#f87171">❌ NOT PLACED</div>
                    <div class="result-sub" style="color:#fca5a5">Mahasiswa diprediksi belum berhasil mendapat pekerjaan</div>
                    <div style="font-size:2.5rem; font-weight:800; color:#fca5a5; margin-top:0.5rem">{prob_not_placed*100:.1f}%</div>
                    <div style="color:#fca5a5; font-size:0.85rem">Confidence</div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("""
                <div class="tip-box">
                    💡 <strong>Saran:</strong> Tingkatkan CGPA, kurangi backlogs, dan tambah pengalaman magang untuk meningkatkan peluang penempatan.
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.markdown("#### 📊 Probability Breakdown")
            fig, ax = plt.subplots(figsize=(5, 3.5))
            fig.patch.set_facecolor("#1e2333")
            ax.set_facecolor("#1e2333")

            bars = ax.barh(
                ["Not Placed", "Placed"],
                [prob_not_placed * 100, prob_placed * 100],
                color=["#ef4444", "#34d399"],
                height=0.45,
                edgecolor="none"
            )
            for bar, val in zip(bars, [prob_not_placed, prob_placed]):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                        f"{val*100:.1f}%", va="center", color="white", fontsize=11, fontweight="bold")

            ax.set_xlim(0, 115)
            ax.set_xlabel("Probability (%)", color="#94a3b8")
            ax.tick_params(colors="#cbd5e1")
            ax.spines[:].set_visible(False)
            ax.xaxis.label.set_color("#94a3b8")
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_color("#cbd5e1")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # ── Metric summary ────────────────────────────────
        st.markdown("---")
        st.markdown("#### 📋 Input Summary")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">CGPA</div><div class="metric-value metric-blue">{cgpa}</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Tech Score</div><div class="metric-value metric-green">{tech_score}</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Soft Score</div><div class="metric-value metric-amber">{soft_score}</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Backlogs</div><div class="metric-value" style="color:{"#f87171" if backlogs > 2 else "#34d399"}">{backlogs}</div></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# TAB 2 — PROFILE ANALYSIS
# ════════════════════════════════════════════════════════════
with tab2:
    st.markdown("#### 🕸️ Skill Radar Chart")

    categories = ["CGPA\n(/10)", "Tech\nSkill", "Soft\nSkill", "Attendance\n(%)", "Entrance\nScore", "Work Exp\n(months)"]
    max_vals   = [10, 100, 100, 100, 100, 24]
    raw_vals   = [cgpa, tech_score, soft_score, attendance, entrance, work_exp]
    norm_vals  = [v / m for v, m in zip(raw_vals, max_vals)]
    N = len(categories)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    norm_vals_plot = norm_vals + norm_vals[:1]

    fig2, ax2 = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    fig2.patch.set_facecolor("#1e2333")
    ax2.set_facecolor("#1e2333")

    ax2.plot(angles, norm_vals_plot, color="#60a5fa", linewidth=2)
    ax2.fill(angles, norm_vals_plot, color="#60a5fa", alpha=0.25)
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, color="#cbd5e1", fontsize=9)
    ax2.set_yticklabels([])
    ax2.set_ylim(0, 1)
    ax2.spines["polar"].set_color("#2d3561")
    ax2.grid(color="#2d3561", linestyle="--", linewidth=0.7)
    plt.tight_layout()

    col_r1, col_r2 = st.columns([1, 1])
    with col_r1:
        st.pyplot(fig2)
        plt.close()

    with col_r2:
        st.markdown("#### 📈 Academic Scores")
        fig3, ax3 = plt.subplots(figsize=(5, 3.5))
        fig3.patch.set_facecolor("#1e2333")
        ax3.set_facecolor("#1e2333")

        acad_labels = ["SSC", "HSC", "Degree", "Attendance"]
        acad_vals   = [ssc_pct, hsc_pct, degree_pct, attendance]
        colors_a    = ["#818cf8", "#a78bfa", "#c084fc", "#e879f9"]
        bars3 = ax3.bar(acad_labels, acad_vals, color=colors_a, width=0.5, edgecolor="none")
        ax3.set_ylim(0, 110)
        ax3.axhline(75, color="#fbbf24", linestyle="--", linewidth=1, alpha=0.6, label="75% threshold")
        for bar, val in zip(bars3, acad_vals):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                     f"{val}%", ha="center", color="white", fontsize=10, fontweight="bold")
        ax3.tick_params(colors="#cbd5e1")
        ax3.spines[:].set_visible(False)
        ax3.yaxis.set_visible(False)
        for label in ax3.get_xticklabels():
            label.set_color("#cbd5e1")
        ax3.legend(facecolor="#1e2333", labelcolor="#fbbf24", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

        st.markdown("#### 💼 Experience Summary")
        exp_df = pd.DataFrame({
            "Category": ["Internships", "Live Projects", "Certifications", "Work Exp (mo)"],
            "Count": [internships, live_proj, certs, work_exp]
        })
        st.dataframe(exp_df.set_index("Category"), use_container_width=True)


# ════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ════════════════════════════════════════════════════════════
with tab3:
    st.markdown("""
    #### ℹ️ Tentang Aplikasi

    Aplikasi ini dibangun sebagai bagian dari **UTS DTSC6012001 - Model Deployment** (2025/2026).

    **Arsitektur:** Monolithic — model inference dan UI berada dalam satu server Streamlit.

    **Model yang digunakan:**
    - **Klasifikasi** — Scikit-Learn Pipeline (Preprocessor → Random Forest Classifier)  
      Memprediksi apakah mahasiswa akan berhasil mendapat pekerjaan.
    - **Regresi** — Scikit-Learn Pipeline (Preprocessor → Ridge Regression)  
      Memprediksi estimasi gaji dalam LPA (Lakh Per Annum) untuk mahasiswa yang diterima.

    **Dataset:** B — 5.000 data mahasiswa, mencakup performa akademik, technical skills, lifestyle factors.

    **Fitur Input:**
    | Kategori | Fitur |
    |---|---|
    | Akademik | SSC %, HSC %, Degree %, CGPA, Backlogs, Attendance |
    | Skills | Technical Score, Soft Skill Score, Entrance Exam Score |
    | Pengalaman | Internship, Live Projects, Work Experience, Certifications |
    | Personal | Gender, Extracurricular Activities |
    """)
