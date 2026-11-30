import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Modül yolunu ekle
sys.path.append(os.path.dirname(__file__))

from src.data_catalog import MITOTOXIN_DATASET
from src.analyzer import analyze_molecule, compute_therapeutic_window_score
from src.ml_classifier import MitoRepurposingML

# Sayfa Ayarları
st.set_page_config(
    page_title="MitoTox-AI: Mitotoksinlerden İlaç Keşfine",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Özel CSS ile Modern ve Şık Biyo-Tasarım
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1e3d59;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #17a2b8;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .highlight-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #bce8f1;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Başlık
st.markdown('<div class="main-title">🧬 MitoTox-AI: Mitotoksin Terapötik Yeniden Konumlandırma Platformu</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Yapay Zekâ ve Kemoinformatik ile Mitokondriyal Zehirlerden Hedefli Kanser ve Metabolizma İlaçlarına</div>', unsafe_allow_html=True)

ml_engine = MitoRepurposingML()

# Kenar Çubuğu (Sidebar)
st.sidebar.image("https://img.icons8.com/fluency/96/dna-helix.png", width=64)
st.sidebar.title("Kontrol Paneli")
app_mode = st.sidebar.radio(
    "Mod Seçimi:",
    ["Molekül Analizi & Tahmin", "Mitotoksin Veri Kütüphanesi", "Karşılaştırmalı Analiz & Görselleştirme", "Proje Hakkında & Metodoloji"]
)

# -------------------------------------------------------------------------------------------------
# 1. MOLEKÜL ANALİZİ & TAHMİN
# -------------------------------------------------------------------------------------------------
if app_mode == "Molekül Analizi & Tahmin":
    st.subheader("🔬 Özel Molekül Testi veya Hazır Aday İnceleme")
    
    col_input1, col_input2 = st.columns([1, 2])
    
    with col_input1:
        st.markdown("**Hazır Kütüphaneden Seç:**")
        mol_names = [m["name"] for m in MITOTOXIN_DATASET]
        selected_preset = st.selectbox("Aday Bileşik:", ["-- Özel SMILES Gir --"] + mol_names)
    
    if selected_preset != "-- Özel SMILES Gir --":
        matched_item = next(m for m in MITOTOXIN_DATASET if m["name"] == selected_preset)
        default_smiles = matched_item["smiles"]
        default_is_approved = matched_item["is_approved"]
        category_info = matched_item["category"]
        indication_info = matched_item["therapeutic_indication"]
        mechanism_info = matched_item["mechanism_of_action"]
    else:
        default_smiles = "CN(C)C(=N)NC(=N)N"  # Metformin
        default_is_approved = False
        category_info = "Kullanıcı Tarafından Girilen Aday"
        indication_info = "Bilinmiyor / Deneysel"
        mechanism_info = "Belirtilmedi"

    with col_input2:
        st.markdown("**SMILES Kimyasal Dizilimi:**")
        user_smiles = st.text_input("SMILES Kodu:", value=default_smiles)
        is_app = st.checkbox("Bu bileşik halihazırda onaylanmış bir ilaç mı?", value=default_is_approved)

    if st.button("🧪 Molekülü ve Terapötik İndeksi Analiz Et", type="primary"):
        with st.spinner("Kemoinformatik tanımlayıcılar ve AI skoru hesaplanıyor..."):
            try:
                desc = analyze_molecule(user_smiles)
                scores = compute_therapeutic_window_score(desc, is_approved=is_app)
                ml_res = ml_engine.predict_repurposing_probability(user_smiles)
                
                st.success("Analiz başarıyla tamamlandı!")
                
                # Özet Kartları
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Molekül Ağırlığı (MW)", f"{desc['molecular_weight']} Da", "≤ 500 Da (Lipinski)")
                col2.metric("LogP (Lipofilisite)", f"{desc['logp']}", "≤ 5.0 (Membran Geçirgenliği)")
                col3.metric("Lipinski İhlalleri", f"{desc['lipinski_violations']} / 4", "0 = İdeal İlaç Benzeri")
                col4.metric("QED İlaç Benzerliği", f"{desc['qed']}", "0.0 - 1.0 Arası")
                
                st.markdown("---")
                
                # Terapötik Karar Paneli
                col_res1, col_res2 = st.columns([1, 1])
                
                with col_res1:
                    st.markdown("### 🎯 Mito-Terapötik Potansiyel İndeksi")
                    
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = scores["composite_potential"],
                        title = {'text': scores["category"], 'font': {'size': 18}},
                        gauge = {
                            'axis': {'range': [0, 100]},
                            'bar': {'color': scores["color"]},
                            'steps': [
                                {'range': [0, 50], 'color': "#f8d7da"},
                                {'range': [50, 75], 'color': "#fff3cd"},
                                {'range': [75, 100], 'color': "#d4edda"}
                            ],
                            'threshold': {
                                'line': {'color': "black", 'width': 4},
                                'thickness': 0.75,
                                'value': scores["composite_potential"]
                            }
                        }
                    ))
                    fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    st.info(f"💡 **AI Tavsiyesi:** {scores['recommendation']}")

                with col_res2:
                    st.markdown("### 🤖 ML İlaçlaştırılabilirlik Tahmini")
                    st.write(f"**Tahmin Edilen Sınıf:** `{ml_res['classification']}`")
                    st.write(f"**Yeniden Konumlandırma Olasılığı:** `%{int(ml_res['repurposing_probability'] * 100)}`")
                    st.progress(float(ml_res['repurposing_probability']))
                    
                    st.markdown("#### 🔬 Biyolojik Hedef & Mekanizma")
                    st.write(f"**Kategori:** {category_info}")
                    st.write(f"**Hedef / Endikasyon:** {indication_info}")
                    st.write(f"**Etki Mekanizması:** {mechanism_info}")

            except Exception as e:
                st.error(f"Hata oluştu: {str(e)}")

# -------------------------------------------------------------------------------------------------
# 2. MİTOTOKSİN VERİ KÜTÜPHANESİ
# -------------------------------------------------------------------------------------------------
elif app_mode == "Mitotoksin Veri Kütüphanesi":
    st.subheader("📚 Küratörlüğü Yapılmış Mitotoksin & Terapötik Bileşik Kütüphanesi")
    st.write("Literatürde yer alan klasik solunum zinciri zehirleri ve bunların onaylı/deneysel ilaç analogları:")
    
    table_data = []
    for item in MITOTOXIN_DATASET:
        desc = analyze_molecule(item["smiles"])
        score = compute_therapeutic_window_score(desc, is_approved=item["is_approved"])
        table_data.append({
            "Bileşik": item["name"],
            "Kategori": item["category"],
            "Mitokondriyal Hedef": item["mitochondrial_target"],
            "MW (Da)": desc["molecular_weight"],
            "LogP": desc["logp"],
            "QED": desc["qed"],
            "Mito-Terapötik Skor": score["composite_potential"],
            "Onaylı mı?": "✅ Evet" if item["is_approved"] else "🧪 Araştırma"
        })
        
    df_lib = pd.DataFrame(table_data)
    st.dataframe(df_lib, use_container_width=True)
    
    st.download_button(
        label="📥 Kütüphaneyi CSV Olarak İndir",
        data=df_lib.to_csv(index=False).encode('utf-8'),
        file_name="mitotoxin_therapeutics_dataset.csv",
        mime="text/csv"
    )

# -------------------------------------------------------------------------------------------------
# 3. KARŞILAŞTIRMALI ANALİZ & GÖRSELLEŞTİRME
# -------------------------------------------------------------------------------------------------
elif app_mode == "Karşılaştırmalı Analiz & Görselleştirme":
    st.subheader("📊 Kimyasal Uzay ve Terapötik Pencere Analizi")
    
    # Veri hazırlığı
    plot_rows = []
    for item in MITOTOXIN_DATASET:
        desc = analyze_molecule(item["smiles"])
        scores = compute_therapeutic_window_score(desc, is_approved=item["is_approved"])
        plot_rows.append({
            "Adı": item["name"],
            "MW": desc["molecular_weight"],
            "LogP": desc["logp"],
            "TPSA": desc["tpsa"],
            "QED": desc["qed"],
            "Potansiyel_Skor": scores["composite_potential"],
            "Kategori": item["category"],
            "Durum": "Onaylı İlaç" if item["is_approved"] else "Mitotoksin / Aday"
        })
    df_plot = pd.DataFrame(plot_rows)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Molekül Ağırlığı vs. LogP (Lipofilisite Uzayı)**")
        fig1 = px.scatter(
            df_plot, x="MW", y="LogP", color="Durum", size="Potansiyel_Skor",
            hover_name="Adı", text="Adı",
            title="Kimyasal Uzay Dağılımı (Boyut = Terapötik İndeks)"
        )
        fig1.add_hline(y=5.0, line_dash="dash", line_color="red", annotation_text="Lipinski LogP Limiti")
        fig1.add_vline(x=500, line_dash="dash", line_color="red", annotation_text="Lipinski MW Limiti")
        st.plotly_chart(fig1, use_container_width=True)
        
    with col2:
        st.markdown("**QED İlaç Benzerliği vs. Mito-Terapötik Skor**")
        fig2 = px.bar(
            df_plot.sort_values(by="Potansiyel_Skor", ascending=False),
            x="Adı", y="Potansiyel_Skor", color="Durum",
            title="Bileşiklerin Terapötik Potansiyel Sıralaması"
        )
        st.plotly_chart(fig2, use_container_width=True)

# -------------------------------------------------------------------------------------------------
# 4. PROJE HAKKINDA & METODOLOJİ
# -------------------------------------------------------------------------------------------------
else:
    st.subheader("📖 Proje Hakkında & Bilimsel Arka Plan")
    st.markdown("""
    ### Mitotoksinler Neden İlaç Olarak Kullanılır?
    Mitokondri, hücrelerin enerji santralidir (ATP üretimi) ve aynı zamanda programlı hücre ölümünün (apoptoz) ana merkezidir.
    
    - **Kanser Terapisi (Mitocans):** Kanser hücreleri ve kanser kök hücreleri hayatta kalabilmek için mitokondriyal metabolizmayı yeniden programlar. Kompleks I, III veya ATP sentazı hedefleyen mitotoksinler (ör. Rotenon, Oligomisin veya Menadion türevleri), kanser hücrelerinde aşırı Reaktif Oksijen Türleri (ROS) üreterek seçici hücre ölümünü tetikler.
    - **Metabolik İlaçlar:** Tip 2 diyabetin bir numaralı ilacı olan **Metformin**, aslında hafif bir mitokondriyal Kompleks I inhibitörüdür. Enerji krizini tetikleyerek AMPK yolunu aktive eder.
    - **Lösemi Tedavisi:** Tarihin en bilinen zehirlerinden **Arsenik Trioksit (ATO)**, mitokondriyal mPTP kanallarını açarak bugün Akut Promiyelositik Lösemi tedavisinde FDA onaylı bir standarttır.

    ### Platformun Amacı
    Bu proje, toksisitesi yüksek olan mitokondriyal inhibitörlerin **kemoinformatik özelliklerini** (Lipinski kuralı, TPSA, LogP) ve **makine öğrenmesi sınıflandırıcılarını** kullanarak bunların birer hedefli ilaç adayı (pro-drug / ADC / nano-taşıyıcı) haline getirilme fizibilitesini hesaplar.
    """)
    st.success("Telif Hakkı & Açık Kaynak: MIT Lisansı altında geliştirilmiştir.")
