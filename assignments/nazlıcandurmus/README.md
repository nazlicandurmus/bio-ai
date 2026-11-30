# 🧬 MitoTox-AI: Mitotoksinlerin Terapötik İlaç Adayı Olarak Değerlendirilmesi

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Bio-AI](https://img.shields.io/badge/Domain-Chemoinformatics%20%26%20BioAI-green.svg)](#)

> **MitoTox-AI**, ölümcül mitokondriyal toksinlerin (solunum zinciri zehirleri, iyonoforlar, fotofosforilasyon inhibitörleri) kemoinformatik özelliklerini ve yapay zekâ sınıflandırma algoritmalarını kullanarak **kanser ve metabolik hastalıklarda hedeflenebilir terapötik ilaç adaylarına (Mitocans)** dönüştürülme potansiyelini (Mito-Therapeutic Index) hesaplayan açık kaynaklı bir platformdur.

---

## 📌 Bilimsel Arka Plan & Problem Tanımı

Mitokondri, hücrenin enerji (ATP) santrali olmasının yanında apoptozun (programlı hücre ölümünün) merkez üssüdür. Kanser hücreleri ve lösemi kök hücreleri hayatta kalabilmek için mitokondriyal solunumu ve redoks dengesini yeniden programlar.
- **Tarihsel Dönüşüm:** Tarihin en bilinen zehirlerinden **Arsenik Trioksit (ATO)**, mitokondriyal mPTP kanallarını açarak bugün Akut Promiyelositik Lösemi tedavisinde FDA onaylı bir standarttır.
- **Metabolik Başarı:** Dünyada en çok reçete edilen diyabet ilacı **Metformin**, aslında hafif bir mitokondriyal Kompleks I inhibitörüdür.
- **MitoTox-AI Misyonu:** Klasik mitotoksinlerin (Rotenon, Antimisin A, Oligomisin vb.) dar olan terapötik penceresini hesaplamak ve yapısal modifikasyon / nano-taşıyıcılar ile güvenli bir ilaç haline getirilme fizibilitesini değerlendirmektir.

---

## 🚀 Temel Özellikler

- **🧪 Çift Motorlu Kemoinformatik Hesaplama:** RDKit kütüphanesi yüklü olduğunda yüksek hassasiyetli tanımlayıcılar hesaplar; harici kütüphane olmadığında dahi sıfır bağımlılıkla çalışan dahili kimyasal analiz motorunu kullanır.
- **📏 Lipinski 5 Kuralı & Druggability Filtreleri:** MW, LogP, HBD, HBA, TPSA ve QED (Quantitative Estimate of Drug-likeness) analizi.
- **🎯 Mito-Terapötik Potansiyel İndeksi (MTI):** Toksisite riski, hücresel/mitokondriyal membran geçirgenliği ve terapötik pencereyi birleştiren kompozit skor (0 - 100).
- **🤖 Makine Öğrenmesi Sınıflandırıcısı:** Kimyasal özellik vektörlerinden ilaca dönüştürülebilirlik olasılığı (%0 - %100) tahmini.
- **🖥️ Çift Arayüz:** Hem terminal üzerinden hızlı çalışan **CLI** (`main.py`), hem de etkileşimli grafikler sunan **Streamlit Dashboard** (`app.py`).

---

## 📁 Proje Dizin Yapısı

```bash
mitotox_ai/
│
├── app.py                  # Streamlit interaktif web arayüzü ve görselleştirme paneli
├── main.py                 # Komut satırı (CLI) analiz ve değerlendirme betiği
├── requirements.txt        # Proje bağımlılıkları (Streamlit, Pandas, Plotly, RDKit vb.)
├── README.md               # Proje tanıtım ve bilimsel dokümantasyon dosyası
│
└── src/
    ├── __init__.py
    ├── data_catalog.py     # Küratörlüğü yapılmış mitotoksin ve ilaç veri kütüphanesi
    ├── analyzer.py         # Kemoinformatik tanımlayıcılar ve MTI skorlama motoru
    └── ml_classifier.py    # Makine öğrenmesi sınıflandırıcısı ve tahmin modeli
```

---

## 🛠️ Kurulum

```bash
# 1. Projeyi klonlayın
git clone https://github.com/karakaplanm/bio-ai.git
cd bio-ai/mitotox_ai

# 2. İsteğe bağlı sanal ortam oluşturun
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Bağımlılıkları yükleyin
pip install -r requirements.txt
```

---

## 💻 Kullanım

### 1. Komut Satırı Arayüzü (CLI)

```bash
# Kütüphanedeki mitotoksin ve ilaçları listeleme
python main.py --list

# Tüm veri setini toplu değerlendirme
python main.py --eval-all

# Özel bir molekülü (SMILES koduyla) analiz etme
python main.py --smiles "CN(C)C(=N)NC(=N)N"
```

### 2. Streamlit Web Paneli (Arayüz)

```bash
streamlit run app.py
```
*Web tarayıcınızda otomatik olarak açılacak ve interaktif gösterge panelleriyle molekül analizi yapabileceksiniz.*

---

## 📊 Kütüphanedeki Bazı Bileşikler

| Bileşik Adı | Mitokondriyal Hedef | Terapötik Endikasyon | Durum |
|---|---|---|---|
| **Metformin** | Kompleks I (Reversibl) | Tip 2 Diyabet & Kanser Önleme | FDA Onaylı İlaç |
| **Arsenik Trioksit** | mPTP Kanalı & ROS | Akut Promiyelositik Lösemi | FDA Onaylı İlaç |
| **Rotenon** | Kompleks I | Malign Melanom (Araştırma) | Mitotoksin / Aday |
| **Antimisin A** | Kompleks III (bc1) | Kanser Kök Hücre Eliminasyonu | Mitotoksin / Aday |
| **Atovakuon** | Kompleks III | Kanser Radyosensitizasyonu & Sıtma | FDA Onaylı İlaç |
| **MitoQ** | Matriks / Membran (TPP+) | Nörodejenerasyon & İskemi | Araştırma Fazı |

---

## 📜 Lisans

Bu proje **MIT Lisansı** ile lisanslanmıştır. Bilimsel araştırma ve eğitim amaçlı kullanıma tamamen açıktır.
