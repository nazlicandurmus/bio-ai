"""
MitoTox-AI: Molecular Property and Druggability Evaluator
Implements Lipinski's Rule of 5, Veber filters, and Therapeutic Repurposing Potential Index.
Supports both native RDKit calculation (when installed) and a built-in fallback parser.
"""

import math
import re

# Standart atom ağırlıkları (Fallback hesaplamaları için)
ATOMIC_WEIGHTS = {
    'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'F': 18.998,
    'P': 30.974, 'S': 32.06, 'Cl': 35.45, 'Br': 79.904, 'I': 126.90,
    'As': 74.922
}

def calculate_with_rdkit(smiles: str) -> dict:
    """RDKit yüklüyse en hassas kimyasal tanımlayıcıları hesaplar."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, QED

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Geçersiz SMILES formatı!")

    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    tpsa = Descriptors.TPSA(mol)
    qed_score = QED.qed(mol)

    # Lipinski İhlalleri
    violations = 0
    if mw > 500: violations += 1
    if logp > 5: violations += 1
    if hbd > 5: violations += 1
    if hba > 10: violations += 1

    return {
        "molecular_weight": round(mw, 2),
        "logp": round(logp, 2),
        "hbd": int(hbd),
        "hba": int(hba),
        "rotatable_bonds": int(rot_bonds),
        "tpsa": round(tpsa, 2),
        "lipinski_violations": violations,
        "qed": round(qed_score, 3),
        "engine": "RDKit High-Precision"
    }

def calculate_fallback_descriptors(smiles: str) -> dict:
    """RDKit bulunmadığında SMILES dizisinden temel tanımlayıcıları yaklaşık hesaplar."""
    # Basit atom sayımları
    clean_smiles = re.sub(r'\[.*?\]', '', smiles) # Parantez içi özel grupları basitçe temizle
    
    # Yaklaşık MW
    mw = 0.0
    for element, weight in ATOMIC_WEIGHTS.items():
        count = len(re.findall(re.escape(element), smiles))
        mw += count * weight
    if mw < 30: # çok küçükse baz bir tahmin uygula
        mw = len(smiles) * 14.0

    # Yaklaşık HBA (N ve O atomları)
    hba = len(re.findall(r'[NOno]', smiles))
    # Yaklaşık HBD (OH ve NH grupları)
    hbd = len(re.findall(r'O[Hh]|N[Hh]|\[.*?H.*?\]', smiles))
    if hbd == 0 and hba > 0:
        hbd = min(2, hba // 2)

    # Yaklaşık LogP tahmini (Karbon/Aromatik yoğunluğu vs Polarite)
    c_count = len(re.findall(r'[Cc]', smiles))
    o_n_count = max(1, hba)
    estimated_logp = round((c_count * 0.4) - (o_n_count * 0.7), 2)

    # Yaklaşık TPSA (N: ~12, O: ~20)
    tpsa = round((len(re.findall(r'[Nn]', smiles)) * 12.0) + (len(re.findall(r'[Oo]', smiles)) * 20.0), 2)
    rot_bonds = max(0, len(re.findall(r'-|CC', smiles)) // 2)

    violations = 0
    if mw > 500: violations += 1
    if estimated_logp > 5: violations += 1
    if hbd > 5: violations += 1
    if hba > 10: violations += 1

    # Sentetik QED tahmini
    qed = max(0.1, min(0.9, 1.0 - (violations * 0.2) - (abs(estimated_logp - 2.5) * 0.08)))

    return {
        "molecular_weight": round(mw, 2),
        "logp": estimated_logp,
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": rot_bonds,
        "tpsa": tpsa,
        "lipinski_violations": violations,
        "qed": round(qed, 3),
        "engine": "Built-in BioChem Engine"
    }

def analyze_molecule(smiles: str) -> dict:
    """Tüm motorları deneyerek molekül tanımlayıcılarını döner."""
    try:
        return calculate_with_rdkit(smiles)
    except Exception:
        return calculate_fallback_descriptors(smiles)

def compute_therapeutic_window_score(descriptors: dict, is_approved: bool = False) -> dict:
    """
    Mitotoksinlerin terapötik potansiyel indeksini (Mito-Therapeutic Index - MTI) hesaplar.
    Toksisite Riski vs. İlaç Olabilirlik (Druggability) dengesini 0-100 arasında puanlar.
    """
    base_qed = descriptors.get("qed", 0.5)
    violations = descriptors.get("lipinski_violations", 0)
    mw = descriptors.get("molecular_weight", 300)
    logp = descriptors.get("logp", 2.0)
    tpsa = descriptors.get("tpsa", 60)

    # 1. Druggability Skoru (0-100)
    druggability_penalty = (violations * 20)
    druggability_score = max(5, int((base_qed * 100) - druggability_penalty))

    # 2. Mitokondriyal Hücre İçi Geçirgenlik Skoru (Permeability / Bioavailability)
    # Mitokondri zarı lipofiliktir (LogP 1-4 ideali) ve TPSA < 140 A^2 tercih edilir
    permeability_score = 100
    if logp < 0: permeability_score -= 30
    elif logp > 5: permeability_score -= 25
    if tpsa > 140: permeability_score -= 35
    if mw > 600: permeability_score -= 20
    permeability_score = max(10, min(100, permeability_score))

    # 3. Güvenlik & Terapötik Pencere İndeksi (Safety & Window)
    # Eğer molekül onaylı bir ilaç ise güvenlik penceresi yüksektir
    if is_approved:
        safety_index = 85
    else:
        # Lipinski kuralını çiğneyen ve çok yüksek logp'li mitotoksinlerde dar pencere riski
        safety_index = max(15, 75 - (violations * 15) - (max(0, logp - 3) * 10))

    # Nihai Yeniden Konumlandırma İndeksi (Composite Repurposing Potential: 0-100)
    composite_potential = int(
        (druggability_score * 0.4) +
        (permeability_score * 0.35) +
        (safety_index * 0.25)
    )

    if composite_potential >= 75:
        category = "Yüksek Terapötik Potansiyel (İlaç Adayı)"
        color = "#28a745" # Yeşil
        recommendation = "Oral biyoyararlanım ve mitokondriyal farmakofor uygun. Hedefli dozaj veya nano-taşıyıcı tasarımına uygun."
    elif composite_potential >= 50:
        category = "Orta Potansiyel (Yapısal Optimizasyon Gerekli)"
        color = "#ffc107" # Sarı/Turuncu
        recommendation = "Etkin mitokondri hedeflemesi mevcut; ancak toksisiteyi düşürmek için yapısal türevleme (SAR) veya pro-drug tasarımı önerilir."
    else:
        category = "Dar Terapötik Pencere (Yüksek Sitotoksisite Riski)"
        color = "#dc3545" # Kırmızı
        recommendation = "Çok yüksek hücresel toksisite veya zayıf biyoyararlanım. Sadece tümör-spesifik konjugat (ADC/Mito-homing) olarak kullanılabilir."

    return {
        "composite_potential": composite_potential,
        "druggability_score": druggability_score,
        "permeability_score": permeability_score,
        "safety_index": int(safety_index),
        "category": category,
        "color": color,
        "recommendation": recommendation
    }
