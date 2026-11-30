"""
MitoTox-AI: Command Line Interface (CLI)
Enables running molecular evaluation directly from the terminal without GUI.
"""

import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.analyzer import analyze_molecule, compute_therapeutic_window_score
from src.ml_classifier import MitoRepurposingML
from src.data_catalog import MITOTOXIN_DATASET

def run_cli():
    parser = argparse.ArgumentParser(description="MitoTox-AI: Mitotoksin Terapötik Değerlendirme Aracı")
    parser.add_argument("--smiles", type=str, help="Analiz edilecek SMILES kodu (Örn: CN(C)C(=N)NC(=N)N)")
    parser.add_argument("--list", action="store_true", help="Kütüphanedeki mitotoksin ve ilaçları listele")
    parser.add_argument("--eval-all", action="store_true", help="Tüm veri setini değerlendir ve özet çıkar")
    
    args = parser.parse_args()

    if args.list:
        print("\n================= MITOTOX-AI KÜTÜPHANESİ =================")
        for i, item in enumerate(MITOTOXIN_DATASET, 1):
            durum = "ONAYLI İLAÇ" if item["is_approved"] else "MİTOTOKSİN / ADAY"
            print(f"[{i:02d}] {item['name']:<18} | {durum:<18} | Hedef: {item['mitochondrial_target']}")
        print("==========================================================\n")
        return

    if args.eval_all:
        print("\n================= TÜM VERİ SETİ DEĞERLENDİRMESİ =================")
        print(f"{'Bileşik':<18} | {'MW':<7} | {'LogP':<6} | {'QED':<6} | {'Mito-Skor':<10} | {'Sınıf'}")
        print("-" * 75)
        for item in MITOTOXIN_DATASET:
            desc = analyze_molecule(item["smiles"])
            score = compute_therapeutic_window_score(desc, is_approved=item["is_approved"])
            print(f"{item['name']:<18} | {desc['molecular_weight']:<7} | {desc['logp']:<6} | {desc['qed']:<6} | {score['composite_potential']:<10} | {score['category'][:22]}")
        print("=================================================================\n")
        return

    smiles = args.smiles or "CN(C)C(=N)NC(=N)N"  # Default: Metformin
    print(f"\n[+] Molekül Analiz Ediliyor: {smiles}")
    
    desc = analyze_molecule(smiles)
    scores = compute_therapeutic_window_score(desc)
    ml_engine = MitoRepurposingML()
    ml_res = ml_engine.predict_repurposing_probability(smiles)

    print("\n--- Kimyasal Tanımlayıcılar ---")
    print(f"Molekül Ağırlığı (MW): {desc['molecular_weight']} Da")
    print(f"LogP (Lipofilisite)   : {desc['logp']}")
    print(f"Lipinski İhlalleri    : {desc['lipinski_violations']} / 4")
    print(f"QED İlaç Benzerliği   : {desc['qed']}")
    
    print("\n--- Mito-Terapötik Tahmin Sonuçları ---")
    print(f"Mito-Terapötik İndeks  : {scores['composite_potential']} / 100")
    print(f"Kategori              : {scores['category']}")
    print(f"AI Tavsiyesi          : {scores['recommendation']}")
    print(f"ML Sınıflandırması    : {ml_res['classification']} (Olasılık: %{int(ml_res['repurposing_probability']*100)})\n")

if __name__ == "__main__":
    run_cli()
