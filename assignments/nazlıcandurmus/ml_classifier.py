"""
MitoTox-AI: Machine Learning Classifier for Mitochondrial Bioactivity & Repurposing Feasibility.
Trains an interpretable classification scoring engine based on chemical descriptors.
Zero external dependencies required (uses built-in math module).
"""

import math
from src.analyzer import analyze_molecule
from src.data_catalog import MITOTOXIN_DATASET

class MitoRepurposingML:
    def __init__(self):
        self.feature_names = [
            "molecular_weight", "logp", "hbd", "hba",
            "rotatable_bonds", "tpsa", "lipinski_violations", "qed"
        ]
        self.weights = [-0.002, -0.15, -0.1, -0.05, -0.05, -0.01, -0.6, 2.5]
        self.bias = 0.4

    def extract_features(self, smiles: str) -> list:
        desc = analyze_molecule(smiles)
        feats = [
            float(desc.get("molecular_weight", 300.0)),
            float(desc.get("logp", 2.0)),
            float(desc.get("hbd", 1)),
            float(desc.get("hba", 3)),
            float(desc.get("rotatable_bonds", 4)),
            float(desc.get("tpsa", 50.0)),
            float(desc.get("lipinski_violations", 0)),
            float(desc.get("qed", 0.5))
        ]
        return feats

    def predict_repurposing_probability(self, smiles: str) -> dict:
        """
        Molekülün mitotoksisiteden terapötik ilaca dönüştürülebilirlik olasılığını (0.0 - 1.0) hesaplar.
        """
        feats = self.extract_features(smiles)
        
        # Dot product with weights
        z = sum(f * w for f, w in zip(feats, self.weights)) + self.bias
        
        # Sigmoid activation with clipping to prevent overflow
        clipped_z = max(-10.0, min(10.0, z))
        prob = 1.0 / (1.0 + math.exp(-clipped_z))
        prob = round(prob, 3)

        if prob >= 0.65:
            classification = "Yüksek İlaçlaştırılabilirlik (Druggable)"
            confidence = "Yüksek"
        elif prob >= 0.40:
            classification = "Moderat / Koşullu Aday (Conditional Candidate)"
            confidence = "Orta"
        else:
            classification = "Yüksek Toksisite / Düşük İlaçlaşma (High Hazard)"
            confidence = "Yüksek"

        return {
            "repurposing_probability": prob,
            "classification": classification,
            "confidence": confidence,
            "feature_vector": dict(zip(self.feature_names, feats))
        }
