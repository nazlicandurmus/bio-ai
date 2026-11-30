"""
MitoTox-AI: Curated Dataset of Mitochondrial Toxins, Known Therapeutics,
and their Therapeutic Candidates/Repurposed Analogues.
"""

# Format:
# name: Bileşik Adı
# smiles: Kimyasal Formül (SMILES)
# source_class: Toksin / İlaç sınıfı (Örn: Kompleks I İnhibitörü, Kanser İlacı, Antibiyotik)
# natural_target: Mitokondriyal veya hücresel hedef
# therapeutic_potential: Terapötik potansiyeli ve araştırma alanı
# known_toxicity_level: Toksisite riski (Yüksek, Orta, Kontrollü)
# status: 'Repurposed Candidate', 'Approved Drug', 'Investigational Toxin'

MITOTOXIN_DATASET = [
    {
        "name": "Metformin",
        "smiles": "CN(C)C(=N)NC(=N)N",
        "category": "Approved Therapeutic (Mito-Modulator)",
        "mitochondrial_target": "Complex I (Partial/Reversible)",
        "therapeutic_indication": "Tip 2 Diyabet / Kanser Kemoprevansiyonu",
        "mechanism_of_action": "Hafif Kompleks I inhibisyonu -> AMP/ATP oranı artışı -> AMPK aktivasyonu",
        "is_approved": True,
        "notes": "Hafif mitokondriyal toksin etkisini terapötik metabolik avantaja dönüştüren altın standart örnek."
    },
    {
        "name": "Rotenone",
        "smiles": "COc1cc2c(cc1OC)[C@@H]3[C@H]4Oc5ccc(c(c5C(=O)[C@H]4[C@@H](O2)C3)O)C(=C)C",
        "category": "Mitotoxin (Complex I Inhibitor)",
        "mitochondrial_target": "Complex I (NADH:ubiquinone oxidoreductase)",
        "therapeutic_indication": "Düşük doz antikanser (Malign melanom/meme kanseri)",
        "mechanism_of_action": "Tümör hücrelerinde mitokondriyal ROS patlaması ve apoptoz indüksiyonu",
        "is_approved": False,
        "notes": "Pestisit olarak bilinir; ancak hedefli nano-taşıyıcılarla kanser hücrelerine yönlendirildiğinde mitoterapötik etki gösterir."
    },
    {
        "name": "Antimycin A",
        "smiles": "CCCCCCCCCC(=O)N[C@@H]1[C@H](C)OC(=O)[C@H](CC(=O)O1)OC(=O)c2cccc(NC=O)c2O",
        "category": "Mitotoxin (Complex III Inhibitor)",
        "mitochondrial_target": "Complex III (Cytochrome bc1 complex)",
        "therapeutic_indication": "Kanser kök hücre eliminasyonu / BCL-2 aşırı eksprese eden lösemi",
        "mechanism_of_action": "Sitokrom c salınımı, mitokondriyal zar potansiyeli çöküşü (MOMP)",
        "is_approved": False,
        "notes": "Güçlü bir toksin; sentetik analogları (ör. BCL-2 inhibitörleri) geliştirilmektedir."
    },
    {
        "name": "Oligomycin A",
        "smiles": "CC[C@H]1OC(=O)C=CC=CC=C[C@H](C)[C@@H](O)[C@@H](C)CC(=O)[C@H](C)[C@H](O)[C@H](C)[C@@H]2C[C@@H](C)C[C@@H](O2)[C@@H](C)[C@H](O)C[C@@H]3OC(=O)C[C@@H]3C1",
        "category": "Mitotoxin (Complex V Inhibitor)",
        "mitochondrial_target": "Complex V (ATP Synthase - Fo subunit)",
        "therapeutic_indication": "Kemorezistan kanserlerin glikolitik duyarlılaştırılması",
        "mechanism_of_action": "Oksidatif fosforilasyonu tamamen durdurarak kanser hücrelerini enerji krizine sokma",
        "is_approved": False,
        "notes": "Kombinasyon terapisinde glikoliz inhibitörleri (2-DG) ile sinerjistik antitümör etki."
    },
    {
        "name": "Doxorubicin",
        "smiles": "COc1cccc2C(=O)c3c(O)c4CC(O)(C(=O)CO)CC(O[C@H]5C[C@H](N)[C@@H](O)[C@H](C)O5)c4c(O)c3C(=O)c12",
        "category": "Approved Chemotherapeutic (Mito-off-target)",
        "mitochondrial_target": "Mitochondrial Topoisomerase II & Iron/ROS",
        "therapeutic_indication": "Çeşitli Kanser Türleri (Lösemi, Meme, Lenfoma)",
        "mechanism_of_action": "Mito-DNA hasarı ve kardiyotoksisite yaratan ROS oluşumu",
        "is_approved": True,
        "notes": "Kullanımı sınırlayan ana faktör mitotoksisitedir (kardiyomiyopati)."
    },
    {
        "name": "Arsenic Trioxide",
        "smiles": "O=[As]O[As]=O",
        "category": "Repurposed Toxic Agent",
        "mitochondrial_target": "Mitochondrial Permeability Transition Pore (mPTP)",
        "therapeutic_indication": "Akut Promiyelositik Lösemi (APL)",
        "mechanism_of_action": "mPTP açılması, Glutatyon redoks dengesi bozulması ve apoptoz",
        "is_approved": True,
        "notes": "Klasik zehirden FDA onaylı hayat kurtarıcı lösemi ilacına dönüşümün en başarılı örneği."
    },
    {
        "name": "Bedaquiline",
        "smiles": "COc1ccc2c(c1)c(c(cn2)c3cccc4ccccc34)C(Cc5ccccc5)(CCN(C)C)C(O)(c6ccccc6)C",
        "category": "Approved Antibiotic (Mito-targeted design)",
        "mitochondrial_target": "Bacterial & Mycobacterial ATP Synthase",
        "therapeutic_indication": "İlaca Dirençli Tüberküloz (MDR-TB)",
        "mechanism_of_action": "Seçici ATP sentaz rotasyon inhibisyonu",
        "is_approved": True,
        "notes": "Mitokondriyal mekanizma benzerliğiyle çalışan bakteriyel enerji zehiri."
    },
    {
        "name": "MitoQ (Mitoquinone)",
        "smiles": "COc1c(C)c(=O)c(c(c1OC)C)CCCCCCCCCC[P+](c2ccccc2)(c3ccccc3)c4ccccc4",
        "category": "Investigational Mito-Therapeutic",
        "mitochondrial_target": "Mitochondrial Matrix / Inner Membrane (TPP+ Conjugate)",
        "therapeutic_indication": "Nörodejenerasyon, Karaciğer Hastalıkları, İskemi-Reperfüzyon",
        "mechanism_of_action": "TPP+ katyonu sayesinde mitokondriye hedeflenmiş koenzim Q türevi antioksidan",
        "is_approved": False,
        "notes": "Toksik mitokondriyal hedefleme motiflerinin (TPP+) terapötik kargo için kullanılması."
    },
    {
        "name": "Menadione (Vitamin K3)",
        "smiles": "CC1=CC(=O)c2ccccc2C1=O",
        "category": "Pro-oxidant Toxin Derivative",
        "mitochondrial_target": "Mitochondrial Redox Cycling / Complex I bypass",
        "therapeutic_indication": "Kanser hücresi seçici sitotoksisite",
        "mechanism_of_action": "Süperoksit üretimi, tiyol tükenmesi ve mitokondri kaynaklı nekroptoz",
        "is_approved": False,
        "notes": "Yüksek dozda mitotoksik, düşük/orta dozda vitamin K türevi ve immünomodülatör."
    },
    {
        "name": "Tamoxifen",
        "smiles": "CC/C(=C(/c1ccccc1)c2ccc(OCCN(C)C)cc2)c3ccccc3",
        "category": "Approved Anticancer / Mito-permeabilizer",
        "mitochondrial_target": "Complex I & Mitochondrial Membrane Fluidity",
        "therapeutic_indication": "Meme Kanseri (ER+)",
        "mechanism_of_action": "Östrojen reseptör blokajı + mitokondri membran yapısını bozarak apoptoz",
        "is_approved": True,
        "notes": "Antineoplastik etkisinin önemli bir kısmını mitokondriyel disfonksiyon üzerinden gösterir."
    },
    {
        "name": "Atovaquone",
        "smiles": "CC1CCC(CC1)c2c(O)c(=O)c3ccccc3c2=O",
        "category": "Approved Antiparasitic / Anticancer Repurposed",
        "mitochondrial_target": "Complex III (Cytochrome bc1)",
        "therapeutic_indication": "Pnömosistis pnömonisi, Malarya, Hipoksik Tümör Radyosensitizasyonu",
        "mechanism_of_action": "Tümör oksijen tüketim hızını (OCR) düşürerek radyoterapiye duyarlılaştırma",
        "is_approved": True,
        "notes": "Kompleks III inhibitörü toksin benzeri mekanizmayla çalışan onaylı ilaç."
    },
    {
        "name": "CCCP (Carbonyl cyanide m-chlorophenyl hydrazone)",
        "smiles": "N#CC(=NNC1=CC(=CC=C1)Cl)C#N",
        "category": "Classic Mitotoxin (Proton Ionophore / Uncoupler)",
        "mitochondrial_target": "Inner Mitochondrial Membrane Potential (Delta Psi)",
        "therapeutic_indication": "Mitofaji indüksiyonu / Obezite metabolik araştırmaları (Analog türevler)",
        "mechanism_of_action": "Zar potansiyelini çökertir, proton sızıntısı yaptırır ve PINK1/Parkin mitofajisini tetikler",
        "is_approved": False,
        "notes": "Doğrudan kullanımı dar terapötik pencereye sahiptir; kontrollü salınımlı analogları obezite ve karaciğer yağlanmasında araştırılmaktadır."
    }
]
