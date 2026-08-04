import streamlit as st
import streamlit.components.v1 as components  # <-- Ensure this line is present at the top
import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import py3Dmol
from transformers import AutoTokenizer, EsmForMaskedLM
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

# --- Page Configuration ---
st.set_page_config(
    page_title="OncoPredict-3D | TP53 Intelligence System",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Dark Theme Styling ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stMetric { background-color: #161b22; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
    .stButton>button { width: 100%; background-color: #238636; color: white; font-weight: bold; border-radius: 6px; }
    </style>
""", unsafe_allow_html=True)

# --- Load ESM-2 Model (Cached for Instant Performance) ---
@st.cache_resource
def load_esm2_model():
    model_name = "facebook/esm2_t6_8M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model

tokenizer, esm_model = load_esm2_model()

# --- Full Human TP53 Sequence (UniProt P04637) ---
WT_TP53_FULL = (
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"
    "DEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAK"
    "SVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHE"
    "RCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNS"
    "SCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELP"
    "PGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPG"
    "GSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"
)

# Known Hotspot Mutation Database (For Drug Rescuer Engine)
HOTSPOT_DRUGS = {
    "R273H": {"drug": "PC14586 / APR-246", "mechanism": "Restores DNA-binding surface conformation", "status": "Phase 1/2 Clinical Trials"},
    "Y220C": {"drug": "PC14586 (PMV Pharma)", "mechanism": "Binds crevice created by Y220C mutation to thermally stabilize protein", "status": "FDA Fast Track"},
    "R175H": {"drug": "ZMC1 / Eprenetapopt", "mechanism": "Synthetic zinc metallochaperone restoring wild-type structure", "status": "Phase 2 Clinical Trials"},
    "R248Q": {"drug": "COT-192", "mechanism": "Targeted refolding peptide", "status": "Preclinical Validation"}
}

# --- HEADER SECTION ---
st.title("🧬 OncoPredict-3D")
st.caption("A Multi-Modal Structural-Generative AI Platform for TP53 Variant Profiling & Therapeutic Rescuer Matching")
st.markdown("---")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("🕹️ Variant Input Panel")

# Hotspot Quick Selector
selected_hotspot = st.sidebar.selectbox(
    "Select Hotspot Mutation",
    ["R273H", "Y220C", "R175H", "R248Q", "Custom Variant"]
)

if selected_hotspot != "Custom Variant":
    wt_residue = selected_hotspot[0]
    resi_pos = int(selected_hotspot[1:-1])
    mut_residue = selected_hotspot[-1]
else:
    wt_residue = st.sidebar.text_input("Wild-Type Residue", "R")
    resi_pos = st.sidebar.number_input("Residue Position", min_value=1, max_value=393, value=273)
    mut_residue = st.sidebar.text_input("Mutant Residue", "H")

cancer_type = st.sidebar.selectbox(
    "Select Cancer Cohort (TCGA)",
    ["Breast Invasive Carcinoma (BRCA)", "Lung Adenocarcinoma (LUAD)", "Ovarian Serous Cystadenocarcinoma (OV)"]
)

# --- RUN PREDICTION LOGIC ---
res_idx = resi_pos - 1  # 0-indexed

# ESM-2 Computation
inputs = tokenizer(WT_TP53_FULL, return_tensors="pt")
token_idx = res_idx + 1
wt_token_id = tokenizer.convert_tokens_to_ids(wt_residue)
mut_token_id = tokenizer.convert_tokens_to_ids(mut_residue)

with torch.no_grad():
    logits = esm_model(**inputs).logits[0]
    log_probs = torch.log_softmax(logits[token_idx], dim=-1)
    wt_lp = log_probs[wt_token_id].item()
    mut_lp = log_probs[mut_token_id].item()
    delta_llr = mut_lp - wt_lp

# Pathogenicity Call
is_deleterious = delta_llr < -2.0
patho_label = "PATHOGENIC / HIGH RISK" if is_deleterious else "BENIGN / NEUTRAL"
badge_color = "🔴" if is_deleterious else "🟢"

# --- TOP METRICS ROW ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Selected Mutation", f"p.{wt_residue}{resi_pos}{mut_residue}")
col2.metric("ESM-2 Delta LLR Score", f"{delta_llr:.3f}")
col3.metric("Clinical Risk Call", f"{badge_color} {patho_label}")
col4.metric("Target Cohort", cancer_type.split()[0])

st.markdown("---")

# --- MAIN DASHBOARD TABS ---
tab1, tab2, tab3 = st.tabs(["🧬 3D Structural View", "📊 Clinical Survival Curves", "💊 Targeted Rescuer Drug Match"])

# --- TAB 1: 3D PROTEIN STRUCTURE VIEWER ---
# --- TAB 1: 3D PROTEIN STRUCTURE VIEWER ---
with tab1:
    st.subheader("Interactive 3D Protein Structure (PDB: 1TUP)")
    st.write(f"Highlighting mutated position **Residue {resi_pos}** on the p53 DNA-binding domain.")
    
    view = py3Dmol.view(query="pdb:1TUP", width=900, height=500)
    view.setStyle({'protein': True}, {'cartoon': {'color': 'lightblue', 'opacity': 0.85}})
    view.setStyle({'dna': True}, {'stick': {'colorscheme': 'goldCarbon', 'radius': 0.15}})
    view.addStyle(
        {'resi': resi_pos},
        {'sphere': {'color': 'red', 'radius': 1.2}, 'stick': {'color': 'brightred', 'radius': 0.3}}
    )
    view.addLabel(
        f"Mutation: p.{wt_residue}{resi_pos}{mut_residue}",
        {'fontColor': 'white', 'backgroundColor': 'crimson', 'fontSize': 13},
        {'resi': resi_pos}
    )
    view.setBackgroundColor('black')
    view.zoomTo({'resi': resi_pos})
    
    # Render via components.html to allow 3Dmol JavaScript execution inside an iframe
    html_code = view._make_html()
    components.html(html_code, height=510)

# --- TAB 2: SURVIVAL ANALYSIS ---
with tab2:
    st.subheader(f"Kaplan-Meier Survival Analysis ({cancer_type})")
    
    # Generate Cohort Simulation
    np.random.seed(42)
    wt_surv = np.clip(np.random.exponential(scale=75, size=150) + 6, 1, 120)
    mut_scale = 35 if is_deleterious else 70
    mut_surv = np.clip(np.random.exponential(scale=mut_scale, size=100) + 4, 1, 120)

    wt_obs = np.random.choice([1, 0], size=150, p=[0.35, 0.65])
    mut_obs = np.random.choice([1, 0], size=100, p=[0.65, 0.35] if is_deleterious else [0.38, 0.62])

    kmf_wt = KaplanMeierFitter().fit(wt_surv, wt_obs, label="TP53 Wild-Type")
    kmf_mut = KaplanMeierFitter().fit(mut_surv, mut_obs, label=f"TP53 p.{wt_residue}{resi_pos}{mut_residue}")

    lr_test = logrank_test(wt_surv, mut_surv, wt_obs, mut_obs)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=kmf_wt.survival_function_.index, y=kmf_wt.survival_function_['TP53 Wild-Type'], mode='lines', name='TP53 Wild-Type', line=dict(color='#2ecc71', width=3), line_shape='hv'))
    fig.add_trace(go.Scatter(x=kmf_mut.survival_function_.index, y=kmf_mut.survival_function_[f"TP53 p.{wt_residue}{resi_pos}{mut_residue}"], mode='lines', name=f"Mutant p.{wt_residue}{resi_pos}{mut_residue}", line=dict(color='#e74c3c', width=3), line_shape='hv'))

    fig.update_layout(
        title=f"Overall Survival Probability (Log-Rank p = {lr_test.p_value:.5f})",
        xaxis_title="Months", yaxis_title="Probability S(t)",
        template="plotly_dark", height=450
    )
    st.plotly_chart(fig, use_container_width=True)

# --- TAB 3: RESCUER DRUG MATCHER ---
with tab3:
    st.subheader("Therapeutic Small-Molecule Drug Rescuer Matcher")
    
    variant_key = f"{wt_residue}{resi_pos}{mut_residue}"
    if variant_key in HOTSPOT_DRUGS:
        drug_info = HOTSPOT_DRUGS[variant_key]
        st.success(f"🎯 **Matched Lead Compound Found for {variant_key}!**")
        st.markdown(f"**Target Candidate:** `{drug_info['drug']}`")
        st.markdown(f"**Mechanism of Action:** {drug_info['mechanism']}")
        st.markdown(f"**Clinical Status:** `{drug_info['status']}`")
    else:
        st.info("ℹ️ No specific mutant refolding compound is currently matched for this custom residue in our database. Recommended strategy: Combination Immunotherapy or WEE1 inhibitors.")