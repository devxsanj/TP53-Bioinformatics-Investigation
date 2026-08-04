# 🧬 T53 Bioinformatics AI & Protein Analyzer

An interactive Streamlit application powered by Meta AI's **ESM (Evolutionary Scale Modeling)** language models for protein sequence analysis, mutation prediction, and 3D structural visualization.

## ✨ Key Features
- 🧬 **ESM Model Integration:** Predicts protein masked language modeling tokens using Meta's ESM architectures.
- 🎨 **3D Molecular Viewer:** Interactive protein structure rendering via `py3Dmol`.
- 📊 **Bioinformatics & Survival Analysis:** Survival curves and data analytics using `lifelines` and `Plotly`.

## 🛠️ Tech Stack
- **Frontend/App:** Streamlit, Plotly
- **AI/ML Framework:** PyTorch, Hugging Face Transformers (`EsmForMaskedLM`, `AutoTokenizer`)
- **Bioinformatics:** py3Dmol, SciPy, Scikit-learn, Lifelines

## 🚀 Local Installation
```bash
git clone [https://github.com/YOUR_USERNAME/T53-BIOINFORMATICS-AI.git](https://github.com/YOUR_USERNAME/T53-BIOINFORMATICS-AI.git)
cd T53-BIOINFORMATICS-AI
pip install -r requirements.txt
streamlit run app.py