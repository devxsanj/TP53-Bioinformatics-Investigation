import torch
from transformers import AutoTokenizer, EsmForMaskedLM

def analyze_tp53_variant():
    model_name = "facebook/esm2_t6_8M_UR50D"
    print("⏳ Loading ESM-2 Protein Language Model...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name)
    model.eval()
    print("✅ ESM-2 Model loaded successfully!\n")

    # Full-length Human TP53 Sequence (UniProt P04637, 393 aa)
    WT_TP53_FULL = (
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"
        "DEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAK"
        "SVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHE"
        "RCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNS"
        "SCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELP"
        "PGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPG"
        "GSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"
    )

    # Residue 273 (Arg / R) is at 0-based index 272
    res_pos = 272  
    wt_aa = "R"
    mut_aa = "H"

    # Verify wild-type residue at position 273
    assert WT_TP53_FULL[res_pos] == wt_aa, f"Expected {wt_aa} at position {res_pos + 1}, found {WT_TP53_FULL[res_pos]}"

    # Tokenize full sequence
    inputs = tokenizer(WT_TP53_FULL, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0]  # Shape: [seq_len, vocab_size]

    # ESM token offset: token 0 is <cls>, so sequence index maps to index + 1
    token_idx = res_pos + 1
    wt_token_id = tokenizer.convert_tokens_to_ids(wt_aa)
    mut_token_id = tokenizer.convert_tokens_to_ids(mut_aa)

    log_probs = torch.log_softmax(logits[token_idx], dim=-1)
    
    wt_log_prob = log_probs[wt_token_id].item()
    mut_log_prob = log_probs[mut_token_id].item()
    delta_llr = mut_log_prob - wt_log_prob

    # Classification threshold (typically delta LLR < -2.5 indicates deleterious)
    impact = "PATHOGENIC / DELETERIOUS" if delta_llr < -2.0 else "BENIGN / NEUTRAL"

    print("=" * 50)
    print(f"🧬 TP53 MUTATION ANALYZED: p.{wt_aa}{res_pos + 1}{mut_aa}")
    print("=" * 50)
    print(f"• ESM-2 Delta Log-Likelihood: {delta_llr:.4f}")
    print(f"• Wild-type Log-Probability:  {wt_log_prob:.4f}")
    print(f"• Mutant Log-Probability:     {mut_log_prob:.4f}")
    print(f"• Predicted Clinical Impact:   {impact}")
    print("=" * 50)

if __name__ == "__main__":
    analyze_tp53_variant()