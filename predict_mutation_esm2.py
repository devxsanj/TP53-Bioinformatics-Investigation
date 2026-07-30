import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

def predict_binding_sites(protein_sequence, model_path="AmelieSchreiber/esm2_t6_8M_general_binding_sites_v2"):
    """
    Predicts binding sites for a given protein sequence using ESM-2.
    """
    print(f"Loading ESM-2 model: {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    
    # Put the model in evaluation mode
    model.eval()
    
    print("Tokenizing sequence...")
    inputs = tokenizer(protein_sequence, return_tensors="pt")
    
    print("Running inference...")
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get the predicted classes (0 = not binding site, 1 = binding site)
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)
    
    # Map predictions back to the sequence
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    results = []
    # Skip the special tokens <cls> and <eos>
    for token, pred in zip(tokens[1:-1], predictions[0][1:-1]):
        results.append({
            "amino_acid": token,
            "is_binding_site": bool(pred.item())
        })
        
    return results

if __name__ == "__main__":
    # Example: First 50 amino acids of human p53 (Wild Type)
    p53_wild_type = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQ"
    
    # Example: A simulated mutation (e.g., L22 to P mutation)
    p53_mutant = "MEEPQSDPSVEPPLSQETFSDPWKLLPENNVLSPLPSQAMDDLMLSPDDIEQ" 
    
    print("--- Testing Wild Type p53 ---")
    wt_results = predict_binding_sites(p53_wild_type)
    binding_residues_wt = [i for i, r in enumerate(wt_results) if r["is_binding_site"]]
    print(f"Wild Type Binding Residue Indices: {binding_residues_wt}")
    
    print("\n--- Testing Mutant p53 ---")
    mut_results = predict_binding_sites(p53_mutant)
    binding_residues_mut = [i for i, r in enumerate(mut_results) if r["is_binding_site"]]
    print(f"Mutant Binding Residue Indices: {binding_residues_mut}")
    
    if binding_residues_wt != binding_residues_mut:
        print("\nConclusion: The AI model detects a difference in binding potential due to the mutation!")
    else:
        print("\nConclusion: The AI model suggests this specific mutation may not disrupt this binding region.")