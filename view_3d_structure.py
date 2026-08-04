import py3Dmol

def generate_p53_3d_view(target_resi: int = 273, mut_name: str = "R273H"):
    """
    Fetches PDB 1TUP (p53 DNA-binding domain + DNA) and highlights target mutated residue.
    """
    print(f"⏳ Fetching 3D Protein Structure for p53 (PDB: 1TUP) highlighting position {target_resi}...")

    # Initialize py3Dmol Viewer
    view = py3Dmol.view(query="pdb:1TUP", width=800, height=600)

    # 1. Style the main p53 protein chains in translucent light blue cartoon
    view.setStyle({'protein': True}, {'cartoon': {'color': 'lightblue', 'opacity': 0.85}})

    # 2. Style the bound DNA double-helix backbone in gold sticks
    view.setStyle({'dna': True}, {'stick': {'colorscheme': 'goldCarbon', 'radius': 0.15}})

    # 3. Target Residue (e.g., Arg 273): Highlight in neon red spheres + sticks
    view.addStyle(
        {'resi': target_resi},
        {
            'sphere': {'color': 'red', 'radius': 1.2, 'opacity': 0.9},
            'stick': {'color': 'brightred', 'radius': 0.3}
        }
    )

    # 4. Add a floating 3D label pointing to the mutation position
    view.addLabel(
        f"MUTATION SITE: p.{mut_name} (Residue {target_resi})",
        {
            'fontColor': 'white',
            'backgroundColor': 'crimson',
            'fontSize': 14,
            'backgroundOpacity': 0.9
        },
        {'resi': target_resi}
    )

    # Set background color and zoom controls
    view.setBackgroundColor('black')
    view.zoomTo({'resi': target_resi})
    
    # Render and save to static HTML for instant web browser testing
    html_content = view._make_html()
    output_filename = "p53_3d_viewer.html"
    
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"✅ Interactive 3D Model generated! Open '{output_filename}' in your browser to inspect.")

if __name__ == "__main__":
    generate_p53_3d_view(target_resi=273, mut_name="R273H")