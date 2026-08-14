# ===============================================================
# EXPLAINABILITY TEST — for dti_v18_2_sparsity_nci_bindingdb.py
# Full research-style pipeline
#
# RUN THIS AFTER dti_v18_2_sparsity_nci_bindingdb.py has finished, in the SAME
# Kaggle/Jupyter session. Required in-scope objects:
#   model, test_df, explain_core, BINDING_AA, FUNCTIONAL_GROUPS,
#   drug_graph_cache, load_protein_embedding, pad_protein,
#   DTIModel, device, extract_cross_attention.
#
# Tailored to dti_v18_2_sparsity_nci_bindingdb.py:
#   • Dataset is BindingDB Kd (much larger + more diverse than
#     DAVIS; many non-kinase targets — the kinase-motif analysis
#     below will only apply to the kinase subset).
#   • Auxiliary losses in this training file are exactly TWO:
#       - gate_sparsity_loss
#       - nci_guided_loss   (chemistry-informed prior; sequence-based)
#     No region_overlap_loss, no locality, no diversity, no align.
#   • Attribution dict key is "smoothgrad" in this training file.
#     (The rename to "smoothed_gxi" was applied only in
#     dti_v18_2_revised.py.) The implementation is still
#     noise-averaged Gradient×Input — NOT classic SmoothGrad —
#     regardless of the dict-key name.
#   • Interpretation block reflects the reduced guidance set:
#     gate is NOT trained on motif positions; any DFG/HRD/VAIK
#     overlap is EMERGENT, not enforced by region_overlap_loss.
#   • extract_cross_attention is taken from the training file
#     and reads attention AFTER ResidueGate + LocalSelfAttn —
#     outputs are POST-GATED association maps, not contacts.
# ===============================================================

import numpy as np
import torch
from rdkit import Chem

print("\n" + "="*70)
print("EXPLAINER SAMPLE B (v18.2 NCI, BindingDB Kd) — IG-Centered Analysis")
print("="*70)


# ===============================================================
# HELPER FUNCTIONS
# ===============================================================
def _longest(seq, variants):
    for m in variants:
        p = seq.find(m)
        if p >= 0:
            return p
    return -1


def detect_motifs(seq):
    patterns = {"LGQGAFG": "LGQGAFG", "VAIK": "VAIK", "HRD": "HRD", "DFG": "DFG"}
    motifs_found = []
    for name, mseq in patterns.items():
        start = 0
        while True:
            pos = seq.find(mseq, start)
            if pos == -1:
                break
            motifs_found.append({"name": name, "start": pos,
                                 "end": pos + len(mseq) - 1})
            start = pos + 1
    anchors = {
        "DFG": _longest(seq, ["DFGLAKL", "DFGLAK", "DFG"]),
        "HRD": _longest(seq, ["HRDLAARN", "HRD"]),
        "VAIK": _longest(seq, ["VAIKEL", "VAIK"]),
        "LGQGAFG": seq.find("LGQGAFG"),
    }
    return motifs_found, anchors


def _motif_overlap(motifs_found, *index_sets):
    results = []
    for motif in motifs_found:
        mrange = set(range(motif["start"], motif["end"] + 1))
        ovs = [sorted(mrange & s) for s in index_sets]
        if any(ovs):
            results.append((motif, ovs))
    return results


def safe_region(s, e, L):
    return max(0, s), min(L, e)


def print_residue_table(title, indices, seq, score_vec, score_label,
                        binding_aa=None):
    print(f"\n{'='*70}")
    print(title)
    print(f"{'='*70}")
    for rank, idx in enumerate(indices, 1):
        if idx >= len(seq):
            continue
        aa = seq[idx]
        mark = " ★" if (binding_aa and aa in binding_aa) else ""
        print(f"{rank:>2}. Residue {idx:>4} {aa} | "
              f"{score_label}={score_vec[idx]:.4f}{mark}")


def print_atom_table(drug_smiles, drug_attr, top_k=25):
    print(f"\n{'='*70}")
    print("TOP DRUG ATOMS")
    print(f"{'='*70}")
    mol = Chem.MolFromSmiles(drug_smiles)
    if mol is None:
        print("Invalid molecule"); return
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    fused = drug_attr["fused"]; grad = drug_attr["grad"]; mask = drug_attr["mask"]
    top_idx = np.argsort(fused)[::-1][:top_k]
    for rank, idx in enumerate(top_idx, 1):
        if idx >= len(symbols):
            continue
        print(f"{rank:>2}. Atom {idx:>3} ({symbols[idx]}) | "
              f"fused={fused[idx]:.4f} grad={grad[idx]:.4f} mask={mask[idx]:.4f}")


def print_functional_groups(fgs, top_k=10):
    print(f"\n{'='*70}")
    print("FUNCTIONAL GROUPS")
    print(f"{'='*70}")
    seen = set(); shown = 0
    for fg in fgs:
        key = (fg["group"], tuple(fg["atoms"]))
        if key in seen:
            continue
        seen.add(key); shown += 1
        print(f"{shown:>2}. {fg['group']:<18} atoms={fg['atoms']} "
              f"score={fg['score']:.4f}")
        if shown >= top_k:
            break
    if shown == 0:
        print("No functional groups detected")


def build_anchored_regions(L, dfg_pos, hrd_pos, vaik_pos, gly_pos):
    regions = []
    if gly_pos >= 0:
        regions.append(("P-loop (LGQGAFG)", *safe_region(gly_pos, gly_pos + 7, L)))
    elif vaik_pos >= 0:
        regions.append(("P-loop (est<-VAIK)", *safe_region(vaik_pos - 28, vaik_pos - 18, L)))
    elif dfg_pos >= 0:
        s, e = safe_region(dfg_pos - 230, dfg_pos - 210, L)
        if e > s:
            regions.append(("P-loop (est<-DFG)", s, e))
    if vaik_pos >= 0:
        regions.append(("aC-helix (<-VAIK)", *safe_region(vaik_pos - 18, vaik_pos - 5, L)))
    elif hrd_pos >= 0:
        regions.append(("aC-helix (est<-HRD)", *safe_region(hrd_pos - 135, hrd_pos - 115, L)))
    elif dfg_pos >= 0:
        s, e = safe_region(dfg_pos - 175, dfg_pos - 155, L)
        if e > s:
            regions.append(("aC-helix (est<-DFG)", s, e))
    if dfg_pos >= 0:
        regions.append(("Pre-DFG / b5", *safe_region(dfg_pos - 30, dfg_pos - 8, L)))
    if hrd_pos >= 0 and dfg_pos >= 0:
        mid = (hrd_pos + dfg_pos) // 2
        regions.append(("Hinge (HRD<->DFG)", *safe_region(mid - 5, mid + 5, L)))
    elif dfg_pos >= 0:
        s, e = safe_region(dfg_pos - 48, dfg_pos - 36, L)
        if e > s:
            regions.append(("Hinge (est<-DFG)", s, e))
    if hrd_pos >= 0:
        regions.append(("Catalytic loop (HRD)", *safe_region(hrd_pos - 2, hrd_pos + 8, L)))
    elif dfg_pos >= 0:
        regions.append(("Catalytic (est<-DFG)", *safe_region(dfg_pos - 10, dfg_pos + 2, L)))
    if dfg_pos >= 0:
        regions.append(("Activation loop", *safe_region(dfg_pos, dfg_pos + 18, L)))
    return regions


def choose_explainability_sample(frame, ordinal=0):
    candidates = []
    compact = []
    for position, (_, row) in enumerate(frame.iterrows()):
        seq = row["Target"]
        if len(seq) > MAX_TRAIN_LEN:
            continue
        anchors_found = sum(motif in seq for motif in ("DFG", "HRD", "VAIK"))
        mol = Chem.MolFromSmiles(row["Drug"])
        if mol is not None and 6 <= mol.GetNumAtoms() <= 80:
            compact.append(position)
        if anchors_found >= 2 and mol is not None and 6 <= mol.GetNumAtoms() <= 80:
            candidates.append(position)
    if candidates:
        return candidates[min(ordinal, len(candidates) - 1)]
    if compact:
        return compact[min(ordinal, len(compact) - 1)]
    return min(ordinal, len(frame) - 1)


# ===============================================================
# SAMPLE
# ===============================================================
sample_idx = choose_explainability_sample(test_df, ordinal=1)
sample_row = test_df.iloc[sample_idx]
drug_test  = sample_row["Drug"]
prot_test  = sample_row["Target"]

print(f"Sample index   : {sample_idx}")
print(f"Protein length : {len(prot_test)}")
mol = Chem.MolFromSmiles(drug_test)
print(f"Drug atoms     : {mol.GetNumAtoms() if mol else 'invalid molecule'}")


# ===============================================================
# COMPUTE
# ===============================================================
result = explain_core(model, drug_test, prot_test,
                      top_k=25, run_masking=True, masking_top_k=15)
print(f"Predicted pKd  : {result['pred']:.4f}")


# ===============================================================
# EXTRACT SIGNALS
#   NOTE: dti_v18_2_sparsity_nci.py keeps the original
#         "smoothgrad" key. (The rename to "smoothed_gxi" exists
#         only in dti_v18_2_revised.py.) The implementation is
#         still noise-averaged Gradient×Input — NOT classic
#         SmoothGrad — regardless of the dict-key name.
# ===============================================================
drug_attr    = result["drug_attr"]
prot_attr    = result["prot_attr"]
primary_attr = prot_attr["ig_stabilized"]
ig_scores    = prot_attr["ig"]
sg_scores    = prot_attr["smoothgrad"]    # original key (sparsity_nci file did not rename it)
gate_map     = prot_attr["gate_map"]
top_attr_idx = result["top_attr_idx"]
top_gate_idx = result["top_gate_idx"]
fgs          = result["functional_groups"]
mask_test    = result["masking"]
attn_map     = prot_attr.get("attention_map", None)   # not produced by
                                                      # explain_core in
                                                      # the revised file


# ===============================================================
# 1) TOP ATTRIBUTED RESIDUES  (IG + Smoothed G×I)
# ===============================================================
print(f"\n{'='*70}")
print("TOP ATTRIBUTED RESIDUES")
print(f"{'='*70}")
for rank, idx in enumerate(top_attr_idx, 1):
    if idx >= len(prot_test):
        continue
    aa = prot_test[idx]
    mark = " ★" if aa in BINDING_AA else ""
    print(f"{rank:>2}. Residue {idx:>4} {aa} | score={primary_attr[idx]:.4f} "
          f"IG={ig_scores[idx]:.4f} sG×I={sg_scores[idx]:.4f}{mark}")


# ===============================================================
# 2) TOP GATE-LOCALIZED RESIDUES  (Residue Gate)
# ===============================================================
print_residue_table("TOP GATE-LOCALIZED RESIDUES",
                    top_gate_idx, prot_test, gate_map, "gate", BINDING_AA)


# ===============================================================
# 3) TOP DRUG ATOMS  (Grad×Input + Atom Masking)
# ===============================================================
print_atom_table(drug_test, drug_attr, top_k=25)


# ===============================================================
# 4) FUNCTIONAL GROUPS  (from top drug atoms)
# ===============================================================
print_functional_groups(fgs, top_k=10)


# ===============================================================
# KINASE MOTIF ANALYSIS
# ===============================================================
print(f"\n{'='*70}")
print("KINASE MOTIF ANALYSIS")
print(f"{'='*70}")
motifs_found, anchors = detect_motifs(prot_test)
for m in motifs_found:
    print(f"{m['name']:<10} at residues {m['start']}-{m['end']}")
if not motifs_found:
    print("No kinase motifs detected")

dfg_pos  = anchors["DFG"]
hrd_pos  = anchors["HRD"]
vaik_pos = anchors["VAIK"]
gly_pos  = anchors["LGQGAFG"]
n_anchors = sum(x >= 0 for x in anchors.values())
is_kinase = n_anchors >= 1

print(f"\nAnchor positions")
print(f"  DFG     : {dfg_pos if dfg_pos >= 0 else 'not found'}")
print(f"  HRD     : {hrd_pos if hrd_pos >= 0 else 'not found'}")
print(f"  VAIK    : {vaik_pos if vaik_pos >= 0 else 'not found'}")
print(f"  LGQGAFG : {gly_pos if gly_pos >= 0 else 'not found'}")
print(f"  Kinase  : {'YES' if is_kinase else 'NO'} ({n_anchors} anchor(s))")


# ===============================================================
# MOTIF OVERLAP
# ===============================================================
print(f"\n{'='*70}")
print("MOTIF OVERLAP")
print(f"{'='*70}")
attr_set = set(top_attr_idx)
gate_set = set(top_gate_idx)
motif_attr_hits = 0
motif_gate_hits = 0
for motif, (a_ov, g_ov) in _motif_overlap(motifs_found, attr_set, gate_set):
    print(f"{motif['name']:<10}")
    if a_ov:
        motif_attr_hits += len(a_ov)
        print(f"  Attribution hits : {a_ov}")
    if g_ov:
        motif_gate_hits += len(g_ov)
        print(f"  Gate hits        : {g_ov}")
if motif_attr_hits == 0 and motif_gate_hits == 0:
    print("No motif overlap with top residues")


# ===============================================================
# REGION SCORES (silent)
# ===============================================================
L = len(prot_test)
if is_kinase:
    regions = build_anchored_regions(L, dfg_pos, hrd_pos, vaik_pos, gly_pos)
else:
    regions = [
        ("P-loop",     int(L*0.15), int(L*0.25)),
        ("aC-helix",   int(L*0.30), int(L*0.40)),
        ("Catalytic",  int(L*0.45), int(L*0.60)),
        ("Activation", int(L*0.65), int(L*0.85)),
    ]

region_scores = []
for name, s, e in regions:
    if s >= e or s >= L:
        continue
    rrange = set(range(s, e))
    ma = float(primary_attr[s:e].mean())
    mg = float(gate_map[s:e].mean())
    na = len(rrange & attr_set)
    ng = len(rrange & gate_set)
    region_scores.append((name, ma, mg, na, ng))


# ===============================================================
# DOMINANT REGIONS
# ===============================================================
print(f"\n{'='*70}")
print("DOMINANT REGIONS")
print(f"{'='*70}")
print("By attribution:")
for rank, (name, ma, mg, na, ng) in enumerate(
        sorted(region_scores, key=lambda x: -x[1]), 1):
    print(f"  {rank}. {name:<24} attr={ma:.4f} a_hits={na}")
print("By gate:")
for rank, (name, ma, mg, na, ng) in enumerate(
        sorted(region_scores, key=lambda x: -x[2]), 1):
    print(f"  {rank}. {name:<24} gate={mg:.4f} g_hits={ng}")


# ===============================================================
# OPTIONAL ATTENTION ANALYSIS
#   explain_core in the revised file does NOT inject an
#   "attention_map" key, so this block is silent unless the host
#   notebook adds one.
# ===============================================================
if attn_map is not None:
    top_attn = list(np.argsort(attn_map)[::-1][:15])
    print_residue_table("ATTENTION ANALYSIS", top_attn,
                        prot_test, attn_map, "attn")


# ===============================================================
# 5) CAUSAL MASKING VALIDATION + FINAL SUMMARY
# ===============================================================
active_gate = int(np.sum(gate_map > 0.5))
Lc = min(len(primary_attr), len(gate_map))
corr = float(np.corrcoef(primary_attr[:Lc], gate_map[:Lc])[0, 1])

print(f"\n{'='*70}")
print("FINAL SUMMARY")
print(f"{'='*70}")
if mask_test is not None:
    ratio = mask_test.get("causal_ratio", None)
    if ratio is not None:
        quality = ("EXCELLENT" if ratio > 10 else
                   "STRONG"    if ratio > 5  else
                   "MODERATE"  if ratio > 2  else "WEAK")
        print(f"Causal ratio           : {ratio:.2f}x [{quality}]")
print(f"Attribution-gate corr  : {corr:.4f}")
print(f"Active gate residues   : {active_gate}")


# ===============================================================
# INTERPRETATION
#   Adapted for the FULL v18.2 model: the gate is GUIDED here
#   (sparsity + locality + region_overlap + diversity + alignment
#   + chemistry-informed). Any motif alignment is therefore a
#   COMBINATION of induced (via region_overlap_loss and the
#   chemistry-informed prior) and emergent components — NOT a
#   purely emergent finding as in the gate-only/no-guidance
#   ablation.
# ===============================================================
print(f"\n{'='*70}")
print("INTERPRETATION")
print(f"{'='*70}")
if motif_attr_hits > 0 and motif_gate_hits > 0:
    print("Attribution and gate localization both align with kinase")
    print("motifs. In this training file (sparsity + nci only, BindingDB):")
    print("  - sparsity loss does NOT induce motif alignment;")
    print("  - nci_guided uses residue-type compatibility only;")
    print("    it does NOT target DFG/HRD/VAIK/LGQGAFG positions.")
    print("So motif alignment of the GATE here is largely EMERGENT,")
    print("not enforced — closer to a discovery than to a constraint.")
    print("IG signal is independent of the gate-guidance losses.")
elif motif_gate_hits > 0:
    print("Gate localization aligns with kinase motifs while IG")
    print("attribution highlights affinity-relevant residues outside")
    print("the canonical motifs. In this file the gate is NOT trained")
    print("on motif positions (no region_overlap_loss), so the gate-")
    print("motif overlap is EMERGENT, not enforced.")
elif motif_attr_hits > 0:
    print("IG attribution captures kinase motifs while gate")
    print("localization remains broader / less motif-specific.")
else:
    if not is_kinase:
        print("Non-kinase protein — motif overlap not expected.")
    else:
        print("Weak motif alignment — expected if gate sparsity and")
        print("residue-type compatibility alone are insufficient to")
        print("re-discover kinase motifs without region_overlap_loss.")
print("="*70)


# ===============================================================
# CROSS-ATTENTION  GROUP <-> MOTIF/REGION  (exploratory associations)
# Uses extract_cross_attention from dti_v18_2_sparsity_nci_bindingdb.py
# (full path: ResidueGate -> LocalSelfAttn -> CrossAttn). The
# returned map is a POST-GATED ATOM-RESIDUE ASSOCIATION map, NOT
# an interaction or contact map.
# ===============================================================
print(f"\n{'='*70}")
print("CROSS-ATTENTION  GROUP <-> MOTIF/REGION  (exploratory associations)")
print(f"{'='*70}")


def _group_membership(smiles):
    mol = Chem.MolFromSmiles(smiles)
    out = {}
    if mol is None:
        return out
    for name, sm in FUNCTIONAL_GROUPS.items():
        pat = Chem.MolFromSmarts(sm)
        if pat is None:
            continue
        atoms = set()
        for match in mol.GetSubstructMatches(pat):
            atoms.update(match)
        if atoms:
            out[name] = sorted(atoms)
    return out


def _regions_for(seq):
    _, anch = detect_motifs(seq)
    Lr = len(seq)
    regs = build_anchored_regions(
        Lr, anch["DFG"], anch["HRD"], anch["VAIK"], anch["LGQGAFG"])
    return [(n, s, e) for (n, s, e) in regs if e > s and s < Lr]


def _enrichment_matrix(A, symbols, seq, membership, regions):
    L = len(seq)
    groups = [g for g in membership if any(a < A.shape[0] for a in membership[g])]
    rnames = [r[0] for r in regions]
    M = np.zeros((len(groups), len(rnames)))
    for gi, gname in enumerate(groups):
        idx = [a for a in membership[gname] if a < A.shape[0]]
        gvec = A[idx, :].mean(axis=0)
        total = gvec.sum() + 1e-12
        for ri, (rn, s, e) in enumerate(regions):
            seg = gvec[s:e]
            rlen = max(e - s, 1)
            obs_density = seg.sum() / rlen
            exp_density = total / L
            M[gi, ri] = obs_density / (exp_density + 1e-12)
    return groups, rnames, M


def _rank(groups, rnames, M, top=12):
    pairs = [(groups[gi], rnames[ri], M[gi, ri])
             for gi in range(len(groups)) for ri in range(len(rnames))]
    pairs.sort(key=lambda x: -x[2])
    return pairs[:top]


ca = extract_cross_attention(model, drug_test, prot_test, layer=0)
A_ca   = ca["A"]
sym_ca = ca["symbols"]
seq_ca = ca["seq"]
print(f"A (atoms x residues): {A_ca.shape} | row-sum~{A_ca.sum(1).mean():.3f}")
print("Note: A is a POST-GATED association map, not an interaction/contact map.")

mem  = _group_membership(drug_test)
regs = _regions_for(seq_ca)

if not mem:
    print("No functional groups matched — skipping cross-attention map.")
elif not regs:
    print("No kinase motifs detected — skipping cross-attention map.")
else:
    groups, rnames, M_enr = _enrichment_matrix(A_ca, sym_ca, seq_ca, mem, regs)

    print("\nGROUP x REGION  (ENRICHMENT = observed / uniform-expected)")
    hdr = "%-16s" % "" + "".join("%16s" % r[:15] for r in rnames)
    print(hdr)
    for gi, g in enumerate(groups):
        n_at = len([a for a in mem[g] if a < A_ca.shape[0]])
        line = "%-16s" % g + "".join("%16.2f" % M_enr[gi, j]
                                     for j in range(len(rnames)))
        print(line + f"   (n_atoms={n_at})")

    print("\nTOP GROUP -> REGION ASSOCIATIONS (enrichment)")
    for i, (g, r, v) in enumerate(_rank(groups, rnames, M_enr), 1):
        print(f"  {i:>2}. {g:<16} -> {r:<20} {v:.2f}x expected")

    # ---- CONTROL: untrained model -------------------------------
    print("\n" + "-" * 70)
    print("CONTROL — UNTRAINED model (fresh weights). High enrichment")
    print("here = length/architecture artifact, NOT learned signal:")
    try:
        torch.manual_seed(0)
        fresh = DTIModel(device).to(device)
        ca0 = extract_cross_attention(fresh, drug_test, prot_test, layer=0)
        g0, rn0, M0 = _enrichment_matrix(
            ca0["A"], ca0["symbols"], ca0["seq"], mem, _regions_for(ca0["seq"]))
        for i, (g, r, v) in enumerate(_rank(g0, rn0, M0, top=5), 1):
            print(f"  {i}. {g:<16} -> {r:<20} {v:.2f}x  (untrained)")
        del fresh
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  (skipped: {e})")

print("\n" + "="*70)
print("EXPLAINABILITY TEST COMPLETE")
print("="*70)