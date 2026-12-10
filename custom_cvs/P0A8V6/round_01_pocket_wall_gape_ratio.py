"""LLM-designed protein-specific Collective Variable.

Target ID   : P0A8V6
Round       : 1
CV Name     : pocket_wall_gape_ratio
Model       : workbuddy/deepseek-v4.1-flash
Timestamp   : 2026-12-10T10:26:04Z
Description : Dimensionless SE(3)-invariant pocket-breathing coordinate for the buried helical pocket of P0A8V6: 0.55*(CB-centroid distance between helix-A wall [102,105,106,109,110,149,153] and the B+C helix wall [172,175,176,179,180,183,184,219,220,223,224,227]) normalized by its reference value, plus 0.45*(mean CB-shell radius of the 19-residue 5 A ligand lining set) normalized by its reference value. Equals 1.0 at the Boltz-2 default prediction.

Rationale:
  - Diagnosis      : P0A8V6 is a 243-aa helical protein (H=161, E=4) with a single PAE domain but a clear bilobal Fiedler split: lobe1 = [1-95]+[239-243], lobe2 = [96-236]. The 16-heavy-atom ligand sits intra-domain inside lobe2: 35 of 36 lining residues within 8 A come from lobe2 (only 1 from lobe1), and the 0-5 A shell (19 residues: 102,105,106,109,110,149,153,172,175,176,179,180,183,184,219,220,223,224,227) is almost entirely alpha-helical. Ray-cast burial=0.98, openness=0.02, SASA=298 A^2 -> a closed_buried pocket. The critical CB-CB inter-helix contacts are all tight (6.02-6.43 A) and define a triangular pocket wall of helix A (102-110 + 149-153), helix B (~172-184) and helix C (~219-227), with A-B (102-179, 105-172) and B-C (179-183, 183-227, 223-227) interfaces both near 6 A. ANM modes are all domain_hinge (w=0.36/0.34/0.20) with hotspots concentrated in the N-terminal lobe (37-54, 79-85, 66-74, 33-40) and 122-126; the low-pLDDT flexible tails (1-10, 235-243) are far from the ligand. Thus the pocket degree of freedom, not the N-terminal lobe hinge, is the functionally relevant coordinate here.
  - Hypothesis     : Boltz-2's default prediction is a closed/ligand-stabilized state of a helical-bundle pocket. The plausible alternative conformation is a hinge-type SPLAYING of the helical pocket walls inside lobe2 (the 102-110 / 149-153 helix wall moving away from the 172-184 + 219-227 bundle), i.e. pocket breathing rather than a global inter-lobe rigid-body rotation (which cannot open this pocket because lobe1 contributes only 1 lining residue). I therefore design a dimensionless, strictly SE(3)-invariant 'pocket gape + shell radius' CV: CV = 0.55*(d_AB/d_AB_ref) + 0.45*(r_shell/r_shell_ref), where d_AB is the distance between the CB centroid of the A-wall (102,105,106,109,110,149,153) and the CB centroid of the B+C wall (172,175,176,179,180,183,184,219,220,223,224,227), and r_shell is the mean radius of the 19-residue 5 A lining CB shell about its own centroid. Both terms equal 1.0 at the reference so beta values lie on the exact numeric scale of the CV. Only internal distances are used (no alignment, no vector dot-products against ref), so the CV is rigid-motion invariant and does not dissipate force into the flexible 1-10/235-243 tails.
  - Expected Effect: beta>1 (opening): pocket gape and lining-shell radius expand 7-21% (~0.6-1.8 A of wall separation), pocket SASA/openness increase from 298 A^2 / 0.02, RMSF localizes to pocket helices 102-110, 149-153, 172-184 and 219-227, PC1 dominated by one monotonic pocket-splay mode with Spearman >= 0.9, and hybrid-mode physical pass rate >= 0.70. beta<1 (0.90/0.95) probes the compaction direction: walls are already at 6.0-6.4 A CB-CB, so these particles are expected to hit steric limits - an informative negative control guiding the Round-2 direction choice.

Potential   : {"kind": "harmonic", "beta": 1, "low": 0.0, "high": 0.0, "sign": 1.0, "scale": 2}
Beta Values : [0.9, 0.95, 1.07, 1.14, 1.21]
Steering    : {"mode": "hybrid", "alpha": 30, "num_sampling_steps": 40, "num_particles": 6, "gamma_mode": "always_nonzero", "tstart": 40, "tstop": 4}
Validation  : {"name": "pocket_wall_gape_ratio", "shape": [2], "elapsed_ms": 4.061899002408609, "grad_norm": 0.08330121636390686, "ref_cv_value": 1.0, "se3_max_diff": 1.7881393432617188e-07}
"""
def custom_cv(coords, ref_coords, ctx):
    dev = coords.device
    ref = ref_coords.to(dev)
    B = coords.shape[0]

    left_res = [102, 105, 106, 109, 110, 149, 153]
    right_res = [172, 175, 176, 179, 180, 183, 184, 219, 220, 223, 224, 227]
    shell_res = [102, 105, 106, 109, 110, 149, 153,
                 172, 175, 176, 179, 180, 183, 184,
                 219, 220, 223, 224, 227]

    li = ctx.residue_cb_indices(left_res).to(dev)
    ri = ctx.residue_cb_indices(right_res).to(dev)
    si = ctx.residue_cb_indices(shell_res).to(dev)

    def gape(c):
        cl = c[..., li, :].mean(dim=-2)
        cr = c[..., ri, :].mean(dim=-2)
        d = cl - cr
        return torch.sqrt((d * d).sum(dim=-1) + 1e-8)

    def shell_radius(c):
        pts = c[..., si, :]
        cen = pts.mean(dim=-2, keepdim=True)
        d = pts - cen
        r = torch.sqrt((d * d).sum(dim=-1) + 1e-8)
        return r.mean(dim=-1)

    with torch.no_grad():
        g_ref = gape(ref.unsqueeze(0)).reshape(())
        r_ref = shell_radius(ref.unsqueeze(0)).reshape(())

    g = gape(coords)
    r = shell_radius(coords)

    cv = 0.55 * (g / (g_ref + 1e-8)) + 0.45 * (r / (r_ref + 1e-8))
    return cv.reshape(B)
