"""
CE637 Term Paper — Group 6
Generates ALL required plots for the assignment:
  1. Load-displacement response (boundary)
  2. Deviatoric stress-strain (Abaqus vs Python Euler)
  3. Volumetric stress-strain (Abaqus vs Python Euler)
  4. Stress-path in p-q space (Abaqus vs Python Euler)
  5. Error between Abaqus and Python results

Material parameters (Group 6 — Drucker-Prager Shear Hardening):
  Based on Rondon et al. (2009) Unbound Granular Material:
    E   = 60 MPa   (elastic stiffness)
    nu  = 0.30     (Poisson's ratio)
    beta= 54 deg   (linear DP friction angle)
    K   = 1.0      (flow stress ratio, triaxial compression)
    psi = 15 deg   (dilation angle, non-associated)
    d0  = 86 kPa   (initial cohesion — intercept in p-q space)

Stress integration: Explicit (Forward) Euler with yield-surface
drift correction and automatic sub-stepping.

Run:  python generate_plots.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, sys

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

def find_file(filename, subfolders=['data', '.', 'Final_Model']):
    for sf in subfolders:
        p1 = os.path.join(ROOT_DIR, sf, filename)
        if os.path.exists(p1): return p1
        p2 = os.path.join(SCRIPT_DIR, sf, filename)
        if os.path.exists(p2): return p2
    return os.path.join(ROOT_DIR, 'data', filename)

STRAIN_FILE = find_file('strain_history.txt')
LD_FILE     = find_file('load_displacement.txt')
OUT_DIR     = os.path.join(ROOT_DIR, 'assets') if os.path.exists(os.path.join(ROOT_DIR, 'assets')) else os.path.join(ROOT_DIR, '.')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Material constants (Group 6) ──────────────────────────────────────────────
E_MOD  = 60e6       # Pa
NU     = 0.30
BETA   = 54.0       # degrees
PSI    = 15.0       # degrees
K_FLOW = 1.0

# Shear hardening table: (sigma_c_compression [Pa], PEEQ)
HARDENING = np.array([
    [ 86e3, 0.000],
    [140e3, 0.005],
    [250e3, 0.020],
    [400e3, 0.060],
    [500e3, 0.120],
    [520e3, 0.200],
])

# ── Derived constants ─────────────────────────────────────────────────────────
tan_b = np.tan(np.radians(BETA))
tan_p = np.tan(np.radians(PSI))
G     = E_MOD / (2.0*(1.0+NU))
lam   = E_MOD*NU / ((1.0+NU)*(1.0-2.0*NU))

# 4×4 tensor-component elasticity  (11,22,33,12)
C = np.array([
    [lam+2*G, lam,     lam,     0  ],
    [lam,     lam+2*G, lam,     0  ],
    [lam,     lam,     lam+2*G, 0  ],
    [0,       0,       0,       2*G],
])

# ── Helper functions ──────────────────────────────────────────────────────────
def _sigma_c(peeq):
    return np.interp(peeq, HARDENING[:,1], HARDENING[:,0])

def _H(peeq):
    """Hardening modulus dσ_c/dε^p_eq"""
    pts = HARDENING
    for i in range(len(pts)-1):
        if peeq <= pts[i+1,1]:
            return (pts[i+1,0]-pts[i,0])/(pts[i+1,1]-pts[i,1])
    return 0.0

def _p_q_S(sig):
    """Return (mean_eff_stress p, dev_stress q, deviatoric tensor S)"""
    p  = -(sig[0]+sig[1]+sig[2])/3.0
    S  = sig.copy(); S[:3] += p; S[3] = sig[3]   # deviatoric (tensor)
    J2 = 0.5*(S[0]**2+S[1]**2+S[2]**2+2*S[3]**2)
    q  = np.sqrt(3.0*J2) if J2>0 else 0.0
    return p, q, S

def _F(sig, peeq):
    p, q, _ = _p_q_S(sig)
    sc = _sigma_c(peeq)
    d  = sc*(1.0 - tan_b/3.0)
    return q - p*tan_b - d

def _normals(sig):
    p, q, S = _p_q_S(sig)
    n_F = np.zeros(4); n_G = np.zeros(4)
    if q < 1e-9: return n_F, n_G
    fac = 1.5/q
    for n,t in [(n_F, tan_b),(n_G, tan_p)]:
        n[0] = fac*S[0] + t/3.0
        n[1] = fac*S[1] + t/3.0
        n[2] = fac*S[2] + t/3.0
        n[3] = fac*S[3]
    return n_F, n_G

def _inner(a, b):
    """Tensor inner product a:b (double-counts shear)"""
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+2*a[3]*b[3]

# ── Explicit Euler stress driver ──────────────────────────────────────────────
def euler_integrate(df):
    n      = len(df)
    sig_h  = np.zeros((n,4))
    peeq_h = np.zeros(n)
    sig    = np.zeros(4)
    peeq   = 0.0
    E_prev = np.zeros(4)

    for i in range(1, n):
        E_curr = np.array([df['E11'].iloc[i], df['E22'].iloc[i],
                           df['E33'].iloc[i], df['E12'].iloc[i]])
        dE = E_curr - E_prev

        # ---- trial elastic update ----
        dSig_e   = C @ dE
        sig_tr   = sig + dSig_e
        F_tr     = _F(sig_tr, peeq)

        if F_tr <= 1e-3:                          # elastic
            sig = sig_tr
        else:                                      # plastic — sub-step
            N_sub  = max(20, int(abs(F_tr)/500)+1)
            sdE    = dE / N_sub
            for _ in range(N_sub):
                dSe_s  = C @ sdE
                sig_ts = sig + dSe_s
                F_s    = _F(sig_ts, peeq)
                if F_s <= 1e-3:
                    sig = sig_ts
                    continue
                n_F, n_G = _normals(sig)
                CnG  = C @ n_G
                H    = _H(peeq) * (1.0-tan_b/3.0) * (1.0-tan_p/3.0)
                denom= _inner(n_F, CnG) + H
                if abs(denom) < 1e-12: sig = sig_ts; continue
                dl   = _inner(n_F, dSe_s) / denom
                if dl < 0: dl = 0.0
                sig   = sig + dSe_s - dl*CnG
                peeq += dl * (1.0 - tan_p/3.0)
                # drift correction
                F_d = _F(sig, peeq)
                if F_d > 50.0:
                    dl_c = F_d / (denom if abs(denom)>1e-12 else 1e-12)
                    sig  = sig - dl_c*CnG
                    peeq+= dl_c * (1.0-tan_p/3.0)

        sig_h[i]  = sig
        peeq_h[i] = peeq
        E_prev    = E_curr

    return sig_h, peeq_h

# ── Derived scalar fields from 4-component stress/strain arrays ───────────────
def calc_q(s):
    p_ = -(s[:,0]+s[:,1]+s[:,2])/3.0
    S0 = s[:,0]+p_; S1 = s[:,1]+p_; S2 = s[:,2]+p_; S3 = s[:,3]
    J2 = 0.5*(S0**2+S1**2+S2**2+2*S3**2)
    return np.sqrt(np.maximum(3.0*J2,0))

def calc_p(s):
    return -(s[:,0]+s[:,1]+s[:,2])/3.0

# ── Figure styling ────────────────────────────────────────────────────────────
STYLE = {
    'figure.dpi'       : 150,
    'font.family'      : 'DejaVu Serif',
    'axes.labelsize'   : 11,
    'axes.titlesize'   : 12,
    'xtick.labelsize'  : 9,
    'ytick.labelsize'  : 9,
    'legend.fontsize'  : 9,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
    'axes.grid'        : True,
    'grid.alpha'       : 0.35,
}
plt.rcParams.update(STYLE)

ABQ_CLR  = '#1F4E79'   # dark blue
PY_CLR   = '#C00000'   # dark red
FILL_ALP = 0.08

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if not os.path.exists(STRAIN_FILE):
        sys.exit(f"ERROR: {STRAIN_FILE} not found. Run extract_results.py first.")

    df   = pd.read_csv(STRAIN_FILE)
    df_l = pd.read_csv(LD_FILE)

    print(f"Loaded {len(df)} frames from strain_history.txt")
    print(f"Loaded {len(df_l)} frames from load_displacement.txt")

    # ── Run Python explicit Euler ──────────────────────────────────────────────
    print("Running explicit Euler stress integration …")
    sig_py, peeq_py = euler_integrate(df)
    print("Done.")

    # Prepare numpy arrays
    s_abq = np.column_stack([df['S11'], df['S22'], df['S33'], df['S12']]).astype(float)
    e_abq = np.column_stack([df['E11'], df['E22'], df['E33'], df['E12']]).astype(float)

    time  = df['Time'].values
    e22   = df['E22'].values                    # axial (compression)
    e_vol = (e_abq[:,0]+e_abq[:,1]+e_abq[:,2])  # volumetric

    q_abq = calc_q(s_abq)
    p_abq = calc_p(s_abq)
    q_py  = calc_q(sig_py)
    p_py  = calc_p(sig_py)

    peeq_abq = np.zeros(len(df))
    if 'PEEQ' in df.columns:
        peeq_abq = df['PEEQ'].fillna(0).values

    # Settlement in mm for load-disp plot
    U2_mm  = df_l['U2_m'].values * 1000.0
    RF2_kN = np.abs(df_l['RF2_N'].values) / 1000.0   # half-width reaction

    # ══ Plot 1: Load-Displacement ═══════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(7,4.5))
    ax.plot(np.abs(U2_mm), RF2_kN, color=ABQ_CLR, lw=2, label='Abaqus (symmetry half)')
    ax.set_xlabel('Vertical settlement |U₂| (mm)')
    ax.set_ylabel('Reaction force RF₂ (kN)')
    ax.set_title('Load–Displacement Response\n(footing centreline node, half-width = 1.25 m)')
    ax.legend()
    fname = os.path.join(OUT_DIR, 'Fig1_LoadDisplacement.png')
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)
    print(f"Saved {fname}")

    # ══ Plot 2: Deviatoric Stress–Strain ═════════════════════════════════════
    dev_strain = np.abs(e22 - e_vol/3.0)   # approximate deviatoric component
    fig, ax = plt.subplots(figsize=(7,4.5))
    ax.plot(dev_strain*100, q_abq/1e3, color=ABQ_CLR, lw=2, label='Abaqus')
    ax.plot(dev_strain*100, q_py /1e3, color=PY_CLR,  lw=1.5, ls='--', label='Python (Explicit Euler)')
    ax.fill_between(dev_strain*100,
                    q_abq/1e3, q_py/1e3,
                    alpha=FILL_ALP, color='grey', label='Discrepancy')
    ax.set_xlabel('Deviatoric strain |ε₂₂ − εᵥ/3| (%)')
    ax.set_ylabel('Deviatoric stress  q  (kPa)')
    ax.set_title('Deviatoric Stress–Strain Response\n(representative element, Drucker-Prager)')
    ax.legend()
    fname = os.path.join(OUT_DIR, 'Fig2_DeviatoricStressStrain.png')
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)
    print(f"Saved {fname}")

    # ══ Plot 3: Volumetric Stress–Strain ══════════════════════════════════════
    fig, ax = plt.subplots(figsize=(7,4.5))
    ax.plot(e_vol*100, p_abq/1e3, color=ABQ_CLR, lw=2, label='Abaqus')
    ax.plot(e_vol*100, p_py /1e3, color=PY_CLR,  lw=1.5, ls='--', label='Python (Explicit Euler)')
    ax.fill_between(e_vol*100,
                    p_abq/1e3, p_py/1e3,
                    alpha=FILL_ALP, color='grey', label='Discrepancy')
    ax.set_xlabel('Volumetric strain  εᵥ = ε₁₁+ε₂₂+ε₃₃  (%)')
    ax.set_ylabel('Mean effective stress  p  (kPa)')
    ax.set_title('Volumetric Stress–Strain Response\n(representative element)')
    ax.legend()
    fname = os.path.join(OUT_DIR, 'Fig3_VolumetricStressStrain.png')
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)
    print(f"Saved {fname}")

    # ══ Plot 4: Stress Path in p-q Space ══════════════════════════════════════
    fig, ax = plt.subplots(figsize=(7,4.5))
    ax.plot(p_abq/1e3, q_abq/1e3, color=ABQ_CLR, lw=2,   label='Abaqus path')
    ax.plot(p_py /1e3, q_py /1e3, color=PY_CLR,  lw=1.5, ls='--', label='Python path')

    # draw DP yield line
    p_line = np.linspace(0, max(p_abq.max(),p_py.max())/1e3 * 1.1, 300)
    sc0    = _sigma_c(0.0)
    d0     = sc0*(1.0 - tan_b/3.0)
    q_yld  = tan_b * p_line + d0/1e3
    q_peak = (_sigma_c(HARDENING[-1,1])*(1.0-tan_b/3.0))/1e3 + tan_b*p_line
    ax.plot(p_line, q_yld,  'k-',  lw=1.0, label=f'Initial yield surface (β={BETA}°)')
    ax.plot(p_line, q_peak, 'k--', lw=0.8, label='Peak yield surface')

    ax.set_xlabel('Mean effective stress  p  (kPa)')
    ax.set_ylabel('Deviatoric stress  q  (kPa)')
    ax.set_title('Stress Path in p–q Space\n(Drucker-Prager, Linear criterion)')
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fname = os.path.join(OUT_DIR, 'Fig4_StressPath_pq.png')
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)
    print(f"Saved {fname}")

    # ══ Plot 5: Pointwise error evolution ═════════════════════════════════════
    err_q = np.abs(q_abq - q_py)
    err_p = np.abs(p_abq - p_py)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(time, err_q/1e3, color='#7030A0', lw=1.5)
    axes[0].set_xlabel('Pseudo-time (load factor)')
    axes[0].set_ylabel('|Δq| (kPa)')
    axes[0].set_title('Absolute error in deviatoric stress  q')

    axes[1].plot(time, err_p/1e3, color='#00B050', lw=1.5)
    axes[1].set_xlabel('Pseudo-time (load factor)')
    axes[1].set_ylabel('|Δp| (kPa)')
    axes[1].set_title('Absolute error in mean effective stress  p')

    fig.suptitle('Discrepancy between Abaqus and Explicit Euler Integration', fontsize=12)
    fname = os.path.join(OUT_DIR, 'Fig5_ErrorPlots.png')
    fig.tight_layout(); fig.savefig(fname); plt.close(fig)
    print(f"Saved {fname}")

    # ══ Print summary statistics ══════════════════════════════════════════════
    print("\n" + "="*55)
    print("  RESULTS SUMMARY")
    print("="*55)
    print(f"  Frames extracted           : {len(df)}")
    print(f"  Max footing settlement     : {np.abs(U2_mm).max():.2f} mm")
    print(f"  Max reaction force (half)  : {RF2_kN.max():.2f} kN")
    print(f"  Max q (Abaqus)             : {q_abq.max()/1e3:.2f} kPa")
    print(f"  Max q (Python)             : {q_py.max()/1e3:.2f} kPa")
    print(f"  Max p (Abaqus)             : {p_abq.max()/1e3:.2f} kPa")
    print(f"  Max |Delta_q| error        : {err_q.max()/1e3:.2f} kPa")
    print(f"  RMS |Delta_q| error        : {np.sqrt(np.mean(err_q**2))/1e3:.2f} kPa")
    print(f"  Max |Delta_p| error        : {err_p.max()/1e3:.2f} kPa")
    print("="*55)
    print("\nAll figures saved to:", OUT_DIR)

if __name__ == '__main__':
    main()
