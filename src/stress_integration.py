import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

# --- Material Parameters ---
E = 60e6        # Pa
NU = 0.3
BETA = 54.0     # degrees
PSI = 15.0      # degrees

# Hardening table: (Yield Stress, PEEQ)
HARDENING = np.array([
    [100000.0, 0.0],
    [300000.0, 0.05],
    [500000.0, 0.1]
])

# Derived Constants
tan_beta = np.tan(np.radians(BETA))
tan_psi  = np.tan(np.radians(PSI))

# Elasticity matrix (Plane Strain / 3D general)
# Voigt notation: 11, 22, 33, 12
G = E / (2.0 * (1.0 + NU))
K_bulk = E / (3.0 * (1.0 - 2.0 * NU))

lam = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
C = np.zeros((4, 4))
C[0,0] = C[1,1] = C[2,2] = lam + 2.0*G
C[0,1] = C[0,2] = C[1,0] = C[1,2] = C[2,0] = C[2,1] = lam
C[3,3] = G  # Engineering shear strain used? Uniaxial Abaqus LE12 is tensor shear strain. We assume tensor strain E12 in input.
# If tensor strain is used, stress = C * (e11, e22, e33, 2*e12). 
# Wait, let's work with tensor components directly:
C_tensor = np.zeros((4,4))
C_tensor[0:3, 0:3] = lam
np.fill_diagonal(C_tensor[0:3, 0:3], lam + 2*G)
C_tensor[3,3] = 2*G  # relates sigma_12 to tensor strain eps_12

def get_yield_stress(peeq):
    # Linear interpolation from HARDENING table
    peeq_data = HARDENING[:, 1]
    sigma_data = HARDENING[:, 0]
    return np.interp(peeq, peeq_data, sigma_data)

def get_hardening_modulus(peeq):
    peeq_data = HARDENING[:, 1]
    sigma_data = HARDENING[:, 0]
    # Simple derivative
    for i in range(len(peeq_data)-1):
        if peeq <= peeq_data[i+1]:
            return (sigma_data[i+1] - sigma_data[i]) / (peeq_data[i+1] - peeq_data[i])
    return 0.0 # perfectly plastic after last point

def compute_p_q_S(sigma):
    # sigma = [s11, s22, s33, s12]
    p_eff = -(sigma[0] + sigma[1] + sigma[2]) / 3.0
    S = np.zeros(4)
    S[0] = sigma[0] + p_eff
    S[1] = sigma[1] + p_eff
    S[2] = sigma[2] + p_eff
    S[3] = sigma[3]
    
    # q = sqrt(3/2 S:S)
    # S:S = S11^2 + S22^2 + S33^2 + 2*S12^2
    J2 = 0.5 * (S[0]**2 + S[1]**2 + S[2]**2 + 2.0*S[3]**2)
    q = np.sqrt(3.0 * J2) if J2 > 0 else 0.0
    return p_eff, q, S

def yield_function(sigma, peeq):
    p_eff, q, _ = compute_p_q_S(sigma)
    sig_c = get_yield_stress(peeq)
    d = sig_c * (1.0 - (1.0/3.0)*tan_beta)
    F = q - p_eff * tan_beta - d
    return F

def compute_normals(sigma):
    p_eff, q, S = compute_p_q_S(sigma)
    n_F = np.zeros(4)
    n_G = np.zeros(4)
    if q < 1e-6:
        # Avoid division by zero at origin
        return n_F, n_G
        
    # Note: dp/dsigma = [-1/3, -1/3, -1/3, 0]
    # dq/dsigma = 3/2 * S / q
    # For shear component, derivative is 2 * 3/2 * S12 / q = 3 * S12 / q ?
    # Wait, q = sqrt(3/2 (S11^2 + S22^2 + S33^2 + 2S12^2))
    # dq/dsigma12 = 3/2q * (2*S12) = 3 S12 / q.
    
    fac = 1.5 / q
    n_G[0] = fac * S[0] + (1.0/3.0)*tan_psi
    n_G[1] = fac * S[1] + (1.0/3.0)*tan_psi
    n_G[2] = fac * S[2] + (1.0/3.0)*tan_psi
    n_G[3] = fac * S[3] * 2.0 # Voigt factor 2 for the flow rule conjugate to d_gamma?
    # Wait, we are doing tensor math: d^p = d_lam * n_G_tensor.
    # d^p_12 = d_lam * (3/2 S_12 / q).
    # Since we use tensor strain d_eps12 = d^p_12, we should just use fac * S[3]
    
    n_G[3] = fac * S[3]
    
    n_F[0] = fac * S[0] + (1.0/3.0)*tan_beta
    n_F[1] = fac * S[1] + (1.0/3.0)*tan_beta
    n_F[2] = fac * S[2] + (1.0/3.0)*tan_beta
    n_F[3] = fac * S[3]
    
    return n_F, n_G

def dp_driver():
    print("Starting Stress Integration (Explicit Euler)...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(base_dir, '..', 'data', 'strain_history.txt'),
        os.path.join(base_dir, 'data', 'strain_history.txt'),
        os.path.join(base_dir, 'strain_history.txt'),
        'data/strain_history.txt',
        'strain_history.txt'
    ]
    strain_file = None
    for p in possible_paths:
        if os.path.exists(p):
            strain_file = p
            break
            
    if strain_file is None:
        print("strain_history.txt not found in data/ or current directory.")
        return
        
    df = pd.read_csv(strain_file)
    
    # Output arrays
    sigma_history = np.zeros((len(df), 4))
    peeq_history = np.zeros(len(df))
    
    # State variables
    sigma = np.zeros(4)
    peeq = 0.0
    
    # We reconstruct the increment dE from total strain.
    prev_E = np.zeros(4)
    
    for i in range(1, len(df)):
        E_curr = np.array([df['E11'][i], df['E22'][i], df['E33'][i], df['E12'][i]])
        dE = E_curr - prev_E
        
        # Trial state
        dSig_e = np.dot(C_tensor, dE)
        sigma_tr = sigma + dSig_e
        
        F_tr = yield_function(sigma_tr, peeq)
        
        if F_tr <= 1e-4:
            # Elastic
            sigma = sigma_tr
        else:
            # Plastic - Euler Explicit Substepping
            # Subdivide strain increment to ensure stability and accuracy
            n_substeps = max(10, int(F_tr / 1000.0) + 1)
            # Find point where it crosses yield (approx) -> for simplicity all steps plastic
            # since normally explicit Euler uses substepping.
            sub_dE = dE / n_substeps
            
            for sub in range(n_substeps):
                dSig_e_sub = np.dot(C_tensor, sub_dE)
                sigma_tr_sub = sigma + dSig_e_sub
                
                # Check yield for each substep
                F_curr = yield_function(sigma, peeq)
                if F_curr > 0:
                    F_val = F_curr
                else:
                    F_val = yield_function(sigma_tr_sub, peeq)
                
                if F_val <= 1e-4:
                    sigma = sigma_tr_sub
                else:
                    # Plastic step evaluated at state 'sigma'
                    n_F, n_G = compute_normals(sigma)
                    
                    H_mat = get_hardening_modulus(peeq)
                    H = (1.0 - (1.0/3.0)*tan_beta) * H_mat * (1.0 - (1.0/3.0)*tan_psi)
                    
                    # C : n_G
                    C_nG = np.dot(C_tensor, n_G)
                    # Denom = n_F : C : n_G + H
                    # n_F : C_nG. Remember Voigt inner product needs x2 for shear if we used engineering shear!
                    # Here we use tensor components: n_F[0]*C_nG[0] + ... + 2 * n_F[3]*C_nG[3]
                    denom = n_F[0]*C_nG[0] + n_F[1]*C_nG[1] + n_F[2]*C_nG[2] + 2.0*n_F[3]*C_nG[3] + H
                    
                    # Numerator = n_F : C : dE_sub
                    num = n_F[0]*dSig_e_sub[0] + n_F[1]*dSig_e_sub[1] + n_F[2]*dSig_e_sub[2] + 2.0*n_F[3]*dSig_e_sub[3]
                    
                    d_lam = num / denom
                    if d_lam < 0: d_lam = 0.0
                    
                    # Update stress
                    sigma = sigma + dSig_e_sub - d_lam * C_nG
                    
                    # Update PEEQ
                    peeq += d_lam * (1.0 - (1.0/3.0)*tan_psi)
                    
                    # Yield Surface Drift Correction (essential for explicit schemes)
                    F_correct = yield_function(sigma, peeq)
                    if F_correct > 1e-1:
                        # simple return map along C_nG
                        d_lam_corr = F_correct / denom
                        sigma = sigma - d_lam_corr * C_nG
                        peeq += d_lam_corr * (1.0 - (1.0/3.0)*tan_psi)
                        
        sigma_history[i,:] = sigma
        peeq_history[i] = peeq
        prev_E = E_curr

    # Save to file
    out_df = pd.DataFrame({
        'Time': df['Time'],
        'S11_py': sigma_history[:,0],
        'S22_py': sigma_history[:,1],
        'S33_py': sigma_history[:,2],
        'S12_py': sigma_history[:,3],
        'PEEQ_py': peeq_history
    })
    out_df.to_csv('python_stress_results.csv', index=False)
    print("Integration complete. Saved to python_stress_results.csv.")
    
    # Plotting comparison
    plot_comparison(df, out_df)

def plot_comparison(df, out_df):
    try:
        # Create Plots
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        
        # Abaqus values 
        e22 = df['E22'].values
        s22_abaqus = df['S22'].values
        s22_py = out_df['S22_py'].values
        
        axs[0,0].plot(np.abs(e22), np.abs(s22_abaqus), 'k-', label='Abaqus S22')
        axs[0,0].plot(np.abs(e22), np.abs(s22_py), 'r--', label='Python S22 (Euler)')
        axs[0,0].set_title('Vertical Stress-Strain')
        axs[0,0].set_xlabel('Absolute E22')
        axs[0,0].set_ylabel('Absolute S22 (Pa)')
        axs[0,0].legend()
        axs[0,0].grid(True)
        
        # Volumetric strain / stress (p)
        ev = df['E11'] + df['E22'] + df['E33']
        p_abq = (df['S11'] + df['S22'] + df['S33']) / 3.0
        p_py = (out_df['S11_py'] + out_df['S22_py'] + out_df['S33_py']) / 3.0
        
        axs[0,1].plot(np.abs(ev), np.abs(p_abq), 'k-', label='Abaqus P')
        axs[0,1].plot(np.abs(ev), np.abs(p_py), 'r--', label='Python P')
        axs[0,1].set_title('Volumetric Stress-Strain')
        axs[0,1].set_xlabel('Absolute Volumetric Strain')
        axs[0,1].set_ylabel('Mean Stress p (Pa)')
        axs[0,1].legend()
        axs[0,1].grid(True)
        
        # Deviatoric stress q
        def calc_q(s11, s22, s33, s12):
            p = -(s11+s22+s33)/3.0
            s1 = s11+p; s2 = s22+p; s3 = s33+p
            return np.sqrt(1.5 * (s1**2 + s2**2 + s3**2 + 2*s12**2))
            
        q_abq = [calc_q(row['S11'], row['S22'], row['S33'], row['S12']) for _, row in df.iterrows()]
        q_py = [calc_q(row['S11_py'], row['S22_py'], row['S33_py'], row['S12_py']) for _, row in out_df.iterrows()]
        
        e_dev = e22 - ev/3.0 # Approx equivalent deviatoric strain component
        axs[1,0].plot(np.abs(e_dev), q_abq, 'k-', label='Abaqus q')
        axs[1,0].plot(np.abs(e_dev), q_py, 'r--', label='Python q')
        axs[1,0].set_title('Deviatoric Stress-Strain')
        axs[1,0].set_xlabel('Deviatoric Strain component')
        axs[1,0].set_ylabel('Deviatoric Stress q (Pa)')
        axs[1,0].legend()
        axs[1,0].grid(True)
        
        # Error plot
        err = np.abs(np.array(q_abq) - np.array(q_py))
        axs[1,1].plot(df['Time'], err, 'b-')
        axs[1,1].set_title('Absolute Error in q')
        axs[1,1].set_xlabel('Time')
        axs[1,1].set_ylabel('Error in q (Pa)')
        axs[1,1].grid(True)
        
        plt.tight_layout()
        plt.savefig('comparison_plot.png')
        print("Comparison plot saved to 'comparison_plot.png'")
        
    except Exception as e:
        print("Error during plotting. Do you have matplotlib installed?")
        print(e)

if __name__ == "__main__":
    dp_driver()
