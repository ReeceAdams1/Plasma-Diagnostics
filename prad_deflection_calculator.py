
# prad_deflection_calculator.py
import numpy as np
import matplotlib.pyplot as plt

def proton_speed_m_per_s(E_MeV):
    m_p = 1.67262192369e-27
    c = 299792458.0
    E_J = E_MeV * 1.602176634e-13
    gamma = 1.0 + E_J/(m_p*c*c)
    v = c*np.sqrt(1.0 - 1.0/(gamma*gamma))
    return v

def prad_deflection(B_T=30.0, ell_m=0.5e-3, L2_m=50e-3, E_MeV=10.0):
    e = 1.602176634e-19
    m_p = 1.67262192369e-27
    v = proton_speed_m_per_s(E_MeV)
    alpha = e*B_T*ell_m/(m_p*v)
    dx = L2_m * alpha
    return alpha, dx, v

if __name__ == "__main__":
    energies = np.linspace(3, 20, 200)
    dxs = []
    for E in energies:
        a, dx, v = prad_deflection(E_MeV=E)
        dxs.append(dx*1e3)
    plt.figure(figsize=(6,4))
    plt.plot(energies, dxs, linewidth=2)
    plt.xlabel("Proton energy (MeV)")
    plt.ylabel("Detector shift Δx (mm)")
    plt.title("PRAD deflection vs energy (B=30 T, ℓ=0.5 mm, L2=50 mm)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
