
# tie_shadowgraphy_demo.py
import numpy as np
import matplotlib.pyplot as plt

def make_synthetic_phase(nx=384, ny=384, blobs=2, seed=7):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:ny, 0:nx]
    X = (x - nx/2) / (nx/2)
    Y = (y - ny/2) / (ny/2)
    phi = np.zeros_like(X, dtype=float)
    centers = rng.uniform(-0.4, 0.4, size=(blobs, 2))
    amps = rng.uniform(0.6, 1.2, size=blobs)
    sigs = rng.uniform(0.18, 0.35, size=blobs)
    for (cx, cy), A, s in zip(centers, amps, sigs):
        phi += A * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2*s**2))
    return phi

def tie_forward(phi, wavelength_m=532e-9, dz=1e-3, I0=1.0):
    lap = (np.gradient(np.gradient(phi, axis=1), axis=1) +
           np.gradient(np.gradient(phi, axis=0), axis=0))
    dIdz = - (wavelength_m / (2*np.pi)) * (I0 * lap)
    I_plus = I0 + dIdz * dz
    I_minus = I0 - dIdz * dz
    return I_minus, I_plus

def tie_invert(I_minus, I_plus, wavelength_m=532e-9, dz=1e-3, I0=1.0):
    dIdz = (I_plus - I_minus) / (2*dz)
    rhs = - (2*np.pi/(wavelength_m * I0)) * dIdz
    ny, nx = rhs.shape
    ky = 2*np.pi*np.fft.fftfreq(ny)
    kx = 2*np.pi*np.fft.fftfreq(nx)
    KX, KY = np.meshgrid(kx, ky)
    RHS = np.fft.fft2(rhs)
    denom = -(KX**2 + KY**2)
    denom[0,0] = 1.0
    PHI = RHS / denom
    PHI[0,0] = 0.0
    phi_rec = np.fft.ifft2(PHI).real
    return phi_rec

if __name__ == "__main__":
    phi_true = make_synthetic_phase()
    I_minus, I_plus = tie_forward(phi_true)
    phi_rec = tie_invert(I_minus, I_plus)
    fig, axes = plt.subplots(2,3, figsize=(12,7))
    im0 = axes[0,0].imshow(I_minus, cmap="gray"); axes[0,0].set_title("I(z-Δz)"); plt.colorbar(im0, ax=axes[0,0])
    im1 = axes[0,1].imshow(I_plus, cmap="gray"); axes[0,1].set_title("I(z+Δz)"); plt.colorbar(im1, ax=axes[0,1])
    im2 = axes[0,2].imshow((I_plus - I_minus)/(2*1e-3), cmap="coolwarm"); axes[0,2].set_title("∂I/∂z"); plt.colorbar(im2, ax=axes[0,2])
    im3 = axes[1,0].imshow(phi_true, cmap="viridis"); axes[1,0].set_title("True φ"); plt.colorbar(im3, ax=axes[1,0])
    im4 = axes[1,1].imshow(phi_rec, cmap="viridis"); axes[1,1].set_title("Recovered φ"); plt.colorbar(im4, ax=axes[1,1])
    im5 = axes[1,2].imshow(phi_rec - phi_true, cmap="magma"); axes[1,2].set_title("Residual"); plt.colorbar(im5, ax=axes[1,2])
    plt.tight_layout(); plt.show()
