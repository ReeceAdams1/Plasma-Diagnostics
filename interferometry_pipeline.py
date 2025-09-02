
# interferometry_pipeline.py
# Synthetic interferometry -> FFT demod -> unwrap -> line-integrated density
import numpy as np
import matplotlib.pyplot as plt

def make_synthetic_phase(nx=512, ny=384, blobs=3, seed=4):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:ny, 0:nx]
    X = (x - nx/2) / (nx/2)
    Y = (y - ny/2) / (ny/2)
    phi = np.zeros_like(X, dtype=float)
    centers = rng.uniform(-0.4, 0.4, size=(blobs, 2))
    amps = rng.uniform(0.6, 1.2, size=blobs)
    sigs = rng.uniform(0.15, 0.35, size=blobs)
    for (cx, cy), A, s in zip(centers, amps, sigs):
        phi += A * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2*s**2))
    phi += 0.2*X - 0.1*Y
    return phi

def synth_interferogram(phi, fringe_freq=0.07, visibility=0.9, I0=1.0, noise_sigma=0.02, seed=5):
    rng = np.random.default_rng(seed)
    ny, nx = phi.shape
    x = np.arange(nx)[None, :]
    carrier = 2*np.pi*fringe_freq * x
    I = I0 * (1.0 + visibility * np.cos(carrier + phi))
    flat = 1.0 + 0.05 * (np.sin(2*np.pi*np.linspace(0, 3, nx))[None,:])
    I = I * flat
    I += rng.normal(0.0, noise_sigma, size=I.shape)
    I = (I - I.min()) / (I.max() - I.min())
    return I

def fft_demodulation(I, fringe_freq=0.07, band_sigma=0.03):
    ny, nx = I.shape
    F = np.fft.fftshift(np.fft.fft2(I))
    ky = np.fft.fftshift(np.fft.fftfreq(ny, d=1.0))
    kx = np.fft.fftshift(np.fft.fftfreq(nx, d=1.0))
    KX, KY = np.meshgrid(kx, ky)
    r = np.sqrt((KX - fringe_freq)**2 + (KY/2.0)**2)
    mask = np.exp(-(r**2)/(2*band_sigma**2))
    F_filt = F * mask
    analytic = np.fft.ifft2(np.fft.ifftshift(F_filt))
    phase_wrapped = np.angle(analytic)
    phase_unwrap = np.unwrap(np.unwrap(phase_wrapped, axis=1), axis=0)
    y, x = np.mgrid[0:ny, 0:nx]
    A = np.column_stack([x.ravel(), y.ravel(), np.ones(nx*ny)])
    coeff, *_ = np.linalg.lstsq(A, phase_unwrap.ravel(), rcond=None)
    plane = (coeff[0]*x + coeff[1]*y + coeff[2])
    phi = phase_unwrap - plane
    return phase_wrapped, phi

def phase_to_lineint_density(phase, wavelength_m=532e-9):
    lam_um = wavelength_m*1e6
    Nc_cm3 = 1.115e21/(lam_um**2)
    Nc_m3 = Nc_cm3*1e6
    k0 = 2*np.pi / wavelength_m
    coeff = - (2.0 * Nc_m3) / k0
    return coeff * phase, dict(Nc_cm3=Nc_cm3, coeff=coeff)

if __name__ == "__main__":
    phi_true = make_synthetic_phase()
    I = synth_interferogram(phi_true)
    _, phi_rec = fft_demodulation(I)
    lineint, meta = phase_to_lineint_density(phi_rec)
    fig, axes = plt.subplots(2,2, figsize=(12,7))
    im0 = axes[0,0].imshow(I, cmap="gray"); axes[0,0].set_title("Interferogram"); plt.colorbar(im0, ax=axes[0,0])
    im1 = axes[0,1].imshow(phi_rec, cmap="viridis"); axes[0,1].set_title("Recovered phase"); plt.colorbar(im1, ax=axes[0,1])
    im2 = axes[1,0].imshow(lineint, cmap="magma"); axes[1,0].set_title("Line-int density (m^-2)"); plt.colorbar(im2, ax=axes[1,0])
    axes[1,1].axis("off"); axes[1,1].text(0.0, 0.8, f"Nc (cm^-3) ≈ {meta['Nc_cm3']:.2e}\nCoeff (m^-2/rad) ≈ {meta['coeff']:.2e}", fontsize=10)
    plt.tight_layout(); plt.show()
