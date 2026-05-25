# First-Code
Fireball
#!/usr/bin/env python3

import numpy as np
from scipy import optimize
import matplotlib.pyplot as plt

# =============================================================
# Fixed constants
# =============================================================
T_fixed  = 0.133


m  = 0.140
mu = 0.0
t_fm = 10.5

z0 = 0.2915

a0_fixed = 6.06
b0_fixed = 3.5


# ---- FIXED PARAMETER
B_fixed = 0.014

SCALE_CONST = 5.068**3 / (2*np.pi)**4

# =============================================================
# Data (Z only)
# =============================================================
Zdata_77 =  np.array([
        [0.275,35.8467],[0.325,26.8747],[0.375,20.1955],[0.425,15.325],
        [0.475,11.6697],[0.525,8.8866],[0.575,6.7815],[0.625,5.3432],
        [0.675,4.1107],[0.725,3.1941],[0.45,13.4413],[0.55,7.9107],
        [0.65,4.748],[0.75,2.9006],[0.85,1.801],[0.95,1.1257],
        [1.05,0.7172],[1.15,0.4655],[1.25,0.3051],[1.35,0.2021],
        [1.45,0.1345],[1.55,0.091],[1.65,0.0617],[1.75,0.043],
        [1.85,0.0298],[1.95,0.0209]
    ])

PT_Z  = Zdata_77[:,0]
Z_obs = Zdata_77[:,1]

# =============================================================
# Geometry (v_inf is now a variable)
# =============================================================
def a_t(t, A, delta_v, v_inf):
    return (
        a0_fixed
        + v_inf*(t - (1 - np.exp(-A*t))/A)
        - delta_v*(t - (1 - np.exp(-B_fixed*t))/B_fixed)
    )

def b_t(t, A, delta_v, v_inf):
    return (
        b0_fixed
        + v_inf*(t - (1 - np.exp(-A*t))/A)
        + delta_v*(t - (1 - np.exp(-B_fixed*t))/B_fixed)
    )

def da_dt(t, A, delta_v, v_inf):
    return v_inf*(1 - np.exp(-A*t)) - delta_v*(1 - np.exp(-B_fixed*t))

def db_dt(t, A, delta_v, v_inf):
    return v_inf*(1 - np.exp(-A*t)) + delta_v*(1 - np.exp(-B_fixed*t))

def J_u_theta(u, theta, a1):
    ch, sh = np.cosh(u), np.sinh(u)
    return a1**2 * (ch**2*np.cos(theta)**2 + sh**2*np.sin(theta)**2)

# =============================================================
# Core integral
# =============================================================
def compute_integrals_for_PT(
    PT, A, delta_v, v0, v_inf,
    T=T_fixed, N=12, Nz=12
):

    at = a_t(t_fm, A, delta_v, v_inf)
    bt = b_t(t_fm, A, delta_v, v_inf)
    va = da_dt(t_fm, A, delta_v, v_inf)
    vb = db_dt(t_fm, A, delta_v, v_inf)

    ratio = np.clip(bt/(at + 1e-12), -0.999999, 0.999999)
    u_max = max(np.arctanh(ratio), 1e-6)
    a1 = bt / np.sinh(u_max + 1e-16)

    th_x, th_w = np.polynomial.legendre.leggauss(N)
    u_x,  u_w  = np.polynomial.legendre.leggauss(N)
    ph_x, ph_w = np.polynomial.legendre.leggauss(N)
    z_x,  z_w  = np.polynomial.legendre.leggauss(Nz)

    theta = np.pi*(th_x+1)
    u     = 0.5*(u_x+1)*u_max
    phi   = np.pi*(ph_x+1)

    z_max = z0 + v0*t_fm
    z     = z_max*z_x

    w_theta = np.pi*th_w
    w_u     = 0.5*u_max*u_w
    w_phi   = np.pi*ph_w
    w_z     = z_max*z_w

    Theta,U,Phi,Z = np.meshgrid(theta,u,phi,z,indexing='ij')
    Wt,Wu,Wp,Wz   = np.meshgrid(w_theta,w_u,w_phi,w_z,indexing='ij')

    rx = a1*np.sinh(U)*np.cos(Theta)
    ry = a1*np.cosh(U)*np.sin(Theta)

    rBx = bt*np.cos(Theta)
    rBy = at*np.sin(Theta)

    r  = np.sqrt(rx**2+ry**2) + 1e-12
    rB = np.sqrt(rBx**2+rBy**2) + 1e-12

    ratio_r = np.clip(r/rB,0.0,10.0)

    vx = ratio_r*vb*np.cos(Theta)
    vy = ratio_r*va*np.sin(Theta)
    v2_loc = np.minimum(vx**2+vy**2,0.9999)

    gamma = 1/np.sqrt(1-v2_loc)

    E = np.sqrt(PT**2+m**2)
    vdotp = vx*PT*np.cos(Phi)+vy*PT*np.sin(Phi)

    eta_s = np.arctanh(np.clip(Z*v0/(z0+v0*t_fm),-0.999999,0.999999))
    cosh_eta = np.cosh(eta_s)

    expo = (gamma*(E*cosh_eta-vdotp)-mu)/T
    expo = np.clip(expo,-700,700)

    f = 1/(np.exp(expo)-1+1e-12)

    base = J_u_theta(U,Theta,a1)*E*f

    integral = np.sum(base*Wt*Wu*Wp*Wz)
    Z_val = SCALE_CONST*integral

    return float(Z_val)

# =============================================================
# Residuals (ONLY Z)
# =============================================================
def residuals_global(params):
    A, delta_v, v0, v_inf = params

    Z_model = np.array([
        compute_integrals_for_PT(pt, A, delta_v, v0, v_inf)
        for pt in PT_Z
    ])

    return np.nan_to_num((Z_model - Z_obs), nan=1e6, posinf=1e6, neginf=-1e6)

# =============================================================
# Fit
# =============================================================
p0 = [1.3, 0.10, 0.6, 0.6]

bounds = (
    [0.50,  0.1, 0.4, 0.5],
    [2.0,  0.1011, 0.7, 0.7]
)

print("Starting fit (B fixed)...")

res = optimize.least_squares(
    residuals_global,
    p0,
    bounds=bounds,
    xtol=1e-6,
    ftol=1e-6,
    verbose=2,
    max_nfev=250
)

A_fit, delta_v_fit, v0_fit, v_inf_fit = res.x

print("\nFitted parameters:")
print(f"A       = {A_fit:.6f}")
print(f"delta_v = {delta_v_fit:.6f}")
print(f"v0      = {v0_fit:.6f}")
print(f"v_inf   = {v_inf_fit:.6f}")
print(f"B       = {B_fixed:.6f} (fixed)")

# =============================================================
# Plot
# =============================================================
PT_plot = np.linspace(0.1,2.0,120)
Z_curve = np.array([
    compute_integrals_for_PT(pt, A_fit, delta_v_fit, v0_fit, v_inf_fit, N=14)
    for pt in PT_plot
])

plt.figure(figsize=(8,5))
plt.plot(PT_plot, Z_curve, 'k-', lw=2, label='model')
plt.scatter(PT_Z, Z_obs, color='blue', s=55, label='data')
plt.yscale('log')
plt.xlabel(r'$p_T$ [GeV]')
plt.ylabel(r'$\frac{1}{2\pi p_T}\frac{d^2N}{dp_T dy}$')
plt.title(r'$p_T$ spectra (B fixed)')
plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()
plt.show()

print("✔ Fit completed successfully.")
