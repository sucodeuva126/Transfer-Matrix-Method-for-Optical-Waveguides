# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

wavelength0 = 1.55e-6  # Comprimento de onda (1.55 um)
k0 = 2 * np.pi / wavelength0
n = np.array([1.000, 2.200, 1.945])
g = np.array([0.0, 0.05, 0.0])
w = np.array([0, 480e-9, 0])
j = len(n)
eps_x = n**2
eps_z = n**2
eps_Voigt = (eps_x * eps_z - g**2) / eps_x
beta_range = np.linspace(start=1.945 * k0 + 1e-5,stop=2.195 * k0,num=5000)

def solve_TNG(beta_vals):
    gamma = np.sqrt(beta_vals[:, None]**2 - (k0**2) * eps_Voigt[None, :] + 0j)
    TNG = np.zeros((len(beta_vals), 2, 2), dtype=complex)
    TNG[:, 0, 0] = 1.0
    TNG[:, 1, 1] = 1.0
    T = np.zeros((len(beta_vals), j, 2, 2), dtype=complex)
    for i in range(1, j):
        term_iso = ((gamma[:, i] / gamma[:, i - 1])* (eps_Voigt[i - 1] / eps_Voigt[i]))
        term_gyro = ( 1j * (beta_vals / (gamma[:, i - 1] * eps_Voigt[i]))* (g[i] / eps_x[i]- g[i - 1] / eps_x[i - 1]) )
        ratio = term_iso + term_gyro
        theta_prev = gamma[:, i - 1] * w[i - 1]
        T[:, i, 0, 0] = 0.5 * (1 + ratio) * np.exp(-theta_prev)
        T[:, i, 0, 1] = 0.5 * (1 - ratio) * np.exp(-theta_prev)
        T[:, i, 1, 0] = 0.5 * (1 - ratio) * np.exp(theta_prev)
        T[:, i, 1, 1] = 0.5 * (1 + ratio) * np.exp(theta_prev)
        TNG = np.einsum('nij,njk->nik', TNG, T[:, i, :, :])
    return TNG

TNG_pos = solve_TNG(beta_range)
idx_pos, _ = find_peaks(-np.abs(TNG_pos[:, 1, 1])**2)
beta_pos = beta_range[idx_pos] if len(idx_pos) > 0 else None

TNG_neg = solve_TNG(-beta_range)
idx_neg, _ = find_peaks(-np.abs(TNG_neg[:, 1, 1])**2)
beta_neg = -beta_range[idx_neg] if len(idx_neg) > 0 else None


#(NRPS) [3, 4]
beta_pos = beta_range[idx_pos] if len(idx_pos) > 0 else None
beta_neg = -beta_range[idx_neg] if len(idx_neg) > 0 else None
if beta_pos is not None and beta_neg is not None and len(beta_pos) > 0 and len(beta_neg) > 0:
    delta_beta = abs(beta_pos - abs(beta_neg))
    print('Modo Direto beta+ :' + str(beta_pos) + ' m^-1 ' + '(neff = ' + str(beta_pos/k0) + ')')
    print('Modo Inverso beta- : ' + str(abs(beta_neg)) + ' m^-1 ' + '(neff = ' + str(abs(beta_neg)/k0) + ')')
    print('Deslocamento Não-Recíproco Delta_beta: ' + str(delta_beta) + ' m^-1')


def get_Hy_profile(beta_val):
    gamma = np.sqrt(beta_val**2 - (k0**2) * eps_Voigt + 0j)

    T = np.zeros((j, 2, 2), dtype=complex)

    for i in range(1, j):
        term_iso = ((gamma[i] / gamma[i - 1])* (eps_Voigt[i - 1] / eps_Voigt[i]))
        term_gyro = (1j* (beta_val / (gamma[i - 1] * eps_Voigt[i]))* ( g[i] / eps_x[i] - g[i - 1] / eps_x[i - 1] ))
        ratio = term_iso + term_gyro
        theta_prev = gamma[i - 1] * w[i - 1]
        T[i, 0, 0] = 0.5 * (1 + ratio) * np.exp(-theta_prev)
        T[i, 0, 1] = 0.5 * (1 - ratio) * np.exp(-theta_prev)
        T[i, 1, 0] = 0.5 * (1 - ratio) * np.exp(theta_prev)
        T[i, 1, 1] = 0.5 * (1 + ratio) * np.exp(theta_prev)

    AB = np.zeros((j, 2), dtype=complex)
    AB[j - 1] = [0.0, 1.0]
    for m in range(j - 1, 0, -1):
        AB[m - 1] = T[m] @ AB[m]
    t_start = np.array([-300e-9, 0.0, 480e-9])
    t_end = np.array([0.0, 480e-9, 780e-9])
    x_list, Hy_list = [], []
    for i in range(j):
        xi = np.linspace(t_start[i], t_end[i], 500)
        if i == 0:
            Hyi = AB[0, 0] * np.exp(gamma[0] * xi)
        else:
            x_local = xi - t_start[i]
            Hyi = (AB[i, 0] * np.exp(gamma[i] * x_local)+ AB[i, 1] * np.exp(-gamma[i] * x_local))
        x_list.extend(xi)
        Hy_list.extend(Hyi)
    x_arr = np.array(x_list) * 1e9  # Escala em nm
    Hy_arr = np.real(np.array(Hy_list))
    Hy_norm = Hy_arr / np.max(np.abs(Hy_arr))
    return x_arr, Hy_norm

x_pos, Hy_pos = get_Hy_profile(beta_pos[0])
x_neg, Hy_neg = get_Hy_profile(beta_neg[0])

plt.figure(figsize=(9, 5), facecolor='w')
plt.plot(
    x_pos,
    Hy_pos,
    label=r'Modo Direto ($\beta^+$)',
    color='blue',
    linewidth=2)
plt.plot(
    x_neg,
    Hy_neg,
    label=r'Modo Inverso ($\beta^-$)',
    color='red',
    linestyle='--',
    linewidth=2)
plt.axvspan(
    -300, 0,
    alpha=0.08,
    color='blue',
    label='Ar ($n_1 = 1.000$)'
)
plt.axvspan(
    0, 480,
    alpha=0.18,
    color='orange',
    label=r'Bi:YIG ($n_2 = 2.200, g_2 = 0.05$)'
)
plt.axvspan(
    480, 780,
    alpha=0.08,
    color='purple',
    label='GGG ($n_3 = 1.945$)'
)
for interface in [0, 480]:
    plt.axvline(
        x=interface,
        color='gray',
        linestyle='--',
        alpha=0.7
    )
plt.xlabel('Posição $x$ (nm)', fontsize=12)
plt.ylabel(r'$H_y(x)$ (normalizado)', fontsize=12)
plt.title(
    r'Perfil Transversal do Campo Magnético $H_y(x)$ '
    r'($\lambda = 1.55\ \mu$m)',
    fontsize=13
)
plt.xlim(-300, 780)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='upper right', fontsize=9.5)
plt.tight_layout()
plt.show()
