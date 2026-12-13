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
beta_range = np.linspace(start=1.945 * k0 + 1e-6,stop=2.200 * k0 - 1e-6,num=5000)

def resolver_TNG(beta_vals):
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

TNG_pos = resolver_TNG(beta_range)
idx_pos, _ = find_peaks(-np.abs(TNG_pos[:, 1, 1])**2)
beta_pos = beta_range[idx_pos] if len(idx_pos) > 0 else None

TNG_neg = resolver_TNG(-beta_range)
idx_neg, _ = find_peaks(-np.abs(TNG_neg[:, 1, 1])**2)
beta_neg = -beta_range[idx_neg] if len(idx_neg) > 0 else None


#(NRPS) [3, 4]
if beta_pos is not None and beta_neg is not None and len(beta_pos) > 0 and len(beta_neg) > 0:
    delta_beta = abs(beta_pos - abs(beta_neg))
    print('Modo Direto beta+ :' + str(beta_pos) + ' m^-1 ' + '(neff = ' + str(beta_pos/k0) + ')')
    print('Modo Inverso beta- : ' + str(abs(beta_neg)) + ' m^-1 ' + '(neff = ' + str(abs(beta_neg)/k0) + ')')
    print('Deslocamento Não-Recíproco Delta_beta: ' + str(delta_beta) + ' m^-1')
