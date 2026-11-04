import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
wavelength0 = 600e-9
wavelengths = np.linspace(start=300e-9, stop=900e-9, num=1000)
betamin_all = []
neff_all = []
n = np.array([1, 2.42, 1.45, 2.6, 1.45])
t = np.array([0, 100e-9, 200e-9, 300e-9, 400e-9])
w = np.array([500e-9, 100e-9, 100e-9, 100e-9, 100e-9])
j=len(n)
Hy_all = []
x = []
T = np.zeros((1000, j, 2, 2,), dtype=complex)
AB = np.zeros((1000, j, 2,), dtype=complex)
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.set_title(f'Dispersion Curve $n_{{eff}}$ for TM Modes',fontsize=13)
ax1.grid(True,linestyle=':',alpha=0.5)
fig2, ax2 = plt.subplots(figsize=(8, 5))
if_done = False
for wavelength in wavelengths:
    k0 = 2 * np.pi / wavelength
    beta = np.linspace(start=1.45*k0 + 1e-6, stop=2.6*k0 - 1e-6, num=1000)
    neff = beta/k0
    gamma = k0 * np.sqrt(neff[:, None]**2 - n[None, :]**2 + 0j) #broadcasting of numpy for operatations on arrays of different shapes
    theta = w*gamma
    TNG = np.zeros((len(beta), 2, 2,), dtype=complex)
    TNG[:, 0, 0] = 1.0
    TNG[:, 1, 1] = 1.0
    Hy = np.zeros((len(beta), j, len(x)), dtype=complex)
    for i in range(1, j):
        ratio = (gamma[:, i]/gamma[:, i-1]) * ((n[i-1]**2)/(n[i]**2))
        for m in range(2):
            for h in range(2):
                if (np.array([m+1, h+1]) == [1, 1]).all() or (np.array([m+1, h+1]) == [2, 1]).all():
                    T[:, i, m, h,] = (0.5)*((1+((-1)**(h+m+2))*(ratio))*np.exp(-theta[:, i]))
                else:
                    T[:, i, m, h,] = (0.5)*((1+((-1)**(h+m+2))*(ratio))*np.exp(theta[:, i]))
        TNG = np.einsum('nij,njk->nik', TNG, T[:, i, :, :])
    index, properties = find_peaks((-1)*((np.abs(TNG[:, 1, 1]))**2))
    betamin = beta[index]
    betamin_all.append(betamin)
    T22min = np.abs(TNG[index, 1, 1])
    neff_all.append(neff[index])
    if len(index) > 0:
        ax1.scatter(
                np.full(len(index), wavelength * 1e9),
                neff[index],
                color='red',
                s=5,)
        ax1.set_ylabel(r'$n_{eff}$', fontsize=12)
        ax1.set_xlabel(r'$\lambda$ (nm)', fontsize=12)

    if np.isclose(wavelength, wavelength0, atol=(900-300)*1e-9/1500) and not if_done:
        if_done = True   
        b_idx = index[1]     
        AB[b_idx, j - 1, :] = [0.0, 1.0] #substrate
        for m in range(j - 1, 0, -1): 
            AB[b_idx, m - 1, :] = (T[b_idx, m, :, :] @ AB[b_idx, m, :]) 
        AB[b_idx, 0, 1] = 0.0

        for i in range(j):
            if i == 0:
                xi = np.linspace(start = t[i] - w[i], stop = t[i], num = 1000)
                x.extend(xi)
                Hyi = (AB[b_idx, i, 0] * np.exp(gamma[b_idx, i] * (xi-(t[i])))+ AB[b_idx, i, 1] * np.exp((-1)*gamma[b_idx, i] * (xi-(t[i]))))
                Hy_all.extend([Hyi])
            elif i == j -1:
                xi = np.linspace(start = t[i], stop = t[i] + w[i], num = 1000)
                x.extend(xi)
                Hyi = (AB[b_idx, i, 0] * np.exp(gamma[b_idx, i] * (xi-t[i]))+ AB[b_idx, i, 1] * np.exp((-1)*gamma[b_idx, i] * (xi-t[i])))
                Hy_all.extend([Hyi])
            elif i != j - 1 and i != 0:
                xi = np.linspace(start = t[i-1], stop = t[i], num = 1000)
                x.extend(xi)
                Hyi = (AB[b_idx, i, 0] * np.exp(gamma[b_idx, i] * (xi-t[i]))+ AB[b_idx, i, 1] * np.exp((-1)*gamma[b_idx, i] * (xi-t[i])))
                Hy_all.extend([Hyi])
        x = np.array(x)*1e9
        ax2.plot(x,np.real(np.ravel(Hy_all)/np.max(np.abs(np.ravel(Hy_all)))),color='purple',linewidth=2,label=f'Mode ${b_idx}$ ($n_{{eff}} = {neff[b_idx]:.4f}$)')
        for interface in [0, 100, 200, 300]:
            ax2.axvline( x=interface,color='gray',linestyle='--',alpha=0.7)
        ax2.set_xlabel('Position $x$ (nm)', fontsize=12)
        ax2.set_ylabel(r'$H_y(x)$ (normalized)', fontsize=12)
        ax2.set_title(f'Transverse Profile of the Magnetic Field 'f'$H_y(x)$ ($\\lambda = {wavelength * 1e9:.0f}$ nm)',fontsize=13)
        ax2.set_xlim(((-1)*w[0]+t[0])*1e9,(t[-2] + w[-1])*1e9)
        ax2.grid(True,linestyle=':',alpha=0.5)
        ax2.legend(loc='upper right', fontsize=9,framealpha=0.9)
plt.show()

