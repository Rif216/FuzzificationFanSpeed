# SEL 8: GUI Streamlit FLC Mamdani: fuzzifikasi -> aturan MIN (per aturan) -> agregasi MAX -> centroid
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


def garis(x, x1, y1, x2, y2):
    if x1 == x2:
        return y1
    m = (y2 - y1) / (x2 - x1)
    return y1 + m * (x - x1)


def invers_z(y, x1, y1, x2, y2):
    m = (y2 - y1) / (x2 - x1)
    return x1 + (y - y1) / m


def trap_kiri(x, a, b):
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return garis(x, a, 1.0, b, 0.0)


def trap_kanan(x, a, b):
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return garis(x, a, 0.0, b, 1.0)


def tri(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return garis(x, a, 0.0, b, 1.0)
    return garis(x, b, 1.0, c, 0.0)


MF_T = {
    "T_Low": lambda x: trap_kiri(x, 10, 20),
    "T_Med": lambda x: tri(x, 15, 25, 35),
    "T_High": lambda x: trap_kanan(x, 30, 40),
}
MF_H = {
    "H_Low": lambda x: trap_kiri(x, 20, 40),
    "H_Med": lambda x: tri(x, 30, 50, 70),
    "H_High": lambda x: trap_kanan(x, 60, 80),
}
MF_F = {
    "FS_Slow": lambda z: trap_kiri(z, 1.0, 1.5),
    "FS_Med": lambda z: tri(z, 1.0, 1.5, 2.0),
    "FS_Fast": lambda z: trap_kanan(z, 1.5, 2.0),
}
EDGES_F = [
    (1.0, 1.0, 1.5, 0.0),
    (1.0, 0.0, 1.5, 1.0),
    (1.5, 1.0, 2.0, 0.0),
    (1.5, 0.0, 2.0, 1.0),
]
nama_t, nama_h, nama_f = list(MF_T), list(MF_H), list(MF_F)
rules = [
    [0, 0, 1],
    [0, 1, 2],
    [1, 2, 2],
]
xt = [i * 0.25 for i in range(201)]
xh = [i * 0.5 for i in range(201)]
zf = [i * 0.01 for i in range(301)]


def mu_agg(z, a_out):
    return max(min(f(z), a) for f, a in zip(MF_F.values(), a_out))


def integral_segmen(z1, z2, y1, y2):
    if z2 == z1:
        return 0.0, 0.0
    m = (y2 - y1) / (z2 - z1)
    c = y1 - m * z1
    luas = (m / 2.0) * (z2**2 - z1**2) + c * (z2 - z1)
    momen = (m / 3.0) * (z2**3 - z1**3) + (c / 2.0) * (z2**2 - z1**2)
    return momen, luas


def hitung_flc(temp, hum):
    mu_t = [f(temp) for f in MF_T.values()]
    mu_h = [f(hum) for f in MF_H.values()]
    alpha_mat = [[min(mu_t[i], mu_h[j]) for j in range(3)] for i in range(3)]

    alpha_out = [0.0, 0.0, 0.0]
    for i in range(3):
        for j in range(3):
            k = rules[i][j]
            alpha_out[k] = max(alpha_out[k], alpha_mat[i][j])

    batas = {0.0, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0}
    for a in alpha_out:
        if 0.0 < a < 1.0:
            for e in EDGES_F:
                batas.add(round(invers_z(a, *e), 10))
    batas = sorted(batas)

    pembilang, penyebut, segmen = 0.0, 0.0, []
    for k in range(len(batas) - 1):
        z1, z2 = batas[k], batas[k + 1]
        mom, luas = integral_segmen(z1, z2, mu_agg(z1, alpha_out), mu_agg(z2, alpha_out))
        pembilang += mom
        penyebut += luas
        if luas > 0:
            segmen.append((z1, z2, mom, luas))

    z_star = 0.0 if penyebut == 0 else pembilang / penyebut
    return mu_t, mu_h, alpha_mat, alpha_out, z_star, pembilang, penyebut, segmen


def plot_mf(ax, x, mf, judul, **kw):
    for nama, f in mf.items():
        ax.plot(x, [f(v) for v in x], label=nama, **kw)
    ax.set_title(judul)
    ax.legend(fontsize=8)


st.set_page_config(page_title="FLC AC Fan Speed", layout="wide")
st.title("Fuzzy Logic Controller - AC Fan Speed (Mamdani)")

temp = st.sidebar.number_input("Temperature (°C)", 0.0, 50.0, 32.9, 0.1)
hum = st.sidebar.number_input("Humidity (%)", 0.0, 100.0, 64.0, 0.5)

mu_t, mu_h, alpha_mat, alpha_out, z_star, pembilang, penyebut, segmen = hitung_flc(temp, hum)
aktif = [(i, j, rules[i][j], alpha_mat[i][j]) for i in range(3) for j in range(3) if alpha_mat[i][j] > 0]

# 1. Fuzzifikasi
st.header("1. Fuzzifikasi")
c1, c2 = st.columns(2)
c1.metric("μ Temp (Low / Med / High)", " / ".join(f"{m:.2f}" for m in mu_t))
c2.metric("μ Hum (Low / Med / High)", " / ".join(f"{m:.2f}" for m in mu_h))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
plot_mf(ax[0], xt, MF_T, "IMF Temperature")
ax[0].axvline(temp, color="r", linestyle="--")
plot_mf(ax[1], xh, MF_H, "IMF Humidity")
ax[1].axvline(hum, color="r", linestyle="--")
plt.tight_layout()
st.pyplot(fig)

# 2. Evaluasi aturan (MIN)
st.header("2. Evaluasi Aturan (MIN)")
st.table(pd.DataFrame(alpha_mat, index=nama_t, columns=nama_h).round(4))

# 3. Inferensi per aturan (visualisasi satu per satu)
st.subheader("Representasi Grafis Inferensi per Aturan")
if aktif:
    n = len(aktif)
    fig2, ax2 = plt.subplots(n, 3, figsize=(13, 2.5 * n), squeeze=False)
    for r, (i, j, k, a) in enumerate(aktif):
        ft, fh, ff = MF_T[nama_t[i]], MF_H[nama_h[j]], MF_F[nama_f[k]]

        ax2[r][0].plot(xt, [ft(x) for x in xt])
        ax2[r][0].fill_between(xt, 0, [min(ft(x), mu_t[i]) for x in xt], alpha=0.4)
        ax2[r][0].axvline(temp, color="r", linestyle="--")
        ax2[r][0].axhline(mu_t[i], color="gray", linestyle=":")
        ax2[r][0].set_title(f"Rule {r + 1}: {nama_t[i]} (μ = {mu_t[i]:.2f})", fontsize=9)

        ax2[r][1].plot(xh, [fh(x) for x in xh])
        ax2[r][1].fill_between(xh, 0, [min(fh(x), mu_h[j]) for x in xh], alpha=0.4)
        ax2[r][1].axvline(hum, color="r", linestyle="--")
        ax2[r][1].axhline(mu_h[j], color="gray", linestyle=":")
        ax2[r][1].set_title(f"AND {nama_h[j]} (μ = {mu_h[j]:.2f})", fontsize=9)

        ax2[r][2].plot(zf, [ff(z) for z in zf], "--", alpha=0.4)
        ax2[r][2].fill_between(zf, 0, [min(ff(z), a) for z in zf], alpha=0.5, color="tab:green")
        ax2[r][2].axhline(a, color="gray", linestyle=":")
        ax2[r][2].set_title(f"THEN {nama_f[k]} (min = {a:.2f})", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig2)
else:
    st.info("Tidak ada aturan aktif untuk input ini.")

# 4. Agregasi (MAX)
st.header("3. Agregasi (MAX)")
st.write(" | ".join(f"{nm}: {a:.4f}" for nm, a in zip(nama_f, alpha_out)))
fig3, ax3 = plt.subplots(1, 2, figsize=(11, 3.5))
for (i, j, k, a) in aktif:
    ff = MF_F[nama_f[k]]
    ax3[0].fill_between(zf, 0, [min(ff(z), a) for z in zf], alpha=0.35, label=f"{nama_f[k]} (α = {a:.2f})")
ax3[0].set_title("Output tiap aturan (terpotong α)")
ax3[0].legend(fontsize=8)
plot_mf(ax3[1], zf, MF_F, "Hasil Agregasi (MAX)", linestyle="--", alpha=0.4)
ax3[1].fill_between(zf, 0, [mu_agg(z, alpha_out) for z in zf], alpha=0.5, color="tab:gray")
plt.tight_layout()
st.pyplot(fig3)

# 5. Defuzzifikasi centroid
st.header("4. Defuzzifikasi Centroid")
st.table(pd.DataFrame(segmen, columns=["z1", "z2", "Momen", "Luas"]).round(5))
st.write(f"Σ Momen = {pembilang:.5f} | Σ Luas = {penyebut:.5f}")
st.metric("Fan Speed (z*)", f"{z_star:.4f}")
fig4, ax4 = plt.subplots(figsize=(6, 3.5))
plot_mf(ax4, zf, MF_F, "Agregasi & Centroid", linestyle="--", alpha=0.4)
ax4.fill_between(zf, 0, [mu_agg(z, alpha_out) for z in zf], alpha=0.5, color="tab:gray")
ax4.axvline(z_star, color="r", lw=2, label=f"z* = {z_star:.4f}")
ax4.legend(fontsize=8)
plt.tight_layout()
st.pyplot(fig4)
