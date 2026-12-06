"""Penjelajah Pola Bencana Parah - association rules (Apriori) pada data GDACS 2000-2025.
Jalankan lokal:  streamlit run app.py"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from aturan import TARGET, batas_tingkat, ciri_kejadian, cari_aturan, keranjang, validasi_waktu, wilson

st.set_page_config(page_title="Pola Bencana Parah", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.kartu {border-radius: 14px; padding: 20px 22px; margin-bottom: 10px;}
.kartu h2 {margin: 0 0 4px 0; font-size: 1.6rem;}
.kartu p {margin: 0; font-size: 0.95rem;}
.merah {background: #FDECEA; border-left: 8px solid #D62828;}
.kuning {background: #FFF4E0; border-left: 8px solid #F4A261;}
.hijau {background: #E8F5EE; border-left: 8px solid #2A9D8F;}
.abu {background: #F4F6F8; border-left: 8px solid #9AA5B1;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Menyiapkan data...")
def muat():
    d = pd.read_csv("data/kejadian.csv")
    it = ciri_kejadian(d, dengan_periode=True)
    return d, it


@st.cache_data(show_spinner="Mencari aturan...")
def aturan_cari(min_support, min_conf, min_lift, max_len, pakai_periode):
    d, it = muat()
    x = it if pakai_periode else it.drop(columns=["periode"])
    return cari_aturan(keranjang(x, d), min_support, min_conf, min_lift, max_len)


@st.cache_data(show_spinner="Menguji kestabilan...")
def uji_waktu():
    d, _ = muat()
    return validasi_waktu(d)


d, it = muat()
DASAR = d.high_alert.mean()
PILIHAN = {
    "jenis": ("Jenis bencana", sorted(it["jenis"].unique())),
    "musim": ("Musim (bulan kejadian)", ["musim=Jan-Mar", "musim=Apr-Jun", "musim=Jul-Sep", "musim=Okt-Des"]),
    "durasi": ("Lama kejadian", ["durasi=sesaat (0 hari)", "durasi=1-30 hari", "durasi=lebih dari 30 hari"]),
    "terpapar": ("Penduduk terpapar", ["terpapar=kurang dari 100 rb", "terpapar=100 rb-1 jt", "terpapar=1 jt atau lebih"]),
    "pdb": ("Pendapatan negara (PDB per kapita)", ["pdb=rendah", "pdb=menengah", "pdb=tinggi"]),
    "kepadatan": ("Kepadatan penduduk negara", ["kepadatan=rendah", "kepadatan=menengah", "kepadatan=tinggi"]),
}
CONTOH = {
    "Siklon di negara padat": {"jenis": "jenis=Siklon tropis", "kepadatan": "kepadatan=tinggi"},
    "Banjir lebih dari 30 hari": {"jenis": "jenis=Banjir", "durasi": "durasi=lebih dari 30 hari"},
    "Banjir Juli-September": {"jenis": "jenis=Banjir", "musim": "musim=Jul-Sep"},
    "Gempa bumi biasa": {"jenis": "jenis=Gempa bumi"},
}


def pakai_contoh(nama):
    for k in PILIHAN:
        st.session_state[f"p_{k}"] = CONTOH[nama].get(k, "(semua)")


st.title("🔎 Penjelajah Pola Bencana Parah")
st.markdown("Kejadian bencana seperti apa yang sering berakhir **Orange atau Red** (tingkat tinggi) menurut GDACS? "
            "Aplikasi ini memakai *association rules* pada 26.169 kejadian tahun 2000-2025 untuk menjawabnya.")
tab1, tab2, tab3 = st.tabs(["Cek ciri kejadian", "Aturan teratas", "Tentang dan uji kestabilan"])

with tab1:
    st.caption("Pilih ciri kejadian, lalu lihat seberapa sering kejadian dengan ciri itu berakhir Orange/Red. Boleh dikosongkan atau coba contoh:")
    kc = st.columns(len(CONTOH))
    for k, nama in zip(kc, CONTOH):
        k.button(nama, on_click=pakai_contoh, args=(nama,), width="stretch")
    kiri, kanan = st.columns([1, 1], gap="large")
    with kiri:
        st.subheader("1. Pilih ciri")
        pilih = {}
        for k, (label, opsi) in PILIHAN.items():
            pilih[k] = st.selectbox(label, ["(semua)"] + opsi, key=f"p_{k}", format_func=lambda s: s if s == "(semua)" else s.split("=", 1)[1])
        st.caption("Catatan: data penduduk terpapar tidak dicatat GDACS untuk banjir, kebakaran hutan, dan kekeringan, sehingga memilih ciri ini otomatis menyingkirkan jenis-jenis itu.")
    aktif = {k: v for k, v in pilih.items() if v != "(semua)"}
    m = np.ones(len(d), bool)
    for k, v in aktif.items():
        m &= (it[k].values == v)
    n, k_ = int(m.sum()), int(d.high_alert.values[m].sum())
    with kanan:
        st.subheader("2. Hasil")
        if not aktif:
            st.info("Belum ada ciri yang dipilih. Pilih satu atau lebih ciri di sebelah kiri.")
        elif n == 0:
            st.markdown('<div class="kartu abu"><h2>Tidak ada kejadian</h2><p>Tidak ada kejadian pada data dengan kombinasi ciri ini. Coba kurangi salah satu ciri.</p></div>', unsafe_allow_html=True)
        else:
            p = k_ / n
            lo, hi = wilson(k_, n)
            lift = p / DASAR
            kelas = "merah" if lift >= 5 else ("kuning" if lift >= 1.5 else "hijau")
            judul = f"{p*100:.1f}% berakhir Orange/Red".replace(".", ",")
            kal = f"{lift:.1f} kali rata-rata seluruh kejadian ({DASAR*100:.2f}%)".replace(".", ",") if lift >= 1.05 else "Tidak berbeda jauh dari rata-rata seluruh kejadian."
            st.markdown(f'<div class="kartu {kelas}"><h2>{judul}</h2><p>{k_} dari {format(n, ",").replace(",", ".")} kejadian dengan ciri ini. {kal}</p></div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            a.metric("Lift", f"{lift:.1f}".replace(".", ","), help="Berapa kali lebih sering dibanding rata-rata seluruh kejadian. 1 berarti sama saja, 5 berarti lima kali lebih sering.")
            b.metric("Kisaran 95%", f"{lo*100:.0f}% - {hi*100:.0f}%", help="Perkiraan rentang peluang sebenarnya. Makin sedikit kejadian, makin lebar rentangnya.")
            if n < 30:
                st.warning(f"Hanya {n} kejadian dengan ciri ini, sehingga angkanya belum stabil. Baca sebagai gambaran arah, bukan angka pasti.")
            df_b = pd.DataFrame({"Kelompok": ["Rata-rata seluruh kejadian", "Kejadian dengan ciri ini"], "Persen": [DASAR * 100, p * 100]})
            gr = alt.Chart(df_b).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("Kelompok:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
                x=alt.X("Persen:Q", title="Persen kejadian yang berakhir Orange/Red"),
                color=alt.Color("Kelompok:N", scale=alt.Scale(domain=["Rata-rata seluruh kejadian", "Kejadian dengan ciri ini"], range=["#9AA5B1", "#E76F51"]), legend=None),
                tooltip=["Kelompok", alt.Tooltip("Persen:Q", format=".1f")]).properties(height=alt.Step(40))
            st.altair_chart(gr, width="stretch")
            st.caption("Ini hubungan yang sering muncul bersamaan di data, bukan sebab-akibat.")

with tab2:
    st.markdown("Aturan berbentuk **jika kejadian memiliki ciri A, maka sering berakhir Orange/Red**. Atur batas di bawah untuk melihat lebih banyak atau lebih sedikit aturan. "
                "Pengaturan awal sama dengan yang dipakai di laporan.")
    c1, c2, c3, c4 = st.columns(4)
    min_sup = c1.slider("Support minimal (%)", 0.1, 2.0, 0.2, 0.1, help="Aturan harus didukung minimal sekian persen dari seluruh kejadian.") / 100
    min_conf = c2.slider("Confidence minimal (%)", 5, 50, 10, 1, help="Minimal sekian persen kejadian dengan ciri itu berakhir Orange/Red.") / 100
    min_lift = c3.slider("Lift minimal", 1.2, 5.0, 1.5, 0.1, help="Minimal sekian kali lebih sering dari rata-rata.")
    max_len = c4.selectbox("Banyak ciri per aturan", [2, 3], index=1, help="Maksimal ciri yang digabung dalam satu aturan.")
    periode = st.checkbox("Sertakan ciri periode (2000-2008, 2009-2017, 2018-2025)", value=True,
                          help="Menguji apakah perubahan pencatatan data ikut membentuk aturan. Dengan ciri ini hasilnya sama dengan laporan (27 aturan).")
    A = aturan_cari(min_sup, min_conf, min_lift, max_len, periode)
    st.markdown(f"**{len(A)} aturan** lolos.")
    if len(A):
        top = A.head(10).iloc[::-1].copy()
        top["Ciri"] = top["Ciri kejadian (jika)"].str.replace(r"\w+=", "", regex=True)
        gr = alt.Chart(top).mark_bar(color="#E76F51", cornerRadiusEnd=3).encode(
            y=alt.Y("Ciri:N", sort=None, title=None, axis=alt.Axis(labelLimit=360)), x=alt.X("Lift:Q", title="Lift (kali lebih sering dari rata-rata)"),
            tooltip=["Ciri kejadian (jika)", "Kejadian", "Orange/Red", alt.Tooltip("Confidence (%):Q", format=".1f"), "Lift"]).properties(height=alt.Step(26))
        st.altair_chart(gr, width="stretch")
        st.dataframe(A, hide_index=True, width="stretch", height=380)
        st.caption("Kejadian = jumlah kejadian dengan ciri itu. Orange/Red = berapa di antaranya berstatus Orange/Red. Support = persen dari seluruh kejadian. Confidence = persen kejadian dengan ciri itu yang Orange/Red.")

with tab3:
    st.subheader("Cara membaca")
    st.markdown("- **Support**: seberapa sering kombinasi ciri itu muncul sekaligus berstatus Orange/Red dari seluruh kejadian.\n"
                "- **Confidence**: dari kejadian yang punya ciri itu, berapa persen berakhir Orange/Red.\n"
                f"- **Lift**: confidence dibagi rata-rata seluruh data ({DASAR*100:.2f}%). Lift 10 berarti sepuluh kali lebih sering dari rata-rata.\n".replace(".", ",", 1) +
                "- Contoh: *siklon tropis di negara berkepadatan tinggi* memiliki confidence sekitar 50% dan lift sekitar 19. Artinya dari kejadian seperti itu, separuhnya berakhir Orange/Red.")
    st.subheader("Uji kestabilan: apakah aturan bertahan pada data baru?")
    V, info = uji_waktu()
    st.markdown(f"Aturan dicari **hanya dari data 2000-2017** ({info['aturan']} aturan), lalu diuji pada **data 2018-2025** yang tidak ikut dipakai. "
                f"Rata-rata Orange/Red turun dari {info['dasar_lama']*100:.1f}% menjadi {info['dasar_baru']*100:.1f}%.".replace(".", ","))
    if len(V):
        bertahan = float((V["Lift data baru"] > 1).mean()); kuat = float((V["Lift data baru"] >= 1.5).mean())
        korel = float(np.corrcoef(V["Confidence data lama (%)"], V["Confidence data baru (%)"])[0, 1])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Aturan diuji", len(V)); c2.metric("Masih di atas rata-rata", f"{bertahan*100:.0f}%"); c3.metric("Masih lift ≥ 1,5", f"{kuat*100:.0f}%")
        c4.metric("Korelasi urutan", f"{korel:.2f}".replace(".", ","), help="Seberapa mirip urutan kuat-lemah aturan pada data lama dan baru (1 = sama persis).")
        st.dataframe(V, hide_index=True, width="stretch", height=300)
        st.markdown("**Kesimpulan:** arah aturan bertahan (hampir semuanya masih di atas rata-rata dan urutannya mirip), tetapi besarnya mengecil pada data baru. "
                    "Jadi aturan ini layak dipakai untuk **menentukan prioritas**, bukan untuk menghitung peluang yang tepat.")
    st.subheader("Keterbatasan")
    st.markdown("- **Hubungan, bukan sebab-akibat.** Ciri yang sering muncul bersama Orange/Red belum tentu penyebabnya.\n"
                "- **Sebagian ciri ikut menentukan alert.** Lama kejadian dan penduduk terpapar dipakai GDACS untuk menentukan alert, sehingga aturan yang memuatnya bersifat penjelasan.\n"
                "- **Data kecil per aturan.** Banyak aturan didukung puluhan sampai ratusan kejadian; perhatikan kisaran 95%.\n"
                "- **Pencatatan GDACS berubah** selama 2000-2025, terutama gempa bumi dan banjir sebelum 2009.\n"
                "- Batas kategori (tiga kelompok sama besar, 30 hari, 100 ribu dan 1 juta orang) ditentukan peneliti.")
