"""Penyusunan 'keranjang' ciri kejadian, pencarian aturan asosiasi (Apriori), dan hitungan peluang."""
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

NAMA_JENIS = {"Earthquake": "Gempa bumi", "Flood": "Banjir", "Tropical Cyclone": "Siklon tropis",
              "Forest Fire": "Kebakaran hutan", "Drought": "Kekeringan", "Eruption": "Erupsi"}
TARGET = "alert=Orange/Red"


def batas_tingkat(d):
    """Batas tiga kelompok sama besar untuk PDB dan kepadatan (dihitung dari data yang diberikan)."""
    return {k: d[k].quantile([1 / 3, 2 / 3]).values for k in ["gdp_per_capita", "pop_density"]}


def ciri_kejadian(d, batas=None, dengan_periode=False):
    """Mengubah tabel kejadian menjadi kategori (satu kolom per jenis ciri)."""
    batas = batas or batas_tingkat(d)
    it = pd.DataFrame(index=d.index)
    it["jenis"] = "jenis=" + d["disaster_type"].map(NAMA_JENIS)
    it["musim"] = "musim=" + pd.cut(d["month"], [0, 3, 6, 9, 12], labels=["Jan-Mar", "Apr-Jun", "Jul-Sep", "Okt-Des"]).astype(str)
    it["durasi"] = "durasi=" + pd.cut(d["duration_days"].fillna(0), [-1, 0, 30, np.inf], labels=["sesaat (0 hari)", "1-30 hari", "lebih dari 30 hari"]).astype(str)
    ep = d["exposed_population"]
    it["terpapar"] = np.where(ep.isna(), "terpapar=tidak tercatat", np.where(ep < 1e5, "terpapar=kurang dari 100 rb", np.where(ep < 1e6, "terpapar=100 rb-1 jt", "terpapar=1 jt atau lebih")))
    for kolom, nama in [("gdp_per_capita", "pdb"), ("pop_density", "kepadatan")]:
        b = batas[kolom]
        tingkat = pd.Series(np.where(d[kolom].isna(), None, np.where(d[kolom] <= b[0], "rendah", np.where(d[kolom] <= b[1], "menengah", "tinggi"))), index=d.index)
        it[nama] = np.where(tingkat.isna(), None, nama + "=" + tingkat.astype(str))
    if dengan_periode:
        it["periode"] = "periode=" + pd.cut(d["year"], [1999, 2008, 2017, 2025], labels=["2000-2008", "2009-2017", "2018-2025"]).astype(str)
    return it


def keranjang(it, d):
    """Tabel True/False untuk Apriori. Hanya Orange/Red yang dijadikan item alert."""
    x = it.copy()
    x["alert"] = np.where(d["high_alert"] == 1, TARGET, None)
    return pd.get_dummies(x.stack()).groupby(level=0).max().astype(bool)


def cari_aturan(B, min_support=0.002, min_conf=0.10, min_lift=1.5, max_len=3):
    sering = apriori(B, min_support=min_support, use_colnames=True, max_len=max_len)
    if sering.empty:
        return pd.DataFrame(columns=["Ciri kejadian (jika)", "Kejadian", "Orange/Red", "Support (%)", "Confidence (%)", "Lift"])
    a = association_rules(sering, metric="confidence", min_threshold=min_conf)
    a = a[a["consequents"].apply(lambda s: s == {TARGET}) & (a["lift"] >= min_lift)].copy()
    a["Ciri kejadian (jika)"] = a["antecedents"].apply(lambda s: " + ".join(sorted(s)))
    a["Orange/Red"] = (a["support"] * len(B)).round().astype(int)
    a["Kejadian"] = (a["Orange/Red"] / a["confidence"]).round().astype(int)
    a["Support (%)"] = (a["support"] * 100).round(2)
    a["Confidence (%)"] = (a["confidence"] * 100).round(1)
    a["Lift"] = a["lift"].round(2)
    return a.sort_values("Lift", ascending=False)[["Ciri kejadian (jika)", "Kejadian", "Orange/Red", "Support (%)", "Confidence (%)", "Lift"]].reset_index(drop=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return (max(0, c - h), min(1, c + h))


def validasi_waktu(d, tahun_batas=2017, min_uji=10):
    """Uji kestabilan: aturan dicari dari data lama (<= tahun_batas), lalu dicek pada data baru."""
    tr, te = d[d.year <= tahun_batas], d[d.year > tahun_batas]
    batas = batas_tingkat(tr)
    it_tr, it_te = ciri_kejadian(tr, batas), ciri_kejadian(te, batas)
    a = cari_aturan(keranjang(it_tr, tr))
    dasar_te = te.high_alert.mean()
    baris = []
    for _, r in a.iterrows():
        m = np.ones(len(te), bool)
        for s in r["Ciri kejadian (jika)"].split(" + "):
            m &= (it_te[s.split("=")[0]].values == s)
        n, k = int(m.sum()), int(te.high_alert.values[m].sum())
        if n >= min_uji:
            baris.append({"Ciri kejadian (jika)": r["Ciri kejadian (jika)"], "Confidence data lama (%)": r["Confidence (%)"], "Lift data lama": r["Lift"],
                          "Kejadian data baru": n, "Confidence data baru (%)": round(k / n * 100, 1), "Lift data baru": round(k / n / dasar_te, 2)})
    return pd.DataFrame(baris), {"dasar_lama": tr.high_alert.mean(), "dasar_baru": dasar_te, "aturan": len(a)}
