"""Clean-room Indonesian ASR, Jaksel code-switch & currency/tax ITN benchmark generator."""

from __future__ import annotations

import random
import re
from typing import Any

SPLIT_SPEC: dict[str, dict[str, int]] = {
    "train": {
        "financial_gov": 450,
        "codeswitch_jaksel_tech": 425,
        "telephony_umkm": 425,
    },
    "validation": {
        "financial_gov": 50,
        "codeswitch_jaksel_tech": 50,
        "telephony_umkm": 50,
    },
    "test_clean_financial_gov": {
        "financial_gov": 120,
    },
    "test_codeswitch_jaksel_tech": {
        "codeswitch_jaksel_tech": 120,
    },
    "test_noisy_telephony_umkm": {
        "telephony_umkm": 120,
    },
}

SPEAKER_IDS_BY_SPLIT: dict[str, tuple[int, ...]] = {
    "train": tuple(range(0, 14)),
    "validation": (14, 15),
    "test_clean_financial_gov": (16, 17, 18, 19),
    "test_codeswitch_jaksel_tech": (16, 17, 18, 19),
    "test_noisy_telephony_umkm": (16, 17, 18, 19),
}

_UNITS = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
    "sepuluh",
    "sebelas",
)


def int_to_id_words(n: int) -> str:
    """Convert non-negative integer (< 1 billion) into unambiguous Indonesian spoken words."""
    if n < 0 or n >= 1_000_000_000:
        raise ValueError(f"Unsupported integer range for Indonesian verbalization: {n}")
    if n < 12:
        return _UNITS[n]
    if n < 20:
        return f"{_UNITS[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        base = f"{_UNITS[tens]} puluh"
        return f"{base} {_UNITS[rem]}" if rem else base
    if n < 200:
        rem = n - 100
        return f"seratus {int_to_id_words(rem)}" if rem else "seratus"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_UNITS[hundreds]} ratus"
        return f"{base} {int_to_id_words(rem)}" if rem else base
    if n < 2000:
        rem = n - 1000
        return f"seribu {int_to_id_words(rem)}" if rem else "seribu"
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        base = f"{int_to_id_words(thousands)} ribu"
        return f"{base} {int_to_id_words(rem)}" if rem else base
    millions, rem = divmod(n, 1_000_000)
    base = f"{int_to_id_words(millions)} juta"
    return f"{base} {int_to_id_words(rem)}" if rem else base


def format_idr(amount: int) -> tuple[str, str]:
    """Return canonical written IDR string and Indonesian spoken phrase."""
    written = f"Rp{amount:,}".replace(",", ".")
    spoken = f"{int_to_id_words(amount)} rupiah"
    return written, spoken


ACRONYM_SEGMENTS: dict[str, list[dict[str, str]]] = {
    "QRIS": [{"lang": "id", "text": "kiu ris"}],
    "NPWP": [{"lang": "id", "text": "en pe we pe"}],
    "BPJS": [{"lang": "id", "text": "be pe je es"}],
    "PPN": [{"lang": "id", "text": "pe pe en"}],
    "PPh 21": [{"lang": "id", "text": "pe pe ha dua puluh satu"}],
    "PPh 23": [{"lang": "id", "text": "pe pe ha dua puluh tiga"}],
    "SKRD": [{"lang": "id", "text": "es ka er de"}],
    "OJK": [{"lang": "id", "text": "o je ka"}],
    "UMKM": [{"lang": "id", "text": "u em ka em"}],
    "BI-FAST": [{"lang": "id", "text": "be i"}, {"lang": "en", "text": "fast"}],
    "KTP": [{"lang": "id", "text": "ka te pe"}],
    "NIK": [{"lang": "id", "text": "en i ka"}],
}

PERCENT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("11%", "sebelas persen"),
    ("12%", "dua belas persen"),
    ("5%", "lima persen"),
    ("10%", "sepuluh persen"),
    ("2%", "dua persen"),
    ("0,5%", "nol koma lima persen"),
    ("1,5%", "satu koma lima persen"),
    ("2,5%", "dua koma lima persen"),
)

DATES_POOL: tuple[tuple[str, str], ...] = (
    ("5 Januari 2026", "lima januari dua ribu dua puluh enam"),
    ("12 Februari 2026", "dua belas februari dua ribu dua puluh enam"),
    ("18 Maret 2026", "delapan belas maret dua ribu dua puluh enam"),
    ("9 April 2026", "sembilan april dua ribu dua puluh enam"),
    ("14 Mei 2026", "empat belas mei dua ribu dua puluh enam"),
    ("22 Juni 2026", "dua puluh dua juni dua ribu dua puluh enam"),
    ("7 Juli 2026", "tujuh juli dua ribu dua puluh enam"),
    ("27 Agustus 2026", "dua puluh tujuh agustus dua ribu dua puluh enam"),
    ("15 September 2026", "lima belas september dua ribu dua puluh enam"),
    ("21 Oktober 2026", "dua puluh satu oktober dua ribu dua puluh enam"),
    ("11 November 2026", "sebelas november dua ribu dua puluh enam"),
    ("29 Desember 2026", "dua puluh sembilan desember dua ribu dua puluh enam"),
)

# Strictly disjoint issuer pools: (written_name, spoken_id_name)
ISSUERS_BY_SPLIT: dict[str, dict[str, list[tuple[str, str]]]] = {
    "train": {
        "financial_gov": [
            ("PT Nusantara Logistik", "pe te nusantara logistik"),
            ("PT Surya Mandala Sejahtera", "pe te surya mandala sejahtera"),
            ("CV Karya Prima Utama", "ce ve karya prima utama"),
            ("Dinas Pendapatan Kota Bandung", "dinas pendapatan kota bandung"),
            ("Pemda Kabupaten Sleman", "pemda kabupaten sleman"),
            ("Bank Daerah Jawa Barat", "bank daerah jawa barat"),
            ("PT Samudra Niaga Perkasa", "pe te samudra niaga perkasa"),
            ("Koperasi Simpan Pinjam Melati", "koperasi simpan pinjam melati"),
            ("PT Graha Energi Terpadu", "pe te graha energi terpadu"),
            ("Badan Pengelola Aset Semarang", "badan pengelola aset semarang"),
            ("PT Cipta Pangan Mandiri", "pe te cipta pangan mandiri"),
            ("RSUD Harapan Bangsa", "er es u de harapan bangsa"),
        ],
        "codeswitch_jaksel_tech": [
            ("PT Aksara Awan Indonesia", "pe te aksara awan indonesia"),
            ("PT Lintas Data Nusantara", "pe te lintas data nusantara"),
            ("PT Gelora Bayar Digital", "pe te gelora bayar digital"),
            ("PT Ruang Kode Kreasi", "pe te ruang kode kreasi"),
            ("PT Rintis Sistem Terbuka", "pe te rintis sistem terbuka"),
            ("PT Gerbang Niaga Elektronik", "pe te gerbang niaga elektronik"),
            ("PT Pilar Kecerdasan Sentosa", "pe te pilar kecerdasan sentosa"),
            ("PT Jaringan Awan Merdeka", "pe te jaringan awan merdeka"),
            ("PT Kilat Transaksi Finansial", "pe te kilat transaksi finansial"),
            ("PT Sinyal Mikro Teknologi", "pe te sinyal mikro teknologi"),
            ("PT Duta Analitik Pintar", "pe te duta analitik pintar"),
            ("PT Lembah Inovasi Digital", "pe te lembah inovasi digital"),
        ],
        "telephony_umkm": [
            ("Warung Kopi Merapi", "warung kopi merapi"),
            ("Toko Bahan Kue Lestari", "toko bahan kue lestari"),
            ("UD Berkah Tani Makmur", "u de berkah tani makmur"),
            ("Kedai Bakmi Sari Rasa", "kedai bakmi sari rasa"),
            ("Bengkel Motor Maju Jaya", "bengkel motor maju jaya"),
            ("Apotek Sehat Sentral", "apotek sehat sentral"),
            ("Kios Pulsa Cahaya Baru", "kios pulsa cahaya baru"),
            ("Binatu Bersih Kilau", "binatu bersih kilau"),
            ("Toko Elektronik Bintang Timur", "toko elektronik bintang timur"),
            ("Depot Air Minum Tirta", "depot air minum tirta"),
            ("Penjahit Busana Anggun", "penjahit busana anggun"),
            ("Kedai Martabak Kenangan", "kedai martabak kenangan"),
        ],
    },
    "validation": {
        "financial_gov": [
            ("PT Pelita Finansial Abadi", "pe te pelita finansial abadi"),
            ("Dinas Pajak Daerah Malang", "dinas pajak daerah malang"),
            ("CV Harmoni Konstruksi", "ce ve harmoni konstruksi"),
            ("Pemkot Balikpapan", "pemkot balikpapan"),
        ],
        "codeswitch_jaksel_tech": [
            ("PT Karsa Digital Platform", "pe te karsa digital platform"),
            ("PT Optima Dompet Nusantara", "pe te optima dompet nusantara"),
            ("PT Simpul Layanan Siber", "pe te simpul layanan siber"),
            ("PT Satelit Arus Data", "pe te satelit arus data"),
        ],
        "telephony_umkm": [
            ("Warung Sate Pak Slamet", "warung sate pak slamet"),
            ("Toko Beras Subur Abadi", "toko beras subur abadi"),
            ("UD Karya Kayu Jepara", "u de karya kayu jepara"),
            ("Kedai Roti Hangat Pagi", "kedai roti hangat pagi"),
        ],
    },
    "test_clean_financial_gov": {
        "financial_gov": [
            ("PT Mahakam Perdana Energi", "pe te mahakam perdana energi"),
            ("Dinas Retribusi Kota Surakarta", "dinas retribusi kota surakarta"),
            ("Pemda Kabupaten Banyuwangi", "pemda kabupaten banyuwangi"),
            ("PT Andalas Mitra Infrastruktur", "pe te andalas mitra infrastruktur"),
            ("CV Bahtera Maritim Sejati", "ce ve bahtera maritim sejati"),
            ("Bank Pembangunan Nusa Tenggara", "bank pembangunan nusa tenggara"),
            ("Kantor Pelayanan Pajak Bogor", "kantor pelayanan pajak bogor"),
            ("PT Khatulistiwa Agro Industri", "pe te khatulistiwa agro industri"),
            ("Badan Keuangan Daerah Makassar", "badan keuangan daerah makassar"),
            ("PT Permata Asuransi Bersama", "pe te permata asuransi bersama"),
            ("CV Inti Sarana Medika", "ce ve inti sarana medika"),
            ("Pemkot Denpasar", "pemkot denpasar"),
        ],
    },
    "test_codeswitch_jaksel_tech": {
        "codeswitch_jaksel_tech": [
            ("PT Vektor Komputasi Cerdas", "pe te vektor komputasi cerdas"),
            ("PT Cakra Dompet Pintar", "pe te cakra dompet pintar"),
            ("PT Orbit Layanan Terintegrasi", "pe te orbit layanan terintegrasi"),
            ("PT Selaras Teknologi Pembayaran", "pe te selaras teknologi pembayaran"),
            ("PT Dinamika Infrastruktur Awan", "pe te dinamika infrastruktur awan"),
            ("PT Prakarsa Perangkat Lunak", "pe te prakarsa perangkat lunak"),
            ("PT Sinar Solusi Otomasi", "pe te sinar solusi otomasi"),
            ("PT Bima Gerbang Digital", "pe te bima gerbang digital"),
            ("PT Nirmala Analisis Bisnis", "pe te nirmala analisis bisnis"),
            ("PT Widya Rekayasa Data", "pe te widya rekayasa data"),
            ("PT Tirta Jaringan Korporat", "pe te tirta jaringan korporat"),
            ("PT Mandala Sistem Keuangan", "pe te mandala sistem keuangan"),
        ],
    },
    "test_noisy_telephony_umkm": {
        "telephony_umkm": [
            ("Warung Nasi Padang Minang", "warung nasi padang minang"),
            ("Toko Kelontong Rizki Barokah", "toko kelontong rizki barokah"),
            ("UD Tani Segar Lembang", "u de tani segar lembang"),
            ("Kedai Es Teh Nusantara", "kedai es teh nusantara"),
            ("Bengkel Las Karya Mandiri", "bengkel las karya mandiri"),
            ("Toko Sepatu Kulit Cibaduyut", "toko sepatu kulit cibaduyut"),
            ("Apotek Keluarga Mulia", "apotek keluarga mulia"),
            ("Warung Pecel Lele Lamongan", "warung pecel lele lamongan"),
            ("Kios Sayur Organik Batu", "kios sayur organik batu"),
            ("Studio Foto Cahaya Senja", "studio foto cahaya senja"),
            ("Toko Alat Tulis Cendekia", "toko alat tulis cendekia"),
            ("Kedai Jamu Tradisional Solo", "kedai jamu tradisional solo"),
        ],
    },
}

# Strictly disjoint item pools: (written_item, segments)
ITEMS_BY_SPLIT: dict[str, dict[str, list[tuple[str, list[dict[str, str]]]]]] = {
    "train": {
        "financial_gov": [
            ("jasa audit laporan tahunan", [{"lang": "id", "text": "jasa audit laporan tahunan"}]),
            ("retribusi izin reklame", [{"lang": "id", "text": "retribusi izin reklame"}]),
            ("iuran jaminan kesehatan pegawai", [{"lang": "id", "text": "iuran jaminan kesehatan pegawai"}]),
            ("pengadaan perangkat jaringan kantor", [{"lang": "id", "text": "pengadaan perangkat jaringan kantor"}]),
            ("setoran pajak pertambahan nilai", [{"lang": "id", "text": "setoran pajak pertambahan nilai"}]),
            ("biaya pemeliharaan gedung arsip", [{"lang": "id", "text": "biaya pemeliharaan gedung arsip"}]),
            ("honorarium tenaga ahli keuangan", [{"lang": "id", "text": "honorarium tenaga ahli keuangan"}]),
            ("retribusi kebersihan pasar kota", [{"lang": "id", "text": "retribusi kebersihan pasar kota"}]),
            ("sewa armada distribusi barang", [{"lang": "id", "text": "sewa armada distribusi barang"}]),
            ("layanan konsultasi kepatuhan pajak", [{"lang": "id", "text": "layanan konsultasi kepatuhan pajak"}]),
            ("pembayaran premi perlindungan kerja", [{"lang": "id", "text": "pembayaran premi perlindungan kerja"}]),
            ("penerbitan sertifikat laik fungsi", [{"lang": "id", "text": "penerbitan sertifikat laik fungsi"}]),
        ],
        "codeswitch_jaksel_tech": [
            ("payment gateway integration", [{"lang": "en", "text": "payment gateway integration"}]),
            ("webhook signature validation", [{"lang": "en", "text": "webhook signature validation"}]),
            ("cloud server scaling", [{"lang": "en", "text": "cloud server scaling"}]),
            ("backend latency optimization", [{"lang": "en", "text": "backend latency optimization"}]),
            ("automated settlement pipeline", [{"lang": "en", "text": "automated settlement pipeline"}]),
            ("staging database migration", [{"lang": "en", "text": "staging database migration"}]),
            ("merchant onboarding dashboard", [{"lang": "en", "text": "merchant onboarding dashboard"}]),
            ("fraud detection microservice", [{"lang": "en", "text": "fraud detection microservice"}]),
            ("production cluster monitoring", [{"lang": "en", "text": "production cluster monitoring"}]),
            ("digital ledger reconciliation", [{"lang": "en", "text": "digital ledger reconciliation"}]),
            ("rate limiter deployment", [{"lang": "en", "text": "rate limiter deployment"}]),
            ("audit trail encryption", [{"lang": "en", "text": "audit trail encryption"}]),
        ],
        "telephony_umkm": [
            ("paket kopi bubuk robusta", [{"lang": "id", "text": "paket kopi bubuk robusta"}]),
            ("tepung terigu kemasan karung", [{"lang": "id", "text": "tepung terigu kemasan karung"}]),
            ("gula aren cair botol", [{"lang": "id", "text": "gula aren cair botol"}]),
            ("jasa servis rutin motor", [{"lang": "id", "text": "jasa servis rutin motor"}]),
            ("minyak goreng kemasan liter", [{"lang": "id", "text": "minyak goreng kemasan liter"}]),
            ("paket seragam kerja katun", [{"lang": "id", "text": "paket seragam kerja katun"}]),
            ("air mineral galon isi ulang", [{"lang": "id", "text": "air mineral galon isi ulang"}]),
            ("vitamin harian paket keluarga", [{"lang": "id", "text": "vitamin harian paket keluarga"}]),
            ("bumbu kering rempah pilihan", [{"lang": "id", "text": "bumbu kering rempah pilihan"}]),
            ("layanan cuci setrika kilat", [{"lang": "id", "text": "layanan cuci setrika kilat"}]),
            ("kartu perdana paket data", [{"lang": "id", "text": "kartu perdana paket data"}]),
            ("kabel pengisi daya cepat", [{"lang": "id", "text": "kabel pengisi daya cepat"}]),
        ],
    },
    "validation": {
        "financial_gov": [
            ("layanan verifikasi aset daerah", [{"lang": "id", "text": "layanan verifikasi aset daerah"}]),
            ("retribusi parkir tepi jalan", [{"lang": "id", "text": "retribusi parkir tepi jalan"}]),
            ("iuran pensiun karyawan tetap", [{"lang": "id", "text": "iuran pensiun karyawan tetap"}]),
            ("pengadaan mesin cetak dokumen", [{"lang": "id", "text": "pengadaan mesin cetak dokumen"}]),
        ],
        "codeswitch_jaksel_tech": [
            ("billing engine refactor", [{"lang": "en", "text": "billing engine refactor"}]),
            ("gateway failover routing", [{"lang": "en", "text": "gateway failover routing"}]),
            ("compliance reporting module", [{"lang": "en", "text": "compliance reporting module"}]),
            ("realtime alert worker", [{"lang": "en", "text": "realtime alert worker"}]),
        ],
        "telephony_umkm": [
            ("beras pulen kemasan lima kilo", [{"lang": "id", "text": "beras pulen kemasan lima kilo"}]),
            ("kursi kayu jati minimalis", [{"lang": "id", "text": "kursi kayu jati minimalis"}]),
            ("roti tawar gandum segar", [{"lang": "id", "text": "roti tawar gandum segar"}]),
            ("bumbu kacang siap saji", [{"lang": "id", "text": "bumbu kacang siap saji"}]),
        ],
    },
    "test_clean_financial_gov": {
        "financial_gov": [
            ("jasa penilaian jaminan kredit", [{"lang": "id", "text": "jasa penilaian jaminan kredit"}]),
            ("retribusi terminal angkutan umum", [{"lang": "id", "text": "retribusi terminal angkutan umum"}]),
            ("pelaporan surat pemberitahuan masa", [{"lang": "id", "text": "pelaporan surat pemberitahuan masa"}]),
            ("pengadaan server arsip elektronik", [{"lang": "id", "text": "pengadaan server arsip elektronik"}]),
            ("biaya sertifikasi kelayakan kapal", [{"lang": "id", "text": "biaya sertifikasi kelayakan kapal"}]),
            ("iuran jaminan kecelakaan kerja", [{"lang": "id", "text": "iuran jaminan kecelakaan kerja"}]),
            ("jasa pengawasan proyek irigasi", [{"lang": "id", "text": "jasa pengawasan proyek irigasi"}]),
            ("retribusi pengujian kualitas air", [{"lang": "id", "text": "retribusi pengujian kualitas air"}]),
            ("pembayaran sewa gudang logistik", [{"lang": "id", "text": "pembayaran sewa gudang logistik"}]),
            ("konsultasi restrukturisasi utang usaha", [{"lang": "id", "text": "konsultasi restrukturisasi utang usaha"}]),
            ("pengadaan alat laboratorium klinik", [{"lang": "id", "text": "pengadaan alat laboratorium klinik"}]),
            ("biaya pembaruan izin operasional", [{"lang": "id", "text": "biaya pembaruan izin operasional"}]),
        ],
    },
    "test_codeswitch_jaksel_tech": {
        "codeswitch_jaksel_tech": [
            ("inference endpoint optimization", [{"lang": "en", "text": "inference endpoint optimization"}]),
            ("wallet callback handler", [{"lang": "en", "text": "wallet callback handler"}]),
            ("container registry cleanup", [{"lang": "en", "text": "container registry cleanup"}]),
            ("checkout queue worker", [{"lang": "en", "text": "checkout queue worker"}]),
            ("cloud storage backup", [{"lang": "en", "text": "cloud storage backup"}]),
            ("release branch hotfix", [{"lang": "en", "text": "release branch hotfix"}]),
            ("scheduler cron migration", [{"lang": "en", "text": "scheduler cron migration"}]),
            ("telemetry metrics exporter", [{"lang": "en", "text": "telemetry metrics exporter"}]),
            ("sandbox testing environment", [{"lang": "en", "text": "sandbox testing environment"}]),
            ("schema validation service", [{"lang": "en", "text": "schema validation service"}]),
            ("caching proxy tuning", [{"lang": "en", "text": "caching proxy tuning"}]),
            ("payout batch processor", [{"lang": "en", "text": "payout batch processor"}]),
        ],
    },
    "test_noisy_telephony_umkm": {
        "telephony_umkm": [
            ("paket rendang kemasan vakum", [{"lang": "id", "text": "paket rendang kemasan vakum"}]),
            ("telur ayam kampung segar", [{"lang": "id", "text": "telur ayam kampung segar"}]),
            ("sayur bayam hidroponik bersih", [{"lang": "id", "text": "sayur bayam hidroponik bersih"}]),
            ("minuman teh melati botol", [{"lang": "id", "text": "minuman teh melati botol"}]),
            ("jasa pengelasan pagar besi", [{"lang": "id", "text": "jasa pengelasan pagar besi"}]),
            ("sepatu kulit kerja pria", [{"lang": "id", "text": "sepatu kulit kerja pria"}]),
            ("madu hutan murni botol", [{"lang": "id", "text": "madu hutan murni botol"}]),
            ("sambal terasi rumahan pedas", [{"lang": "id", "text": "sambal terasi rumahan pedas"}]),
            ("wortel manis panen pagi", [{"lang": "id", "text": "wortel manis panen pagi"}]),
            ("cetak pas foto ukuran standar", [{"lang": "id", "text": "cetak pas foto ukuran standar"}]),
            ("buku tulis sampul tebal", [{"lang": "id", "text": "buku tulis sampul tebal"}]),
            ("jamu kunyit asam botolan", [{"lang": "id", "text": "jamu kunyit asam botolan"}]),
        ],
    },
}

CITIES_BY_SPLIT: dict[str, list[str]] = {
    "train": ["Jakarta Pusat", "Bandung Barat", "Semarang Timur", "Surabaya Selatan", "Medan Baru", "Yogyakarta"],
    "validation": ["Malang Kota", "Balikpapan"],
    "test_clean_financial_gov": ["Surakarta", "Banyuwangi", "Makassar", "Denpasar"],
    "test_codeswitch_jaksel_tech": ["Kemang", "Senopati", "Kuningan", "Sudirman"],
    "test_noisy_telephony_umkm": ["Cibaduyut", "Lamongan", "Lembang", "Solo Baru"],
}


def _merge_segments(segs: list[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for seg in segs:
        txt = " ".join(seg["text"].split()).strip()
        if not txt:
            continue
        if merged and merged[-1]["lang"] == seg["lang"]:
            merged[-1]["text"] = f"{merged[-1]['text']} {txt}"
        else:
            merged.append({"lang": seg["lang"], "text": txt})
    return merged


def _validate_segments(segs: list[dict[str, str]]) -> None:
    if not segs:
        raise ValueError("Sample produced empty segments list")
    for seg in segs:
        if seg["lang"] not in ("id", "en"):
            raise ValueError(f"Invalid segment language: {seg['lang']}")
        if re.search(r"[0-9%$]", seg["text"]):
            raise ValueError(f"Unverbalized digits or symbols in TTS segment: {seg['text']!r}")


def _pick_amount(rng: random.Random, domain: str) -> int:
    if domain == "financial_gov":
        base = rng.randint(15, 2500) * 10_000
    elif domain == "codeswitch_jaksel_tech":
        base = rng.randint(10, 1200) * 10_000
    else:
        base = rng.randint(3, 450) * 5_000
    return base


def _build_financial_gov_sample(
    rng: random.Random,
    issuer_w: str,
    issuer_s: str,
    item_w: str,
    item_segs: list[dict[str, str]],
    city: str,
) -> tuple[str, list[dict[str, str]], list[str]]:
    amt1 = _pick_amount(rng, "financial_gov")
    amt1_w, amt1_s = format_idr(amt1)
    pct_w, pct_s = rng.choice(PERCENT_OPTIONS)
    date_w, date_s = rng.choice(DATES_POOL)
    variant = rng.randrange(5)

    if variant == 0:
        tax_acro = rng.choice(["PPN", "PPh 21", "PPh 23"])
        pay_acro = rng.choice(["QRIS", "BI-FAST"])
        transcript = (
            f"Pembayaran {tax_acro} tarif {pct_w} dari {issuer_w} untuk {item_w} "
            f"sebesar {amt1_w} telah diterima via {pay_acro} pada {date_w}."
        )
        segs = (
            [{"lang": "id", "text": "pembayaran"}]
            + ACRONYM_SEGMENTS[tax_acro]
            + [{"lang": "id", "text": f"tarif {pct_s} dari {issuer_s} untuk"}]
            + item_segs
            + [{"lang": "id", "text": f"sebesar {amt1_s} telah diterima via"}]
            + ACRONYM_SEGMENTS[pay_acro]
            + [{"lang": "id", "text": f"pada {date_s}"}]
        )
        entities = [tax_acro, pct_w, amt1_w, pay_acro]
    elif variant == 1:
        transcript = (
            f"Tagihan SKRD wilayah {city} atas nama {issuer_w} untuk {item_w} "
            f"senilai {amt1_w} wajib dilunasi dengan NPWP aktif sebelum {date_w}."
        )
        segs = (
            [{"lang": "id", "text": "tagihan"}]
            + ACRONYM_SEGMENTS["SKRD"]
            + [{"lang": "id", "text": f"wilayah {city.lower()} atas nama {issuer_s} untuk"}]
            + item_segs
            + [{"lang": "id", "text": f"senilai {amt1_s} wajib dilunasi dengan"}]
            + ACRONYM_SEGMENTS["NPWP"]
            + [{"lang": "id", "text": f"aktif sebelum {date_s}"}]
        )
        entities = ["SKRD", amt1_w, "NPWP"]
    elif variant == 2:
        transcript = (
            f"Setoran iuran BPJS melalui {issuer_w} untuk {item_w} di {city} "
            f"berjumlah {amt1_w} dan dipotong PPh 21 sebesar {pct_w}."
        )
        segs = (
            [{"lang": "id", "text": "setoran iuran"}]
            + ACRONYM_SEGMENTS["BPJS"]
            + [{"lang": "id", "text": f"melalui {issuer_s} untuk"}]
            + item_segs
            + [{"lang": "id", "text": f"di {city.lower()} berjumlah {amt1_s} dan dipotong"}]
            + ACRONYM_SEGMENTS["PPh 21"]
            + [{"lang": "id", "text": f"sebesar {pct_s}"}]
        )
        entities = ["BPJS", amt1_w, "PPh 21", pct_w]
    elif variant == 3:
        transcript = (
            f"Laporan kepatuhan OJK oleh {issuer_w} mencatat nilai {item_w} sebesar {amt1_w} "
            f"beserta PPN {pct_w} dengan nomor NPWP terverifikasi."
        )
        segs = (
            [{"lang": "id", "text": "laporan kepatuhan"}]
            + ACRONYM_SEGMENTS["OJK"]
            + [{"lang": "id", "text": f"oleh {issuer_s} mencatat nilai"}]
            + item_segs
            + [{"lang": "id", "text": f"sebesar {amt1_s} beserta"}]
            + ACRONYM_SEGMENTS["PPN"]
            + [{"lang": "id", "text": f"{pct_s} dengan nomor"}]
            + ACRONYM_SEGMENTS["NPWP"]
            + [{"lang": "id", "text": "terverifikasi"}]
        )
        entities = ["OJK", amt1_w, "PPN", pct_w, "NPWP"]
    else:
        amt2 = rng.randint(5, 80) * 10_000
        amt2_w, amt2_s = format_idr(amt2)
        transcript = (
            f"Kwitansi resmi {issuer_w} di {city} mencatat pokok {item_w} {amt1_w}, "
            f"potongan PPh 23 {amt2_w}, dan pelunasan via BI-FAST."
        )
        segs = (
            [{"lang": "id", "text": f"kwitansi resmi {issuer_s} di {city.lower()} mencatat pokok"}]
            + item_segs
            + [{"lang": "id", "text": f"{amt1_s}, potongan"}]
            + ACRONYM_SEGMENTS["PPh 23"]
            + [{"lang": "id", "text": f"{amt2_s}, dan pelunasan via"}]
            + ACRONYM_SEGMENTS["BI-FAST"]
        )
        entities = [amt1_w, "PPh 23", amt2_w, "BI-FAST"]

    return transcript, _merge_segments(segs), entities


def _build_jaksel_tech_sample(
    rng: random.Random,
    issuer_w: str,
    issuer_s: str,
    item_w: str,
    item_segs: list[dict[str, str]],
    area: str,
) -> tuple[str, list[dict[str, str]], list[str]]:
    amt1 = _pick_amount(rng, "codeswitch_jaksel_tech")
    amt1_w, amt1_s = format_idr(amt1)
    pct_w, pct_s = rng.choice(PERCENT_OPTIONS)
    date_w, date_s = rng.choice(DATES_POOL)
    variant = rng.randrange(5)

    if variant == 0:
        transcript = (
            f"Tim engineering {issuer_w} di {area} sudah deploy {item_w} "
            f"dengan budget {amt1_w} sebelum deadline {date_w} untuk transaksi QRIS."
        )
        segs = (
            [{"lang": "id", "text": "tim"}, {"lang": "en", "text": "engineering"}, {"lang": "id", "text": f"{issuer_s} di {area.lower()} sudah"}, {"lang": "en", "text": "deploy"}]
            + item_segs
            + [{"lang": "id", "text": "dengan"}, {"lang": "en", "text": "budget"}, {"lang": "id", "text": f"{amt1_s} sebelum"}, {"lang": "en", "text": "deadline"}, {"lang": "id", "text": f"{date_s} untuk transaksi"}]
            + ACRONYM_SEGMENTS["QRIS"]
        )
        entities = [amt1_w, "QRIS"]
    elif variant == 1:
        transcript = (
            f"Backend squad {issuer_w} lagi review {item_w} karena biaya cloud naik {pct_w} "
            f"menjadi {amt1_w} termasuk PPN."
        )
        segs = (
            [{"lang": "en", "text": "backend squad"}, {"lang": "id", "text": f"{issuer_s} lagi"}, {"lang": "en", "text": "review"}]
            + item_segs
            + [{"lang": "id", "text": "karena biaya"}, {"lang": "en", "text": "cloud"}, {"lang": "id", "text": f"naik {pct_s} menjadi {amt1_s} termasuk"}]
            + ACRONYM_SEGMENTS["PPN"]
        )
        entities = [pct_w, amt1_w, "PPN"]
    elif variant == 2:
        transcript = (
            f"Audit compliance OJK untuk {item_w} milik {issuer_w} "
            f"mencatat settlement BI-FAST senilai {amt1_w} dengan NPWP tervalidasi."
        )
        segs = (
            [{"lang": "id", "text": "audit"}, {"lang": "en", "text": "compliance"}, {"lang": "id", "text": "o je ka untuk"}]
            + item_segs
            + [{"lang": "id", "text": f"milik {issuer_s} mencatat"}, {"lang": "en", "text": "settlement"}]
            + ACRONYM_SEGMENTS["BI-FAST"]
            + [{"lang": "id", "text": f"senilai {amt1_s} dengan"}]
            + ACRONYM_SEGMENTS["NPWP"]
            + [{"lang": "id", "text": "tervalidasi"}]
        )
        entities = ["OJK", "BI-FAST", amt1_w, "NPWP"]
    elif variant == 3:
        transcript = (
            f"Sprint planning tim {area} di {issuer_w} menyetujui {item_w} "
            f"senilai {amt1_w} dan potongan PPh 21 {pct_w} pada {date_w}."
        )
        segs = (
            [{"lang": "en", "text": "sprint planning"}, {"lang": "id", "text": f"tim {area.lower()} di {issuer_s} menyetujui"}]
            + item_segs
            + [{"lang": "id", "text": f"senilai {amt1_s} dan potongan"}]
            + ACRONYM_SEGMENTS["PPh 21"]
            + [{"lang": "id", "text": f"{pct_s} pada {date_s}"}]
        )
        entities = [amt1_w, "PPh 21", pct_w]
    else:
        transcript = (
            f"Tim produk {issuer_w} melakukan rollback {item_w} di staging "
            f"agar transaksi QRIS UMKM senilai {amt1_w} tetap stabil."
        )
        segs = (
            [{"lang": "id", "text": f"tim produk {issuer_s} melakukan"}, {"lang": "en", "text": "rollback"}]
            + item_segs
            + [{"lang": "id", "text": "di"}, {"lang": "en", "text": "staging"}, {"lang": "id", "text": "agar transaksi"}]
            + ACRONYM_SEGMENTS["QRIS"]
            + ACRONYM_SEGMENTS["UMKM"]
            + [{"lang": "id", "text": f"senilai {amt1_s} tetap stabil"}]
        )
        entities = ["QRIS", "UMKM", amt1_w]

    return transcript, _merge_segments(segs), entities


def _build_telephony_umkm_sample(
    rng: random.Random,
    issuer_w: str,
    issuer_s: str,
    item_w: str,
    item_segs: list[dict[str, str]],
    district: str,
) -> tuple[str, list[dict[str, str]], list[str]]:
    amt1 = _pick_amount(rng, "telephony_umkm")
    amt1_w, amt1_s = format_idr(amt1)
    pct_w, pct_s = rng.choice(PERCENT_OPTIONS)
    date_w, date_s = rng.choice(DATES_POOL)
    variant = rng.randrange(5)

    if variant == 0:
        transcript = (
            f"Pesanan {item_w} dari {issuer_w} kawasan {district} "
            f"totalnya {amt1_w} sudah dibayar lewat QRIS ya."
        )
        segs = (
            [{"lang": "id", "text": "pesanan"}]
            + item_segs
            + [{"lang": "id", "text": f"dari {issuer_s} kawasan {district.lower()} totalnya {amt1_s} sudah dibayar lewat"}]
            + ACRONYM_SEGMENTS["QRIS"]
            + [{"lang": "id", "text": "ya"}]
        )
        entities = [amt1_w, "QRIS"]
    elif variant == 1:
        transcript = (
            f"Nota belanja {issuer_w} untuk {item_w} senilai {amt1_w} "
            f"dikenakan PPN {pct_w} dan dicatat untuk laporan UMKM."
        )
        segs = (
            [{"lang": "id", "text": f"nota belanja {issuer_s} untuk"}]
            + item_segs
            + [{"lang": "id", "text": f"senilai {amt1_s} dikenakan"}]
            + ACRONYM_SEGMENTS["PPN"]
            + [{"lang": "id", "text": f"{pct_s} dan dicatat untuk laporan"}]
            + ACRONYM_SEGMENTS["UMKM"]
        )
        entities = [amt1_w, "PPN", pct_w, "UMKM"]
    elif variant == 2:
        amt_ship = rng.randint(2, 12) * 5_000
        ship_w, ship_s = format_idr(amt_ship)
        transcript = (
            f"Halo {issuer_w}, tagihan {item_w} {amt1_w} ditambah ongkir {ship_w} "
            f"mohon transfer BI-FAST tanggal {date_w}."
        )
        segs = (
            [{"lang": "id", "text": f"halo {issuer_s}, tagihan"}]
            + item_segs
            + [{"lang": "id", "text": f"{amt1_s} ditambah ongkir {ship_s} mohon transfer"}]
            + ACRONYM_SEGMENTS["BI-FAST"]
            + [{"lang": "id", "text": f"tanggal {date_s}"}]
        )
        entities = [amt1_w, ship_w, "BI-FAST"]
    elif variant == 3:
        transcript = (
            f"Pemilik {issuer_w} di {district} melampirkan KTP dan NPWP "
            f"untuk pengajuan modal UMKM sebesar {amt1_w}."
        )
        segs = (
            [{"lang": "id", "text": f"pemilik {issuer_s} di {district.lower()} melampirkan"}]
            + ACRONYM_SEGMENTS["KTP"]
            + [{"lang": "id", "text": "dan"}]
            + ACRONYM_SEGMENTS["NPWP"]
            + [{"lang": "id", "text": "untuk pengajuan modal"}]
            + ACRONYM_SEGMENTS["UMKM"]
            + [{"lang": "id", "text": f"sebesar {amt1_s}"}]
        )
        entities = ["KTP", "NPWP", "UMKM", amt1_w]
    else:
        transcript = (
            f"Pembayaran {item_w} ke {issuer_w} sebesar {amt1_w} beserta SKRD daerah "
            f"dan iuran BPJS sudah diverifikasi lewat QRIS."
        )
        segs = (
            [{"lang": "id", "text": "pembayaran"}]
            + item_segs
            + [{"lang": "id", "text": f"ke {issuer_s} sebesar {amt1_s} beserta"}]
            + ACRONYM_SEGMENTS["SKRD"]
            + [{"lang": "id", "text": "daerah dan iuran"}]
            + ACRONYM_SEGMENTS["BPJS"]
            + [{"lang": "id", "text": "sudah diverifikasi lewat"}]
            + ACRONYM_SEGMENTS["QRIS"]
        )
        entities = [amt1_w, "SKRD", "BPJS", "QRIS"]

    return transcript, _merge_segments(segs), entities


def _acoustic_profile_for_sample(split: str, domain: str, rng: random.Random) -> str:
    if split == "test_clean_financial_gov":
        return "clean"
    if split == "test_codeswitch_jaksel_tech":
        return "room_ambient"
    if split == "test_noisy_telephony_umkm":
        return "telephony_noisy"
    # In train/validation, mix acoustic conditions while favoring domain-matching conditions
    roll = rng.random()
    if domain == "financial_gov":
        return "clean" if roll < 0.55 else ("room_ambient" if roll < 0.85 else "telephony_noisy")
    if domain == "codeswitch_jaksel_tech":
        return "room_ambient" if roll < 0.55 else ("clean" if roll < 0.80 else "telephony_noisy")
    return "telephony_noisy" if roll < 0.55 else ("room_ambient" if roll < 0.85 else "clean")


def generate_all_samples(base_seed: int = 20261209) -> dict[str, list[dict[str, Any]]]:
    """Generate all 1,810 clean-room paired items partitioned strictly disjointly."""
    rng = random.Random(base_seed)
    all_by_split: dict[str, list[dict[str, Any]]] = {}
    seen_transcripts: set[str] = set()

    split_short = {
        "train": "tr",
        "validation": "va",
        "test_clean_financial_gov": "tcfg",
        "test_codeswitch_jaksel_tech": "tcjt",
        "test_noisy_telephony_umkm": "tntu",
    }

    for split_name, domain_counts in SPLIT_SPEC.items():
        rows: list[dict[str, Any]] = []
        speaker_pool = SPEAKER_IDS_BY_SPLIT[split_name]
        cities = CITIES_BY_SPLIT[split_name]
        idx = 0

        for domain, count in domain_counts.items():
            issuers = ISSUERS_BY_SPLIT[split_name][domain]
            items = ITEMS_BY_SPLIT[split_name][domain]
            for local_i in range(count):
                for _attempt in range(32):
                    issuer_w, issuer_s = issuers[(local_i + _attempt) % len(issuers)]
                    item_w, item_segs = items[(local_i * 3 + _attempt + rng.randrange(len(items))) % len(items)]
                    city = rng.choice(cities)

                    if domain == "financial_gov":
                        transcript, segments, entities = _build_financial_gov_sample(
                            rng, issuer_w, issuer_s, item_w, item_segs, city
                        )
                    elif domain == "codeswitch_jaksel_tech":
                        transcript, segments, entities = _build_jaksel_tech_sample(
                            rng, issuer_w, issuer_s, item_w, item_segs, city
                        )
                    else:
                        transcript, segments, entities = _build_telephony_umkm_sample(
                            rng, issuer_w, issuer_s, item_w, item_segs, city
                        )

                    if transcript not in seen_transcripts:
                        seen_transcripts.add(transcript)
                        break
                else:
                    raise RuntimeError(f"Failed to generate unique transcript in {split_name}/{domain}")

                _validate_segments(segments)
                for ent in entities:
                    if ent not in transcript:
                        raise AssertionError(f"Target entity {ent!r} missing from transcript {transcript!r}")

                speaker_id = speaker_pool[(idx + rng.randrange(len(speaker_pool))) % len(speaker_pool)]
                acoustic_profile = _acoustic_profile_for_sample(split_name, domain, rng)
                sample_id = f"nv_{split_short[split_name]}_{idx:04d}"
                rows.append(
                    {
                        "id": sample_id,
                        "split": split_name,
                        "domain": domain,
                        "issuer": issuer_w,
                        "item": item_w,
                        "speaker_id": speaker_id,
                        "acoustic_profile": acoustic_profile,
                        "segments": segments,
                        "transcript": transcript,
                        "target_entities": entities,
                        "seed": base_seed + len(seen_transcripts),
                    }
                )
                idx += 1

        all_by_split[split_name] = rows

    verify_zero_leakage(all_by_split)
    return all_by_split


def verify_zero_leakage(all_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Assert strictly zero cross-split overlap for issuers, items, transcripts, and test speakers."""
    split_names = list(all_by_split.keys())
    issuers_map = {sp: {r["issuer"] for r in rows} for sp, rows in all_by_split.items()}
    items_map = {sp: {r["item"] for r in rows} for sp, rows in all_by_split.items()}
    tx_map = {sp: {r["transcript"] for r in rows} for sp, rows in all_by_split.items()}

    for i, sp_a in enumerate(split_names):
        for sp_b in split_names[i + 1 :]:
            if issuers_map[sp_a] & issuers_map[sp_b]:
                raise AssertionError(f"Issuer leakage between {sp_a} and {sp_b}: {issuers_map[sp_a] & issuers_map[sp_b]}")
            if items_map[sp_a] & items_map[sp_b]:
                raise AssertionError(f"Item leakage between {sp_a} and {sp_b}: {items_map[sp_a] & items_map[sp_b]}")
            if tx_map[sp_a] & tx_map[sp_b]:
                raise AssertionError(f"Transcript leakage between {sp_a} and {sp_b}")

    train_val_speakers = {r["speaker_id"] for sp in ("train", "validation") for r in all_by_split.get(sp, [])}
    test_speakers = {
        r["speaker_id"]
        for sp in ("test_clean_financial_gov", "test_codeswitch_jaksel_tech", "test_noisy_telephony_umkm")
        for r in all_by_split.get(sp, [])
    }
    if train_val_speakers & test_speakers:
        raise AssertionError(f"Speaker leakage between train/val and test: {train_val_speakers & test_speakers}")

    return {
        "total_samples": sum(len(rows) for rows in all_by_split.values()),
        "split_counts": {sp: len(rows) for sp, rows in all_by_split.items()},
        "unique_issuers_per_split": {sp: len(v) for sp, v in issuers_map.items()},
        "unique_items_per_split": {sp: len(v) for sp, v in items_map.items()},
        "cross_split_issuer_overlap_count": 0,
        "cross_split_item_overlap_count": 0,
        "cross_split_transcript_overlap_count": 0,
        "train_test_speaker_overlap_count": 0,
    }
