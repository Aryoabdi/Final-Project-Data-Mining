"""Utilitas pembersihan teks dan pengelolaan stopword Bahasa Indonesia."""

import html
import re
import unicodedata

try:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    HAS_SASTRAWI = True
except ImportError:
    HAS_SASTRAWI = False

# Fallback stopword Bahasa Indonesia jika Sastrawi belum terpasang
FALLBACK_STOPWORDS = {
    "ada", "adalah", "adanya", "adapun", "agak", "agaknya", "agar", "akan",
    "akankah", "akhir", "akhiri", "akhirnya", "aku", "akulah", "amat", "anda",
    "antar", "antara", "antaranya", "apa", "apaan", "apabila", "apakah",
    "apalagi", "atas", "atau", "ataukah", "ataupun", "awal", "awalnya",
    "bagai", "bagaikan", "bagaimana", "bagi", "bagian", "bahkan", "bahwa",
    "baik", "bakal", "balik", "banyak", "bapak", "baru", "bawah", "beberapa",
    "begini", "begitu", "bekerja", "belakang", "belakangan", "belum", "benar",
    "berada", "berakhir", "berapa", "berarti", "berawal", "berbagai", "beri",
    "berikan", "berikut", "berikutnya", "berjumlah", "berkata", "berlalu",
    "berlangsung", "bermaksud", "bermula", "bersama", "bertanya", "besar",
    "betul", "biasa", "biasanya", "bila", "bisa", "boleh", "buat", "bukan",
    "bulan", "cara", "cukup", "cuma", "dahulu", "dalam", "dan", "dapat",
    "dari", "daripada", "datang", "dekat", "demi", "demikian", "dengan",
    "depan", "di", "dia", "diantara", "diberi", "diberikan", "dibuat",
    "didapat", "digunakan", "dikatakan", "diketahui", "dilakukan", "dilihat",
    "dimaksud", "diminta", "dimulai", "dini", "dipastikan", "diperlukan",
    "diri", "dirinya", "disampaikan", "disebut", "disebutkan", "disini",
    "ditambahkan", "ditanya", "ditujukan", "ditunjukkan", "diungkapkan",
    "dong", "dua", "dulu", "empat", "enggak", "entah", "guna", "gunakan",
    "hal", "hampir", "hanya", "hari", "harus", "hendak", "hingga", "ia",
    "ialah", "ibu", "ikut", "ingat", "ingin", "ini", "inilah", "itu", "itulah",
    "jadi", "jangan", "jauh", "jawab", "jelas", "jika", "jikalau", "juga",
    "jumlah", "justru", "kala", "kalau", "kalian", "kami", "kamu", "kan",
    "kapan", "karena", "kasus", "kata", "katanya", "ke", "keadaan", "kecil",
    "kedua", "keduanya", "kelihatan", "keluar", "kembali", "kemudian",
    "kenapa", "kepada", "ketika", "kini", "kira", "kita", "kok", "kurang",
    "lagi", "lah", "lain", "lainnya", "lalu", "lama", "lanjut", "lebih",
    "lewat", "lima", "luar", "macam", "maka", "makin", "malah", "mampu",
    "mana", "masa", "masalah", "masih", "masing", "mau", "maupun",
    "melainkan", "melakukan", "melalui", "melihat", "memang", "memastikan",
    "memberi", "memberikan", "membuat", "memerlukan", "meminta", "mempunyai",
    "memulai", "mendapat", "mendapatkan", "mengapa", "mengatakan",
    "mengenai", "mengetahui", "menggunakan", "mengingat", "mengungkapkan",
    "menjadi", "menjawab", "menjelaskan", "menuju", "menunjukkan", "menurut",
    "menyampaikan", "menyatakan", "menyebutkan", "merasa", "mereka",
    "merupakan", "meski", "meskipun", "minta", "mirip", "misal", "misalnya",
    "mulai", "mungkin", "nah", "naik", "namun", "nanti", "nya", "oleh",
    "pada", "padahal", "pak", "paling", "panjang", "pantas", "para", "pasti",
    "penting", "per", "perlu", "pernah", "pertama", "pihak", "pula", "pun",
    "punya", "rasa", "rasanya", "saat", "saatnya", "saja", "saling", "sama",
    "sambil", "sampai", "sana", "sangat", "satu", "saya", "sebab", "sebagai",
    "sebagaimana", "sebagian", "sebaiknya", "sebaliknya", "sebanyak",
    "sebelum", "sebelumnya", "sebenarnya", "sebuah", "sebut", "secara",
    "sedang", "sedangkan", "sedikit", "segala", "segera", "seharusnya",
    "sehingga", "sejak", "sejumlah", "sekadar", "sekali", "sekaligus",
    "sekarang", "sekitar", "selain", "selalu", "selama", "selanjutnya",
    "seluruh", "semakin", "sementara", "sempat", "semua", "semuanya",
    "sendiri", "seolah", "seorang", "sepanjang", "seperti", "sering",
    "serta", "seseorang", "sesuatu", "sesudah", "setelah", "setiap", "siap",
    "siapa", "sih", "sini", "soal", "soalnya", "suatu", "sudah", "supaya",
    "tadi", "tahu", "tahun", "tak", "tambah", "tampak", "tanpa", "tanya",
    "tapi", "telah", "tempat", "tengah", "tentang", "tentu", "tentunya",
    "tepat", "terakhir", "terdapat", "terdiri", "terhadap", "terjadi",
    "terlalu", "terlihat", "termasuk", "ternyata", "tersebut", "tertentu",
    "terus", "terutama", "tetap", "tetapi", "tiap", "tiba", "tidak", "tiga",
    "tinggi", "toh", "turut", "ujar", "ujarnya", "umum", "ungkap", "untuk",
    "usai", "waktu", "walau", "walaupun", "yaitu", "yakin", "yakni", "yang",
    "nih", "deh", "ya", "yuk",
}


def get_stopwords() -> tuple[set[str], str]:
    """Ambil daftar stopword umum Bahasa Indonesia (utamakan Sastrawi)."""
    if HAS_SASTRAWI:
        return set(StopWordRemoverFactory().get_stop_words()), "Sastrawi"
    return FALLBACK_STOPWORDS, "fallback bawaan"


def clean_text(text: str) -> str:
    """Membersihkan teks tweet sambil menjaga struktur kalimat untuk embedding."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URL
    text = re.sub(r"@\w+", " ", text)                    # mention
    text = text.replace("#", " ")                        # hashtag: hapus '#' saja
    text = re.sub(r"\bRT\b", " ", text)                  # prefix RT jika ada
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)             # tanda baca, emoji, simbol
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str, stopwords: set[str]) -> str:
    """Menghapus stopword umum dari teks yang sudah dibersihkan untuk c-TF-IDF."""
    return " ".join(word for word in text.split() if word not in stopwords)
