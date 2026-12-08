"""Modul utilitas pemuatan artefak & ringkasan klaster untuk dashboard Streamlit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from safetensors.numpy import load_file
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS

from src.config import (
    BERTOPIC_INITIAL_MODEL_DIR,
    BERTOPIC_MODEL_DIR,
    BERTOPIC_RESULT_PATH,
    HIERARCHICAL_TOPICS_PATH,
    MODEL_COMPARISON_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REDUCTION_EVAL_PATH,
    TOPICS_OVER_TIME_PATH,
    UMAP_EMBEDDINGS_PATH,
)

UMAP_2D_PATH = MODELS_DIR / "umap_2d.npy"

TOPIC_META: dict[int, dict[str, Any]] = {
    -1: {
        "short": "Outlier (-1)",
        "title": "Outlier / Noise",
        "category": "Outlier",
        "severity": "Netral",
        "color": "#64748B",
        "icon": "◎",
        "implication": "Tweet heterogen atau di luar 12 klaster tema utama yang dipisahkan HDBSCAN agar klaster inti tetap bersih.",
    },
    0: {
        "short": "T0: Keracunan & Sekolah",
        "title": "Kasus Keracunan & Sekolah",
        "category": "Krisis",
        "severity": "Tinggi",
        "color": "#F87171",
        "icon": "⚠",
        "implication": "Prioritas utama mitigasi keamanan pangan (food safety), inspeksi bahan baku, dan SOP distribusi makanan ke sekolah.",
    },
    1: {
        "short": "T1: Korupsi & Kejagung",
        "title": "Dugaan Korupsi & Kejaksaan Agung",
        "category": "Tata Kelola",
        "severity": "Tinggi",
        "color": "#FB923C",
        "icon": "⚖",
        "implication": "Membutuhkan transparansi pengadaan, audit independen, dan mekanisme pelaporan publik agar akuntabilitas terjaga.",
    },
    2: {
        "short": "T2: Gizi, Manfaat & Pembenahan",
        "title": "Gizi, Penerima Manfaat & Pembenahan",
        "category": "Program",
        "severity": "Stabil",
        "color": "#34D399",
        "icon": "✦",
        "implication": "Narasi positif & pembenahan perlu disertai bukti perbaikan nyata di lapangan karena engagement-nya jauh lebih rendah dibanding isu krisis.",
    },
    3: {
        "short": "T3: Kritik Informal Warga",
        "title": "Kritik & Opini Informal Warga",
        "category": "Opini Warga",
        "severity": "Tinggi",
        "color": "#A78BFA",
        "icon": "💬",
        "implication": "97,1% berasal dari akun non-media dengan engagement sangat tinggi; pembuat kebijakan wajib melakukan social listening organik.",
    },
    4: {
        "short": "T4: Prabowo & BGN",
        "title": "Pernyataan Presiden Prabowo & BGN",
        "category": "Kebijakan",
        "severity": "Sedang",
        "color": "#818CF8",
        "icon": "🏛",
        "implication": "Dominasi pemberitaan media (45,2%); pernyataan resmi pejabat perlu sinkron dengan fakta evaluasi operasional di lapangan.",
    },
    5: {
        "short": "T5: APBN & Gugatan MK",
        "title": "Anggaran APBN & Gugatan MK",
        "category": "Tata Kelola",
        "severity": "Sedang",
        "color": "#60A5FA",
        "icon": "📊",
        "implication": "Sorotan fiskal dan uji materi konstitusi menuntut komunikasi transparan terkait alokasi anggaran pendidikan vs MBG.",
    },
    6: {
        "short": "T6: Aksi Mahasiswa & Massa",
        "title": "Aksi Demonstrasi Mahasiswa & Massa",
        "category": "Opini Warga",
        "severity": "Sedang",
        "color": "#F472B6",
        "icon": "📣",
        "implication": "Lonjakan aksi mahasiswa pada Juni 2026 menjadi indikator eskalasi ketidakpuasan publik yang perlu direspons melalui dialog terbuka.",
    },
    7: {
        "short": "T7: Penutupan Dapur SPPG",
        "title": "Evaluasi & Penutupan Dapur SPPG",
        "category": "Krisis",
        "severity": "Tinggi",
        "color": "#FB7185",
        "icon": "🔥",
        "implication": "Mencatat rata-rata likes tertinggi (360,9); audit ketat, sertifikasi higienitas, dan sanksi tegas bagi dapur SPPG bermasalah sangat diapresiasi publik.",
    },
    8: {
        "short": "T8: Polri & Pengawasan SPPG",
        "title": "Pengawalan Polri/Polres & SPPG",
        "category": "Program",
        "severity": "Stabil",
        "color": "#2DD4BF",
        "icon": "🛡",
        "implication": "Pengawalan aparat dalam operasional SPPG relatif minim interaksi organik, lebih bersifat publikasi institusional.",
    },
    9: {
        "short": "T9: Ekonomi Makro & Rupiah",
        "title": "Pertumbuhan Ekonomi Makro & Rupiah",
        "category": "Ekonomi",
        "severity": "Stabil",
        "color": "#38BDF8",
        "icon": "📈",
        "implication": "Diskursus dampak fiskal MBG terhadap stabilitas makroekonomi dan nilai tukar rupiah perlu dijawab dengan data dampak ekonomi terukur.",
    },
    10: {
        "short": "T10: Harga Telur & Ayam",
        "title": "Pasokan & Harga Telur/Ayam Peternak",
        "category": "Ekonomi",
        "severity": "Stabil",
        "color": "#FBBF24",
        "icon": "🥚",
        "implication": "Penyerapan komoditas peternak lokal berpotensi menggerakkan ekonomi daerah namun memerlukan stabilisasi pasokan dan harga pasar.",
    },
    11: {
        "short": "T11: Pemberitaan Gibran",
        "title": "Pemberitaan Wapres Gibran",
        "category": "Kebijakan",
        "severity": "Stabil",
        "color": "#C084FC",
        "icon": "📰",
        "implication": "Topik paling didominasi media (61,8% akun media) terkait liputan kunjungan dan respons pimpinan terhadap pelaksanaan MBG.",
    },
}


@dataclass
class DashboardBundle:
    df: pd.DataFrame
    df_tot: pd.DataFrame
    df_comp: pd.DataFrame
    df_red_eval: pd.DataFrame
    df_hier: pd.DataFrame
    topic_reps: dict[int, list[tuple[str, float]]]
    topic_embs: np.ndarray
    topic_keys_all: list[int]
    reduced_ids: list[int]
    umap_2d: np.ndarray
    initial_reps: dict[int, list[tuple[str, float]]] | None
    initial_embs: np.ndarray | None
    initial_keys_all: list[int] | None


def get_topic_info_meta(tid: int, topic_reps: dict[int, list[tuple[str, float]]] | None = None) -> dict[str, Any]:
    if tid in TOPIC_META:
        return TOPIC_META[tid]
    kws = [w for w, _ in (topic_reps or {}).get(tid, [])[:2]]
    label = f"T{tid}: {', '.join(kws)}" if kws else f"Topik {tid}"
    return {
        "short": label,
        "title": label,
        "category": "Lainnya",
        "severity": "Stabil",
        "color": "#A78BFA",
        "icon": "◆",
        "implication": "Topik percakapan publik terkait Program MBG.",
    }


def _load_model_json_and_embs(model_dir: Path) -> tuple[dict[int, list[tuple[str, float]]], np.ndarray, list[int]]:
    topics_json = json.loads((model_dir / "topics.json").read_text(encoding="utf-8"))
    raw_reps = topics_json["topic_representations"]
    reps = {int(k): [(str(w), float(s)) for w, s in v] for k, v in raw_reps.items()}
    embs = load_file(str(model_dir / "topic_embeddings.safetensors"))["topic_embeddings"]
    keys_all = sorted(reps.keys())
    return reps, np.asarray(embs), keys_all


def load_dashboard_bundle() -> DashboardBundle:
    """Muat seluruh artefak CSV, safetensors, dan proyeksi 2D secara ringan tanpa PyTorch."""
    df = pd.read_csv(BERTOPIC_RESULT_PATH, parse_dates=["created_at_dt"])
    df["topic"] = df["topic"].astype(int)
    if "topic_awal" in df.columns:
        df["topic_awal"] = df["topic_awal"].astype(int)

    df_tot = pd.read_csv(TOPICS_OVER_TIME_PATH)
    df_comp = pd.read_csv(MODEL_COMPARISON_PATH)
    df_red_eval = pd.read_csv(REDUCTION_EVAL_PATH) if REDUCTION_EVAL_PATH.exists() else pd.DataFrame()
    df_hier = pd.read_csv(HIERARCHICAL_TOPICS_PATH) if HIERARCHICAL_TOPICS_PATH.exists() else pd.DataFrame()

    topic_reps, topic_embs, topic_keys_all = _load_model_json_and_embs(BERTOPIC_MODEL_DIR)
    reduced_ids = sorted(int(t) for t in df["topic"].unique() if int(t) != -1)

    if UMAP_2D_PATH.exists():
        umap_2d = np.load(UMAP_2D_PATH)
    elif UMAP_EMBEDDINGS_PATH.exists():
        umap_2d = np.load(UMAP_EMBEDDINGS_PATH)[:, :2]
    else:
        umap_2d = np.zeros((len(df), 2), dtype=np.float32)

    initial_reps = None
    initial_embs = None
    initial_keys_all = None
    if (BERTOPIC_INITIAL_MODEL_DIR / "topics.json").exists() and (
        BERTOPIC_INITIAL_MODEL_DIR / "topic_embeddings.safetensors"
    ).exists():
        initial_reps, initial_embs, initial_keys_all = _load_model_json_and_embs(BERTOPIC_INITIAL_MODEL_DIR)

    return DashboardBundle(
        df=df,
        df_tot=df_tot,
        df_comp=df_comp,
        df_red_eval=df_red_eval,
        df_hier=df_hier,
        topic_reps=topic_reps,
        topic_embs=topic_embs,
        topic_keys_all=topic_keys_all,
        reduced_ids=reduced_ids,
        umap_2d=umap_2d,
        initial_reps=initial_reps,
        initial_embs=initial_embs,
        initial_keys_all=initial_keys_all,
    )


def compute_mds_coords(topic_embs: np.ndarray, topic_keys_all: list[int], reduced_ids: list[int]) -> np.ndarray:
    """Hitung proyeksi MDS 2D dari matriks jarak kosinus embedding topik."""
    offset = 1 if -1 in topic_keys_all else 0
    emb_red = np.asarray(topic_embs)[offset : offset + len(reduced_ids)]
    dist_mat = squareform(pdist(emb_red, metric="cosine"))
    mds = MDS(
        n_components=2,
        metric="precomputed",
        init="classical_mds",
        random_state=RANDOM_STATE,
    )
    return mds.fit_transform(dist_mat)


def compute_cosine_similarity_matrix(
    embs: np.ndarray,
    keys_all: list[int],
    non_outlier_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan (sim_matrix, linkage_Z) untuk topik non-outlier."""
    offset = 1 if -1 in keys_all else 0
    emb_sub = np.asarray(embs)[offset : offset + len(non_outlier_ids)]
    dist_vec = pdist(emb_sub, metric="cosine")
    Z = linkage(dist_vec, method="average")
    sim_mat = 1.0 - squareform(dist_vec)
    np.fill_diagonal(sim_mat, 1.0)
    return sim_mat, Z


def build_topic_summary_table(bundle: DashboardBundle) -> pd.DataFrame:
    """Susun tabel ringkasan lengkap 12 topik untuk tampilan dashboard & tabel klaster."""
    df = bundle.df
    total = len(df)
    rows = []
    for tid in bundle.reduced_ids:
        sub = df[df["topic"] == tid]
        meta = get_topic_info_meta(tid, bundle.topic_reps)
        kws = [w for w, _ in bundle.topic_reps.get(tid, [])[:8]]
        media_pct = float(sub["is_media"].mean() * 100) if "is_media" in sub.columns else 0.0
        rows.append(
            {
                "topic": tid,
                "short": meta["short"],
                "title": meta["title"],
                "category": meta["category"],
                "severity": meta["severity"],
                "color": meta["color"],
                "icon": meta["icon"],
                "count": int(len(sub)),
                "share_pct": round(len(sub) / total * 100, 2),
                "media_pct": round(media_pct, 1),
                "warga_pct": round(100.0 - media_pct, 1),
                "avg_likes": round(float(sub["favorite_count"].mean()), 1) if "favorite_count" in sub.columns else 0.0,
                "avg_rt": round(float(sub["retweet_count"].mean()), 1) if "retweet_count" in sub.columns else 0.0,
                "avg_reply": round(float(sub["reply_count"].mean()), 1) if "reply_count" in sub.columns else 0.0,
                "keywords": ", ".join(kws[:6]),
                "keywords_full": ", ".join(kws),
                "implication": meta["implication"],
            }
        )
    return pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)
