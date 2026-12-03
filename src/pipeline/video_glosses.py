"""Vidéo (page Arte, autre site ou fichier) -> phrases horodatées -> gloses LSFB, en JSON.

Première étape de l'avatar qui signe une vidéo : tout est fait AVANT la lecture,
pas en direct. Les deux modèles tournent l'un après l'autre (16 Go de mémoire) :

1. téléchargement de l'audio (yt-dlp), gardé en cache dans `data/videos/` ;
2. transcription (Kyutai STT) : chaque phrase reçoit son début et sa fin dans la
   vidéo, d'après le rythme du modèle (une étape = 80 ms d'audio) ;
3. traduction en gloses avec la config de prod (`OllamaConfig`).

    uv run python -m src.pipeline.video_glosses "https://www.arte.tv/fr/videos/…"
    uv run python -m src.pipeline.video_glosses ma_video.mp4 --sortie gloses.json

Sortie : `data/videos/<id>.gloses.json` par défaut ; `--transcription-seule` s'arrête
après l'étape 2 (sans Ollama) ; `--retraduire` reprend la transcription de ce fichier et
ne refait que l'étape 3.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from src.config import CONFIG
from src.contracts import TranscriptEvent

ROOT = Path(__file__).resolve().parents[2]
VIDEOS_DIR = ROOT / "data" / "videos"
# Silence ajouté après l'audio : le texte sort ~0,5 s après la parole et la phrase
# n'est validée qu'après `vad_pause_seconds` de silence. Sans lui, la fin est perdue.
TRAILING_SILENCE_SECONDS = 3.0
# Recollage des phrases coupées par une pause (« Il a » / « 1282 pages… ») : un
# morceau sans ponctuation finale est joint au suivant s'il commence dans ce délai,
# tant que l'ensemble reste sous MAX_MERGED_WORDS mots (au-delà, le LLM décroche).
MERGE_GAP_SECONDS = 1.5
MAX_MERGED_WORDS = 40
_SENTENCE_END = re.compile(r"[.!?…»\"]$")

log = logging.getLogger(__name__)


def _fmt(t: float | None) -> str:
    if t is None:
        return "  ?  "
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


# ------------------------------------------------------------------ 1. audio
def download_audio(url: str) -> tuple[Path, dict]:
    """Audio de la page `url` (piste française si le site en propose plusieurs).

    yt-dlp tourne dans un processus à part : importé ici, ses modules paresseux
    font échouer torch.compile du modèle STT (« No module named no_Cryptodome »)."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    ytdlp = [sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings",
             # Piste audio seule si le site la sépare (Arte : française, hors « confort
             # audio » aux dialogues rehaussés), sinon la plus petite vidéo.
             "-f", "bestaudio[language^=fr][format_id!*=confort]/bestaudio[language^=fr]"
                   "/bestaudio/worst[language^=fr]/worst",
             "-o", str(VIDEOS_DIR / "%(extractor)s-%(id)s.%(ext)s")]
    res = subprocess.run(ytdlp + ["-J", url], capture_output=True, text=True)
    if res.returncode:
        sys.exit(f"yt-dlp : {res.stderr.strip()}")
    info = json.loads(res.stdout)
    path = VIDEOS_DIR / f"{info['extractor']}-{info['id']}.{info['ext']}"   # cf. -o
    if path.exists():
        print(f"  audio déjà téléchargé : {path.relative_to(ROOT)}", flush=True)
    else:
        print(f"  téléchargement de « {info.get('title')} »…", flush=True)
        subprocess.run(ytdlp + [url], check=True)
    meta = {"source": url, "titre": info.get("title"), "duree": info.get("duration"),
            "id": f"{info.get('extractor')}-{info.get('id')}"}
    return path, meta


def media_duration(path: Path) -> float | None:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return None


class _TrailingSilence:
    """Source audio suivie de quelques secondes de silence (même interface)."""

    def __init__(self, source, seconds: float) -> None:
        self._source = source
        cfg = source.config
        self._frames = int(seconds * cfg.sample_rate / cfg.block_size)
        self._block = cfg.block_size

    def start(self) -> None:
        self._source.start()

    def stop(self) -> None:
        self._source.stop()

    def frames(self) -> Iterator[np.ndarray]:
        yield from self._source.frames()
        for _ in range(self._frames):
            yield np.zeros(self._block, dtype=np.float32)


# ------------------------------------------------------------ 2. transcription
def merge_fragments(events: list[TranscriptEvent]) -> list[TranscriptEvent]:
    """Joint chaque morceau de phrase inachevé au morceau qui le suit de près."""
    out: list[TranscriptEvent] = []
    for ev in events:
        prev = out[-1] if out else None
        if (prev and not _SENTENCE_END.search(prev.text)
                and prev.end is not None and ev.start is not None
                and ev.start - prev.end <= MERGE_GAP_SECONDS
                and len(prev.text.split()) + len(ev.text.split()) <= MAX_MERGED_WORDS):
            out[-1] = TranscriptEvent(text=f"{prev.text} {ev.text}", language=prev.language,
                                      start=prev.start, end=ev.end)
        else:
            out.append(ev)
    return out


def transcribe(path: Path) -> list[TranscriptEvent]:
    from src.stt_engine.file_source import FileAudioSource
    from src.stt_engine.transcriber import Transcriber
    tr = Transcriber(CONFIG.stt, CONFIG.audio)
    source = _TrailingSilence(FileAudioSource(path, CONFIG.audio), TRAILING_SILENCE_SECONDS)
    events = []
    t0 = time.time()
    for ev in tr.transcribe(source, language="fr"):
        events.append(ev)
        print(f"  [{_fmt(ev.start)} → {_fmt(ev.end)}] {ev.text}", flush=True)
    print(f"  {len(events)} phrases en {time.time() - t0:.0f} s", flush=True)
    events = merge_fragments(events)
    print(f"  {len(events)} phrases après recollage des morceaux", flush=True)
    # Libère le modèle STT avant de charger le traducteur (mémoire partagée).
    del tr
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
    return events


# --------------------------------------------------------------- 3. traduction
async def translate(events: list[TranscriptEvent]) -> list[dict]:
    from src.lsf_translator.translator import LSFTranslator
    tr = LSFTranslator(CONFIG.ollama)
    await tr.connect()
    out = []
    t0 = time.time()
    for i, ev in enumerate(events, 1):
        g = await tr.translate_event(ev)
        out.append({"debut": ev.start, "fin": ev.end, "texte": ev.text, "gloses": g.glosses})
        print(f"  {i}/{len(events)} [{_fmt(ev.start)}] {' '.join(g.glosses)}", flush=True)
    print(f"  traduit en {time.time() - t0:.0f} s", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="URL d'une page vidéo (arte.tv…) ou fichier audio/vidéo")
    ap.add_argument("--sortie", type=Path, help="fichier JSON (défaut : data/videos/<id>.gloses.json)")
    ap.add_argument("--transcription-seule", action="store_true",
                    help="s'arrête après la transcription (sans Ollama)")
    ap.add_argument("--retraduire", action="store_true",
                    help="reprend la transcription du JSON de sortie existant (étape 3 seule)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    print("1. Audio", flush=True)
    if re.match(r"https?://", args.source):
        path, meta = download_audio(args.source)
    else:
        path = Path(args.source).expanduser().resolve()
        meta = {"source": str(path), "titre": path.stem, "duree": None, "id": path.stem}
    meta["duree"] = meta["duree"] or media_duration(path)
    out = args.sortie or VIDEOS_DIR / f"{meta['id']}.gloses.json"

    print("2. Transcription", flush=True)
    if args.retraduire:
        old = json.loads(out.read_text(encoding="utf-8"))["phrases"]
        events = merge_fragments([TranscriptEvent(text=p["texte"], language="fr", start=p["debut"],
                                                  end=p["fin"]) for p in old])
        print(f"  reprise de {out.name} : {len(events)} phrases", flush=True)
    else:
        events = transcribe(path)
    if args.transcription_seule:
        phrases = [{"debut": e.start, "fin": e.end, "texte": e.text, "gloses": None} for e in events]
    else:
        print(f"3. Traduction ({CONFIG.ollama.model})", flush=True)
        phrases = asyncio.run(translate(events))

    out.parent.mkdir(parents=True, exist_ok=True)
    doc = meta | {"modele": None if args.transcription_seule else CONFIG.ollama.model,
                  "genere_le": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "phrases": phrases}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
