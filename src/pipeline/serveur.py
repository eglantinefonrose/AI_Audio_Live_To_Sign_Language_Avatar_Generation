"""Serveur local de l'extension de navigateur : prépare et sert la vidéo de l'avatar.

L'extension (dossier `extension/`) ne fait qu'afficher : la transcription, la traduction
et le rendu tournent ici, sur la machine, avec `video_glosses.py` puis `video_avatar.py`
(une préparation à la fois, les autres attendent leur tour).

    uv run python -m src.pipeline.serveur            # http://127.0.0.1:8765

API (JSON) :
    GET  /api/etat?url=<page vidéo>      {id, etat: absent|attente|en_cours|pret|erreur, etape, progression, duree}
    POST /api/preparer  {"url": …}       lance la préparation si besoin, renvoie l'état
    GET  /videos/<id>.avatar.mp4         vidéo de l'avatar (requêtes Range : saut dans la vidéo)

Seules les vidéos arte.tv sont reconnues pour l'instant.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from src.pipeline.video_glosses import ROOT, VIDEOS_DIR

HOST, PORT = "127.0.0.1", 8765
ARTE_RE = re.compile(r"arte\.tv/\w+/videos/(\d{6}-\d{3}-[A-Z])")

_lock = threading.Lock()
_jobs: dict[str, dict] = {}            # id -> {etat, etape, progression, message}
_queue: list[tuple[str, str]] = []     # (id, url) en attente
_worker: threading.Thread | None = None


def video_id(url: str) -> str | None:
    m = ARTE_RE.search(url)
    return f"ArteTV-{m.group(1)}" if m else None


def _files(vid: str) -> dict[str, Path]:
    return {k: VIDEOS_DIR / f"{vid}.{k}" for k in ("gloses.json", "avatar.mp4", "avatar.json")}


def state(vid: str) -> dict:
    with _lock:
        if vid in _jobs and _jobs[vid]["etat"] != "pret":
            return {"id": vid, **_jobs[vid]}
    f = _files(vid)
    if f["avatar.mp4"].exists() and f["avatar.json"].exists():
        duree = json.loads(f["avatar.json"].read_text(encoding="utf-8")).get("duree")
        return {"id": vid, "etat": "pret", "duree": duree, "video": f"/videos/{vid}.avatar.mp4"}
    return {"id": vid, "etat": "absent"}


def _run(vid: str, url: str) -> None:
    """Les deux étapes, en suivant leur sortie pour donner l'avancement."""
    job = _jobs[vid]
    steps = [
        ("Transcription et traduction", [sys.executable, "-m", "src.pipeline.video_glosses", url]),
        ("Rendu de l'avatar", [sys.executable, "-m", "src.pipeline.video_avatar",
                               str(_files(vid)["gloses.json"])]),
    ]
    if _files(vid)["gloses.json"].exists():
        doc = json.loads(_files(vid)["gloses.json"].read_text(encoding="utf-8"))
        if all(p.get("gloses") is not None for p in doc["phrases"]):
            steps = steps[1:]                          # gloses déjà faites
    duration = None
    for title, cmd in steps:
        with _lock:
            job.update(etat="en_cours", etape=title, progression=0.0)
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        tail: list[str] = []
        for line in proc.stdout:
            tail = (tail + [line.rstrip()])[-20:]
            if m := re.match(r"\s+\[(\d+):(\d+\.\d+) → (\d+):(\d+\.\d+)\]", line):
                end = int(m[3]) * 60 + float(m[4])
                if duration is None:
                    duration = _duration(url)
                prog = 0.6 * min(1.0, end / duration) if duration else 0.0
                with _lock:
                    job.update(etape="Transcription", progression=round(prog, 3))
            elif m := re.match(r"\s+(\d+)/(\d+) \[", line):
                with _lock:
                    job.update(etape="Traduction", progression=round(0.6 + 0.35 * int(m[1]) / int(m[2]), 3))
            elif line.startswith("Rendu de l'avatar"):
                with _lock:
                    job.update(etape="Rendu de l'avatar", progression=0.95)
        if proc.wait():
            with _lock:
                job.update(etat="erreur", message="\n".join(tail))
            return
    with _lock:
        job.update(etat="pret", progression=1.0)


def _duration(url: str) -> float | None:
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings",
                          "--print", "duration", url], capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return None


def _work() -> None:
    while True:
        with _lock:
            if not _queue:
                return
            vid, url = _queue.pop(0)
        try:
            _run(vid, url)
        except Exception as exc:  # le serveur continue avec la vidéo suivante
            with _lock:
                _jobs[vid].update(etat="erreur", message=str(exc))


def prepare(url: str) -> dict:
    global _worker
    vid = video_id(url)
    if vid is None:
        return {"etat": "erreur", "message": "Seules les vidéos arte.tv sont prises en charge."}
    current = state(vid)
    if current["etat"] in ("pret", "attente", "en_cours"):
        return current
    with _lock:
        _jobs[vid] = {"etat": "attente", "etape": "En attente", "progression": 0.0}
        _queue.append((vid, url))
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, daemon=True)
            _worker.start()
    return state(vid)


class Handler(BaseHTTPRequestHandler):
    def _headers(self, code: int, ctype: str, length: int, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _json(self, obj: dict, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._headers(code, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._headers(204, "text/plain", 0, {"Access-Control-Allow-Methods": "GET, POST",
                                             "Access-Control-Allow-Headers": "Content-Type"})

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path == "/api/etat":
            url = parse_qs(u.query).get("url", [""])[0]
            vid = video_id(url)
            return self._json(state(vid) if vid else {"etat": "erreur",
                                                      "message": "Vidéo non reconnue."})
        if m := re.fullmatch(r"/videos/([\w-]+\.avatar\.mp4)", unquote(u.path)):
            return self._video(VIDEOS_DIR / m[1])
        self._json({"erreur": "introuvable"}, 404)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/preparer":
            return self._json({"erreur": "introuvable"}, 404)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            url = json.loads(body or b"{}").get("url", "")
        except json.JSONDecodeError:
            return self._json({"erreur": "JSON invalide"}, 400)
        self._json(prepare(url))

    def _video(self, path: Path) -> None:
        """Fichier vidéo, avec les requêtes Range qu'il faut pour sauter dans la vidéo."""
        if not path.exists():
            return self._json({"erreur": "introuvable"}, 404)
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if rng and (rng[1] or rng[2]):
            if rng[1]:
                start, end = int(rng[1]), int(rng[2]) if rng[2] else size - 1
            else:                                      # suffixe : les N derniers octets
                start = max(0, size - int(rng[2]))
            end = min(end, size - 1)
            self._headers(206, "video/mp4", end - start + 1,
                          {"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})
        else:
            self._headers(200, "video/mp4", size, {"Accept-Ranges": "bytes"})
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass                                   # le lecteur a sauté ailleurs

    def log_message(self, fmt: str, *args) -> None:
        if not self.path.startswith("/videos/"):       # pas une ligne par morceau de vidéo
            sys.stderr.write(f"  {self.command} {self.path[:100]} {args[1] if len(args) > 1 else ''}\n")


def main() -> int:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Serveur de l'avatar LSFB : http://{HOST}:{PORT} (Ctrl+C pour arrêter)", flush=True)
    try:
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
