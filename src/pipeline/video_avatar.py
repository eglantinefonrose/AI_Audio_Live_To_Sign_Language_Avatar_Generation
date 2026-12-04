"""Gloses horodatées d'une vidéo -> vidéo de l'avatar qui signe, de même durée (Blender).

Deuxième étape après `video_glosses.py` : la vidéo de l'avatar se lit en même temps que
la vidéo source (même chronologie). `--apercu` incruste l'avatar en bas à droite de la
vidéo source, pour juger du calage sans l'extension de navigateur.

    uv run python -m src.pipeline.video_avatar data/videos/ArteTV-133252-010-A.gloses.json
    uv run python -m src.pipeline.video_avatar data/videos/<id>.gloses.json --apercu --duree-max 120

Sorties : `<id>.avatar.mp4`, son bilan `<id>.avatar.json` (retard et accélération par
phrase) et, avec `--apercu`, `<id>.apercu.mp4`. Blender : /Applications/Blender.app par
défaut, sinon --blender ou la variable BLENDER.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "src" / "sign_language_3d_avatar" / "avatar_animation" / "video_avatar_blender.py"
DEFAULT_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
# Avatar incrusté : 40 % de la hauteur de la vidéo, à 2 % du bord.
OVERLAY_HEIGHT, OVERLAY_MARGIN = 0.40, 0.02


def render(gloses: Path, out: Path, args) -> None:
    cmd = [args.blender, "-b", "--factory-startup", "--python", str(SCRIPT), "--",
           "--gloses-json", str(gloses), "--sortie", str(out),
           "--resolution", str(args.resolution)]
    for flag, value in (("--avatar", args.avatar), ("--duree-max", args.duree_max),
                        ("--acceleration-max", args.acceleration_max)):
        if value:
            cmd += [flag, str(value)]
    if args.sans_sous_titres:
        cmd.append("--sans-sous-titres")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("[vidéo]"):
            print(" ", line, flush=True)
    if proc.returncode or not out.exists():
        sys.exit(f"Échec du rendu Blender :\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")


def source_video(doc: dict, gloses: Path) -> Path:
    """Vidéo source en basse définition (pour l'aperçu), téléchargée une fois."""
    out = gloses.parent / f"{doc['id']}.video.mp4"
    if not out.exists():
        print("  téléchargement de la vidéo source (basse définition)…", flush=True)
        subprocess.run([sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings",
                        "-f", "worstvideo[vcodec^=avc1][height>=360]/worstvideo[height>=360]/worst",
                        "-o", str(out), doc["source"]], check=True)
    return out


def preview(video: Path, avatar: Path, audio: Path, out: Path, duree_max: float | None) -> None:
    """Vidéo source + avatar en bas à droite + audio source."""
    height = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "stream=height", "-of", "csv=p=0", str(video)],
                                capture_output=True, text=True, check=True).stdout.split()[0])
    side = round(height * OVERLAY_HEIGHT / 2) * 2
    margin = round(height * OVERLAY_MARGIN)
    graph = f"[1:v]scale={side}:{side}[a];[0:v][a]overlay=W-w-{margin}:H-h-{margin}"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(avatar), "-i", str(audio),
           "-filter_complex", graph, "-map", "2:a", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "26", "-c:a", "aac", "-shortest"]
    if duree_max:
        cmd += ["-t", str(duree_max)]
    subprocess.run(cmd + [str(out)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gloses", type=Path, help="JSON de video_glosses.py")
    ap.add_argument("--avatar", help="fichier .vrm (VRoid Studio) ; défaut : mannequin")
    ap.add_argument("--resolution", type=int, default=480, help="côté de l'image de l'avatar (px)")
    ap.add_argument("--acceleration-max", type=float, help="accélération maximale des signes (défaut 1,3)")
    ap.add_argument("--sans-sous-titres", action="store_true")
    ap.add_argument("--duree-max", type=float, help="ne traiter que les N premières secondes (essai)")
    ap.add_argument("--apercu", action="store_true", help="incruste l'avatar dans la vidéo source")
    ap.add_argument("--blender", default=os.environ.get("BLENDER", DEFAULT_BLENDER))
    args = ap.parse_args()

    gloses = args.gloses.expanduser().resolve()
    doc = json.loads(gloses.read_text(encoding="utf-8"))
    stem = gloses.name.removesuffix(".gloses.json")
    out = gloses.parent / f"{stem}.avatar.mp4"
    print(f"Rendu de l'avatar ({doc.get('titre')}, {args.duree_max or doc['duree']:.0f} s)…", flush=True)
    t0 = time.time()
    render(gloses, out, args)
    print(f"  {time.time() - t0:.0f} s → {out}", flush=True)
    if args.apercu:
        audio = next(p for p in gloses.parent.glob(f"{stem}.*")
                     if p.suffix in (".mp4", ".m4a", ".webm", ".mp3")
                     and not p.name.endswith((".avatar.mp4", ".video.mp4", ".apercu.mp4")))
        video = source_video(doc, gloses)
        ap_out = gloses.parent / f"{stem}.apercu.mp4"
        preview(video, out, audio, ap_out, args.duree_max)
        print(f"  aperçu → {ap_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
