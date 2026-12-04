"""Vidéo de l'avatar pour toute une vidéo source, calée sur ses phrases horodatées.

Entrée : le JSON de `src/pipeline/video_glosses.py` (phrases avec début, fin et gloses).
Chaque phrase est signée à son horodatage (`sequence.assemble_video`), l'avatar est au
repos entre les phrases ; la vidéo produite a la durée de la vidéo source, pour être
lue en même temps qu'elle. Un bilan par phrase (retard, accélération) est écrit à côté.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \\
        --python src/sign_language_3d_avatar/avatar_animation/video_avatar_blender.py -- \\
        --gloses-json data/videos/<id>.gloses.json --sortie data/videos/<id>.avatar.mp4

Le plus simple est de passer par `src/pipeline/video_avatar.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_phrase_blender import render_joints  # noqa: E402
from sequence import FPS, HOLD_MISSING, MAX_SPEEDUP, TRANSITION, assemble_video, load_index  # noqa: E402

# Mot sans signe : 0,24 s de repos au lieu de 0,6 s (la moitié des gloses d'une vidéo
# documentaire n'ont pas de signe) ; son sous-titre reste affiché pendant les transitions.
VIDEO_HOLD_MISSING = 12


def _hold_subtitles(timeline: list) -> list:
    """Sous-titre d'une entrée prolongé jusqu'à l'entrée suivante si elle suit de près
    (transition) : un mot sans signe reste lisible malgré un repos court."""
    out = []
    for k, (a, b, *rest) in enumerate(timeline):
        nxt = timeline[k + 1][0] if k + 1 < len(timeline) else b
        out.append((max(0, a - TRANSITION // 2), nxt if nxt - b <= 2 * TRANSITION else b, *rest))
    return out


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="video_avatar_blender.py")
    ap.add_argument("--gloses-json", required=True, type=Path)
    ap.add_argument("--sortie", required=True, type=Path)
    ap.add_argument("--avatar", help="fichier .vrm (VRoid Studio) ; défaut : mannequin")
    ap.add_argument("--resolution", type=int, default=480, help="côté de l'image (px)")
    ap.add_argument("--acceleration-max", type=float, default=MAX_SPEEDUP)
    ap.add_argument("--pause-mot-absent", type=int, default=VIDEO_HOLD_MISSING,
                    help=f"images (50/s) de repos pour un mot sans signe (phrase seule : {HOLD_MISSING})")
    ap.add_argument("--sans-sous-titres", action="store_true",
                    help="ne pas écrire le mot signé (les mots sans signe restent écrits)")
    ap.add_argument("--duree-max", type=float, help="ne rendre que les N premières secondes (essai)")
    args = ap.parse_args(argv)

    doc = json.loads(args.gloses_json.read_text(encoding="utf-8"))
    duration = args.duree_max or doc["duree"]
    phrases = [(p["debut"], p["fin"], p["gloses"] or []) for p in doc["phrases"]
               if p["debut"] is not None and p["debut"] < duration]
    t0 = time.time()
    joints, timeline, report = assemble_video(phrases, duration, load_index(),
                                              args.acceleration_max, args.pause_mot_absent)
    late = [r for r in report if r["retard"] > 2]
    print(f"[vidéo] {len(phrases)} phrases, {len(timeline)} signes, "
          f"{len(joints['hip']) / FPS:.1f} s ; {len(late)} phrases en retard de plus de 2 s "
          f"(max {max((r['retard'] for r in report), default=0):.1f} s)", flush=True)
    bilan = args.sortie.with_suffix(".json")
    bilan.parent.mkdir(parents=True, exist_ok=True)
    bilan.write_text(json.dumps({"source": doc.get("source"), "duree": duration,
                                 "acceleration_max": args.acceleration_max,
                                 "pause_mot_absent": args.pause_mot_absent / FPS,
                                 "phrases": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    render_joints(joints, _hold_subtitles(timeline), args.sortie, args.avatar, fps=FPS,
                  subtitles=not args.sans_sous_titres, resolution=args.resolution)
    print(f"[vidéo] rendu en {time.time() - t0:.0f} s ; bilan : {bilan}", flush=True)


if __name__ == "__main__":
    main()
