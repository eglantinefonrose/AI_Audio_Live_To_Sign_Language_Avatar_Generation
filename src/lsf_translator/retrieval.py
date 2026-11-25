"""Few-shot DYNAMIQUE : exemples choisis phrase par phrase.

Pour chaque phrase à traduire, on prend dans une banque d'exemples (le split
**train** d'un dataset rangé, jamais le split valid = jeu de dev, ni l'éval)
les k paires qui lui ressemblent le plus : mêmes lemmes de contenu et même
structure (question, interrogatif, négation, temps, possessif, lieu, nombre,
modal, sujet, topicalisation), parmi les exemples du même type de phrase.
Elles sont placées après les exemples de base, la plus proche en dernier.

Régénération de la banque :
    uv run python -m src.lsf_translator.retrieval src/finetune/data/2184f8f3751e
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

from src.lsf_translator.conventions import NEG_RE, explicit_times, implicit_time
from src.lsf_translator.lexicon import POINTING_OF, lemma, tokens

BANK_PATH = Path(__file__).with_name("examples_bank.jsonl")

# Mots sans contenu lexical : ignorés pour la ressemblance des lemmes.
STOP = frozenset("""
le la les l un une des du de d au aux à a en dans sur sous chez pour par avec sans
et ou mais donc or ni car que qu qui quoi ce cet cette ces ça cela c y ne n pas plus
est sont être avoir ai as avons avez ont été se s très
""".split()) | frozenset(POINTING_OF)
WH_WORDS = frozenset({"que", "qu", "quoi", "où", "qui", "quand", "pourquoi", "comment",
                      "combien", "quel", "quelle", "quels", "quelles"})
POSSESSIVES = frozenset({"mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
                         "notre", "nos", "votre", "vos", "leur", "leurs"})
SUBJECTS = ("je", "j", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles")
NUMBERS = frozenset("""un deux trois quatre cinq six sept huit neuf dix onze douze vingt
trente quarante cinquante cent mille""".split())
MODALS = frozenset({"pouvoir", "devoir", "vouloir"})
PLACE_RE = re.compile(r"\b(à|au|aux|en|dans|chez)\s+(?!direct|live|retard)\w")
STRUCTURE_WEIGHT = 0.5
# Traits qui doivent être identiques entre la phrase et ses exemples dynamiques.
KEY_TAGS = frozenset({"question", "négation", "topicalisation"})


def content_lemmas(text: str) -> frozenset[str]:
    return frozenset(lemma(t) for t in tokens(text) if t not in STOP and not t.isdigit())


def structure(text: str) -> frozenset[str]:
    """Traits de structure qui décident de l'ordre et des gloses fermées."""
    low = text.lower()
    toks = tokens(text)
    tags: set[str] = set()
    if text.strip().endswith("?"):
        tags.add("question")
    tags.update(f"wh:{t}" for t in toks if t in WH_WORDS)
    if NEG_RE.search(text):
        tags.add("négation")
    if marker := implicit_time(text):
        tags.add(f"temps:{marker}")
    if explicit_times(text):
        tags.add("temps:explicite")
    if POSSESSIVES & set(toks):
        tags.add("possessif")
    if NUMBERS & set(toks):
        tags.add("nombre")
    if PLACE_RE.search(low):
        tags.add("lieu")
    if MODALS & {lemma(t) for t in toks}:
        tags.add("modal")
    if "," in text:
        tags.add("topicalisation")
    subj = next((t for t in toks if t in SUBJECTS), None)
    if subj:
        tags.add(f"sujet:{POINTING_OF[subj]}")
    return frozenset(tags)


def _dice(a: frozenset, b: frozenset) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a or b else 0.0


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


@lru_cache(maxsize=1)
def bank() -> tuple[tuple[str, tuple[str, ...], frozenset, frozenset], ...]:
    """(texte, gloses, lemmes, structure) de chaque exemple de la banque."""
    if not BANK_PATH.exists():
        return ()
    out = []
    for line in BANK_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.append((r["text"], tuple(r["glosses"]),
                        content_lemmas(r["text"]), structure(r["text"])))
    return tuple(out)


def _key(struct: frozenset) -> frozenset:
    return frozenset(t for t in struct if t in KEY_TAGS)


def nearest(text: str, k: int) -> list[tuple[str, list[str]]]:
    """Les k exemples les plus proches de `text`, le plus proche en DERNIER. Seuls les
    exemples de même type de phrase (question, négation, topicalisation) concourent,
    s'il y en a au moins k : un exemple au vocabulaire proche mais à la structure
    différente (« Ce livre, je le trouve génial » pour « Je ne connais pas cet homme »)
    entraîne le modèle vers le mauvais ordre."""
    lem, struct = content_lemmas(text), structure(text)
    same = [i for i, (b_text, _, _, b_struct) in enumerate(bank())
            if b_text != text and _key(b_struct) == _key(struct)]
    pool = same if len(same) >= k else [i for i, b in enumerate(bank()) if b[0] != text]
    scored = [(_dice(lem, bank()[i][2]) + STRUCTURE_WEIGHT * _jaccard(struct, bank()[i][3]), -i)
              for i in pool]
    best = sorted(scored, reverse=True)[:k]
    return [(bank()[-i][0], list(bank()[-i][1])) for _, i in reversed(best)]


def build(data_dir: Path) -> list[dict]:
    """Paires du split train de `data_dir`, hors exemples déjà dans le prompt."""
    from src.lsf_translator.prompts import FEW_SHOT_EXAMPLES, FEW_SHOT_TARGETED
    in_prompt = {t for t, _ in FEW_SHOT_EXAMPLES + FEW_SHOT_TARGETED}
    out = []
    for line in (data_dir / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            msgs = json.loads(line)["messages"]
            text = re.search(r'"(.*)"\s*$', msgs[-2]["content"]).group(1)
            if text not in in_prompt:
                out.append({"text": text,
                            "glosses": json.loads(msgs[-1]["content"])["glosses"]})
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rows = build(Path(sys.argv[1]))
    BANK_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                         encoding="utf-8")
    print(f"{len(rows)} exemples -> {BANK_PATH}")
