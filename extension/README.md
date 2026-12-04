# Extension « Avatar LSFB pour arte.tv »

Sur une page vidéo arte.tv, un bouton **LSFB** en haut à droite du lecteur affiche un
avatar qui signe en LSFB, en bas à droite de la vidéo, calé sur ce qui est dit. Rien
n'est fait en direct : la première fois, la vidéo de l'avatar est préparée sur votre
machine (environ 2,5 fois la durée de l'émission), puis elle est gardée.

L'extension ne fait qu'afficher. Le travail est fait par le serveur local du projet :

| Étape | Commande lancée par le serveur | Durée pour 11 min de vidéo |
|---|---|---|
| Audio, transcription horodatée, traduction en gloses | `src/pipeline/video_glosses.py` | ~27 min |
| Vidéo de l'avatar (Blender), même durée que l'émission | `src/pipeline/video_avatar.py` | ~2 min |

## Installation (Chrome, Edge, Brave…)

Chrome signale `'background.scripts' requires manifest version of 2 or lower` sur la carte
de l'extension : c'est un avertissement attendu (la clé sert à Firefox), sans effet.

1. Lancer le serveur local, depuis la racine du projet (Ollama doit tourner) :

   ```bash
   uv run python -m src.pipeline.serveur
   ```

2. Dans Chrome : `chrome://extensions` → activer le **Mode développeur** → **Charger
   l'extension non empaquetée** → choisir ce dossier `extension/`.
3. Ouvrir une vidéo sur arte.tv et cliquer sur **LSFB**. Le bouton affiche l'avancement
   (« Transcription 35 % »…) puis l'avatar apparaît. Un nouveau clic le masque ou le
   réaffiche.

## Installation (Firefox 121 ou plus récent)

Le même dossier sert aux deux navigateurs : le manifeste déclare l'arrière-plan sous les
deux formes (`service_worker` pour Chrome, `scripts` pour Firefox), chacun prend la sienne.

1. Lancer le serveur local (comme pour Chrome).
2. Ouvrir `about:debugging#/runtime/this-firefox` → **Charger un module complémentaire
   temporaire…** → choisir le fichier `extension/manifest.json`.
3. Autoriser l'accès aux sites, une seule fois : dans Firefox, une extension Manifest V3
   n'a pas d'office accès aux sites qu'elle déclare (elle apparaît grisée dans le menu des
   extensions, la pièce de puzzle). Sur une page arte.tv : pièce de puzzle → « Avatar
   LSFB pour arte.tv » → **Autoriser** ; la page se recharge. Autre chemin :
   `about:addons` → l'extension → onglet **Permissions** → activer **www.arte.tv** et
   **127.0.0.1**. Sans cela, le bouton LSFB n'apparaît pas, ou affiche « serveur arrêté ».
4. Ouvrir une vidéo sur arte.tv et cliquer sur **LSFB**.

Un module temporaire disparaît à la fermeture de Firefox : il faut le recharger à chaque
fois. Pour une installation durable, l'extension doit être signée par Mozilla (dépôt
« non listé » sur addons.mozilla.org, gratuit), ou installée dans Firefox Developer
Edition avec `xpinstall.signatures.required` à `false` dans `about:config`.

## Fonctionnement

- `content.js` : bouton, cadre de l'avatar, synchronisation (temps, pause, vitesse,
  plein écran) toutes les 250 ms. Pendant une publicité (même élément vidéo, autre
  durée, lecteur marqué `avp-ad-active`), l'avatar est masqué.
- `player.html` / `player.js` : la vidéo de l'avatar, servie par le serveur local ; le
  temps n'est corrigé qu'au-delà de 0,25 s d'écart, pour ne pas saccader.
- `background.js` : les appels au serveur local. Faits depuis la page arte.tv, ils
  seraient bloqués (un site public n'a pas le droit d'interroger la machine locale).

Les vidéos préparées sont dans `data/videos/` (ignoré par git). Signes dérivés de
LSFB-ISOL (CC BY-NC-SA 4.0) : usage non commercial.
