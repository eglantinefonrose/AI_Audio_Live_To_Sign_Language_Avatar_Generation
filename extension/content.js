// Sur une page vidéo arte.tv : bouton « LSFB » sur le lecteur ; au clic, demande au serveur
// local la vidéo de l'avatar (ou sa préparation), puis l'affiche en bas à droite, calée
// sur la vidéo arte.tv. Arte est une application d'une seule page : on surveille l'URL.
(() => {
  const VIDEO_PAGE = /arte\.tv\/\w+\/videos\/\d{6}-\d{3}-[A-Z]/;
  const POLL_MS = 3000, SYNC_MS = 250;
  let root = null, button = null, frame = null, etat = null, url = null;
  let pollTimer = null, syncTimer = null, checkTimer = null;
  let lecteur = {};                               // ce que le lecteur de l'avatar a signalé

  const ask = (type) => new Promise(res => chrome.runtime.sendMessage({ type, url }, res));
  const player = () => document.querySelector(".avp-player");
  const video = () => player()?.querySelector("video");
  // Conteneur du lecteur, hors de `.avp-player` : celui-ci a overflow hidden et défile
  // (vidéo décalée) dès qu'un de ses enfants prend le focus.
  const home = () => player()?.closest(".avp") || player();

  function show(text, title = "") {
    button.textContent = text;
    button.title = title;
  }

  function reset() {
    clearInterval(pollTimer); clearInterval(syncTimer); clearTimeout(checkTimer);
    lecteur = {};
    root?.remove();
    root = button = frame = etat = null;
  }

  function mount() {
    const p = home();
    if (!p || root) return;
    root = document.createElement("div");
    root.className = "lsfb-root";
    button = document.createElement("button");
    button.className = "lsfb-bouton";
    button.addEventListener("mousedown", e => e.preventDefault());   // pas de focus
    button.addEventListener("click", onClick);
    root.append(button);
    p.append(root);
    show("LSFB", "Afficher l'avatar qui signe en LSFB");
  }

  // En plein écran, seul l'élément plein écran est visible : l'avatar doit y être.
  document.addEventListener("fullscreenchange", () => {
    if (!root) return;
    const fs = document.fullscreenElement;
    const target = fs && !fs.contains(root) ? fs : home();
    if (target && root.parentElement !== target) target.append(root);
  });

  async function onClick() {
    if (frame) {                                   // deuxième clic : masquer / réafficher
      frame.hidden = !frame.hidden;
      return;
    }
    etat = await ask("etat");
    if (etat.etat === "absent" || etat.etat === "erreur") etat = await ask("preparer");
    update();
    clearInterval(pollTimer);
    if (etat.etat !== "pret") pollTimer = setInterval(async () => { etat = await ask("etat"); update(); }, POLL_MS);
  }

  function update() {
    if (!button) return;
    switch (etat.etat) {
      case "hors_ligne":
        clearInterval(pollTimer);
        return show("LSFB : serveur arrêté", "Lancez : uv run python -m src.pipeline.serveur");
      case "erreur":
        clearInterval(pollTimer);
        return show("LSFB : erreur", etat.message || "");
      case "attente":
        return show("LSFB : en attente…");
      case "en_cours":
        return show(`LSFB : ${etat.etape} ${Math.round(100 * (etat.progression || 0))} %`,
                    "La vidéo de l'avatar se prépare sur votre machine");
      case "pret":
        clearInterval(pollTimer);
        show("LSFB ✓", "Masquer / afficher l'avatar");
        return showAvatar();
    }
  }

  function showAvatar() {
    if (frame) return;
    frame = document.createElement("iframe");
    frame.className = "lsfb-avatar";
    frame.allow = "autoplay";
    const src = etat.serveur + etat.video;
    frame.src = chrome.runtime.getURL("player.html") + "?src=" + encodeURIComponent(src);
    root.append(frame);
    for (const ev of ["play", "pause", "seeked", "ratechange"]) video()?.addEventListener(ev, sync);
    syncTimer = setInterval(sync, SYNC_MS);
    // Rien d'affiché au bout de 8 s : dire ce qui manque plutôt qu'un cadre vide.
    checkTimer = setTimeout(() => {
      if (lecteur.erreur) return;
      if (!lecteur.ouvert) show("LSFB : lecteur non chargé", "Le cadre de l'avatar ne s'est pas ouvert");
      else if (!lecteur.chargee) show("LSFB : vidéo non chargée", `Vidéo : ${lecteur.ouvert}`);
      else if (!lecteur.synchro) show("LSFB : pas de synchro", "Le lecteur ne reçoit pas le temps de la vidéo");
    }, 8000);
  }

  window.addEventListener("message", ({ data: m }) => {
    if (!m || m.type !== "lecteur" || !button) return;
    lecteur[m.etat] = m.detail || true;
    if (m.etat === "erreur") show(`LSFB : vidéo illisible — ${m.detail}`, m.detail);
    if (m.etat === "lecture refusée" && !lecteur.erreur) {
      const name = (m.detail || "").split(" :")[0];
      show(`LSFB : lecture refusée (${name}) — cliquez sur l'avatar`, m.detail);
    }
    if (m.etat === "lecture") show("LSFB ✓", "Masquer / afficher l'avatar");
  });

  // L'émission, pas une publicité : même élément vidéo, mais durée différente et
  // lecteur marqué « avp-ad-active » pendant la publicité.
  function sync() {
    const v = video();
    if (!v || !frame?.contentWindow) return;
    const actif = !player().classList.contains("avp-ad-active")
      && Math.abs((v.duration || 0) - etat.duree) < 3;
    frame.style.visibility = actif ? "visible" : "hidden";
    frame.contentWindow.postMessage({ type: "sync", actif, temps: v.currentTime, pause: v.paused,
                                      vitesse: v.playbackRate }, "*");
  }

  setInterval(() => {
    if (location.href === url && (root?.isConnected || !VIDEO_PAGE.test(url))) return;
    if (location.href !== url) { reset(); url = location.href; }
    if (VIDEO_PAGE.test(url)) mount();
  }, 1000);
})();
