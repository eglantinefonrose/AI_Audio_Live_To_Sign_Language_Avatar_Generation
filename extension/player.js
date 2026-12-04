// Vidéo de l'avatar, asservie à la vidéo arte.tv : la page envoie son temps, sa vitesse
// et son état (pause, publicité) ; on ne corrige le temps qu'au-delà d'un petit écart,
// pour ne pas saccader. Le lecteur signale à la page s'il a chargé la vidéo (ou pourquoi
// non) : le bouton LSFB l'affiche.
const video = document.querySelector("video");
const MAX_DRIFT = 0.25;                          // s
let synced = false, refused = false, wanted = null;

const report = (etat, detail = "") => parent.postMessage({ type: "lecteur", etat, detail }, "*");
// Muette par la propriété, pas seulement l'attribut : Firefox n'autorise la lecture
// automatique d'un cadre que pour une vidéo muette.
video.muted = video.defaultMuted = true;
video.addEventListener("loadedmetadata", () => {
  report("chargee", `${video.duration.toFixed(0)} s`);
  refused = false;
  if (wanted) play();                            // la page joue déjà : on la rejoint
});
video.addEventListener("error", () => {
  const e = video.error;
  report("erreur", `lecture : code ${e?.code ?? "?"} ${e?.message ?? ""}`);
});
// La vidéo est téléchargée par fetch puis lue depuis la mémoire : une balise <video>
// pointant vers http://127.0.0.1 est bloquée par Firefox dans un cadre affiché sur un
// site public (NotSupportedError), alors que fetch profite de l'accès accordé à
// l'extension. ~14 Mo pour 11 min de vidéo.
const src = new URLSearchParams(location.search).get("src");
report("ouvert", src);
fetch(src)
  .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.blob(); })
  .then(blob => { video.src = URL.createObjectURL(blob); })
  .catch(async err => {
    // Secours : le script d'arrière-plan, qui joint déjà le serveur pour l'état.
    const res = await chrome.runtime.sendMessage({ type: "video", src }).catch(e => ({ erreur: String(e) }));
    // Copie locale : l'URL du script d'arrière-plan disparaît s'il est mis en veille.
    if (res?.url) video.src = URL.createObjectURL(await (await fetch(res.url)).blob());
    else report("erreur", `téléchargement : ${err} ; arrière-plan : ${res?.erreur ?? "pas de réponse"}`);
  });

function play() {
  video.play().then(() => {
    if (refused) { refused = false; report("lecture"); }
  }).catch(err => {
    if (refused) return;                         // déjà signalé : pas un message par seconde
    refused = true;
    report("lecture refusée", `${err.name} : ${err.message}`);
  });
}

// Dernier recours si le navigateur bloque la lecture automatique : un clic sur l'avatar
// donne au cadre le geste de l'utilisateur qu'il exige.
document.addEventListener("click", () => { if (wanted) play(); });

window.addEventListener("message", ({ data: m }) => {
  if (!m || m.type !== "sync") return;
  if (!synced) { synced = true; report("synchro"); }
  wanted = m.actif && !m.pause;
  if (!video.currentSrc) return;                 // vidéo encore en téléchargement
  if (!m.actif) { if (!video.paused) video.pause(); return; }
  if (video.playbackRate !== m.vitesse) video.playbackRate = m.vitesse;
  if (Math.abs(video.currentTime - m.temps) > MAX_DRIFT) video.currentTime = m.temps;
  if (m.pause && !video.paused) video.pause();
  if (!m.pause && video.paused && !refused) play();
});
