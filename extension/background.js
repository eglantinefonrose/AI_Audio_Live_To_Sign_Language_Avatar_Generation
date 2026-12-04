// Appels au serveur local, faits ici (origine de l'extension) : depuis la page arte.tv,
// le navigateur les bloquerait (requêtes d'un site public vers la machine locale).
const SERVER = "http://127.0.0.1:8765";

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.type === "video") {                    // secours du lecteur (voir player.js)
    videoUrl(msg.src).then(reply, err => reply({ erreur: String(err) }));
    return true;
  }
  const call = msg.type === "preparer"
    ? fetch(`${SERVER}/api/preparer`, { method: "POST", body: JSON.stringify({ url: msg.url }) })
    : fetch(`${SERVER}/api/etat?url=${encodeURIComponent(msg.url)}`);
  call.then(r => r.json())
    .then(etat => reply({ ...etat, serveur: SERVER }))
    .catch(() => reply({ etat: "hors_ligne" }));
  return true;                                   // réponse asynchrone
});

// Vidéo de l'avatar téléchargée ici et rendue au lecteur sous forme d'URL blob (même
// origine que lui) : sert quand le lecteur n'arrive pas à la télécharger lui-même.
// Firefox seulement : le service worker de Chrome n'a pas URL.createObjectURL.
async function videoUrl(src) {
  const r = await fetch(src);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return { url: URL.createObjectURL(await r.blob()) };
}

// Bouton de l'extension : dans Firefox, une extension Manifest V3 n'a pas d'office accès
// aux sites qu'elle déclare (bouton grisé dans le menu des extensions). Le clic demande
// cet accès (la demande doit partir directement du clic), puis recharge la page pour que
// le bouton LSFB apparaisse.
const ORIGINS = ["https://www.arte.tv/*", "http://127.0.0.1:8765/*"];

chrome.action.onClicked.addListener(tab => {
  chrome.permissions.request({ origins: ORIGINS }).then(ok => {
    if (ok && tab.id !== undefined) chrome.tabs.reload(tab.id);
  });
});
