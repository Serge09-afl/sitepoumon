"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const MODEL_URL = "/model/pneumonie_resnet18_v1.onnx";
const ORT_BASE = "/ort/";
const SIZE = 224; // taille d’entrée du ResNet18 (comme Resize((224, 224)) à l’entraînement)
const MAX_MO = 25;

// ---------- chargement d’onnxruntime-web (script local, pas de CDN) ----------
let ortPromise = null;
function chargerOrt() {
  if (!ortPromise) {
    ortPromise = new Promise((resolve, reject) => {
      if (window.ort) return resolve(window.ort);
      const s = document.createElement("script");
      s.src = ORT_BASE + "ort.wasm.min.js";
      s.onload = () => {
        const ort = window.ort;
        ort.env.wasm.wasmPaths = ORT_BASE;
        ort.env.wasm.numThreads = 1; // évite d’exiger des en-têtes COOP/COEP
        resolve(ort);
      };
      s.onerror = () => reject(new Error("Impossible de charger le moteur d’IA."));
      document.head.appendChild(s);
    }).catch((e) => {
      ortPromise = null;
      throw e;
    });
  }
  return ortPromise;
}

// ---------- téléchargement du modèle avec barre de progression ----------
let sessionPromise = null;
function chargerModele(onProgress) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await chargerOrt();
      const rep = await fetch(MODEL_URL);
      if (!rep.ok) throw new Error("Modèle introuvable (" + rep.status + ").");
      const total = Number(rep.headers.get("content-length")) || 0;
      const lecteur = rep.body.getReader();
      const morceaux = [];
      let recu = 0;
      for (;;) {
        const { done, value } = await lecteur.read();
        if (done) break;
        morceaux.push(value);
        recu += value.length;
        onProgress?.(total ? Math.min(recu / total, 1) : null);
      }
      const octets = new Uint8Array(recu);
      let pos = 0;
      for (const m of morceaux) {
        octets.set(m, pos);
        pos += m.length;
      }
      return ort.InferenceSession.create(octets, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    })().catch((e) => {
      sessionPromise = null;
      throw e;
    });
  }
  return sessionPromise;
}

// ---------- prétraitement : image -> tenseur [1, 3, 224, 224] valeurs 0..1 ----------
// La normalisation ImageNet est faite dans le modèle lui-même.
async function imageVersTenseur(fichier) {
  const url = URL.createObjectURL(fichier);
  try {
    const img = await new Promise((ok, ko) => {
      const i = new Image();
      i.onload = () => ok(i);
      i.onerror = () => ko(new Error("Ce fichier n’est pas une image lisible (formats acceptés : JPEG, PNG, WebP)."));
      i.src = url;
    });
    let source = img;
    let w = img.naturalWidth;
    let h = img.naturalHeight;
    // Réduction par paliers : limite le crénelage sur les grandes radios (équivalent du filtre de PIL)
    while (w / 2 >= SIZE && h / 2 >= SIZE) {
      const c = document.createElement("canvas");
      c.width = Math.floor(w / 2);
      c.height = Math.floor(h / 2);
      const g = c.getContext("2d");
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = "high";
      g.drawImage(source, 0, 0, c.width, c.height);
      source = c;
      w = c.width;
      h = c.height;
    }
    const c = document.createElement("canvas");
    c.width = SIZE;
    c.height = SIZE;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "#000";
    g.fillRect(0, 0, SIZE, SIZE);
    g.imageSmoothingEnabled = true;
    g.imageSmoothingQuality = "high";
    g.drawImage(source, 0, 0, SIZE, SIZE);
    const { data } = g.getImageData(0, 0, SIZE, SIZE);
    const n = SIZE * SIZE;
    const sortie = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      sortie[i] = data[4 * i] / 255;
      sortie[n + i] = data[4 * i + 1] / 255;
      sortie[2 * n + i] = data[4 * i + 2] / 255;
    }
    return sortie;
  } finally {
    URL.revokeObjectURL(url);
  }
}

const pct = (x) => (x * 100).toFixed(1).replace(".", ",") + " %";

export default function Page() {
  const [fichier, setFichier] = useState(null);
  const [apercu, setApercu] = useState(null);
  const [etape, setEtape] = useState("attente"); // attente | analyse | fini | erreur
  const [progression, setProgression] = useState(null); // 0..1, null = inconnue
  const [modelePret, setModelePret] = useState(false);
  const [resultat, setResultat] = useState(null);
  const [message, setMessage] = useState("");
  const [survol, setSurvol] = useState(false);
  const entree = useRef(null);

  useEffect(() => () => apercu && URL.revokeObjectURL(apercu), [apercu]);

  const demarrerChargement = useCallback(() => {
    chargerModele((p) => setProgression(p))
      .then(() => {
        setModelePret(true);
        setProgression(1);
      })
      .catch(() => {});
  }, []);

  const choisir = useCallback(
    (f) => {
      if (!f) return;
      if (f.size > MAX_MO * 1024 * 1024) {
        setEtape("erreur");
        setMessage(`Fichier trop volumineux (maximum ${MAX_MO} Mo).`);
        return;
      }
      if (!f.type.startsWith("image/")) {
        setEtape("erreur");
        setMessage("Ce fichier n’est pas une image. Convertissez la radiographie en JPEG ou PNG (les fichiers DICOM ne sont pas pris en charge).");
        return;
      }
      setFichier(f);
      setApercu(URL.createObjectURL(f));
      setResultat(null);
      setMessage("");
      setEtape("attente");
      demarrerChargement(); // le modèle se télécharge pendant que l’utilisateur regarde l’aperçu
    },
    [demarrerChargement]
  );

  async function analyser() {
    if (!fichier) return;
    setEtape("analyse");
    setMessage("");
    try {
      const [ort, session, donnees] = await Promise.all([
        chargerOrt(),
        chargerModele((p) => setProgression(p)),
        imageVersTenseur(fichier),
      ]);
      setModelePret(true);
      const sortie = await session.run({ image: new ort.Tensor("float32", donnees, [1, 3, SIZE, SIZE]) });
      const [normal, pneumonie] = Array.from(sortie.probabilities.data);
      setResultat({ normal, pneumonie });
      setEtape("fini");
    } catch (e) {
      setEtape("erreur");
      setMessage(e.message || "Une erreur est survenue pendant l’analyse.");
    }
  }

  const pneumonieProbable = resultat && resultat.pneumonie >= 0.5;
  const confiance = resultat ? Math.max(resultat.normal, resultat.pneumonie) : 0;

  return (
    <main className="page">
      <header className="entete">
        <h1>Radio du poumon : détection de pneumonie par IA</h1>
        <p className="sous-titre">Démonstration pédagogique d’un réseau de neurones (ResNet18) qui s’exécute dans votre navigateur.</p>
      </header>

      <div className="alerte" role="note">
        <strong>Ce n’est pas un outil médical.</strong> Le résultat ne remplace en aucun cas l’avis d’un médecin. En cas de toux,
        de fièvre ou de difficultés respiratoires, consultez un professionnel de santé.
      </div>

      <section className="carte" aria-labelledby="t-analyse">
        <h2 id="t-analyse">1. Choisir une radiographie thoracique</h2>

        <div
          className={"zone" + (survol ? " survol" : "")}
          onDragOver={(e) => {
            e.preventDefault();
            setSurvol(true);
          }}
          onDragLeave={() => setSurvol(false)}
          onDrop={(e) => {
            e.preventDefault();
            setSurvol(false);
            choisir(e.dataTransfer.files?.[0]);
          }}
        >
          {apercu ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={apercu} alt="Radiographie choisie" className="apercu" />
          ) : (
            <p className="zone-texte">Glissez une image ici ou utilisez le bouton ci-dessous.</p>
          )}
        </div>

        <input
          ref={entree}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            choisir(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <div className="boutons">
          <button className="bouton secondaire" onClick={() => entree.current?.click()}>
            {fichier ? "Changer d’image" : "Choisir une image"}
          </button>
          <button className="bouton" onClick={analyser} disabled={!fichier || etape === "analyse"}>
            {etape === "analyse" ? "Analyse en cours…" : "Analyser"}
          </button>
        </div>

        {fichier && !modelePret && (
          <div className="progres" aria-live="polite">
            <p>
              Chargement du modèle d’IA (22 Mo, une seule fois){progression != null ? " : " + Math.round(progression * 100) + " %" : "…"}
            </p>
            <div className="barre-fond">
              <div className="barre-rempli" style={{ width: (progression != null ? progression * 100 : 30) + "%" }} />
            </div>
          </div>
        )}

        {etape === "erreur" && (
          <p className="erreur" role="alert">
            {message}
          </p>
        )}
      </section>

      {resultat && (
        <section className="carte" aria-live="polite" aria-labelledby="t-resultat">
          <h2 id="t-resultat">2. Résultat du modèle</h2>
          <div className={"verdict " + (pneumonieProbable ? "alerte-rouge" : "ok-vert")}>
            {pneumonieProbable
              ? "Le modèle détecte des signes compatibles avec une pneumonie."
              : "Le modèle ne détecte pas de signe de pneumonie."}
          </div>
          {confiance < 0.7 && <p className="incertain">Le modèle hésite (moins de 70 % de certitude) : ce résultat est peu fiable.</p>}

          <Barre libelle="Radio normale" valeur={resultat.normal} couleur="var(--vert)" />
          <Barre libelle="Pneumonie" valeur={resultat.pneumonie} couleur="var(--rouge)" />

          <p className="note">
            Le modèle ne vérifie pas que l’image est une vraie radiographie thoracique : une autre image donnera quand même un résultat
            sans signification. Aucune image n’a été envoyée sur Internet : l’analyse a eu lieu sur votre appareil.
          </p>
        </section>
      )}

      <section className="carte" aria-labelledby="t-limites">
        <h2 id="t-limites">Performances et limites</h2>
        <p>
          Le modèle a été évalué sur les 624 images du jeu de test public « Chest X-Ray Images (Pneumonia) », qui contient des
          radiographies pédiatriques :
        </p>
        <ul>
          <li>
            <strong>82,1 %</strong> de bonnes réponses au total (512 sur 624).
          </li>
          <li>
            <strong>79,2 %</strong> des pneumonies détectées (309 sur 390) : environ une pneumonie sur cinq n’est <strong>pas</strong> repérée.
          </li>
          <li>
            <strong>86,8 %</strong> des radios normales reconnues (203 sur 234) : environ une radio saine sur huit est signalée à tort.
          </li>
        </ul>
        <p>
          Ces résultats ne sont pas garantis sur d’autres appareils de radiologie, d’autres hôpitaux ou d’autres populations
          (adultes notamment). Le modèle a été entraîné sur peu de données et pendant peu de temps : c’est un projet d’apprentissage,
          pas un dispositif de diagnostic.
        </p>
      </section>

      <section className="carte" aria-labelledby="t-fonctionnement">
        <h2 id="t-fonctionnement">Comment ça marche ?</h2>
        <p>
          L’image est réduite à 224 × 224 pixels, puis traitée par un ResNet18 (réseau de neurones convolutif) dont les dernières
          couches ont été réentraînées pour distinguer « normal » et « pneumonie ». Le modèle (format ONNX) est téléchargé par votre
          navigateur et exécuté localement avec WebAssembly : il n’y a ni serveur d’analyse, ni envoi de données.
        </p>
      </section>

      <footer className="pied">Projet pédagogique d’intelligence artificielle · ResNet18 · onnxruntime-web</footer>
    </main>
  );
}

function Barre({ libelle, valeur, couleur }) {
  return (
    <div className="ligne-barre">
      <div className="ligne-texte">
        <span>{libelle}</span>
        <strong>{pct(valeur)}</strong>
      </div>
      <div className="barre-fond" role="img" aria-label={`${libelle} : ${pct(valeur)}`}>
        <div className="barre-rempli" style={{ width: valeur * 100 + "%", background: couleur }} />
      </div>
    </div>
  );
}
