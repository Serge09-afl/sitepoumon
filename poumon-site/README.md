# Radio du poumon : détection de pneumonie par IA (site Vercel)

Site Next.js statique. Le modèle (ResNet18, format ONNX, 22 Mo) est téléchargé par le navigateur du visiteur et exécuté
localement avec onnxruntime-web (WebAssembly). Il n'y a pas de serveur d'analyse : aucune image n'est envoyée sur Internet.

## Pourquoi cette architecture ?
Vercel exécute de petites fonctions serverless (limite d'environ 250 Mo) et ne garde aucun serveur allumé. PyTorch dépasse cette
limite, et Gradio exige un serveur permanent. En déplaçant le modèle dans le navigateur, le site devient de simples fichiers
statiques : gratuit, rapide, sans maintenance, et les radios restent sur l'appareil du visiteur.

## Tester en local
    npm install
    npm run dev          # puis ouvrir http://localhost:3000

(`npm install` puis `npm run dev` copient automatiquement les fichiers WebAssembly dans `public/ort/`.)

## Déployer sur Vercel
Méthode A, avec GitHub (recommandée, mises à jour automatiques) :
1. Créer un dépôt GitHub et y envoyer le contenu de ce dossier (`git init`, `git add .`, `git commit`, `git push`).
2. Sur vercel.com : « Add New… » puis « Project », importer le dépôt, laisser les réglages par défaut (Framework : Next.js), « Deploy ».

Méthode B, avec la ligne de commande :
    npm install -g vercel
    vercel login
    vercel --prod

Le site est ensuite public à l'adresse `https://<nom-du-projet>.vercel.app`. Le premier chargement télécharge le modèle (22 Mo) ;
les visites suivantes le lisent dans le cache du navigateur.

## Contenu
- `app/page.js` : interface et inférence (prétraitement 224 × 224, appel du modèle, affichage).
- `public/model/pneumonie_resnet18_v1.onnx` : le modèle. Le nom contient la version : si vous changez de modèle, renommez-le
  (`_v2`) et modifiez `MODEL_URL` dans `app/page.js`, sinon les navigateurs garderont l'ancien en cache.
- `scripts/copy-ort.mjs` : copie les fichiers WebAssembly d'onnxruntime-web vers `public/ort/` (exécuté avant `dev` et `build`).
- `model/` : scripts de conversion `.pth` vers ONNX.

## Origine du modèle ONNX
Le fichier fourni a été construit directement à partir de vos poids (`best_model.pth`) par `model/build_onnx_notorch.py`, sans
PyTorch. Il contient la normalisation ImageNet et le softmax. Contrôles faits :
- les 4 radios de test affichées dans votre notebook (cellule de prédiction) donnent les mêmes résultats qu'avec PyTorch, à 1 à 3
  points de pourcentage près (écart dû à la capture d'écran réutilisée comme image) ;
- l'équivalence du graphe avec batch-norm explicite et avec batch-norm fusionnée a été vérifiée (écart inférieur à 0,00001) ;
- le site a été testé dans Chromium : téléversement, analyse, affichage, sans erreur.

Pour reproduire la conversion avec PyTorch (si vous réentraînez le modèle) : `model/export_onnx.py`, puis `model/verify_onnx.py`
pour comparer PyTorch et ONNX sur une vraie radio. Ces deux scripts n'ont pas pu être exécutés dans l'environnement de préparation.

## Attention aux chiffres du notebook
Dans la cellule d'évaluation, `classification_report` et `confusion_matrix` reçoivent les arguments dans l'ordre (prédictions,
vérités) au lieu de (vérités, prédictions). Les lignes « precision » et « recall » sont donc inversées, et la matrice affichée est
transposée. Les vrais chiffres sont : sensibilité (pneumonies détectées) 79,2 % = 309/390, spécificité 86,8 % = 203/234, exactitude
82,05 %. Ce sont ces chiffres, et non 91 % de rappel, qui sont affichés sur le site. Pour corriger le notebook :
`classification_report(all_total, all_reussite, ...)` et `confusion_matrix(all_total, all_reussite)`.

## Avertissement
Projet pédagogique, pas un dispositif médical. Le site affiche cet avertissement et les limites du modèle ; gardez-les.
