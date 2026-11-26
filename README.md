# Clustering K-means / CAH — notebooks + application Streamlit

Projet personnel inspiré d'un TP de segmentation : deux jeux de données, deux méthodes
(K-means et CAH) et une application Streamlit qui charge les modèles entraînés.

## Contenu

- `Graines_Kmeans_CAH(1).ipynb` : 210 graines de blé, 7 mesures morphologiques (K-means + CAH Ward).
- `Wholesale_Kmeans_CAH.ipynb` : 440 clients grossistes, 6 dépenses annuelles (K-means + CAH Ward).
- `Copie de Kmeans_On_Wheat_Seeds_Dataset.ipynb` : ancienne version du TP graines, non utilisée par l'app. Elle s'exécute aussi en local (Drive et Yellowbrick remplacés par un repli sur le CSV et un calcul direct de l'inertie).
- `wheat_seeds_dataset.csv`, `Wholesale customers data.csv` : jeux UCI utilisés pour l'entraînement.
- `models/` : **un fichier par notebook exécuté**, soit 3 modèles :
  `graines_ble_tp_initial_segments.joblib` (ancien TP, 4 classes sur valeurs brutes),
  `graines_ble_segments.joblib` (graines standardisées, 2 classes) et
  `clients_grossistes_segments.joblib` (grossistes, 2 classes). Chacun contient K-means + CAH et leurs métriques.
- `streamlit_app.py` : application de prédiction et d'évaluation.
- `requirements.txt` : dépendances.

Les notebooks contiennent les résultats et les graphiques (courbe du coude, silhouettes,
dendrogrammes, projections ACP, profils de classes, tableau croisé comparatif).

## Entraînement et sauvegarde

Dans un environnement avec pandas, numpy, scikit-learn, scipy, plotly, matplotlib et joblib :

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 Graines_Kmeans_CAH(1).ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 Wholesale_Kmeans_CAH.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 "Copie de Kmeans_On_Wheat_Seeds_Dataset.ipynb"   # ancien TP, facultatif
```

Les trois notebooks ont été exécutés sans erreur et écrivent chacun **un unique fichier**
dans `models/` (ACP : 99,3 % pour le TP initial, 89,0 % pour les graines standardisées,
71,3 % pour les grossistes). Aucun scaler, PCA ou statistique n'est dupliqué dans `models/` :
l'application les reconstruit à partir du CSV d'entraînement.

## Lancer l'application

```bash
streamlit run streamlit_app.py
```

L'application propose trois onglets :

Le sélecteur latéral propose donc trois modèles : *Graines de blé (TP initial)*,
*Graines de blé* et *Clients grossistes*.

1. **Prédiction** — saisie d'une observation (pré-remplissable par un exemple du jeu) ou
   dépôt d'un CSV, avec prédiction K-means **et** CAH, distances aux centroïdes,
   projection ACP et téléchargement des résultats.
2. **Évaluation** — sur le jeu d'entraînement ou un CSV téléversé : silhouettes,
   ARI/AMI entre les deux partitions, tableau croisé, projections ACP et métriques
   externes (ARI, AMI, homogénéité, complétude, V-measure) avec `Channel` par défaut
   pour les grossistes.
3. **Modèle** — contenu du fichier chargé, classes, silhouettes d'entraînement,
   prétraitement, variables et règle de prédiction.

La classe CAH d'une nouvelle observation est celle du centroïde le plus proche
(`AgglomerativeClustering` n'a pas de méthode `predict`). Le chargement du modèle et la
reconstruction du prétraitement sont mis en cache (`cache_resource`) pour éviter de
recalculer l'ACP à chaque interaction.
