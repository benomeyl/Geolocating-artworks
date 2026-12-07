# Entraînement du modèle v16 (lieux de Gemma comme candidats) — instructions pour une session Claude

À donner tel quel à une nouvelle session Claude Code ouverte dans ce dépôt,
sur l'ordinateur le plus puissant (Windows, Ryzen 7 9800X3D, RTX 2070 SUPER).

## Contexte

Le modèle de production est l'hybride v15 : une régression logistique
hiérarchique avec des features tirées du LLM local Gemma3-4B pour la ville,
le quartier et le lieu exact. Un niveau est publié si sa précision mesurée
sur 20 découpages atteint 0,80 (`PUBLICATION_PRECISION`) ; aujourd'hui, la
ville et le pays sont publiés.

**v16** ajoute les lieux précis lus par Gemma comme candidats
(`src/data/llm_candidates.py`). Un lieu est retenu s'il est précis, écrit
dans les métadonnées et confirmé par Wikidata ou Nominatim dans la ville ou
la région donnée par Gemma. Un candidat de la NER qui porte les mêmes mots
mais était mal géocodé est déplacé vers ce lieu (variante « fix »). Une
feature supplémentaire, `llm_verified_place`, signale les candidats placés
à un lieu confirmé.

- **Table d'entraînement** : `results/feature_table_v16_fix.pkl`. Le bon
  lieu exact y figure parmi les candidats de 105 œuvres sur 157, contre 80
  pour v15.
- **Options** : `results/llm/hybrid_v16_options.json`.
- **Résultat d'une version préliminaire** (table construite avant une
  correction, AIC seules, 8 découpages) : 13 œuvres publiées justes de plus
  par découpage pour le même nombre d'erreurs publiées.

L'entraînement n'a besoin ni d'Ollama, ni du réseau, ni du dump AIC.

## 1. Préparer

- `git pull` sur la branche `top-down-geocoding`.
- Mêmes versions que la machine de développement :
  `pip install "numpy==2.5.3" "pandas==3.0.5" "scikit-learn==1.9.1" "joblib==1.6.0" requests pytest`
- Vérifier que `python -m pytest -q` passe en entier.

## 2. Entraîner (≈ 1 h 30 à 2 h)

Une seule commande entraîne le modèle final, le valide sur 20 découpages et
applique la règle de publication. Sous PowerShell, depuis la racine du
dépôt :

```powershell
$env:OMP_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; $env:MKL_NUM_THREADS=1
python scripts/train_from_table.py --table results/feature_table_v16_fix.pkl --options results/llm/hybrid_v16_options.json --model-out results/model_hierarchical_v16.joblib --jobs 8 > results/train_v16.log 2>&1
```

- **Variables `*_NUM_THREADS=1`** : sans elles, chaque découpage lance ses
  propres fils de calcul numérique et la machine se surcharge (constaté le
  03/12 : trois fois plus lent).
- **`--jobs`** : le nombre de cœurs physiques (8).
- **Empêcher la mise en veille.**

## 3. Contrôler

Ouvrir `results/train_v16.log`.

- Le bloc `Œuvres publiées à chaque niveau` donne, pour chaque niveau, la
  précision des œuvres réellement publiées à ce niveau.
- La dernière ligne `Niveaux activés` donne les niveaux publiés. On attend
  la ville et le pays, et peut-être le quartier ou le lieu exact.

Référence v15 hybride (`results/train_v15_hybrid_pub80.log`) :

| Niveau | Précision des œuvres publiées | Prédictions par découpage |
|---|---|---|
| Ville | 0,841 | 14,2 |
| Pays | 0,894 | 41,8 |
| Toutes décisions | 0,869 (8,3 faux positifs par découpage) | – |

**Ne rien modifier** si les chiffres surprennent : les noter dans le
message de commit.

## 4. Test sur 1 000 œuvres AIC (facultatif, ≈ 1 h, GPU)

Ce test demande Ollama avec `gemma3:4b`, le dump AIC et le réseau.
Nominatim et Wikidata servent à confirmer les lieux lus par Gemma.

- **Contact Wikidata** : avant de lancer, écrire une adresse de contact dans
  le fichier non versionné `data/processed/wikidata_user_agent.txt`, au
  format `GeolocatingArtworks/0.1 (contact: <adresse>)`. Sans elle, Wikidata
  bride les requêtes (erreurs HTTP 429).
- **Ne jamais committer ce fichier** : il est ignoré par git.

```powershell
python scripts/predict_sample_csv.py --model results/model_hierarchical_v16.joblib --size 1000 --seed 42 --output results/test_sample_1000_v16.csv > results/predict_1000_v16.log 2>&1
```

Ce sont les mêmes 1 000 œuvres que `results/test_sample_1000_v15_hybrid.csv`.
La colonne `from_llm` indique les prédictions faites sur un candidat ajouté
ou déplacé par Gemma.

## 5. Rendre les résultats

Committer uniquement les fichiers suivants (et les deux du test s'il a
tourné) :
- `results/model_hierarchical_v16.joblib`
- `results/train_v16.log`
- `results/test_sample_1000_v16.csv` et `results/predict_1000_v16.log`

Indiquer la durée dans le message, puis pousser la branche.

## À ne pas faire

- Ne pas modifier le code, les tables `.pkl`, le gold ni les options.
- Ne pas reconstruire la table (`scripts/add_llm_candidates.py`) : elle
  dépend des caches de la machine de développement.
- Ne pas committer `data/processed/` (caches, contact Wikidata).
