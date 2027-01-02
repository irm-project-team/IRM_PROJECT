# IRM_PROJECT — Compression d’IRM cérébrales par CNN Autoencoder

Projet commun sur le dataset **IXI-T1** (coupes 2D axiales `128×128`).

## Organisation du groupe
- **Sofia El Atrassi (`etudiante1_data/`)** : Audit IXI-T1, nettoyage, normalisation, découpage stratifié sans fuite patient et `DataLoader` PyTorch.
- **Hind EL Faqyr (`etudiante2_model/`)** : Architecture CNN Autoencoder (encodeur, décodeur, fonction de perte).
- **Malak Gueddou (`etudiante3_train/`)** : Entraînement, hyperparamètres et suivi des courbes de loss.
- **Malak Dhaili (`etudiante4_eval/`)** : Évaluation (PSNR, SSIM, taux de compression) et comparaison JPEG / JPEG2000.

# Données préparées (Étudiante 1)
Les archives volumineuses (`IXI-T1.tar`, `ixi_slices_128.tar`) sont stockées sur le Google Drive partagé `Projet_IRM` (non versionnées sur GitHub).

- **Patients** : 581 patients uniques (3 sites : Guys, HH, IOP) — 0 doublon, 0 fichier corrompu.
- **Plage retenue** : coupes `105 ≤ z ≤ 175` centrées sur le cerveau (`41 251` coupes `128×128`).
- **Découpage stratifié (0 fuite patient)** :
  - `train` : 406 patients (`28 826` coupes)
  - `val` : 87 patients (`6 177` coupes)
  - `test` : 88 patients (`6 248` coupes)
- **Contrat d’entrée PyTorch** : tenseurs `(B, 1, 128, 128)` en `float32`, valeurs dans `[0.0, 1.0]` (`Sigmoid` en sortie du décodeur).
- **Notes importantes pour l’équipe** :
  - Affichage Matplotlib : utiliser `img.T` avec `origin="lower"`.
  - Évaluation (Étudiante 4) : mesurer PSNR/SSIM sur l’image entière **et** sur la zone cerveau masquée (`img > 0.05`) pour éviter le biais du fond noir.




# Architecture du modèle de compression IRM (ÉTUDIANTE 2)

## 1. Objectif

Concevoir une architecture basée sur un CNN et un mécanisme réversible pour assurer la compression sans perte des images IRM cérébrales.

## 2. Architecture du modèle

**Données d'entrée :**
- Taille : `128 × 128`
- Canaux : `1`
- Type : `float32`
- Valeurs : `[0, 1]`

**Transformation de l'entrée :**

Deux opérations `PixelUnshuffle(2)` permettent de transformer l'image en deux groupes :

| Étape | Dimensions |
|---|---|
| Entrée | `(B, 1, 128, 128)` |
| Après PixelUnshuffle | `(B, 16, 32, 32)` |
| Groupe A | `(B, 8, 32, 32)` |
| Groupe B | `(B, 8, 32, 32)` |

**Prédicteur CNN :**

Le module `IntegerPredictor` utilise trois couches convolutionnelles pour prédire le groupe B à partir du groupe A. Le mécanisme STE facilite la propagation des gradients pendant l'entraînement.

**Couplage réversible :**

Le module `PredictiveIntegerCoupling` utilise l'opération XOR pour calculer un résiduel réversible et permettre de récupérer exactement les données originales.

**Reconstruction :**

Deux opérations `PixelShuffle(2)` permettent de retrouver l'image originale de dimensions `(B, 1, 128, 128)`.

## 3. Fonction de perte

Nous utilisons la fonction MSE pour mesurer l'erreur entre la prédiction du groupe B et sa valeur réelle.

```python
criterion = nn.MSELoss()
```

## 4. Utilisation du modèle

L'architecture est implémentée dans `architecture_inn.py`.

```python
from architecture_inn import LosslessINNAutoencoder

model = LosslessINNAutoencoder()

A_encoded, residual = model.encode(images)
reconstructed = model.decode(A_encoded, residual)
```

## 5. Tests réalisés

Les tests vérifient les dimensions, la propagation des gradients, la modification des poids et la reconstruction exacte après encodage et décodage, y compris après sauvegarde et rechargement du modèle.

## 6. Répartition du travail

- **Étudiante 2 :** conception de l'architecture (`architecture_inn.py`).
- **Étudiante 3 :** entraînement du modèle et sauvegarde des poids.
- **Étudiante 4 :** évaluation de la reconstruction et de l'efficacité de compression.

**Remarque :** la reconstruction exacte ne garantit pas automatiquement une réduction de la taille des fichiers. Le taux de compression doit être mesuré séparément.tient les explications et les tests de construction du modèle.

# Partie entraînement et expérimentation — Étudiante 3 : Malak Gueddou

Cette partie présente les travaux réalisés sur l'entraînement des modèles, le suivi de leurs performances et les expérimentations de compression sans perte appliquées aux images IRM du dataset IXI-T1.

## 1. Entraînement du modèle INN

Le modèle INN (Invertible Neural Network) a été entraîné afin d'étudier la prédiction des composantes transformées et leur utilisation dans un processus de compression réversible.

**Configuration de l'entraînement :**

| Paramètre | Valeur |
|---|---|
| Nombre d'époques | 3 |
| Batch size | 4 |
| Optimiseur | Adam |
| Learning rate | 0,001 |
| Fonction de perte | MSE |
| Répartition des données | 70 % / 15 % / 15 % |

**Résultats de l'entraînement :**

| Époque | Train Loss | Validation Loss |
|---|---:|---:|
| 1 | 0,00224526 | 0,00173107 |
| 2 | 0,00172757 | 0,00166238 |
| 3 | 0,00168228 | 0,00162845 |

Loss du prédicteur sur le jeu de test : **0,00168062**.

**Évolution de la fonction de perte :**

![Courbes d'entraînement et de validation INN](INN_Graphiques/inn_training_validation_loss.png)

La diminution des pertes au fil des époques indique une amélioration de l'apprentissage du prédicteur.

## 2. Vérification de la reconstruction et compression ZIP — INN

Une expérience de vérification a été réalisée sur 19 551 images afin de contrôler la réversibilité du processus d'encodage et de décodage.

| Indicateur | Résultat |
|---|---:|
| Images testées | 19 551 |
| Images identiques | 19 551 |
| Images différentes | 0 |
| Différence maximale | 0 |

La comparaison numérique confirme une reconstruction exacte des images testées.

Une expérience complémentaire a ensuite consisté à compresser les données encodées et les résidus à l'aide de ZIP.

| Indicateur | Résultat |
|---|---:|
| Taille originale | 1 281 294 336 octets |
| Taille de l'archive ZIP | 672 596 395 octets |
| Réduction de stockage | 47,51 % |
| Rapport de compression | 1,905:1 |

Après extraction, les 19 551 images ont été reconstruites sans différence.

*Remarque : les poids du modèle ne sont pas inclus dans cette mesure de compression.*

## 3. Expérimentation complémentaire : ZeroMaskCNN

Une deuxième approche a été étudiée avec ZeroMaskCNN. Ce réseau convolutif a pour objectif de prédire les positions nulles dans la représentation transformée des images IRM afin de réduire la quantité d'informations à stocker.

**Architecture du réseau :**

| Couche | Opération |
|---|---|
| Entrée | 8 canaux |
| Conv2D | 8 → 32 canaux |
| Activation | ReLU |
| Conv2D | 32 → 32 canaux |
| Activation | ReLU |
| Conv2D | 32 → 8 canaux |

Nombre total de paramètres entraînables : **11 848**.

### 3.1. Principe de fonctionnement

Le processus expérimental suit les étapes suivantes :

1. Application de deux transformations PixelUnshuffle à l'image.
2. Séparation de la représentation transformée en deux composantes A et B.
3. Utilisation de ZeroMaskCNN pour prédire le masque des positions nulles de B à partir de A.
4. Calcul d'un masque de correction permettant de prendre en compte les différences entre le masque prédit et le masque réel.
5. Conservation des informations nécessaires à la reconstruction.
6. Compression des données conservées avec zlib.

Lors du décodage, les informations compressées et le masque de correction sont utilisés pour retrouver la représentation initiale et reconstruire l'image.

### 3.2. Suivi de l'entraînement

Les graphiques suivants présentent l'évolution de la perte d'entraînement et des métriques de validation du réseau ZeroMaskCNN.

![Courbe de perte ZeroMaskCNN](ZeroMask_Experiment/Graphiques/zeromask_train_loss.png)

![Métriques de validation ZeroMaskCNN](ZeroMask_Experiment/Graphiques/zeromask_validation_metrics.png)

### 3.3. Résultats de l'évaluation

L'expérience a été évaluée sur 6 248 images.

| Indicateur | Résultat |
|---|---:|
| Images testées | 6 248 |
| Images identiques après reconstruction | 6 248 |
| Images différentes | 0 |
| Erreur maximale | 0 |
| Erreur moyenne | 0 |
| Taille originale | 390,50 MB |
| Données compressées | 203,156 MB |
| Taille du modèle | 0,048 MB |
| Taille totale, modèle inclus | 203,204 MB |
| Réduction de stockage | 47,96 % |
| Temps d'encodage | 74,44 s |
| Temps de décodage et de vérification | 81,97 s |

La vérification bit à bit confirme que les 6 248 images ont été reconstruites exactement à l'identique.

### 3.4. Visualisation des performances

**Comparaison des tailles de stockage :**

![Comparaison des tailles de stockage](Resultats_Finaux/comparaison_stockage.png)

**Temps d'exécution :**

![Temps d'exécution](Resultats_Finaux/temps_execution.png)

**Performances de ZeroMaskCNN :**

![Performances de ZeroMaskCNN](Resultats_Finaux/performances_zeromask.png)

## 4. Comparaison de trois méthodes de compression

Une comparaison complémentaire a été effectuée sur 6 177 images réparties en 49 batches. Elle permet d'étudier l'effet du CNN et de la correction sur la taille totale des données compressées.

| Méthode | Taille totale |
|---|---:|
| Baseline | 211 338 028 octets |
| CNN | 224 412 230 octets |
| CNN corrigé | 210 280 961 octets |

**Analyse des résultats :**

- La méthode CNN seule augmente la taille totale de 6,19 % par rapport à la baseline.
- La méthode CNN corrigé réduit la taille d'environ 0,50 % par rapport à la baseline.

La correction améliore donc le résultat obtenu avec le CNN seul et permet une légère réduction par rapport à la méthode de référence.

![Comparaison des trois méthodes](Resultats_Finaux/comparaison_trois_methodes.png)

## 5. Test global de compression sans perte — UINT32

Une expérimentation distincte a été réalisée sur 128 432 images afin d'évaluer la reconstruction exacte et la réduction globale du stockage avec une représentation UINT32.

**Résultats obtenus :**

| Indicateur | Résultat |
|---|---:|
| Images testées | 128 432 |
| Images identiques | 128 432 |
| Images différentes | 0 |
| Taux de reconstruction exacte | 100 % |
| Erreur maximale | 0 |
| Taille originale | 8,433 Go |
| Taille compressée | 4,442 Go |
| Réduction de stockage | 47,33 % |
| Rapport de compression | 1,899:1 |

Cette expérience confirme une reconstruction exacte sur l'ensemble des images évaluées, avec une réduction de stockage de 47,33 %.

### Visualisation des résultats

**Reconstruction sans perte UINT32 :**

![Reconstruction sans perte UINT32](Resultats_Finaux/reconstruction_lossless.png)

**Comparaison des tailles UINT32 :**

![Comparaison des tailles UINT32](Resultats_Finaux/tailles_lossless.png)

**Comparaison visuelle des images originales et reconstruites :**

![Comparaison des reconstructions](Resultats_Finaux/reconstruction_comparison.png)

![Deuxième exemple : image originale, image reconstruite et carte de différence](Resultats_Finaux/exemple_reconstruction_2.png)

## 6. Conclusion du travail réalisé

Les travaux d'entraînement et d'expérimentation ont permis d'étudier plusieurs approches de compression sans perte appliquées aux images IRM cérébrales.

Le modèle INN a permis de vérifier la reconstruction exacte sur 19 551 images, avec une réduction de stockage de 47,51 % lors de l'expérience ZIP.

L'expérimentation ZeroMaskCNN a également confirmé une reconstruction exacte sur 6 248 images, avec une réduction de stockage de 47,96 %, modèle inclus.

La comparaison de trois méthodes a montré que la correction améliore légèrement le stockage par rapport à la baseline. Enfin, le test global UINT32 a confirmé une reconstruction exacte sur 128 432 images, avec une réduction de stockage de 47,33 %.

Ces expériences ont permis d'étudier conjointement l'apprentissage des modèles, la fidélité de reconstruction, les performances d'exécution et l'efficacité du stockage.

## Guide de passation — Étudiante 4 : Évaluation

Cette section indique où trouver les fichiers nécessaires pour poursuivre le projet et réaliser l'évaluation des modèles entraînés.

### 1. Données du projet

| Fichier | Emplacement | Utilisation |
|---|---|---|
| `ixi_slices_128.tar` | Google Drive partagé `Projet_IRM` | Images IRM préparées pour les expériences. |
| `slices_splits.csv` | Racine du dépôt | Identifier les images des ensembles train, validation et test. |
| `ixi_audit_report.csv` | Racine du dépôt | Consulter les résultats de l'audit du dataset. |

**Important :** les archives volumineuses sont conservées sur Google Drive et ne sont pas versionnées sur GitHub.

### 2. Architecture des modèles

| Fichier | Emplacement | Utilisation |
|---|---|---|
| `architecture_inn.py` | Racine du dépôt | Architecture du modèle Lossless INN. |
| `model_autoencoder.py` | Racine du dépôt | Architecture de l'autoencodeur CNN. |
| `Architecture_INN_Lossless.ipynb` | Racine du dépôt | Notebook consacré à l'architecture et aux tests du modèle INN. |

### 3. Fichiers d'entraînement — Étudiante 3

Les scripts et expériences d'entraînement sont regroupés dans `results/training/`.

| Fichier | Utilisation |
|---|---|
| `training_inn.py` | Script Python d'entraînement du modèle INN. |
| `training_zeromask.py` | Script Python d'entraînement du modèle ZeroMaskCNN. |
| `Lossless_INN_and_ZeroMaskCNN_Training.ipynb` | Notebook regroupant les expériences des deux modèles. |
| `training_history.json` | Historique des pertes d'entraînement et de validation, selon l'expérience enregistrée. |
| `training_results.txt` | Résumé textuel des résultats d'entraînement, selon les expériences qui y sont documentées. |

### 4. Modèles entraînés et résultats nécessaires

Les fichiers de poids des modèles (`.pth`) doivent être récupérés dans le dossier de sauvegarde utilisé pendant l'entraînement, puis mis à disposition de l'étudiante 4.

Ils sont nécessaires pour recharger les modèles et effectuer les évaluations sans recommencer leur entraînement.

Les résultats de test et les fichiers de mesures doivent également être consultés pour distinguer les résultats déjà obtenus des nouvelles expériences.

## Évaluation et comparaison — Étudiante 4 : MALAK DHAILI

Cette partie présente l'évaluation complète, la vérification de la reconstruction sans perte et la comparaison équitable du modèle entraîné **INN (`LosslessINNAutoencoder`)** avec les méthodes classiques (**JPEG 2000 Lossless** et **ZIP DEFLATED**) sur le jeu de test officiel du dataset **IXI-T1**.

---

### 1. Audit du jeu de données et protocole expérimental

L'évaluation a été réalisée sur CPU (Google Colab, `12,67 GB` RAM) à partir des fichiers `slices_splits.csv` et `ixi_slices_128.tar`.

| Paramètre | Valeur vérifiée |
|---|---|
| Images dans l'archive source (`TAR`) | `128 432` fichiers `.npy` (`581` patients) |
| Images sélectionnées (`CSV`) | `41 251` coupes uniques (`0` doublon, `0` manquant) |
| Sélection par patient | `71` coupes centrales (`z105` à `z175`, `std = 0,0`) |
| Coupes périphériques exclues | `87 181` |
| Répartition par site | Guys : `22 862` (`322` pat.) · HH : `13 135` (`185` pat.) · IOP : `5 254` (`74` pat.) |
| Foreground ratio (`fg_ratio`) | Moy. `0,5234` (std `0,0547`, min `0,2915`, max `0,6764`) |
| Format et base brute (test) | `128×128` `float32` · `409 468 928` octets (**`409,47 MB`** / `390,50 MiB`) |

Répartition stricte par patient (`70 % / 15 % / 15 %`) :

| Sous-ensemble | Patients | Images | Proportion | Patients communs |
|---|---:|---:|---:|---|
| Entraînement (`train`) | 406 | 28 826 | 69,88 % | `0` avec `val` / `test` |
| Validation (`val`) | 87 | 6 177 | 14,97 % | `0` avec `train` / `test` |
| Test officiel (`test`) | 88 | 6 248 | 15,15 % | `0` avec `train` / `val` |
| **Total** | **581** | **41 251** | **100 %** | **Aucun data leakage** |

![Audit du dataset](Evaluation/Photos_Visuelles_IRM/09_Dataset_Splits_Sites_Et_FgRatio.png)

> **Important :** Toutes les comparaisons de taille utilisent la même base brute (**`409 468 928` octets**, sans en-têtes `.npy` de `128` octets) et tous les temps sont mesurés *end-to-end* sur CPU (compression, décompression et I/O disque inclus).

---

### 2. Évaluation du modèle INN (`LosslessINNAutoencoder`)

Le modèle INN (`13 896` paramètres, checkpoint `lossless_inn_train_subjects_epoch3_reproduced.pth` vérifié *EXACT MATCH*, `0,0597 MB`) transforme chaque image en `A_encoded` (`float32`, `32 768 B`) et `residual` (`int64`, `65 536 B`). Le résidu est converti sans perte en `uint32` (`32 768 B`) avant compression `.npz` (`np.savez_compressed`).

| Indicateur | Résultat |
|---|---|
| Images testées | 6 248 |
| Images identiques (strict IEEE-754 `uint32`) | 6 248 |
| Images différentes | 0 |
| Erreur maximale / MAE / MSE | 0,0 |
| Plage globale des résidus | `[0 ; 1 037 977 600]` (`0` dépassement `uint32`) |
| Taille originale (base brute) | 409 468 928 octets (`409,47 MB`) |
| Taille compressée (`.npz`) | 232 046 773 octets (`232,05 MB` / `221,30 MiB`) |
| Taille du modèle (`.pth`) | 0,0597 MB |
| Taille totale, modèle inclus | 232,11 MB |
| Réduction de stockage | **43,33 %** (`43,32 %` modèle inclus) |
| Rapport de compression | **1,7646:1** |
| Temps d'encodage *end-to-end* | `26,680 s` (`4,270 ms/img` : `9,113 s` neural + `17,568 s` `.npz`/I/O) |
| Temps de décodage *end-to-end* | `15,504 s` (`2,481 ms/img` : `9,435 s` neural + `6,068 s` `.npz`/I/O) |

![Décomposition du temps INN](Evaluation/Nouveaux_Graphiques/04_Decomposition_Temps_INN.png)
*Remarque :* sur l'image `IXI016_z105.npy`, `np.savez_compressed` appliqué directement à l'image originale occupe `33 897 B`, contre `36 640 B` pour la représentation INN (`-8,09 %`).

---

### 3. Comparaison globale : INN vs JPEG 2000 Lossless vs ZIP

JPEG 2000 Lossless (`glymur` / OpenJPEG) a été évalué en mode *byte-preserving* (`float32 → uint8`, `128×512`) et comparé à l'archivage standard **ZIP (`DEFLATED`, niveau 9)** sur les mêmes `6 248` images.

| Méthode | Taille (octets) | Taille (MB) | Ratio | Réduction | Modèle | Enc. (s) | Déc. (s) | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ZIP (`DEFLATED L9`)** | **212 447 205** | **212,45** | **1,9274:1** | **48,12 %** | — | **16,461** | **3,375** | **100 %** |
| INN (`uint32` + `.npz`) | 232 046 773 | 232,05 | 1,7646:1 | 43,33 %* | 0,060 MB | 26,680 | 15,504 | 100 % |
| JPEG 2000 Lossless (`glymur`) | 271 323 478 | 271,32 | 1,5092:1 | 33,74 % | — | 106,454 | 82,183 | 100 % |

*\*`43,32 %` en incluant les `0,060 MB` du modèle. Sur les `6 248` images, INN est plus petit que JPEG 2000 dans `100 %` des cas (`-39,28 MB` au total), `3,99×` plus rapide en encodage et `5,30×` en décodage.*

#### Visualisation des résultats

![Tailles totales comparées](Evaluation/Nouveaux_Graphiques/01_Tailles_Totales_INN_vs_Baselines.png)
![Réduction et ratio](Evaluation/Nouveaux_Graphiques/02_Reduction_Et_Ratio_Compression.png)
![Temps end-to-end CPU](Evaluation/Nouveaux_Graphiques/03_Temps_EndToEnd_CPU.png)
![Compromis vitesse vs compression](Evaluation/Nouveaux_Graphiques/05_Compromis_Vitesse_vs_Compression.png)
![Amortissement du coût du modèle INN](Evaluation/Nouveaux_Graphiques/06_Amortissement_Cout_Modele_INN.png)

---

### 4. Qualité visuelle et cas extrêmes (`split == 'test'`)

Sur les 6 coupes représentatives (`IXI016_z105`, `IXI020_z134`, `IXI079_z108`, `IXI137_z111`, `IXI354_z123`, `IXI644_z141`), les trois méthodes obtiennent : **`MAE = 0,0`**, **`MSE = 0,0`**, **`Erreur max = 0,0`**, **`PSNR = ∞`** et **`SSIM = 1,0`**.

![Comparaison visuelle et cartes d'erreur](Evaluation/Photos_Visuelles_IRM/07_Comparaison_Visuelle_Et_Erreurs_1_Slice.png)
![Grille 6 coupes IRM](Evaluation/Photos_Visuelles_IRM/08_Comparaison_Visuelle_6_Slices.png)
#### 4.1. Cas extrêmes observés sur les 6 248 images de test (base `65 536 B/image`)

| Rôle / Cas | Image | `fg_ratio` | Zéros réels | `INN` (`.npz`) | `JPEG 2000` | `DEFLATE L9` (payload) |
|---|---|---:|---:|---:|---:|---:|
| **Meilleure compression** | `IXI143_z175.npy` | `0,3986` | `57,23 %` | **`29 509 B`** (`-54,97 %`, `2,22×`) | **`33 672 B`** (`-48,62 %`) | **`26 127 B`** (`-60,13 %`) |
| **Image de référence** | `IXI016_z105.npy` | `0,4755` | `44,48 %` | `36 640 B` (`-44,09 %`) | `43 009 B` (`-34,37 %`) | `33 647 B` (`-48,66 %`) |
| **Pire cas INN / ZIP** | `IXI578_z106.npy` | `0,5876` | `39,82 %` | **`39 786 B`** (`-39,29 %`, `1,65×`) | `46 010 B` (`-29,79 %`) | **`36 600 B`** (`-44,15 %`) |
| **Pire cas JPEG 2000** | `IXI319_z115.npy` | `0,5367` | `39,71 %` | `39 205 B` (`-40,18 %`) | **`46 266 B`** (`-29,40 %`, `1,42×`) | `36 546 B` (`-44,24 %`) |
| **Max `fg_ratio` (test)** | `IXI309_z123.npy` | `0,6577` | `46,11 %` | `36 245 B` (`-44,69 %`) | `41 120 B` (`-37,26 %`) | `32 534 B` (`-50,36 %`) |

---

### 5. Conclusion et limites

- **100 % sans perte :** reconstruction exacte vérifiée bit-à-bit sur les `6 248` coupes de test (`88` patients indépendants).
- **INN vs JPEG 2000 *byte-preserving* :** INN domine nettement en stockage (`-43,33 %` contre `-33,74 %`, `100 %` de victoires par image) et en vitesse *end-to-end* (`3,99×` enc. / `5,30×` déc.).
- **ZIP (`DEFLATED`) en tête :** l'archivage classique ZIP reste plus compact (`-48,12 %`) et plus rapide (`16,46 s` / `3,38 s`), sans aucun poids à stocker.
- **Limites et perspectives :** évaluation sur `71` coupes centrales par patient (`87 181` coupes périphériques exclues), JPEG 2000 en mode *byte-preserving* `float32`, exécution CPU uniquement, et script `training_inn.py` non audité. Pistes futures : codage entropique appris (`ANS`/`rANS`) pour les résidus INN, compression 3D volumique et codecs médicaux natifs 16-bit (`JPEG-LS`, `HTJ2K`).

---

### 6. Fichiers d'évaluation produits

| Fichier / Dossier | Contenu |
|---|---|
| `Rapport_Resultats_Et_Discussion.pdf` | Version PDF complète des résultats, tableaux et figures |
| `Texte_Pour_Word_Overleaf.txt` | Texte français prêt à intégrer dans le rapport final |
| `Nouveaux_Graphiques/` | 6 graphiques comparatifs haute résolution (`300 DPI`) |
| `Photos_Visuelles_IRM/` | Comparaisons visuelles, cartes d'erreur et audit du dataset |
