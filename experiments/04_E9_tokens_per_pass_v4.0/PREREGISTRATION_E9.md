# TDSC N1 — Pré-enregistrement d'E9 (partage du bruit d'échantillonnage avec de vrais drafteurs), v4.0

Écrit et figé le 2026-12-24, **avant toute exécution sur les vrais modèles**. Décisions D126, D131, D132.
Paquet séparé (`TDSC_N1_E9`), qui ne touche à aucun gel antérieur (v1.3, v2.0, v3.1).

## 0. Question
Avec de vrais drafteurs, que gagne la règle SSG en jetons par tour de vérification par rapport à « rien de partagé », et quelle part du gain du partage complet garde-t-elle ? SSG de paramètre α a un prix fini 1/α (document 41, T3) ; le partage complet a un prix infini.

## 1. Dispositif
- **Cible** : Qwen2.5-7B-Instruct. **Drafteurs** : Qwen2.5-0.5B-Instruct (`d1`) et Qwen2.5-1.5B-Instruct (`d2`). bf16. Aucun téléchargement.
- **Températures** : 1,0 (principale) et 0,7 (secondaire). Une carte par température.
- **Textes** : 128 jetons, fin de texte supprimée, comme dans E1 à E8. Par température, 500 textes de test et 200 textes de réglage, sur des prompts disjoints :

| Température | Test | Réglage |
|---|---|---|
| 1,0 | `confirm[0:500]` | `attacker_confirm[0:200]` |
| 0,7 | `confirm[500:1000]` | `attacker_confirm[200:400]` |

  Ces prompts ont déjà servi d'entrées à E1–E4 ; les textes et le bruit d'E9 sont nouveaux. Le test rapide qui précède le lancement utilise d'autres prompts (`pilot[0:64]`, `attacker_pilot[0:64]`).
- **Règles comparées**, avec leur prix : `none` (rien de partagé, prix 1), `ssg0.5` (prix 2), `ssg0.2` (prix 5), `full` (tout le bruit partagé, prix infini).
- **Un seul texte pour toutes les règles (bruit emboîté).** Par jeton du vocabulaire et par position : Z₁ positif 0,5-stable, Z₂ positif 0,4-stable, G de Gumbel, indépendants. Parties publiques : `pub₁ = 0,5 ln Z₁` (SSG 0,5), `pub₂ = pub₁ + 0,2 ln Z₂` (SSG 0,2), `W = pub₂ + 0,2 G` (partage complet ; W est un bruit de Gumbel standard). Le jeton écrit est `y = argmax(ln p + W)`. Sa loi est p ; sachant `pub_j`, elle est `softmax((ln p + pub_j)/α_j)`, c'est-à-dire exactement SSG. Les quatre règles sont donc évaluées sur les mêmes textes, et leurs écarts sont appariés.
- **Drafteur.** Score d'un jeton enfant : `ln softmax(u·ln q + w·pub)`, où q est la loi du drafteur et pub la partie publique de la position (rien pour `none`). Les deux nombres (u, w) sont ajustés par maximum de vraisemblance sur les textes de réglage (positions 16–31 et 80–95, soit 6 400 positions), séparément pour chaque drafteur, règle et température. Arbre : les 64 nœuds de plus grand score cumulé (recherche « meilleur d'abord », exacte) ; les N premiers donnent l'arbre de taille N, pour N = 1, 8, 16, 32, 64. Même procédure pour toutes les règles.
- **Vérification.** Un tour qui part de la position t accepte m jetons : le nombre de nœuds de l'arbre qui sont sur la suite réellement écrite. La cible ajoute ensuite un jeton. La sortie ne dépend jamais du drafteur.
- **E9b, mesure principale.** Un arbre est construit à **chaque** position de chaque texte de test (64 000 départs par température, drafteur et règle). Le nombre de tours nécessaire pour écrire un texte s'obtient en enchaînant les tours depuis la position 0. **Jetons par tour = jetons écrits / tours, sur les 500 textes.** Gain d'une règle = son rapport à `none`, moins 1.
- **E9a, un seul jeton (exact).** Pour chaque position : probabilité exacte que le meilleur jeton proposé (ou l'un des k meilleurs, k = 1, 2, 4, 8) soit accepté, pour chaque règle, avec le drafteur réel et avec un drafteur idéal. Sont aussi rapportés, sans partage : la plus grande probabilité de la cible, l'acceptation du test standard Σ min(p, q) et celle d'un tirage indépendant Σ p·q (décision D123).
- **Intervalles.** Bootstrap par percentiles sur les textes, 2 000 rééchantillonnages, mêmes textes pour toutes les règles, graine fixée dans le code.

## 2. Tests à vérité connue (passés sur CPU le 24/12, rejoués au lancement avant tout calcul sur carte)
1. Générateur pseudo-aléatoire : égalité exacte avec la référence Python.
2. Bruit emboîté : loi du jeton écrit et lois conditionnelles sachant chaque partie publique (z ≤ 2,0 sur 64 000 tirages) ; E‖P_S‖² = 1 − α·Gini à 0,001 près.
3. Réglage : (u, w) connus retrouvés à 3,1 % près.
4. Arbres par lots avec cache et masque d'attention = recherche « meilleur d'abord » naïve sans cache, sur 56 arbres d'un petit modèle aléatoire : aucune différence (au lancement, deux différences au plus sont tolérées, pour un quasi ex æquo numérique sur une autre machine). Les lois calculées avec cache et masque égalent celles d'un passage simple (écart ≤ 10⁻⁶), et diffèrent quand on retire un jeton de contexte (contrôle négatif).
5. Bout en bout : la cible comme son propre drafteur, tout le bruit partagé, score très net : tous les jetons proposés sont acceptés (0 écart).
6. Avant le lancement sur carte, le contrôle 4 (lois avec cache et masque contre passage simple, avec contrôle négatif) est refait sur les **vrais drafteurs** ; un échec arrête tout.

Contrôles internes rapportés avec les résultats : le premier nœud de l'arbre contre la probabilité exacte d'E9a (z par règle) ; E‖P_S‖² = 1 − α·Gini sur les vraies lois ; accord entre la loi recalculée et le jeton écrit.

## 3. Hypothèse (seuils figés avant les données)
**H11.** À température 1,0, pour **au moins un** des deux drafteurs, et pour **N = 32 et N = 64 à la fois** :
- (c1) gain de `ssg0.2` en jetons par tour ≥ **+5 %** ;
- (c2) borne basse de son intervalle à 95 % **> 0** ;
- (c3) gain de `ssg0.2` ≥ **0,8 ×** gain de `full`.

Ce sont les seuils annoncés dans le document 40 (§6), inchangés. Les trois conditions doivent tenir pour le même drafteur. Si un drafteur manque et que l'autre échoue, H11 reste indéterminée.

**Résultats secondaires, sans seuil, tous rapportés** : température 0,7 ; N = 1, 8, 16 ; `ssg0.5` ; jetons acceptés par départ ; tableau E9a ; valeurs de (u, w).

## 4. Déclaré avant les données
- **Écarts par rapport à l'esquisse du document 40.** (i) Un arbre à chaque position (64 000 départs) au lieu de 2 000 contextes. (ii) Pour les arbres, acceptations réalisées et non espérance exacte ; l'espérance exacte reste calculée pour un jeton (E9a). (iii) Grâce au bruit emboîté, le décompte de bout en bout sort des mêmes données pour toutes les règles et toutes les tailles : il n'y a plus de contrôle séparé sur 200 textes. (iv) 200 textes de réglage par température, communs à toutes les règles. Ces choix ont été faits avant toute donnée réelle.
- **Le pilote du 23/12** (petits modèles entraînés ici, drafteurs en partie artificiels) donnait +9 à +18 % pour SSG au prix 5. Rien ne garantit que les vrais modèles le confirment.
- **Le drafteur n'est pas optimal.** Son score est une famille à deux paramètres. Les gains mesurés sont ceux de ce drafteur ; un meilleur usage du bruit public pourrait faire mieux.
- **Deux drafteurs, pas de correction pour comparaisons multiples.** Tous les résultats sont rapportés.
- **Portée.** Une famille de modèles, un jeu de prompts, textes de 128 jetons, jetons par tour et non débit réel (objet d'E10).
- **Référence sans partage.** `none` est la vérification par égalité de jetons, la seule dont la sortie ne dépend pas du drafteur quand rien n'est partagé (document 41, T1). Le test standard, qui croit les probabilités déclarées par le drafteur, n'est mesuré que sur un jeton (E9a).
- **bf16.** Les lois recalculées diffèrent légèrement de celles de la génération ; l'accord est rapporté.
- **Fin de texte.** Un tour qui atteint le 128ᵉ jeton est tronqué. Cela pénalise un peu les règles qui acceptent le plus, donc les gains.
- **Bruit.** Toutes les valeurs aléatoires viennent de la clé `keys.e9` de `configs/base.json`, fixée avant les données.

## 5. Politique d'exécution
E9 est lancée par le PI, une seule fois, par `bash tdsc/run_tdsc_n1_e9.sh e9`. Le lanceur rejoue les tests, vérifie les vrais drafteurs, fait un test rapide sur d'autres prompts, affiche la durée prévue, puis lance le calcul. En cas de coupure, la même commande reprend. Un échec de H11 est consigné tel quel ; aucun seuil n'est retouché après coup. Si H11 échoue, la conclusion du document 40 s'applique : on garde la théorie et l'article conclut « entre parties qui ne se font pas confiance, ne partagez pas ».

## 6. Éthique
Aucun système tiers, aucun réseau, aucune attaque : E9 mesure une vitesse.

## 7. Journal
- **D126** — E9 d'abord et seule (paquet demandé par le PI le 24/12).
- **D131** (24/12) — Dispositif figé : bruit emboîté, arbre à chaque position, écarts appariés.
- **D132** (24/12) — H11 et ses seuils figés, identiques à ceux du document 40.
