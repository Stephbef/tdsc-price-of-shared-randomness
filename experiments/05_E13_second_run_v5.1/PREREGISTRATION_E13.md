# TDSC N1 — Pré-enregistrement d'E13 (dernière expérience), v5.0

Écrit et figé le 2026-12-24, **avant toute exécution d'E13 sur les vrais modèles**. Décisions D139 à D148.
Paquet séparé (`TDSC_N1_E13`), qui ne touche à aucun gel antérieur (v1.3, v2.0, v3.1, v4.0).
E13 réunit ce que les documents 40 et 44 annonçaient sous les noms E10, E11, E12 et E13, plus un contrôle en pleine précision et deux repères (test standard, drafteur idéal). C'est la dernière expérience prévue avant la rédaction de la v2.0.

## 0. Questions
1. La part du gain du partage complet que garde SSG suit-elle 1 − α² (c'est-à-dire 1 − 1/prix²) à d'autres prix que ceux d'E9 ? (H12)
2. Le résultat d'E9 se reproduit-il sur des prompts neufs ? (H11r)
3. Le gain existe-t-il encore avec un échantillonnage tronqué (top-p 0,95) ? (H13)
4. Le taux de change exact 1/α (document 41, T3) se vérifie-t-il sur de vraies paires de modèles et des réponses de 128 jetons ? (H14)
5. Le coût d'extraction baisse-t-il de la même façon sur une deuxième famille de modèles ? (H15)
6. Le gain en jetons par tour reste-t-il un gain de débit quand on compte les temps mesurés et un délai réseau ? (H16)
7. Le petit biais observé dans E9 vient-il de la demi-précision ? (contrôle FP)
8. Que donnerait un drafteur idéal à chaque prix, sur les vraies lois de la cible ? (bras ID, descriptif)
9. Si un petit modèle OLMo-2 est présent : le gain existe-t-il dans une deuxième famille ? (H17, conditionnelle)

## 1. Dispositif commun (identique à E9, code repris et retesté)
- Textes de 128 jetons, fin de texte supprimée. bf16 sauf le bras FP.
- **Bruit emboîté.** Pour une liste décroissante α₁ > … > α_k : Z₁ positif α₁-stable, Z_j positif (α_j/α_{j−1})-stable, G de Gumbel, indépendants, par jeton et par position. Parties publiques `pub_j = Σ_{i≤j} α_i ln Z_i` ; bruit complet `W = pub_k + α_k G` (Gumbel standard). Jeton écrit `y = argmax(ln p + W)`. Sachant `pub_j`, sa loi est `softmax((ln p + pub_j)/α_j)`, c'est-à-dire SSG de paramètre α_j. Un seul texte sert toutes les règles : les écarts entre règles sont appariés.
- **Drafteur.** Score d'un jeton : `ln softmax(u·ln q + w·pub)` ; (u, w) ajustés par maximum de vraisemblance sur les textes de réglage (positions 16–31 et 80–95), par drafteur, règle et bras. Arbre : les 64 nœuds de plus grand score cumulé ; tailles N = 1, 8, 16, 32, 64. Un arbre à **chaque** position de chaque texte de test.
- **Vérification.** Un tour accepte les nœuds de l'arbre qui sont sur la suite écrite, puis la cible ajoute un jeton. La sortie ne dépend jamais du drafteur. Jetons par tour = jetons écrits / tours, en enchaînant les tours depuis la position 0. Gain = rapport à `none`, moins 1.
- **Intervalles.** Bootstrap par percentiles sur les textes, 2 000 rééchantillonnages, mêmes textes rééchantillonnés pour toutes les règles et pour les deux drafteurs d'un bras, graine fixée dans le code.
- **Bruit.** Nouvelle clé `keys.e13`, jamais utilisée. X12 reprend les clés figées d'E6.

## 2. Bras

| Bras | Cible | Drafteurs | T | Troncature | Prix (1/α) | Test | Réglage |
|---|---|---|---|---|---|---|---|
| A10 | Qwen2.5-7B | 0.5B (`d1`), 1.5B (`d2`) | 1,0 | non | 1,25 ; 1,54 ; 2 ; 2,86 ; 5 ; 10 | `human_confirm[0:500]` | `attacker_confirm[0:200]` |
| A07 | Qwen2.5-7B | `d1`, `d2` | 0,7 | non | les mêmes | `human_confirm[500:1000]` | `attacker_confirm[200:400]` |
| TP | Qwen2.5-7B | `d1`, `d2` | 1,0 | top-p 0,95 | 2 ; 5 | `human_pilot[0:300]` | `pilot[100:300]` |
| FP | Qwen2.5-7B, **fp32** | `d1`, `d2`, fp32 | 1,0 | non | 2 ; 5 | les 64 premiers textes d'A10 | celui d'A10 |
| ID | Qwen2.5-7B | **la cible elle-même** | 1,0 | non | 2 ; 5 ; 10 | les 100 premiers textes d'A10 | aucun |
| OL (si présent) | OLMo-2-1124-7B | OLMo-2-0425-1B-Instruct (`od`) | 1,0 | non | 2 ; 5 | `confirm[0:300]` | `attacker_confirm[0:200]` |

Les α valent 0,8 ; 0,65 ; 0,5 ; 0,35 ; 0,2 ; 0,1. Chaque bras compare aussi `none` (prix 1) et `full` (prix infini).
- **Prompts.** Les instructions de `human_confirm` et `human_pilot` n'ont jamais servi de prompts de génération dans le projet. Les prompts de réglage ont déjà servi ; les textes et le bruit sont nouveaux. Le test rapide utilise d'autres prompts (`test`, `attacker_pilot`, `pilot[0:32]`).
- **TP.** La cible tronque sa loi au plus petit ensemble de jetons de masse ≥ 0,95 et la renormalise ; le jeton écrit est `argmax(ln p_tronquée + W)`. Le drafteur n'est pas tronqué ; son score est réglé sur des textes écrits avec la troncature.
- **FP.** Mêmes textes, même bruit et même réglage qu'A10 ; seuls les calculs de la cible (un jeton) et des drafteurs (arbres) sont refaits en pleine précision. Les écarts avec A10 sur ces 64 textes mesurent l'effet de la demi-précision.
- **ID, drafteur idéal.** La cible sert de drafteur sur ses propres textes (ceux d'A10, même bruit). Rien n'est ajusté : son meilleur score est connu, `ln p` sans partage, `(ln p + pub)/α` sous SSG, et le jeton écrit lui-même quand tout est partagé (score `100·(ln p + W)`). Avec ces scores, le score cumulé d'un nœud est la probabilité que la suite écrite passe par lui ; garder les N nœuds de plus grand score maximise donc le nombre attendu de jetons acceptés pour un arbre de N nœuds (à la demi-précision près). Ce bras montre ce que chaque prix permet au mieux, sur de vraies lois ; il sert de repère aux bornes T2 et T5 et à la règle 1 − α², dont une simulation dit qu'elle ne vaut pas pour un drafteur idéal. Bras secondaire : s'il échoue au test rapide, il est retiré et le reste tourne.
- **OL.** Bras facultatif : il ne tourne que si un dossier dont le nom contient `OLMo-2-0425-1B-Instruct` est dans `B3_run/models`, si son tokenizer est identique à celui d'OLMo-2-1124-7B et si le contrôle du masque passe. Sinon il est sauté et consigné ; le reste tourne.

## 3. Mesures ajoutées à E9
- **Un jeton (exact), par position** : comme E9a, plus l'indice de Gini de la cible à chaque position, la taille du support, et les deux divergences de l'identité T3 : D(P‖Q) et D(P_S‖Q_S) pour chaque prix et chaque drafteur (Q : loi du drafteur à la même température ; non calculé dans TP).
- **STD, référence qui croit le drafteur (non robuste).** Bras A10, A07 et OL. À 14 départs par texte (positions 0, 8, …, 104), le drafteur tire une chaîne de 16 jetons selon sa propre loi q ; le test standard accepte le jeton i avec probabilité min(1, p_i/q_i) et s'arrête au premier refus. Le nombre attendu de jetons acceptés sachant la chaîne, Σ_k Π_{i≤k} min(1, p_i/q_i), est calculé exactement (aucune pièce tirée). Comparé, aux mêmes départs, aux règles robustes avec un arbre de même nombre de jetons vérifiés (8 et 16). Aucune hypothèse : c'est une référence.
- **TIM, temps mesurés** sur la carte (lot de 1, médiane de 5 répétitions sur 8 contextes de 64 jetons) : un passage de N = 1, 8, 16, 32, 64 jetons nouveaux sur un contexte en cache, pour la cible et les deux drafteurs ; le tirage du bruit public d'une position.
- **X12, coût d'extraction (code d'E6b inchangé).** Sur Qwen2.5-7B et sur OLMo-2-1124-7B : 300 contextes (`pilot[0:300]`, une position par prompt, loi réduite aux 64 jetons les plus probables plus une queue, construits comme dans E6a), 65 536 tours simulés par contexte, α = 1 ; 0,5 ; 0,2 ; 0,1 ; 0,05, plus Gumbel et tirage au sort. Nombre de tours pour que l'erreur médiane sur les 4 premiers écarts de logits passe sous ε.

## 4. Hypothèses (seuils figés avant les données)
**H11r — réplication de H11.** Bras A10, mêmes seuils qu'E9 : pour au moins un drafteur, à N = 32 et 64 à la fois, gain de `ssg0.2` ≥ +5 %, borne basse de l'intervalle à 95 % > 0, et gain ≥ 0,8 × gain de `full`. Le résultat « pour chaque drafteur » est rapporté à côté.

**H12 — frontière des prix.** Part gardée par SSG = (moyenne sur N = 8, 16, 32, 64 du gain de la règle) / (même moyenne pour `full`), calculée pour chacune des quatre conditions (A10 et A07, `d1` et `d2`), puis moyennée sur les quatre. Pour **chacun des quatre prix nouveaux**, cette moyenne est à **± 0,04** de 1 − α² :

| α | 0,8 | 0,65 | 0,35 | 0,1 |
|---|---|---|---|---|
| Prix | 1,25 | 1,54 | 2,86 | 10 |
| Prédiction 1 − α² | 0,360 | 0,578 | 0,878 | 0,990 |

Les prix 2 et 5 (prédictions 0,75 et 0,96 ; E9 : 0,755 et 0,963) sont rapportés comme réplication, hors hypothèse. H12 tient si les quatre écarts sont dans la tolérance. Si une condition manque, H12 est indéterminée.

**H13 — troncature.** Bras TP, N = 32 : pour au moins un drafteur, borne basse de l'intervalle du gain de `ssg0.2` > 0 et gain ≥ 0,8 × gain de `full`.

**H14 — taux de change.** Pour chaque prix, le rapport [somme des D(P_S‖Q_S)] / [somme des D(P‖Q) / α], sommes prises sur toutes les positions des textes de test des quatre conditions d'A10 et A07, est dans **[0,95 ; 1,05]**. Les rapports par condition, leurs intervalles et leurs z sont rapportés. Un échec signifie une erreur de code, de bruit ou de preuve, à trouver avant toute rédaction.

**H15 — deuxième famille, côté prix.** Rapport de coût = tours du tirage privé / tours sous SSG, à la précision ε. Pour α = 0,5 et α = 0,2, le rapport d'OLMo est à **± 25 %** de celui de Qwen **mesuré dans la même exécution**, à ε = 0,1. Si le tirage privé ou SSG n'atteint pas 0,1 dans une des deux familles, on prend la première précision atteinte par tous dans la liste 0,1 ; 0,15 ; 0,2 ; 0,3 ; si aucune ne l'est, H15 est indéterminée. Les valeurs archivées d'E6b (1,98 et 4,31 ; 200 contextes, 32 768 tours) et les intervalles bootstrap sur les contextes sont rapportés à côté.

**H16 — débit, par un modèle.** Temps d'un tour avec un arbre de N nœuds = N × (un pas du drafteur) + (un passage de la cible sur N jetons) + 2 × délai réseau + (bruit public) × jetons du tour, ce dernier terme pour les règles qui partagent du bruit. Débit = jetons par tour (mesurés, bras A10) / temps du tour, à la meilleure taille N de chaque règle. À **50 ms** de délai aller, le gain de débit de `ssg0.2` sur `none` a une borne basse à 95 % > 0, pour les deux drafteurs. Sont rapportés pour 0, 10, 25, 50, 100, 200 et 300 ms : débits, meilleures tailles, gains, temps de cible par jeton écrit, et le débit de la cible seule (un pas par jeton).

**Contrôle FP.** Sur les 64 textes, pour `ssg0.2` et `full`, à N = 32 et 64, pour les deux drafteurs : |gain en fp32 − gain en bf16| ≤ **1 point de pourcentage**. Sont rapportés : la part des départs dont le compte change, et le contrôle « premier nœud de l'arbre contre probabilité exacte » en fp32.

**H17 — deuxième famille, côté vitesse (seulement si le bras OL tourne).** N = 32 : borne basse de l'intervalle du gain de `ssg0.2` > 0 et gain ≥ 0,8 × gain de `full`.

**Rapportés sans seuil** : le bras ID en entier (jetons par tour, part gardée, budget) ; tout le tableau jetons par tour de chaque bras ; la part gardée par taille d'arbre ; les appels à la cible évités ; (u, w) ; le tableau à un jeton ; la référence STD ; le budget T5 exact (moyenne, sur les départs qui ne peuvent pas atteindre la fin du texte, de Σ −ln(1 − g_i/prix) sur les positions acceptées, contre 2 + ln N) ; E‖P_S‖² = 1 − α·Gini ; l'accord entre loi recalculée et jeton écrit.

## 5. Tests à vérité connue (passés sur CPU le 24/12 ; les dix premiers sont rejoués au lancement, avant tout calcul sur carte)
1. Générateur pseudo-aléatoire : égalité exacte avec la référence Python.
2. Bruit emboîté, pour les deux listes de prix : loi du jeton écrit et lois conditionnelles (z ≤ 2,8 sur 64 000 tirages) ; E‖P_S‖² = 1 − α·Gini à 0,001 près.
3. Réglage : (u, w) connus retrouvés à 3,1 % près.
4. Arbres par lots avec cache et masque = recherche naïve, sur 112 arbres d'un petit Qwen2 aléatoire et 28 d'un petit OLMo-2 aléatoire : aucune différence (deux tolérées au lancement, pour un quasi ex æquo numérique) ; lois avec cache et masque = passage simple, avec contrôle négatif.
5. La cible comme son propre drafteur, tout partagé : tout est accepté.
6. Compteur de tours.
7. Troncature top-p : cas calculés à la main, invariance par permutation.
8. Identité T3 sur des lois synthétiques, six prix : z entre −0,8 et +0,1 ; identité de l'auto-accord : |z| ≤ 1,4.
9. Cible tronquée : toutes les statistiques finies, jeton écrit toujours dans l'ensemble gardé.
10. Test standard : formule fermée = simulation avec pièces (20 000 chaînes).
11. Avant le lancement sur carte : contrôle du masque sur les **vrais drafteurs** de chaque bras ; un échec arrête tout (bras OL : le bras est sauté).

Contrôles faits sur CPU avec de petits modèles et non rejoués sur le serveur (`devtests/`) : le code d'analyse d'E13 appliqué aux données brutes d'E9 redonne les chiffres du document 44 ; jetons écrits = argmax(loi + bruit) par passages simples, bras A10, TP et OL ; bras ID en pleine précision, tout partagé : tout est accepté, et son premier nœud égale la valeur exacte d'un drafteur idéal ; nombre attendu du test standard recalculé pas à pas ; les tirages du drafteur suivent q ; contextes de X12 identiques à ceux que construit le code d'E6a ; budget et débit recalculés à la main ; statistiques à un jeton égales à celles du code d'E9 ; taille réelle du vocabulaire (151 643 jetons) ; deux processus, bf16 puis fp32 ; échec injecté puis reprise ; arrêt brutal puis reprise, résultats identiques ; modèle facultatif absent ; tokenizer différent ; échec de l'analyse finale.

## 6. Déclaré avant les données
- **H12 teste une régularité vue après coup dans E9** (deux prix, quatre conditions). Une simulation la retrouve pour un drafteur de qualité comparable, pas pour un drafteur idéal (0,24 au lieu de 0,36 à α = 0,8) ni pour un drafteur très faible (0,40). Ce n'est pas une loi : H12 dit seulement si elle décrit ces deux drafteurs. Si H12 échoue, l'article montre la courbe mesurée et n'énonce pas la règle.
- **Écarts par rapport aux documents 40 et 44.** (i) E10 devient un modèle de débit fondé sur des temps mesurés, sans système réel ni réseau réel ; le drafteur y avance d'un nœud à la fois, ce qui lui est défavorable. Le critère « gain positif dès 50 ms » est gardé. (ii) E11 est mesurée position par position sur les textes de test, avec un rapport regroupé par prix ; la tolérance de 5 % est gardée. (iii) H15 compare OLMo à Qwen dans la même exécution, avec 300 contextes et 65 536 tours au lieu de 200 et 32 768, parce que le tirage privé n'atteignait ε = 0,1 qu'à 30 284 tours sur Qwen et que le rapport lu à une seule précision est bruité (sur l'archive d'E6b : 1,41 à 1,98 selon ε pour α = 0,5). La tolérance de 25 % est gardée. (iv) Le contrôle en pleine précision porte sur 64 textes d'A10 et non 50 textes nouveaux. (v) La liste des prix et les prédictions sont celles du document 44.
- **Pas de correction pour comparaisons multiples.** Sept hypothèses et un contrôle ; tout est rapporté, succès et échecs.
- **Le drafteur n'est pas optimal** (famille à deux paramètres), et dans TP il ne connaît pas la troncature.
- **Bras OL.** Les prompts sont mis en forme par le tokenizer de la cible (OLMo-2-1124-7B). D'après sa fiche, le modèle 1B attend un format sans jeton de début ; il reçoit donc un format pour lequel il n'a pas été entraîné, ce qui peut le desservir. La sortie n'en dépend pas.
- **STD compare des objets différents** : une chaîne tirée au hasard et un arbre déterministe, à nombre égal de jetons vérifiés. Le test standard n'a pas de garantie face à un drafteur qui ment sur ses probabilités ; il sert de repère.
- **Débit** : c'est un modèle. Aucun temps de bout en bout n'est mesuré. Les temps viennent d'une seule carte, en lot de 1, avec la bibliothèque transformers.
- **Portée.** Deux familles pour le prix (X12) ; une seule pour la vitesse, sauf si le bras OL tourne. Textes de 128 jetons, un jeu de prompts. top-p 0,95 seulement, à température 1,0.
- **bf16.** Les lois recalculées diffèrent légèrement de celles de la génération ; le bras FP quantifie l'effet sur les gains.
- **Fin de texte.** Un tour qui atteint le 128ᵉ jeton est tronqué (pénalise un peu les règles qui acceptent le plus). STD et sa comparaison n'utilisent que des départs sans effet de bord.

## 7. Politique d'exécution
E13 est lancée par le PI, une seule fois, par `bash tdsc/run_tdsc_n1_e13.sh e13`. Le lanceur vérifie son contenu, rejoue les tests, contrôle les vrais drafteurs, fait un test rapide de **toutes** les tâches sur d'autres prompts, affiche la durée prévue, puis lance le calcul sur les deux cartes. Un échec du test rapide dans A10 ou A07 arrête tout ; un échec dans un autre bras retire ce bras (et ceux qui lisent ses résultats), et c'est consigné. Dans le calcul complet, l'échec d'une tâche n'arrête que les tâches qui lisent ses résultats. En cas de coupure, la même commande reprend. L'analyse finale est faite section par section ; une section en erreur est consignée et n'arrête pas les autres ; l'analyse se refait hors serveur à partir de l'archive, qui contient aussi le journal du lanceur. Aucun seuil n'est retouché après coup. Tout échec est consigné tel quel.

## 8. Éthique
Aucun système tiers, aucun réseau. X12 est la simulation d'E6b, sur des lois de modèles publics, sans procédure nouvelle. Les autres bras mesurent une vitesse.

## 9. Journal
- **D139** (24/12) — Recentrage de l'article accepté par le PI (D125).
- **D140** (24/12) — E13 acceptée par le PI, comme dernière expérience.
- **D141** (24/12) — E13 réunit E10, E11, E12 et les deux contrôles du document 44 dans un seul lancement.
- **D142** (24/12) — H12 et ses prédictions figées (document 44, §9), tolérance ± 0,04.
- **D143** (24/12) — H15 : comparaison dans la même exécution, 300 contextes, 65 536 tours ; écart déclaré au §6.
- **D144** (24/12) — H16 : modèle de débit, hypothèses de temps déclarées au §4.
- **D145** (24/12) — Contrôle FP sur les textes d'A10, seuil 1 point.
- **D146** (24/12) — Bras OL facultatif et H17 conditionnelle ; le téléchargement reste la décision D127 du PI.
- **D147** (24/12) — Robustesse du lanceur après l'incident d'E9 (D138) : analyse protégée, journal du lanceur dans l'archive, échecs isolés par tâche.
- **D148** (24/12) — Bras ID (drafteur idéal), descriptif, sans seuil.
