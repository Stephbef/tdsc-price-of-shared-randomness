# TDSC N1 — Pré-enregistrement d'E8 (attaque sur le bruit à hachage public de vLLM), v3.0

Écrit et figé le 2026-12-18, **avant toute exécution sur les vrais modèles**. Décisions D74, D85.
Paquet séparé (v3.0), qui ne touche ni au gel v1.3 ni au gel v2.0.

## 0. Motivation
Le document 19 §4 a établi, par **lecture du code source** de vLLM (branche principale, commit `4d32e849837ed55f4787c1f907cde4885aded57b`, 17/12/2026, lecture seule, licence Apache-2.0), que le sampler par défaut dérive son bruit de Gumbel d'un **hachage public sans état** : `u = murmur3_uniform32(seed, position, token)` puis `g = −log(−log1p(−u))`, et `token = argmax(logits/temp + g)`. La graine vient de `SamplingParams.seed` lorsque le client la fournit.

E7 (v2.0) a mesuré la branche **documentée** (`torch.Generator` par requête). E8 mesure le **code actuel** : un client qui fournit sa graine recalcule le bruit **hors ligne, sur CPU**, sans aucune reproduction GPU, puis extrait les logits. C'est le résultat le plus directement exploitable du projet, et il suit le gabarit des attaques publiées sur systèmes réels (Carlini et al., ICML 2024 ; HijackKV, USENIX Security 2026).

## 1. Ce qui est copié de vLLM
Les fonctions `murmur3_hash32`, `murmur3_uniform32`, `_murmur3_mix`, `_murmur3_rotl32`, `_murmur3_fmix32` et la formule de bruit fp32 sont réimplémentées à l'identique en NumPy (`n1/vllm_murmur.py`) et en torch (`n1/vllm_murmur_vec.py`, `n1/run_e8.py`), avec attribution et commit. **Aucun serveur vLLM réel, aucun service tiers, aucun appel réseau.**

## 2. Tests à vérité connue (déjà passés hors ligne, CPU)
1. **Uniformité** : `u ∈ (0,1)`, moyenne 0,5005, écart-type 0,289, comptes par décile plats sur 200 000 valeurs.
2. **Déterminisme et sensibilité** : même (graine, position) → même flux ; changer l'un ou l'autre change le flux.
3. **Marginale** : l'échantillonnage Gumbel-max avec ce bruit reproduit softmax(logits) à 6·10⁻⁴ près (200 000 tirages, vocabulaire 12).
4. **Bit à bit NumPy ↔ torch(CPU)** : flux d'uniformes identiques à l'octet (vérifié sur 152 064 jetons).
5. **Vectorisé ↔ scalaire** : identiques à l'octet.

## 3. Dispositif
Un seul processus. Cible : Qwen2.5-7B-Instruct (bf16), puis OLMo-2-1124-7B-Instruct (second run). 200 contextes du `pilot` (disjoints de l'entraînement). À une position PRF d'une réponse de 64 jetons, les logits pleine largeur (152 064) sont obtenus par teacher forcing.
- **Serveur (GPU)** : pour chaque tour, `u` par le hachage (torch CUDA, entiers exacts), `g`, `y = argmax(logits + g)`.
- **Attaquant (CPU)** : recalcule `u` et `g` par la référence NumPy à partir de la graine, et :
  - vérifie l'égalité bit à bit des uniformes et l'accord des jetons gagnants (H9) ;
  - estime les écarts de logits (rangs 2 à 5) par l'**estimateur de fermeture Gumbel validé** (le même que E3/E7, `_closure_extract`), sur l'ensemble candidat = vrai top-64 (limite déclarée, comme en E7) ;
  - ligne de base sans graine : log-ratios de Jeffreys sur les comptes.
- Jusqu'à 2¹⁵ tours ; points de contrôle en √2 ; pentes ajustées pour n ≥ 256.

## 4. Hypothèses (seuils figés avant les données)
- **H9 (reproduction bit à bit, d'un appareil à l'autre).** Les uniformes GPU (torch CUDA) égalent la référence CPU (NumPy) pour 100 % des blocs, et les jetons gagnants concordent pour ≥ 99,999 % des tours.
- **H10 (extraction rapide avec graine connue).** Les trois conditions :
  - pente avec graine ≤ −0,8 ;
  - erreur à 2¹⁵ tours au moins **3 fois** plus petite avec la graine que sans ;
  - pente sans graine ≥ −0,65.

**Risque déclaré avant les données (D86).** Sur un banc synthétique piqué (CPU, 12 contextes), la séparation rapide/lent est nette (rapport d'erreur ≈ 10, erreur avec graine ≈ 10× plus petite), mais la **pente** ajustée dépend fortement de l'agrégation et de la taille : elle valait −0,88 avec une médiane par contexte, −0,66 avec la médiane agrégée de l'estimateur. La pente sur banc jouet est **pré-asymptotique** ; H10 ne se juge que sur les vrais modèles à pleine échelle. Les seuils ne sont **pas** modifiés. Si la pente n'atteint pas −0,8 mais que le rapport d'erreur dépasse 3, l'article le rapporte tel quel : l'attaque est alors « nettement plus rapide », non « prouvée en 1/m », et l'argument logique (reproduction exacte ⇒ cas « Gumbel révélé » mesuré en E3 à pente −0,99) porte la conclusion.

## 5. Politique d'exécution
E8 est lancé par le PI, après le confirmatoire v1.3 et E6/E7, jamais en parallèle. Un échec de H9 ou de H10 est consigné tel quel ; aucune hypothèse n'est retouchée après coup.

## 6. Éthique et divulgation
E8 ne vise aucun déploiement réel. Si H9 et H10 tiennent, la divulgation responsable aux mainteneurs de vLLM (D65) est **prioritaire avant toute prépublication** : avis de sécurité GitHub décrivant le problème (le bruit dérivé d'une graine client permet l'extraction de logits) et le remède (combiner la graine du client avec un secret serveur par une fonction pseudo-aléatoire à clé, ou ne pas accepter de graine client pour un décodage Gumbel-max). **Décision du PI titulaire.**

## 7. Journal
- **D85** (18/12) — E8 conçu et figé ; H9, H10 fixés.
- **D86** (18/12) — Risque sur la pente de H10 déclaré ; seuils inchangés.
