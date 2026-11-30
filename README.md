# CFR Lab — agent adaptatif par théorie des jeux

Prototype de recherche : un agent pour jeux à information imparfaite qui joue une stratégie
d'**équilibre de Nash** calculée par *Counterfactual Regret Minimization* (CFR), puis **modélise
son adversaire** et exploite ses habitudes sans devenir lui-même exploitable.
Projet personnel (2026), réalisé avec l'assistance d'une IA.

## Contenu
| Dossier | Contenu |
|---|---|
| `python/cfrlab/` | Jeux (`games.py`), solveurs CFR / CFR+ / DCFR / Monte Carlo CFR (`solvers.py`), meilleure réponse et exploitabilité (`evaluate.py`), modélisation d'adversaire et adaptation (`adapt.py`) |
| `python/experiments/` | Expériences 1 à 5b : convergence, comparaison des variantes, modélisation, frontière gain/risque, robustesse, mode difficulté |
| `python/tests/` | Tests unitaires et vérification croisée des règles |
| `luau/` | Portage Luau : CFR+ sur Kuhn poker, micro-benchmarks |
| `luau/dice-duel/` | Bot complet pour *Dice Duel* (duel de dés menteurs) : règles, solveur, modèle d'adversaire, agent, stratégie précalculée |

## Approche
1. **Équilibre** — Discounted CFR (DCFR) calcule une stratégie d'équilibre ; l'exploitabilité
   exacte sert de mesure de qualité.
2. **Modèle d'adversaire** — comptages de Dirichlet ancrés sur l'équilibre, tests statistiques
   (Hoeffding) pour ne réagir qu'à des écarts confirmés.
3. **Exploitation sûre** — *Restricted Nash Response* : l'agent exploite le modèle tout en gardant
   un risque certifié borné.
4. **Mode difficulté** — l'agent peut viser une perte moyenne donnée contre un joueur humain.

## Quelques résultats mesurés
- DCFR et CFR+ convergent nettement plus vite que CFR « vanilla » (Dice Duel à 4 faces :
  exploitabilité ~10⁻⁷ contre 2×10⁻³ à budget égal).
- En Luau : équilibre Dice Duel 4 faces en ~1,7 s, certificat d'exploitabilité exact en 15 ms.
- Contre un joueur trop crédule, le mode « max » gagne +0,4 à +0,5 point par partie pour un
  risque certifié quasi nul.

## Lancer
```sh
cd python
python -m pytest tests/
python experiments/exp01_convergence.py
```
Code Luau : exécutable avec [Luau](https://github.com/luau-lang/luau) (`luau luau/kuhn_cfr.luau`).
