# EGT-GA — Algorithme génétique piloté par un jeu évolutionnaire

Projet du module *Théorie des jeux* (M2). Un algorithme génétique (GA) répartit ses
descendants entre K = 4 opérateurs de variation. La répartition est l'état d'un
**jeu de population** : les stratégies sont les opérateurs, les gains viennent d'un
**tournoi de rangs** entre descendants, et la mise à jour suit la **dynamique du
réplicateur–mutateur**. La note de cadrage est dans `Note_de_cadrage_EGT-GA.pdf`.

## Correspondance avec le sujet

| Exigence du sujet | Où |
|---|---|
| Module algorithme de base | `egt_ga/core/` : `ga.py` (moteur), `allocation.py`, `controllers.py` (références sans jeu) |
| Module jeu (joueurs, stratégies, gains, mise à jour) | `egt_ga/game/` : `payoffs.py` (formules 2–3), `dynamics.py` (formule 5), `analysis.py` (matrice A, Nash, ε) |
| Module problèmes (≥ 2 familles) | `egt_ga/problems/` : `tsp.py` (TSPLIB), `continuous.py` (Sphere, Rosenbrock, Rastrigin, Ackley décalées) |
| Module expériences | `egt_ga/experiments/` : `run.py` (campagnes), `stats.py` (Partie E), `plots.py` (Partie F) |
| 30 exécutions, meilleur / moyenne / écart-type / taux de succès / vitesse / temps | `stats.py` → `results/<campagne>/tables/summary.*` |
| Test statistique | Wilcoxon–Mann–Whitney + correction de Holm + effet Â12, Friedman + rangs moyens |
| Sensibilité aux paramètres | `configs/sensitivity.json` (grille w × μ) |
| Courbes de convergence moyennes, évolution des quantités du jeu | `plots.py` : `convergence`, `shares`, `exploitability`, `payoff_matrix_*` |

## Le jeu en bref

* δ_j = max(0, f(meilleur parent) − f(enfant)) : amélioration du descendant j.
* u_j = rang moyen normalisé de δ_j parmi les λ descendants de la génération, dans [0, 1], moyenne exactement 1/2 (jeu symétrique à somme constante).
* π_k = moyenne des u_j des descendants de l'opérateur k.
* φ_k = 1 − w + w π_k ; x_k(t+1) = (1 − μ) x_k φ_k / Σ_l x_l φ_l + μ / K.
* n_k = arrondi(λ x_k) par la méthode des plus forts restes.
* Mesures du jeu : matrice empirique A (par phase), mélange de Nash (programme linéaire), ε(t) = max_k π_k − 1/2.

## Installation et exécution

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt    # Windows ; bin/python sous Linux
.venv/Scripts/python -m pytest -q                            # 36 tests

# campagnes (reprises automatiquement si interrompues)
.venv/Scripts/python -m egt_ga.experiments.run configs/pilot.json        # calibration
.venv/Scripts/python -m egt_ga.experiments.run configs/main.json         # campagne principale
.venv/Scripts/python -m egt_ga.experiments.run configs/sensitivity.json

# tableaux et figures
.venv/Scripts/python -m egt_ga.experiments.stats results/main --ref EGT-GA
.venv/Scripts/python -m egt_ga.experiments.plots results/main --ref EGT-GA
```

Dépendances : NumPy (tout le calcul) ; SciPy (tests de Wilcoxon et de Friedman, programme
linéaire du mélange de Nash) ; Matplotlib (figures) ; pytest (tests uniquement).
Python ≥ 3.8.

## Protocole

* Même moteur, même budget, mêmes graines pour tous les algorithmes : seule la règle
  d'allocation change. Graine de l'exécution r sur le problème p :
  `SeedSequence(seed, spawn_key=(crc32(p), r))`, d'où les mêmes populations initiales
  pour tous les algorithmes (nombres aléatoires communs).
* N = λ = 100, tournoi binaire, remplacement (N + λ) sans doublons.
* Algorithmes : **EGT-GA** (w = 0,5, μ = 0,05), GA-U (uniforme), GA-PM (Probability Matching)
  et GA-AP (Adaptive Pursuit). PM et AP reçoivent les mêmes gains u_j et le même plancher μ/K
  que EGT-GA : un écart en faveur d'EGT-GA vient donc de la dynamique du jeu, pas de
  l'information reçue.
* Problèmes : TSP berlin52, kroA100, ch130, pcb442 (budget 100·n) ; Rosenbrock, Rastrigin,
  Ackley décalées en dimension 30 (budget 10⁴·D).

## Décisions prises pendant l'implémentation (et pourquoi)

Les paramètres provisoires de la note ont été fixés par des essais pilotes
(`configs/pilot.json`) sur des instances **absentes de la campagne principale** (eil76,
Rosenbrock-10D, Ackley-10D), pour ne pas régler l'algorithme sur les instances de test.

1. **w = 0,5 et μ = 0,05** (au lieu de 0,3 et 0,1). Avec μ = 0,1, la mutation ramène 10 %
   des parts vers l'uniforme à chaque génération alors que la sélection n'en déplace que
   ~1,5 % : le jeu restait collé à l'uniforme. (0,5 ; 0,05) obtient le meilleur rang moyen
   du pilote. μ = 0,05 est aussi la plus petite valeur testée qui garantit au moins un
   descendant par opérateur à chaque génération (λμ/K = 1,25).
2. **Opérateur d'exploration TSP = double-bridge suivi d'une réparation 2-opt locale**
   (mouvement de recherche locale itérée). Un double-bridge brut appliqué à un optimum
   local est presque toujours plus mauvais que son parent : le remplacement élitiste le
   rejette et la recherche stagnait à 3–4 % de l'optimum (pilote). La réparation ne touche
   que les 8 extrémités du coup ; un enfant reste une évaluation.
3. **Budget TSP = 100·n évaluations** (au lieu de 2000·n), fixé avec GA-U uniquement. Avec
   l'opérateur ci-dessus, tous les algorithmes atteignent l'optimum de ch130 en ~12 000
   évaluations : un grand budget ne mesurerait que la vitesse. pcb442 a été ajoutée comme
   instance difficile.
4. **Cibles de succès** fixées avant la campagne : optimum exact pour le TSP ; f ≤ 10⁻⁴ en
   continu, sauf Rosenbrock-30D (f ≤ 10, aucune exécution pilote n'atteint 10⁻² même en 10D).

## Arborescence

```
egt_ga/
  core/         ga.py, allocation.py, controllers.py
  game/         payoffs.py, dynamics.py, analysis.py
  problems/     base.py, tsp.py, continuous.py
  experiments/  run.py, stats.py, plots.py
configs/        pilot.json, main.json, sensitivity.json
data/tsplib/    instances et tournées optimales TSPLIB
tests/          tests pytest (formules du jeu, opérateurs, moteur)
results/        sorties des campagnes (npz, tableaux, figures)
```

## Résultats (campagne principale, 30 exécutions)

Tableaux complets : `results/main/tables/` (`summary`, `wilcoxon_final`, `wilcoxon_speed`,
`friedman`). Figures : `results/main/figures/` et `results/sensitivity/figures/`.

| Problème | EGT-GA | GA-U | GA-PM | GA-AP |
|---|---|---|---|---|
| berlin52 — succès / ERT | 100 % / 447 | 100 % / 450 | 100 % / 423 | 100 % / **327** |
| kroA100 — succès / ERT | 100 % / 2 597 | 100 % / 3 273 | 100 % / 3 157 | 100 % / **1 660** |
| ch130 — écart moyen % (succès) | **0,065** (77 %) | 0,117 (50 %) | 0,108 (50 %) | 0,074 (70 %) |
| pcb442 — écart moyen % | 0,603 | 0,645 | 0,658 | **0,584** |
| Rosenbrock-30D — f moyen | 68,0 | 62,3 | **58,4** | 163,6 |
| Rastrigin-30D — f moyen | 4,0·10⁻² | 5,6·10⁻⁴ | **3,8·10⁻⁴** | 5,98 |
| Ackley-30D — f moyen | 9,3·10⁻³ | **8,5·10⁻⁴** | 1,2·10⁻³ | 0,87 |

Tests de Wilcoxon (Holm, α = 0,05) d'EGT-GA contre chaque référence :
valeur finale 3 victoires / 15 égalités / 3 défaites ; vitesse (AUC) 3 / 12 / 6.
Friedman sur les 7 problèmes : p = 0,78 (aucune différence globale significative).

Lecture honnête :

* **EGT-GA se place entre l'allocation uniforme et l'Adaptive Pursuit.** Sur le TSP, il
  converge plus vite que GA-U et GA-PM (ch130 : 77 % de succès contre 50 %, Â12 ≈ 0,7, non
  significatif après Holm) mais moins vite qu'AP, qui concentre tout sur DB+2opt. En continu,
  il bat largement AP (Â12 ≥ 0,9) mais perd contre GA-U et GA-PM sur Rastrigin et Ackley.
* **Le jeu fait émerger des phases** (figure `shares`) : sur le TSP, DB+2opt domine au début
  puis les parts de OX et or-opt remontent quand la population converge ; en continu, la
  mutation gaussienne (locale) prend ~45 % et Cauchy (exploration) tombe au plancher μ/K.
* **Limite identifiée** : le gain récompense l'amélioration *immédiate*, donc l'exploitation.
  Sur les fonctions multimodales, affamer l'opérateur d'exploration ralentit la recherche ;
  plus la règle est gloutonne (AP), plus la perte est forte. Le plancher μ/K limite les dégâts.
* **Sensibilité** (`results/sensitivity`) : μ = 0 est le pire réglage pour toute valeur de w —
  la mutation entre stratégies est indispensable. Des μ plus grands (0,1–0,2) avec w ≥ 0,3
  font mieux que le réglage calibré (0,5 ; 0,05). Nous ne l'avons **pas** ré-ajusté sur la
  campagne principale pour ne pas régler l'algorithme sur les instances de test.
* **Coût** : 2 % du temps sur le TSP, ~25 % en continu ; ce temps inclut le journal de la
  matrice A (duels λ × λ), commun à tous les algorithmes, la mise à jour seule est négligeable.
