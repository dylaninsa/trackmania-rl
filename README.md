# TrackMania RL

Projet MTI881 (ÉTS, groupe 4) : PPO et SAC codés de zéro pour terminer un circuit TrackMania 2020 à partir
d'observations LIDAR. [TMRL](https://github.com/trackmania-rl/tmrl) n'est utilisé que pour son interface
Gymnasium avec le jeu. Les résultats sont détaillés dans le rapport, dans
[`docs/entrainement_trackmania.md`](docs/entrainement_trackmania.md) et dans
[`experiments/journal.md`](experiments/journal.md).

## Installation

1. Installer [uv](https://docs.astral.sh/uv/), puis fermer et rouvrir le terminal :
   ```bash
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. À la racine du dépôt :
   ```bash
   uv sync
   uv run python -m tmrl --install
   ```
3. Installer TrackMania 2020 et OpenPlanet en suivant le
   [guide TMRL](https://github.com/trackmania-rl/tmrl/blob/master/readme/Install.md).
4. Copier les pistes dans `Documents\Trackmania\Maps\My Maps` : `tmrl-test` est fournie par TMRL
   (`TmrlData\resources`), `circuit2` est dans [`data/maps/`](data/maps/).
5. Vérifier : `uv run pytest` (sans le jeu), puis `uv run python scripts/check_env.py` (avec le jeu).

**Avant chaque script qui utilise le jeu :** TrackMania ouvert sur la piste, en fenêtré, vue cockpit, plugin
TMRL chargé. Cliquer dans la fenêtre du jeu juste après avoir lancé le script, et la laisser au premier plan.

## Utilisation

```bash
# Entraîner
uv run python scripts/train_sac.py --config configs/sac_trackmania_p3_time.json --seed 4
uv run python scripts/train_ppo.py --config configs/ppo_trackmania.json --seed 0

# Plusieurs entraînements à la suite (relançable après une coupure)
uv run python scripts/run_queue.py experiments/queue_phase3c_time.json

# Évaluer un agent ou le PID sur tmrl-test
uv run python scripts/evaluate.py --policy sac --config configs/sac_trackmania_p3_time.json --checkpoint checkpoints/sac_trackmania_p3_time_seed4_best.pt --episodes 10
uv run python scripts/evaluate.py --policy pid --episodes 10

# Évaluer sur circuit2 (piste chargée dans le jeu)
uv run python scripts/evaluate.py --policy pid --episodes 10 --reward-path data/reward/circuit2.pkl --ep-max-length 4500

# Courbes d'apprentissage
uv run tensorboard --logdir experiments
```

Les checkpoints (`checkpoints/*.pt`) ne sont pas versionnés. Les résultats de chaque run (CSV, log,
TensorBoard) sont dans `experiments/`.

## Structure

| Dossier | Contenu |
|---------|---------|
| `envs/` | Lien avec TrackMania via TMRL, observations, récompense |
| `baselines/` | Politique aléatoire et PID sur LIDAR |
| `networks/`, `algos/` | Réseaux PyTorch, PPO, SAC et replay buffer |
| `training/`, `scripts/` | Entraînement, file d'attente, évaluation |
| `configs/` | Hyperparamètres des expériences |
| `experiments/` | Journal et résultats de chaque run |
| `data/` | Trajectoires de la récompense et piste `circuit2` |
| `docs/` | Documentation détaillée (environnement, références, validation, entraînement) |
| `tests/` | Tests unitaires, exécutables sans le jeu |
