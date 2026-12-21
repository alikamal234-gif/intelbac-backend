# Intellbac — API de détourage

Service FastAPI de détection et segmentation d’objets. L’utilisateur peut choisir les objets à conserver avant de produire une image détourée.

## Structure

- `app/api/routes/` : import, détection, segmentation et suppression de fond.
- `app/models/` : intégrations YOLO, SAM et BRIA.
- `tests/` : couverture des étapes de sélection, segmentation et export.

## Démarrage

Installe les dépendances avec `python -m pip install -r requirements.txt`, prépare les poids de modèles selon la configuration du projet, puis lance `python -m uvicorn app.main:app --reload`. La documentation interactive de FastAPI est disponible sur `/docs`.
