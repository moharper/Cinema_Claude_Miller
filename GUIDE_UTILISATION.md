# 📖 Guide d'Utilisation - Projet Cinema Claude Miller

## 🎯 Objectif Pédagogique

Ce projet est conçu pour montrer comment appliquer le Data Science et le ML à un vrai problème business : **augmenter la fréquentation d'un cinéma rural**.

### Pour les Étudiants
- Apprendre par la pratique (hands-on learning)
- Partir de données brutes → explorer → construire modèles
- Transformer en insights actionnables pour les décideurs

### Pour les Enseignants
- Utiliser comme case study dans les cours de Data Science
- Modifier les données pour différentes difficultés
- Créer des variantes (prédire les revenus, classifier les succès, etc.)

---

## 📚 Parcours d'Apprentissage

### Phase 1: Exploration (Notebook 1 - 1-2 heures)

**Objectif**: Comprendre les données et les patterns

```bash
jupyter notebook notebooks/01_exploration.ipynb
```

**Sections couvertes:**
1. Chargement et inspection des données
2. Analyse de la fréquentation (tendances, patterns)
3. Analyse des films (genres, performances)
4. Analyse des avis clients
5. Analyse de la compétition
6. Corrélations et heatmaps

**Exercices:**
- Identifier les jours/semaines/mois les plus chargés
- Comparer la performance de différents genres
- Calculer les KPIs (average, median, std, etc.)

---

### Phase 2: Analyse Avancée + NLP (Notebook 2 - 1.5-2 heures)

**Objectif**: Analyser les sentiments et identifier les drivers de fréquentation

```bash
jupyter notebook notebooks/02_analyse_avis.ipynb
```

**Sections couvertes:**
1. Vue d'ensemble des avis
2. Notes par film
3. Analyse du sentiment (positif/négatif)
4. Text analysis (mots clés, frequencies)
5. Corrélation avis-affluence

**Concepts:**
- Sentiment analysis (classification de texte)
- Word frequencies
- Correlation analysis

**Exercices:**
- Quelle est la corrélation entre les bons avis et l'affluence?
- Les avis Allociné sont-ils différents de Google?
- Prédire le sentiment à partir des notes

---

### Phase 3: Machine Learning (Notebook 3 - 2-3 heures)

**Objectif**: Construire des modèles pour prédire l'affluence

```bash
jupyter notebook notebooks/03_ml_predictions.ipynb
```

**Sections couvertes:**
1. Préparation des données (feature engineering)
2. Train/test split et normalisation
3. Entraînement de 3 modèles:
   - Linear Regression (baseline)
   - Random Forest (ensemble, non-linéaire)
   - Gradient Boosting (ensemble, optimisé)
4. Évaluation (R², MAE, RMSE)
5. Feature importance
6. Prédictions et résidus
7. Scénarios prédictifs

**Concepts ML:**
- Supervised learning (régression)
- Train/test split
- Scaling et normalization
- Ensemble methods
- Model evaluation metrics
- Feature importance
- Prediction intervals

**Exercices:**
- Quel modèle est le meilleur? Pourquoi?
- Quelles features sont les plus importantes?
- Créer 5 scénarios et prédire l'affluence
- Comment améliorer le modèle?

---

### Phase 4: Dashboard Interactif (Streamlit - Optionnel)

**Objectif**: Présenter les résultats de manière interactive

```bash
streamlit run app.py
```

**Sections du dashboard:**
1. **Overview** - KPIs et métriques principales
2. **Exploration** - Visualisations interactives des données
3. **Avis Clients** - Sentiment analysis et ratings
4. **ML Models** - Comparaison et feature importance
5. **Prédictions** - Scénario simulator

**Utilisation:**
- Utilisable par des non-techniciens (directeur du cinéma, responsable marketing)
- Permet de tester différents scénarios facilement
- Aide à prendre des décisions data-driven

---

## 🛠️ Travaux Pratiques (TP)

### TP1: Feature Engineering

**Fichier**: `src/data_cleaning.py` - Méthode `create_features()`

**Tâche**: Ajouter de nouvelles features pertinentes
- `day_of_month_sin/cos` (cyclique)
- `days_since_last_holiday`
- `concurrent_movies_imdb_max`
- `review_lag` (note moyenne des 7 derniers jours)

**Résultat attendu**: Améliorer le score R² du modèle

---

### TP2: Hyperparameter Tuning

**Fichier**: `notebooks/03_ml_predictions.ipynb`

**Tâche**: Optimiser les hyperparamètres de Random Forest
```python
from sklearn.model_selection import GridSearchCV

params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 5, 10]
}

# À compléter...
```

**Résultat attendu**: R² > 0.85

---

### TP3: Prédiction avec Cross-Validation

**Tâche**: Utiliser `cross_val_score` pour valider la stabilité

```python
from sklearn.model_selection import cross_val_score

# À compléter...
scores = cross_val_score(model, X, y, cv=5, scoring='r2')
print(f"CV Scores: {scores}")
print(f"Mean: {scores.mean():.3f} (+/- {scores.std():.3f})")
```

---

### TP4: Interprétabilité avec SHAP

**Tâche**: Expliquer les prédictions individuelles

```python
import shap

# À compléter...
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test_scaled)
shap.summary_plot(shap_values, X_test_scaled)
```

---

### TP5: Prédictions de Séries Temporelles

**Tâche**: Utiliser un modèle ARIMA ou Prophet

```python
from pmdarima import auto_arima

# À compléter...
model = auto_arima(frequentation['affluence'], seasonal=True, m=7)
forecast = model.predict(n_periods=30)
```

---

## 📊 Données Disponibles

### Raw Data (`data/raw/`)
- `frequentation_mensuelle.csv` (45 jours)
- `films.csv` (10 films)
- `concurrence.csv` (5 cinémas)
- `avis_clients.csv` (7 reviews)

### Generated Data (`data/processed/`)
- `film_ranking.csv` - Classement des films
- `model_results.json` - Résultats ML

---

## 🎓 Concepts Clés à Maîtriser

### Data Science
- [ ] Exploratory Data Analysis (EDA)
- [ ] Feature Engineering
- [ ] Data Cleaning & Preprocessing
- [ ] Correlation & Causation

### Machine Learning
- [ ] Regression vs Classification
- [ ] Train/Test Split
- [ ] Model Evaluation (R², MAE, RMSE)
- [ ] Overfitting vs Underfitting
- [ ] Ensemble Methods (Random Forest, Gradient Boosting)

### Business
- [ ] KPIs (Key Performance Indicators)
- [ ] Decision Making with Data
- [ ] Actionable Insights
- [ ] Scenario Analysis

---

## 💡 Extensions Possibles

### 1. Prévoir les Revenus
- Ajouter prix des billets
- Prédire chiffre d'affaires

### 2. Classifier Succès/Échec
- Définir seuil d'affluence
- Construire modèle de classification

### 3. Recommandations Automatiques
- Suggérer les films à programmer
- Optimiser l'emploi du temps

### 4. Données en Temps Réel
- Connexion à API IMDb
- Web scraping d'avis
- Actualization dashboard

### 5. Déploiement
- Créer API Flask/FastAPI
- Conteneuriser avec Docker
- Déployer sur cloud (Heroku, AWS, GCP)

---

## 📚 Ressources Supplémentaires

### Documentation
- Pandas: https://pandas.pydata.org/docs/
- Scikit-learn: https://scikit-learn.org/
- Streamlit: https://docs.streamlit.io/
- Plotly: https://plotly.com/python/

### Tutoriels
- Kaggle Courses: https://www.kaggle.com/learn
- Fast.ai: https://www.fast.ai/
- Google Colab: https://colab.research.google.com/

### Données
- Kaggle Datasets: https://www.kaggle.com/datasets
- UCI ML Repository: https://archive.ics.uci.edu/ml/
- Wikipedia sur cinémas français

---

## 🐛 Dépannage

### Problème: Jupyter ne démarre pas
```bash
# Solution
python -m jupyter notebook --ip=localhost --port=8888
```

### Problème: Module not found
```bash
# Solution
pip install -r requirements.txt
```

### Problème: Streamlit cache issues
```bash
# Solution
streamlit run app.py --logger.level=debug
```

---

## 📝 Évaluation

### Critères d'Évaluation (Exemple Rubric)

| Critère | Points | Notes |
|---------|--------|-------|
| Exploration EDA | 25 | Visualisations claires, insights pertinents |
| Nettoyage données | 15 | Gestion des NA, outliers, normalisation |
| Feature Engineering | 20 | Features créatives et pertinentes |
| Modèles ML | 20 | Test 3+ modèles, comparaison rigoureuse |
| Résultats & Recommandations | 15 | Actions concrètes proposées |
| Code & Documentation | 5 | Lisibilité, commentaires, best practices |
| **Total** | **100** | |

---

## 👥 Contact & Questions

Pour toute question sur le projet:
1. Consulter README.md
2. Vérifier les notebooks (docstrings, comments)
3. Lancer le code pas à pas (debugging)
4. Consulter les ressources supplémentaires

---

**Dernière mise à jour**: 2025-02-15
**Version**: 1.0
**Auteur**: Data Science Education Project
