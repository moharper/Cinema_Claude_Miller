# 🎬 Étude de Marché - Cinéma Claude Miller, Bourganéuf

Projet pédagogique d'analyse de données et machine learning pour une petite salle de cinéma française.

## 📍 Contexte

**Cinéma Claude Miller** - Bourganéuf (23600), Creuse, France
- Petite salle indépendante en zone rurale
- Objectifs : augmenter la fréquentation, optimiser la programmation

## 🎯 Objectifs du Projet

1. **Exploration** : Comprendre les données de fréquentation
2. **Analyse** : Identifier les tendances et patterns
3. **Prédiction** : Estimer l'affluence future
4. **Recommandations** : Proposer une meilleure programmation

## 📚 Structure Pédagogique

```
cinema-bourganéuf/
├── 📔 notebooks/                 # Jupyter Notebooks (apprentissage)
│   ├── 01_exploration.ipynb      # Exploration initiale (EDA)
│   ├── 02_analyse_avis.ipynb     # Analyse des avis clients
│   └── 03_modele_prediction.ipynb # Modèles ML
├── 🐍 src/                        # Code Python réutilisable
│   ├── data_cleaning.py
│   ├── models.py
│   └── utils.py
├── 📊 app.py                      # Streamlit Dashboard
├── 📁 data/
│   ├── raw/                       # Données brutes
│   └── processed/                 # Données nettoyées
├── requirements.txt               # Dépendances
├── environment.yml                # Conda environment
└── README.md                       # Ce fichier
```

## 🚀 Démarrage

### Installation

```bash
# Option 1: pip
pip install -r requirements.txt

# Option 2: conda
conda env create -f environment.yml
conda activate cinema
```

### Exécution

#### Option 1: Notebooks Jupyter (Recommandé pour l'apprentissage)
```bash
# Lancer Jupyter
jupyter notebook

# Ouvrir les notebooks dans cet ordre:
# 1. notebooks/01_exploration.ipynb      - EDA et visualisations
# 2. notebooks/02_analyse_avis.ipynb     - NLP et sentiment analysis
# 3. notebooks/03_ml_predictions.ipynb   - Modèles prédictifs
```

#### Option 2: Dashboard Streamlit (Recommandé pour les résultats)
```bash
# Lancer le dashboard interactif
streamlit run app.py

# Puis naviguer sur http://localhost:8501
```

## 📊 Données Utilisées

- **Fréquentation** : Ventes billets par jour/semaine/mois
- **Films** : Genre, durée, note IMDb, box-office
- **Démographie** : Population Bourganéuf, zones affluentes
- **Avis** : Allociné, Google (sentiment analysis)
- **Concurrence** : Autres cinémas de la région

## 🔬 Méthodes ML

- **Clustering** : Segmenter les types de jours (weekend, vacances, etc.)
- **Regression** : Prédire l'affluence
- **Classification** : Succès/Échec d'un film
- **NLP** : Analyse des avis clients (sentiment)
- **Time Series** : Tendances temporelles

## 📈 Livrables Finaux

1. ✅ Notebooks d'exploration commentés
2. ✅ Modèles ML entraînés et évalués
3. ✅ Dashboard interactif Streamlit
4. ✅ Rapports d'analyse (PDF)
5. ✅ Recommandations actionables

## 📚 Concepts Pédagogiques

### Niveau 1 (Débutant)
- Exploration avec pandas
- Visualisations avec matplotlib/seaborn
- Statistiques descriptives

### Niveau 2 (Intermédiaire)
- Nettoyage et prétraitement
- Feature engineering
- Modèles simples (régression linéaire, décision trees)

### Niveau 3 (Avancé)
- Séries temporelles (ARIMA, Prophet)
- Ensemble methods (Random Forest, XGBoost)
- Fine-tuning et validation croisée

## 🎓 Compétences Développées

- ✅ Python (pandas, scikit-learn, numpy)
- ✅ Data visualization (matplotlib, seaborn, plotly)
- ✅ Machine learning (classification, regression)
- ✅ Data engineering (ETL, nettoyage)
- ✅ Storytelling avec données
- ✅ Web apps avec Streamlit

## 📝 Notes pour les Étudiants

1. **Commencez par le Notebook 01** - Explorez les données
2. **N'hésitez pas à modifier** - Expérimentez !
3. **Documentez votre code** - Explications claires
4. **Visualisez tout** - Les graphiques sont essentiels
5. **Itérez** - Améliorez progressivement

## 🔗 Ressources Utiles

- [Pandas Docs](https://pandas.pydata.org/)
- [Scikit-learn Docs](https://scikit-learn.org/)
- [Streamlit Docs](https://streamlit.io/)
- [Kaggle Datasets](https://www.kaggle.com/)

## 📞 Support

Questions ou améliorations ? Documentez votre processus et vos findings dans les notebooks !

---

**Bon apprentissage! 🚀** 🎬
