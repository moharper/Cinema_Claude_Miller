"""
Module de nettoyage et prétraitement des données
Pour le projet d'étude de marché - Cinéma Claude Miller
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class DataCleaner:
    """Classe pour nettoyer et préparer les données."""
    
    @staticmethod
    def load_all_data(data_path='../data/raw/'):
        """
        Charge tous les fichiers CSV.
        
        Parameters:
            data_path (str): Chemin vers le dossier data/raw/
            
        Returns:
            dict: Dictionnaire contenant tous les DataFrames
        """
        data = {}
        
        try:
            data['frequentation'] = pd.read_csv(f"{data_path}frequentation_mensuelle.csv")
            data['films'] = pd.read_csv(f"{data_path}films.csv")
            data['concurrence'] = pd.read_csv(f"{data_path}concurrence.csv")
            data['avis'] = pd.read_csv(f"{data_path}avis_clients.csv")
            
            print(f"✅ {len(data)} fichiers chargés avec succès!")
            return data
        
        except FileNotFoundError as e:
            print(f"❌ Erreur: {e}")
            return {}
    
    @staticmethod
    def clean_frequentation(df):
        """
        Nettoie et prépare les données de fréquentation.
        
        Parameters:
            df (pd.DataFrame): DataFrame brut
            
        Returns:
            pd.DataFrame: DataFrame nettoyé
        """
        df = df.copy()
        
        # Convertir la date en datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Supprimer les doublons
        df = df.drop_duplicates(subset=['date', 'film_principal'], keep='first')
        
        # Vérifier les valeurs manquantes
        if df['affluence'].isna().any():
            df['affluence'].fillna(df['affluence'].mean(), inplace=True)
        
        # Créer colonnes supplémentaires
        df['semaine'] = df['date'].dt.isocalendar().week
        df['mois'] = df['date'].dt.month
        df['jour_semaine_num'] = df['date'].dt.dayofweek
        
        # Convertir vacances_scolaires en booléen
        df['vacances_scolaires'] = df['vacances_scolaires'].map({
            'Oui': True, 'Non': False, True: True, False: False
        })
        
        return df.sort_values('date').reset_index(drop=True)
    
    @staticmethod
    def clean_films(df):
        """Nettoie les données des films."""
        df = df.copy()
        df = df.drop_duplicates(subset=['titre'], keep='first')
        
        # Remplir les valeurs manquantes
        df['note_imdb'].fillna(df['note_imdb'].mean(), inplace=True)
        df['budget_millions'].fillna(df['budget_millions'].mean(), inplace=True)
        
        return df
    
    @staticmethod
    def clean_avis(df):
        """Nettoie les données des avis."""
        df = df.copy()
        df = df.drop_duplicates(subset=['date', 'film'], keep='first')
        df['date'] = pd.to_datetime(df['date'])
        
        # Ratio sentiment
        df['ratio_positif'] = (df['sentiment_positif'] / 
                               (df['sentiment_positif'] + df['sentiment_negatif'] + 1)) * 100
        
        return df
    
    @staticmethod
    def merge_datasets(frequentation, films, avis):
        """
        Fusionne les datasets pour analyse.
        
        Returns:
            pd.DataFrame: DataFrame fusionné
        """
        # Merger fréquentation et films (select only films columns not already in frequentation)
        data = frequentation.merge(
            films[['titre', 'box_office_france', 'duree_minutes', 'date_sortie', 'is_francais', 'budget_millions', 'realisateur']],
            left_on='film_principal',
            right_on='titre',
            how='left'
        )
        
        # Merger avec avis
        data = data.merge(
            avis[['date', 'film', 'note_moyenne', 'ratio_positif']],
            left_on=['date', 'film_principal'],
            right_on=['date', 'film'],
            how='left'
        )
        
        return data.drop_duplicates().reset_index(drop=True)
    
    @staticmethod
    def create_features(df):
        """
        Crée des features pour le machine learning.
        
        Parameters:
            df (pd.DataFrame): DataFrame nettoyé
            
        Returns:
            pd.DataFrame: DataFrame avec features additionnelles
        """
        df = df.copy()
        
        # Features temporelles
        df['is_weekend'] = df['jour_semaine'].isin(['Samedi', 'Dimanche']).astype(int)
        df['is_holiday'] = (df['type_jour'] == 'Jour_férié').astype(int)
        
        # Features numériques
        df['affluence_lag1'] = df['affluence'].shift(1)  # Affluence du jour précédent
        df['affluence_lag7'] = df['affluence'].shift(7)  # Affluence de la semaine précédente
        
        # Features du film
        df['note_imdb_filled'] = df['note_imdb'].fillna(df['note_imdb'].mean())
        if 'is_francais' in df.columns:
            # Handle both string ('Oui'/'Non') and numeric values
            df['is_francais'] = df['is_francais'].map({'Oui': 1, 'Non': 0, True: 1, False: 0})
            df['is_francais'] = df['is_francais'].fillna(0).astype(int)
        
        return df.fillna(0)
