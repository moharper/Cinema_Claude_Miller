"""
Module utilitaire pour visualisations et helpers
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


class Visualizations:
    """Classe pour les visualisations communes."""
    
    @staticmethod
    def plot_predictions_vs_actual(y_test, y_pred, model_name):
        """
        Affiche les prédictions vs valeurs réelles.
        
        Parameters:
            y_test: Valeurs réelles
            y_pred: Valeurs prédites
            model_name (str): Nom du modèle
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.scatter(y_test, y_pred, alpha=0.6, s=100, edgecolors='k')
        
        # Ligne de référence (prédictions parfaites)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Prédiction parfaite')
        
        ax.set_xlabel('Valeurs réelles', fontsize=12, fontweight='bold')
        ax.set_ylabel('Valeurs prédites', fontsize=12, fontweight='bold')
        ax.set_title(f'Prédictions vs Réalité - {model_name}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_feature_importance(importance_df, top_n=10):
        """
        Affiche l'importance des features.
        
        Parameters:
            importance_df (pd.DataFrame): DataFrame avec Feature et Importance
            top_n (int): Nombre de top features à afficher
        """
        top_features = importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top_features['Feature'], top_features['Importance'], color='#4ECDC4', edgecolor='black')
        ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Features les plus importantes', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_residuals(y_test, y_pred, model_name):
        """
        Affiche les résidus.
        
        Parameters:
            y_test: Valeurs réelles
            y_pred: Valeurs prédites
            model_name (str): Nom du modèle
        """
        residuals = y_test - y_pred
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Résidus vs prédictions
        ax1.scatter(y_pred, residuals, alpha=0.6, s=100, edgecolors='k')
        ax1.axhline(y=0, color='r', linestyle='--', lw=2)
        ax1.set_xlabel('Prédictions', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Résidus', fontsize=12, fontweight='bold')
        ax1.set_title('Résidus vs Prédictions', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Distribution des résidus
        ax2.hist(residuals, bins=20, edgecolor='black', color='#FF6B6B', alpha=0.7)
        ax2.set_xlabel('Résidus', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Fréquence', fontsize=12, fontweight='bold')
        ax2.set_title('Distribution des résidus', fontsize=12, fontweight='bold')
        ax2.axvline(x=0, color='r', linestyle='--', lw=2)
        
        plt.tight_layout()
        plt.show()


class Statistics:
    """Classe pour les statistiques."""
    
    @staticmethod
    def summarize_data(df):
        """
        Résumé statistique des données.
        
        Parameters:
            df (pd.DataFrame): DataFrame à résumer
        """
        print("\n📊 RÉSUMÉ STATISTIQUE:")
        print(f"  Nombre de lignes: {len(df)}")
        print(f"  Nombre de colonnes: {len(df.columns)}")
        print(f"  Valeurs manquantes: {df.isna().sum().sum()}")
        print(f"  Types de données:\n{df.dtypes.value_counts()}")
    
    @staticmethod
    def print_column_stats(df, columns):
        """
        Affiche les stats pour certaines colonnes.
        
        Parameters:
            df (pd.DataFrame): DataFrame
            columns (list): Colonnes à analyser
        """
        print("\n📈 STATISTIQUES DÉTAILLÉES:")
        for col in columns:
            if col in df.columns:
                print(f"\n{col}:")
                print(f"  Mean: {df[col].mean():.2f}")
                print(f"  Median: {df[col].median():.2f}")
                print(f"  Std: {df[col].std():.2f}")
                print(f"  Min: {df[col].min():.2f}")
                print(f"  Max: {df[col].max():.2f}")


class Helpers:
    """Fonctions helper utiles."""
    
    @staticmethod
    def ensure_path_exists(path):
        """Crée le chemin s'il n'existe pas."""
        import os
        os.makedirs(path, exist_ok=True)
    
    @staticmethod
    def save_dataframe(df, filepath):
        """Sauvegarde un DataFrame."""
        Helpers.ensure_path_exists(os.path.dirname(filepath))
        df.to_csv(filepath, index=False)
        print(f"✅ Sauvegardé: {filepath}")
    
    @staticmethod
    def print_section(title):
        """Affiche un titre de section."""
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}\n")
