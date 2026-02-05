"""
Module de modèles machine learning
Pour prédire et analyser l'affluence du cinéma
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')


class PredictionModels:
    """Classe contenant les modèles de prédiction."""
    
    def __init__(self):
        """Initialise les modèles."""
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.model_names = ['Linear Regression', 'Random Forest', 'Gradient Boosting']
    
    def prepare_data(self, df, target='affluence', test_size=0.2):
        """
        Prépare les données pour l'entraînement.
        
        Parameters:
            df (pd.DataFrame): DataFrame avec features
            target (str): Colonne cible
            test_size (float): Proportion du test set
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        # Colonnes à utiliser
        feature_cols = ['jour_semaine_num', 'semaine', 'mois', 'temperature',
                        'is_weekend', 'is_holiday', 'vacances_scolaires',
                        'note_imdb_filled', 'is_francais']
        
        # Filtrer les colonnes existantes
        available_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[available_cols].fillna(0)
        y = df[target]
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, available_cols
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """
        Entraîne tous les modèles.
        
        Returns:
            dict: Résultats de chaque modèle
        """
        results = {}
        
        # 1. Linear Regression
        print("🔄 Entraînement: Linear Regression...")
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        y_pred_lr = lr.predict(X_test)
        results['Linear Regression'] = {
            'model': lr,
            'y_pred': y_pred_lr,
            'r2': r2_score(y_test, y_pred_lr),
            'mae': mean_absolute_error(y_test, y_pred_lr),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_lr))
        }
        
        # 2. Random Forest
        print("🔄 Entraînement: Random Forest...")
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        results['Random Forest'] = {
            'model': rf,
            'y_pred': y_pred_rf,
            'r2': r2_score(y_test, y_pred_rf),
            'mae': mean_absolute_error(y_test, y_pred_rf),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_rf))
        }
        
        # 3. Gradient Boosting
        print("🔄 Entraînement: Gradient Boosting...")
        gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb.fit(X_train, y_train)
        y_pred_gb = gb.predict(X_test)
        results['Gradient Boosting'] = {
            'model': gb,
            'y_pred': y_pred_gb,
            'r2': r2_score(y_test, y_pred_gb),
            'mae': mean_absolute_error(y_test, y_pred_gb),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_gb))
        }
        
        self.models = results
        return results
    
    def get_best_model(self):
        """Retourne le meilleur modèle basé sur R²."""
        if not self.models:
            return None
        
        best_name = max(self.models, key=lambda x: self.models[x]['r2'])
        self.best_model = self.models[best_name]
        
        return best_name, self.best_model
    
    def print_results_summary(self):
        """Affiche un résumé des résultats."""
        print("\n" + "="*60)
        print("📊 RÉSULTATS DES MODÈLES")
        print("="*60)
        
        results_df = pd.DataFrame({
            'Modèle': list(self.models.keys()),
            'R² Score': [self.models[m]['r2'] for m in self.models],
            'MAE': [self.models[m]['mae'] for m in self.models],
            'RMSE': [self.models[m]['rmse'] for m in self.models]
        }).round(3)
        
        print(results_df.to_string(index=False))
        
        best_name, best_model = self.get_best_model()
        print(f"\n🏆 Meilleur modèle: {best_name}")
        print(f"   R² Score: {best_model['r2']:.3f}")
        print("="*60 + "\n")


class FeatureImportance:
    """Classe pour analyser l'importance des features."""
    
    @staticmethod
    def get_feature_importance(model, feature_names):
        """
        Récupère l'importance des features (pour Random Forest/Gradient Boosting).
        
        Parameters:
            model: Modèle entraîné
            feature_names (list): Noms des features
            
        Returns:
            pd.DataFrame: Importance de chaque feature
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            return importance_df
        else:
            return None
    
    @staticmethod
    def print_feature_importance(model, feature_names):
        """Affiche l'importance des features."""
        importance_df = FeatureImportance.get_feature_importance(model, feature_names)
        
        if importance_df is not None:
            print("\n🔍 IMPORTANCE DES FEATURES:")
            print(importance_df.to_string(index=False))
            return importance_df
        else:
            print("⚠️ Ce modèle ne supporte pas l'importance des features")
            return None
