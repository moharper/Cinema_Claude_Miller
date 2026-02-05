"""
Streamlit Dashboard - Étude de Marché Cinéma Claude Miller
Interactive visualization of cinema market analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Configuration Streamlit
st.set_page_config(
    page_title="Cinéma Claude Miller - Market Dashboard",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Importer les modules
sys.path.insert(0, str(Path(__file__).parent))
from src.data_cleaning import DataCleaner
from src.models import PredictionModels, FeatureImportance
from src.utils import Visualizations, Statistics

# Styles
st.markdown("""
    <style>
    .main {
        padding-top: 1rem;
    }
    .metric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# CACHE & DATA LOADING
# ============================================================================

@st.cache_resource
def load_data():
    """Charger et nettoyer les données"""
    cleaner = DataCleaner()
    data_dict = cleaner.load_all_data('data/raw/')
    
    frequentation = cleaner.clean_frequentation(data_dict['frequentation'])
    films = cleaner.clean_films(data_dict['films'])
    avis = cleaner.clean_avis(data_dict['avis'])
    
    X = cleaner.merge_datasets(frequentation, films, avis)
    X = cleaner.create_features(X)
    
    return frequentation, films, avis, X, cleaner


@st.cache_resource
def train_models(X):
    """Entraîner les modèles ML"""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    
    y = X['affluence']
    X_features = X.drop(['affluence', 'date', 'film_principal'], axis=1)
    
    # Keep only numeric columns for model training
    numeric_cols = X_features.select_dtypes(include=['number']).columns
    X_features_numeric = X_features[numeric_cols]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_features_numeric, y, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    trainer = PredictionModels()
    trainer.results = trainer.train_all_models(X_train_scaled, X_test_scaled, y_train, y_test)
    trainer.best_model_name = max(trainer.results, key=lambda x: trainer.results[x]['r2'])
    
    return trainer, scaler, X_features_numeric, y_train, y_test


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

st.sidebar.markdown("# 🎬 Cinema Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📊 Overview", "📈 Exploration", "💬 Avis Clients", "🤖 ML Models", "🔮 Prédictions"]
)

# Charger les données
frequentation, films, avis, X, cleaner = load_data()
trainer, scaler, X_features, y_train, y_test = train_models(X)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Cinema Claude Miller**\n\n"
    "Bourganéuf, Creuse, France\n\n"
    "Market Study & ML Analysis"
)


# ============================================================================
# PAGE 1: OVERVIEW
# ============================================================================

if page == "📊 Overview":
    st.title("🎬 Cinema Claude Miller - Market Study")
    st.markdown("Interactive analysis of cinema attendance and performance")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📅 Period", "Jan-Feb 2025")
    with col2:
        st.metric("👥 Total Attendees", f"{frequentation['affluence'].sum():.0f}")
    with col3:
        st.metric("🎬 Films", f"{films.shape[0]}")
    with col4:
        st.metric("⭐ Avg Rating", f"{avis['note_moyenne'].mean():.2f}/5.0")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Key Metrics")
        metrics_data = {
            "Metric": [
                "Average Daily Attendance",
                "Peak Day Attendance",
                "Low Day Attendance",
                "Customer Satisfaction"
            ],
            "Value": [
                f"{frequentation['affluence'].mean():.0f}",
                f"{frequentation['affluence'].max():.0f}",
                f"{frequentation['affluence'].min():.0f}",
                f"{avis['sentiment_positif'].sum() / (avis['sentiment_positif'].sum() + avis['sentiment_negatif'].sum()) * 100:.1f}%"
            ]
        }
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
    
    with col2:
        st.subheader("🎯 Competition")
        competition = pd.read_csv("data/raw/concurrence.csv")
        st.dataframe(competition[['cinema_nom', 'distance_km', 'nombre_salles']], use_container_width=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Attendance Trend")
        fig, ax = plt.subplots(figsize=(10, 5))
        frequentation_sorted = frequentation.sort_values('date')
        ax.plot(range(len(frequentation_sorted)), frequentation_sorted['affluence'], 
                linewidth=2.5, marker='o', color='#3498DB', markersize=5)
        ax.fill_between(range(len(frequentation_sorted)), frequentation_sorted['affluence'], 
                        alpha=0.3, color='#3498DB')
        ax.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax.set_ylabel('Attendance', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("📊 Day Type Distribution")
        type_jour_dist = frequentation['type_jour'].value_counts()
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ['#2ECC71', '#F39C12']
        ax.bar(['Weekday', 'Weekend'], 
               [type_jour_dist.get(0, 0), type_jour_dist.get(1, 0)],
               color=colors, edgecolor='black', linewidth=2)
        ax.set_ylabel('Count', fontsize=11, fontweight='bold')
        st.pyplot(fig, use_container_width=True)


# ============================================================================
# PAGE 2: EXPLORATION
# ============================================================================

elif page == "📈 Exploration":
    st.title("📈 Data Exploration")
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["Frequentation", "Films", "Statistics"])
    
    with tab1:
        st.subheader("Attendance Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### Attendance by Day of Week")
            fig, ax = plt.subplots(figsize=(12, 5))
            by_day = frequentation.groupby('jour_semaine')['affluence'].mean().sort_index()
            days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            ax.bar(range(len(by_day)), by_day.values, color='#9B59B6', edgecolor='black', linewidth=2)
            ax.set_xticks(range(len(by_day)))
            ax.set_xticklabels(days, rotation=45)
            ax.set_ylabel('Average Attendance', fontsize=11, fontweight='bold')
            st.pyplot(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### Statistics")
            stats_text = f"""
            **Min:** {frequentation['affluence'].min():.0f}
            
            **Max:** {frequentation['affluence'].max():.0f}
            
            **Mean:** {frequentation['affluence'].mean():.0f}
            
            **Median:** {frequentation['affluence'].median():.0f}
            
            **Std Dev:** {frequentation['affluence'].std():.1f}
            """
            st.markdown(stats_text)
        
        st.markdown("---")
        
        st.markdown("#### Distribution")
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.hist(frequentation['affluence'], bins=20, color='#3498DB', edgecolor='black', linewidth=1.5)
        ax.axvline(frequentation['affluence'].mean(), color='red', linestyle='--', 
                   linewidth=2, label=f"Mean: {frequentation['affluence'].mean():.0f}")
        ax.set_xlabel('Attendance', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.legend()
        st.pyplot(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Film Analysis")
        
        film_stats = films.copy()
        film_stats = film_stats.sort_values('note_imdb', ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Films by Rating")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(film_stats['titre'], film_stats['note_imdb'], 
                   color='#E74C3C', edgecolor='black', linewidth=1.5)
            ax.set_xlabel('IMDb Rating', fontsize=11, fontweight='bold')
            st.pyplot(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### Film Details")
            st.dataframe(film_stats[['titre', 'genre', 'note_imdb', 'duree_minutes']], 
                        use_container_width=True, hide_index=True)
    
    with tab3:
        st.subheader("Descriptive Statistics")
        st.dataframe(frequentation.describe().round(2), use_container_width=True)


# ============================================================================
# PAGE 3: CUSTOMER REVIEWS
# ============================================================================

elif page == "💬 Avis Clients":
    st.title("💬 Customer Reviews & Sentiment")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("⭐ Avg Rating", f"{avis['note_moyenne'].mean():.2f}/5.0")
    with col2:
        pos_ratio = avis['sentiment_positif'].sum() / (avis['sentiment_positif'].sum() + avis['sentiment_negatif'].sum()) * 100
        st.metric("😊 Positive", f"{pos_ratio:.1f}%")
    with col3:
        st.metric("💬 Reviews", f"{avis['nombre_avis'].sum():.0f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎬 Films by Rating")
        film_rating = avis.groupby('film')['note_moyenne'].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 6))
        colors_rating = ['#2ECC71' if x >= 4.0 else '#F39C12' if x >= 3.5 else '#E74C3C' 
                        for x in film_rating.values]
        ax.barh(film_rating.index, film_rating.values, color=colors_rating, edgecolor='black')
        ax.set_xlabel('Average Rating', fontsize=11, fontweight='bold')
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("😊 Sentiment Distribution")
        sentiment_data = {
            'Sentiment': ['Positive', 'Negative'],
            'Count': [avis['sentiment_positif'].sum(), avis['sentiment_negatif'].sum()]
        }
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.pie(sentiment_data['Count'], labels=sentiment_data['Sentiment'], 
               autopct='%1.1f%%', colors=['#2ECC71', '#E74C3C'], startangle=90)
        st.pyplot(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.subheader("📋 Reviews Summary")
    avis_display = avis[['date', 'film', 'source', 'note_moyenne', 'commentaire_type']].copy()
    avis_display['date'] = pd.to_datetime(avis_display['date']).dt.strftime('%Y-%m-%d')
    st.dataframe(avis_display, use_container_width=True, hide_index=True)


# ============================================================================
# PAGE 4: ML MODELS
# ============================================================================

elif page == "🤖 ML Models":
    st.title("🤖 Machine Learning Models")
    st.markdown("Predictive models for attendance forecasting")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("✅ Best Model", trainer.best_model_name)
    with col2:
        st.metric("R² Score", f"{trainer.results[trainer.best_model_name]['r2']:.3f}")
    with col3:
        st.metric("MAE", f"{trainer.results[trainer.best_model_name]['mae']:.1f} attendees")
    
    st.markdown("---")
    
    st.subheader("📊 Model Comparison")
    
    comparison_data = []
    for model_name in ['Linear Regression', 'Random Forest', 'Gradient Boosting']:
        comparison_data.append({
            'Model': model_name,
            'R² Score': f"{trainer.results[model_name]['r2']:.3f}",
            'MAE': f"{trainer.results[model_name]['mae']:.1f}",
            'RMSE': f"{trainer.results[model_name]['rmse']:.1f}"
        })
    
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)
    
    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        r2_scores = [trainer.results[m]['r2'] for m in ['Linear Regression', 'Random Forest', 'Gradient Boosting']]
        ax.bar(['Linear', 'RF', 'GB'], r2_scores, color=['#2ECC71', '#3498DB', '#E74C3C'], 
               edgecolor='black', linewidth=2)
        ax.set_ylabel('R² Score', fontsize=11, fontweight='bold')
        ax.set_ylim([0, 1])
        st.pyplot(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.subheader("🔍 Feature Importance")
    
    # Get the best model object from trainer
    best_model_name, best_model_dict = trainer.get_best_model()
    best_model_obj = best_model_dict['model']
    
    # Get feature importance if available
    importance = FeatureImportance.get_feature_importance(best_model_obj, X_features.columns.tolist())
    
    if importance is not None:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.barh(importance['Feature'], importance['Importance'], color='#9B59B6', edgecolor='black', linewidth=1.5)
        ax.set_xlabel('Importance', fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        st.pyplot(fig, use_container_width=True)
    else:
        st.info("Feature importance not available for Linear Regression")
    
    st.markdown("---")
    
    st.subheader("📈 Predictions vs Reality")
    
    best_model_name, best_model_dict = trainer.get_best_model()
    best_model_obj = best_model_dict['model']
    from sklearn.preprocessing import StandardScaler
    
    # Use test data
    test_size = int(len(X_features) * 0.2)
    X_test_sample = X_features[-test_size:]
    y_test_sample = y_train.iloc[-test_size:]
    
    X_test_scaled = scaler.transform(X_test_sample)
    y_pred = best_model_obj.predict(X_test_scaled)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(y_test_sample, y_pred, s=100, alpha=0.6, edgecolors='k')
        ax.plot([y_test_sample.min(), y_test_sample.max()], 
               [y_test_sample.min(), y_test_sample.max()], 'r--', lw=2)
        ax.set_xlabel('Actual Attendance', fontsize=11, fontweight='bold')
        ax.set_ylabel('Predicted Attendance', fontsize=11, fontweight='bold')
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        residuals = y_test_sample - y_pred
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(y_pred, residuals, s=100, alpha=0.6, edgecolors='k')
        ax.axhline(y=0, color='r', linestyle='--', lw=2)
        ax.set_xlabel('Predicted Attendance', fontsize=11, fontweight='bold')
        ax.set_ylabel('Residuals', fontsize=11, fontweight='bold')
        st.pyplot(fig, use_container_width=True)


# ============================================================================
# PAGE 5: PREDICTIONS
# ============================================================================

elif page == "🔮 Prédictions":
    st.title("🔮 Attendance Predictions")
    st.markdown("Forecast attendance for different scenarios")
    st.markdown("---")
    
    st.subheader("⚙️ Configure Scenario")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        jour_semaine = st.slider("Day of Week", 0, 6, 5, help="0=Monday, 6=Sunday")
        temperature = st.slider("Temperature (°C)", 5, 30, 15)
        note_imdb = st.slider("Film Rating (IMDb)", 3.0, 10.0, 7.5)
    
    with col2:
        is_weekend = st.selectbox("Is Weekend?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        is_holiday = st.selectbox("School Holiday?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        affluence_lag1 = st.slider("Previous Day Attendance", 50, 250, 100)
    
    with col3:
        affluence_lag7 = st.slider("Attendance 7 Days Ago", 50, 250, 100)
        is_francais = st.selectbox("French Film?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        type_jour = is_weekend
    
    st.markdown("---")
    
    # Créer le scénario
    scenario = pd.DataFrame({
        'jour_semaine': [jour_semaine],
        'type_jour': [type_jour],
        'temperature': [temperature],
        'vacances_scolaires': [is_holiday],
        'note_imdb': [note_imdb],
        'is_weekend': [is_weekend],
        'is_holiday': [is_holiday],
        'affluence_lag1': [affluence_lag1],
        'affluence_lag7': [affluence_lag7],
        'note_imdb_filled': [note_imdb],
        'is_francais': [is_francais]
    })
    
    # Ensure scenario has only numeric columns in the same order as training data
    scenario = scenario[X_features.columns]
    scenario_numeric = scenario.select_dtypes(include=['number'])
    
    # Normaliser et prédire
    scenario_scaled = scaler.transform(scenario_numeric)
    best_model = trainer.get_best_model()
    prediction = best_model.predict(scenario_scaled)[0]
    
    st.subheader("🎯 Prediction Result")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.metric("Expected Attendance", f"{prediction:.0f} people", delta=f"{prediction - affluence_lag1:.0f} vs yesterday")
    
    with col2:
        confidence = trainer.results[trainer.best_model_name]['r2']
        st.metric("Model Confidence", f"{confidence*100:.1f}%")
    
    with col3:
        mae = trainer.results[trainer.best_model_name]['mae']
        st.metric("Margin of Error", f"±{mae:.0f} people")
    
    st.markdown("---")
    
    st.subheader("💡 Recommendations")
    
    recommendations = []
    
    if prediction > 150:
        recommendations.append("✅ **High attendance expected** - Increase staff, prepare snacks")
    elif prediction < 80:
        recommendations.append("⚠️ **Low attendance expected** - Consider promotions")
    else:
        recommendations.append("✓ **Normal attendance** - Standard operations")
    
    if note_imdb >= 8.0:
        recommendations.append("⭐ **Strong film rating** - Highlight in marketing")
    
    if is_weekend or is_holiday:
        recommendations.append("🎉 **Weekend/Holiday** - Expect family audiences")
    
    if temperature >= 25:
        recommendations.append("☀️ **Warm weather** - Alternative entertainment may compete")
    
    for rec in recommendations:
        st.info(rec)

