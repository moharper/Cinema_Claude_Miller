import sys
sys.path.insert(0, 'src')

from data_cleaning import DataCleaner
from models import PredictionModels
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

cleaner = DataCleaner()
data = cleaner.load_all_data('data/raw/')

frequentation = cleaner.clean_frequentation(data['frequentation'])
films = cleaner.clean_films(data['films'])
avis = cleaner.clean_avis(data['avis'])

X = cleaner.merge_datasets(frequentation, films, avis)
X = cleaner.create_features(X)

print("All columns:", X.columns.tolist())

y = X['affluence']
X_features = X.drop(['affluence', 'date', 'film_principal'], axis=1)

print("\nColumns after dropping:", X_features.columns.tolist())

# Keep only numeric columns for model training
numeric_cols = X_features.select_dtypes(include=['number']).columns
X_features_numeric = X_features[numeric_cols]

print("Numeric columns for model training:", X_features_numeric.columns.tolist())
print("Data types:", X_features_numeric.dtypes.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X_features_numeric, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

trainer = PredictionModels()
models = trainer.train_all_models(X_train_scaled, X_test_scaled, y_train, y_test)

print("\n✅ Models trained successfully!")
print(f"Training set shape: {X_train_scaled.shape}")
print(f"Test set shape: {X_test_scaled.shape}")
