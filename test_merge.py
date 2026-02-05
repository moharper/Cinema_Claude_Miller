import sys
sys.path.insert(0, '/Users/o/Desktop/Cinema-Bourganéuf/src')

from data_cleaning import DataCleaner
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

cleaner = DataCleaner()
data_dict = cleaner.load_all_data('data/raw/')

frequentation = cleaner.clean_frequentation(data_dict['frequentation'])
films = cleaner.clean_films(data_dict['films'])
avis = cleaner.clean_avis(data_dict['avis'])

print("Before merge:")
print("Frequentation columns:", frequentation.columns.tolist())
print("Films columns:", films.columns.tolist())

X = cleaner.merge_datasets(frequentation, films, avis)
print("\nAfter merge:")
print("Merged columns:", X.columns.tolist())
print("note_imdb in X?", 'note_imdb' in X.columns)
print("note_imdb_x in X?", 'note_imdb_x' in X.columns)

print("\nCreating features...")
X_with_features = cleaner.create_features(X)
print("Final columns:", X_with_features.columns.tolist())
print("✅ Success!")
