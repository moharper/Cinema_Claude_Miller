import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Load data
frequentation = pd.read_csv('data/raw/frequentation_mensuelle.csv')
films = pd.read_csv('data/raw/films.csv')
avis = pd.read_csv('data/raw/avis_clients.csv')

frequentation['date'] = pd.to_datetime(frequentation['date'])
avis['date'] = pd.to_datetime(avis['date'])

print("=== FREQUENTATION ===")
print("Columns:", frequentation.columns.tolist())
print("Sample film_principal values:", frequentation['film_principal'].unique())

print("\n=== FILMS ===")
print("Columns:", films.columns.tolist())
print("Sample titre values:", films['titre'].unique())

# Try the merge
print("\n=== MERGING ===")
merged = frequentation.merge(
    films[['titre', 'note_imdb', 'genre', 'box_office_france']],
    left_on='film_principal',
    right_on='titre',
    how='left'
)

print("After merge columns:", merged.columns.tolist())
print("note_imdb exists?", 'note_imdb' in merged.columns)
print("NULL count per column:", merged.isnull().sum())
