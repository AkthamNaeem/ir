import os
import nltk

folders = [
    "data/raw/dataset1", "data/raw/dataset2", "data/processed",
    "services/preprocessing", "services/indexing", "services/retrieval",
    "services/ranking", "services/evaluation", "services/query_refinement",
    "models/embeddings", "indexes", "ui", "notebooks",
    "evaluation/results/charts"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    if "services" in folder:
        init_file = os.path.join(folder, "__init__.py")
        if not os.path.exists(init_file):
            with open(init_file, 'w') as f:
                pass

print("Project structure created!")

print("Downloading NLTK data...")
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
print("NLTK data downloaded!")
