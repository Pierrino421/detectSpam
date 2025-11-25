
import kagglehub
import pandas as pd
import os
# import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import pickle

# Download latest version
path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")

# Lister les fichiers disponibles dans ce dataset
files=os.listdir(path)
print ("liste des fichiers: \n",files)
# Charger le bon fichier CSV
csv_file = os.path.join(path, "spam.csv")
data_frame = pd.read_csv(csv_file, encoding="latin1")
df= data_frame.copy()

# Supprimer les colonnes Unnamed
df = df.loc[:, ~df.columns.str.contains("Unnamed")]

#renommer les colonnes et ajouter une colonne contenant des 0 et des 1 correspondant au label span et han (encodage)
df.columns = ['label', 'message']
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

#separer le jeu de données en 2, un jeu d'entrainement et un jeu de test
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label_num'], test_size=0.2, random_state=42
)
#transformer les mots en vecteurs numérique
#Le vocabulaire doit être appris uniquement sur les données d’entraînement sinon fuite d’information
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

#entrainer le modele
model = LogisticRegression()
model.fit(X_train_vec, y_train)

#evaluer le modele
y_pred = model.predict(X_test_vec)

print(classification_report(y_test, y_pred))

#sauvgarder le modele et le vectorizer
with open("spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

#charger le modele et test
with open("spam_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    loaded_vectorizer = pickle.load(f)

message = input("Entrez un message : ")

# Transformer avec le vectorizer chargé
X_user = loaded_vectorizer.transform([message])

# Prédiction
prediction = loaded_model.predict(X_user)[0]

if prediction == 1:
    print("🚨 SPAM")
else:
    print("📩 HAM (message normal)")


