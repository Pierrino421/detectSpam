
# 📧 Spam Detector — Machine Learning Project

Ce projet consiste à entraîner un modèle de Machine Learning capable de classifier automatiquement un message comme **SPAM** ou **HAM** (non-spam).
Le modèle est basé sur une vectorisation **TF-IDF** et un algorithme de classification supervisée (Logistic Regression par défaut).

---

## 🚀 Objectifs du projet

* Charger et préparer un dataset de messages SMS/E-mails.
* Nettoyer les données et supprimer les colonnes inutiles.
* Transformer le texte avec **TF-IDF**.
* Entraîner un modèle de classification.
* Évaluer les performances.
* Enregistrer le modèle et le réutiliser pour prédire des messages donnés manuellement.

---

## 📂 Structure du projet

├─ main.py
├─ readme.md
├─ spam_model.pkl
└─ vectorizer.pkl

---

## 🗂️ Dataset

Le dataset utilisé est :
**SMS Spam Collection Dataset (Kaggle)**


Il contient deux colonnes principales :

| Colonne   | Description        |
| --------- | ------------------ |
| `label`   | spam ou ham        |
| `message` | contenu du message |

---

## 🧼 Préparation des données

✔ Suppression des colonnes “Unnamed”
✔ Renommage des colonnes
✔ Encodage du label en 0/1
✔ Nettoyage des valeurs manquantes


---

## 🧠 Entraînement du modèle

Nous utilisons :

* **TfidfVectorizer** pour transformer le texte en vecteurs numériques
* **train_test_split** pour séparer entraînement/test
* **Logistic Regression** pour la classification

---


## 📦 Installation

### 1️⃣ Cloner le projet

```bash
git clone https://github.com/Pierrino421/detectSpam.git
cd spam-detector
```

### 2️⃣ Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 📄 Licence

Projet open-source sous licence MIT.

