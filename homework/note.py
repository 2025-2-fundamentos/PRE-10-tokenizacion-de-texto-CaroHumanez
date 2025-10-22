
"""
Taller evaluable presencial
Descripción: Script para limpiar y procesar texto mediante diferentes métodos de tokenización,
remoción de ruido y stopwords.
"""

# ==============================
# 🔹 Importación de librerías
# ==============================
import pandas as pd
import re
import nltk
import textwrap
from nltk.tokenize import word_tokenize


# ==============================
# 🔹 Carga y guardado de datos
# ==============================
def load_data(input_file):
    """Lee un archivo CSV y devuelve un DataFrame"""
    df = pd.read_csv(input_file)
    return df


def save_data(df, output_file):
    """Guarda el DataFrame en un archivo CSV"""
    df = df.copy()
    df = df[["raw_text", "cleaned_text"]]
    df.to_csv(output_file, index=False)


# ==============================
# 🔹 Creación de claves (n-gram)
# ==============================
def create_key(df, n):
    """
    Crea una columna 'key' en el DataFrame a partir de 'raw_text' aplicando un proceso de n-gramas.
    """
    df = df.copy()
    df["key"] = df["raw_text"].str.strip().str.lower()
    df["key"] = df["key"].str.replace("-", "")
    df["key"] = df["key"].str.translate(
        str.maketrans("", "", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
    )
    df["key"] = df["key"].str.split()
    df["key"] = df["key"].str.join("")
    df["key"] = df["key"].map(lambda x: [x[t:t + n] for t in range(len(x))])
    df["key"] = df["key"].apply(lambda x: sorted(set(x)))
    df["key"] = df["key"].str.join("")
    return df


# ==============================
# 🔹 Limpieza de duplicados
# ==============================
def generate_cleaned_column(df):
    """Crea la columna 'cleaned_text' eliminando duplicados basados en la 'key'."""
    keys = df.copy()
    keys = keys.sort_values(by=["key", "raw_text"], ascending=[True, True])
    keys = keys.drop_duplicates(subset="key", keep="first")
    key_dict = dict(zip(keys["key"], keys["raw_text"]))
    df["cleaned_text"] = df["key"].map(key_dict)
    return df


# ==============================
# 🔹 Tokenización de texto
# ==============================
def tokenize(sequence):
    """Tokeniza el texto en palabras usando NLTK."""
    tokenized_sequence = []
    for file, text in sequence:
        tokens = word_tokenize(text)
        tokenized_sequence.append((file, tokens))
    return tokenized_sequence


# ==============================
# 🔹 Filtros de limpieza de tokens
# ==============================

# --- Opción A: Eliminar tokens no alfabéticos ---
def filter_tokens_a(sequence):
    """Filtra tokens, eliminando aquellos que no sean puramente alfabéticos."""
    filtered_sequence = []
    for file, tokens in sequence:
        filtered_tokens = [token for token in tokens if token.isalpha()]
        filtered_sequence.append((file, filtered_tokens))
    return filtered_sequence


# --- Opción B: Limpieza por expresiones regulares ---
def filter_tokens_b(sequence):
    """
    Filtra tokens usando expresiones regulares, eliminando caracteres no alfabéticos
    y espacios múltiples.
    """
    filtered_sequence = []
    for file, tokens in sequence:
        filtered_tokens = [re.sub(r"[^a-zA-Z\s]", " ", token) for token in tokens]
        filtered_tokens = [re.sub(r"\s+", " ", token) for token in filtered_tokens]
        filtered_tokens = [token.strip() for token in filtered_tokens if token != ""]
        filtered_sequence.append((file, filtered_tokens))
    return filtered_sequence


# ==============================
# 🔹 Remover Stopwords
# ==============================
nltk.download("stopwords")


def remove_stopwords(sequence):
    """Elimina las palabras vacías (stopwords) en inglés."""
    stop_words = set(nltk.corpus.stopwords.words("english"))
    filtered_sequence = []
    for file, tokens in sequence:
        filtered_tokens = [token for token in tokens if token not in stop_words]
        filtered_sequence.append((file, filtered_tokens))
    return filtered_sequence


# Save to disk
import os
import textwrap


def save_data(output_directory, sequence):

    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    for file, tokens in sequence:
        file = file.replace("\\", "/")
        with open(
            f"{output_directory}/{file.split('/')[-1]}",
            "wt",
            encoding="utf-8",
        ) as f:
            f.write(textwrap.fill(" ".join(tokens), width=70))


sequence = load_data(input_file="../files/input")
cleaned_sequence = clean_text(sequence)
tokenized_sequence = tokenize(cleaned_sequence)
filtered_sequence = filter_tokens_b(tokenized_sequence)
filtered_sequence = remove_stopwords(filtered_sequence)
save_data(output_directory="../files/output", sequence=filtered_sequence)



# ==============================
# 🔹 Ejecución principal
# ==============================
def main(input_file, output_file, n=2):
    """Ejecuta el flujo principal de limpieza y guardado."""
    df = load_data(input_file)
    df = create_key(df, n)
    df = generate_cleaned_column(df)
    df.to_csv("files/test.csv", index=False)
    save_data(df, output_file)


if __name__ == "__main__":
    main(
        input_file="files/input.txt",
        output_file="files/output.txt",
    )

