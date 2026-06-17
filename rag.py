# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings

# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch

# # ==================================================
# # Embeddings
# # ==================================================

# embedding_model = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# # ==================================================
# # Chargement de FAISS
# # ==================================================

# vectorstore = FAISS.load_local(
#     "faiss_index",
#     embedding_model,
#     allow_dangerous_deserialization=True
# )

# # ==================================================
# # Modèle LLM
# # ==================================================

# MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# tokenizer.pad_token = tokenizer.eos_token

# dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     torch_dtype=dtype,
#     device_map="auto"
# )

# model.eval()

# # ==================================================
# # Configuration génération
# # ==================================================

# GENERATION_CONFIG = {
#     "max_new_tokens": 200,
#     "temperature": 0.3,
#     "top_p": 0.9,
#     "repetition_penalty": 1.15,
#     "do_sample": True,
# }

# # ==================================================
# # Prompt
# # ==================================================

# def construire_prompt(contexte, question):

#     return f"""
# Tu es un assistant universitaire francophone.

# Réponds uniquement à partir du contexte fourni.

# Si l'information n'existe pas dans le contexte répond :

# Information non disponible.

# Contexte :
# {contexte}

# Question :
# {question}

# Réponse :
# """

# # ==================================================
# # Recherche contexte
# # ==================================================

# def recuperer_contexte(question, k=5):

#     docs = vectorstore.similarity_search(question, k=k)

#     contexte = "\n\n".join(
#         [doc.page_content for doc in docs]
#     )

#     return contexte

# # ==================================================
# # Fonction principale
# # ==================================================

# @torch.inference_mode()
# def poser_question(question):

#     contexte = recuperer_contexte(question)

#     prompt = construire_prompt(contexte, question)

#     inputs = tokenizer(
#         prompt,
#         return_tensors="pt",
#         truncation=True,
#         max_length=2048
#     ).to(model.device)

#     outputs = model.generate(
#         **inputs,
#         **GENERATION_CONFIG,
#         pad_token_id=tokenizer.eos_token_id
#     )

#     response = tokenizer.decode(
#         outputs[0],
#         skip_special_tokens=True
#     )

#     if "Réponse :" in response:
#         response = response.split("Réponse :")[-1].strip()

#     return response

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

print("===================================")
print("Chargement des embeddings...")
print("===================================")

# ==================================================
# EMBEDDINGS
# ==================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings chargés")

# ==================================================
# CHARGEMENT FAISS
# ==================================================

print("Chargement de FAISS...")

vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

print("FAISS chargé")

# ==================================================
# MODELE
# ==================================================

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Chargement du tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token

print("Tokenizer chargé")

print("CUDA disponible :", torch.cuda.is_available())

dtype = torch.float16 if torch.cuda.is_available() else torch.float32

print("Chargement du modèle TinyLlama...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=dtype,
    device_map="auto"
)

model.eval()

print("Modèle chargé avec succès")

# ==================================================
# CONFIG GENERATION
# ==================================================

GENERATION_CONFIG = {
    "max_new_tokens": 50,
    "temperature": 0.3,
    "top_p": 0.9,
    "repetition_penalty": 1.15,
    "do_sample": True,
}

# ==================================================
# PROMPT
# ==================================================

def construire_prompt(contexte, question):

    return f"""
Tu es un assistant universitaire francophone.

Réponds uniquement à partir du contexte fourni.

Si l'information n'existe pas dans le contexte répond :

Information non disponible.

Contexte :
{contexte}

Question :
{question}

Réponse :
"""

# ==================================================
# RECHERCHE DU CONTEXTE
# ==================================================

def recuperer_contexte(question, k=3):

    print("Recherche des documents pertinents...")

    docs = vectorstore.similarity_search(
        question,
        k=k
    )

    print(f"{len(docs)} documents trouvés")

    contexte = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    return contexte

# ==================================================
# QUESTION / REPONSE
# ==================================================

@torch.inference_mode()
def poser_question(question):

    print("===================================")
    print("Nouvelle question reçue")
    print(question)
    print("===================================")

    print("1 - Début")

    contexte = recuperer_contexte(question)

    print("2 - Contexte récupéré")

    prompt = construire_prompt(
        contexte,
        question
    )

    print("3 - Prompt construit")

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to(model.device)

    print("4 - Tokenisation terminée")

    outputs = model.generate(
        **inputs,
        **GENERATION_CONFIG,
        pad_token_id=tokenizer.eos_token_id
    )

    print("5 - Génération terminée")

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("6 - Décodage terminé")

    if "Réponse :" in response:
        response = response.split("Réponse :")[-1].strip()

    print("7 - Réponse prête")

    return response