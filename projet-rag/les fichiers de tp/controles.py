"""controles.py : des contrôles ✔ / ✘ pour un notebook de TP. Ce n'est pas du RAG.

controle(...)  affiche ✔ (ça marche) ou ✘ (concept à revoir)
jalon(...)     fin d'étape : « Bravo » seulement si tous les ✔ sont réussis
"""

resultats = {}          # message -> réussi ? (relancer une cellule remplace l'ancien résultat)


def controle(condition, ok, aide=""):
    """Affiche ✔ si le test réussit, sinon ✘ avec l'aide.
    condition : un booléen, ou une lambda (une erreur Python donne alors un ✘ au lieu de planter)."""
    try:
        reussi = bool(condition() if callable(condition) else condition)
    except Exception as e:
        reussi, aide = False, f"{aide} (erreur : {e})"
    resultats[ok] = reussi
    print(f"✔ {ok}" if reussi else f"✘ {ok}\n   → {aide}")
    return reussi


def jalon(titre):
    """« Bravo » si tous les contrôles depuis le dernier jalon sont ✔ ; sinon liste ce qu'il faut corriger."""
    echecs = [m for m, r in resultats.items() if not r]
    if resultats and not echecs:
        print(f"\n🏁 Bravo ! Jalon atteint : {titre}")
        resultats.clear()                              # l'étape suivante repart de zéro
        return True
    print(f"\n🏁 Jalon pas encore atteint : {titre}")
    for m in echecs:
        print(f"   ✘ {m}")
    return False


def verifier_environnement(modele, dossier=None):
    """✔ / ✘ pour : Python, bibliothèques, modèle (clé dans .env ou serveur Ollama), documents."""
    import os, sys
    from importlib import metadata
    controle(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]}", "installez Python 3.10 ou plus récent")
    absents = []
    for nom in ["langchain-core", "langchain-community", "langchain-text-splitters", "langchain-chroma", "langchain-litellm",
                "sentence-transformers", "chromadb", "pypdf", "rank-bm25", "ragas", "python-dotenv", "gradio", "pandas"]:
        try:
            metadata.version(nom)
        except metadata.PackageNotFoundError:
            absents.append(nom)
    controle(not absents, "bibliothèques installées", f"manquantes : {absents} ; pip install -r requirements.txt, puis redémarrer le noyau")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    fournisseur = modele.split("/", 1)[0].lower() if "/" in modele else ""
    controle(bool(fournisseur), f"modèle « {modele} » bien écrit (fournisseur/nom)", "exemples : ollama/llama3.2, groq/openai/gpt-oss-120b")
    cles = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
            "mistral": "MISTRAL_API_KEY", "gemini": "GEMINI_API_KEY"}
    if fournisseur == "ollama":
        import urllib.request
        def serveur():
            urllib.request.urlopen("http://localhost:11434", timeout=2)
            return True
        controle(serveur, "serveur Ollama joignable (localhost:11434)", f"lancez Ollama puis : ollama pull {modele.split('/', 1)[1]}")
    elif fournisseur in cles:
        controle(lambda: os.environ.get(cles[fournisseur], "") not in ("", "votre_cle"), f"clé {cles[fournisseur]} chargée depuis .env",
                 f"ajoutez {cles[fournisseur]}=... dans le fichier .env, puis redémarrez le noyau")
    if dossier:
        controle(lambda: os.path.isdir(dossier) and any(not f.startswith(".") for f in os.listdir(dossier)),
                 f"documents trouvés dans {dossier}", f"déposez les PDF dans {dossier}")


def essayer(fonction, defaut=None):
    """Exécute la fonction ; si un TROU n'est pas encore écrit (erreur Python), affiche un message court et renvoie `defaut`."""
    try:
        return fonction()
    except Exception as e:
        print(f"   (pas encore possible : {type(e).__name__} : {e})")
        return defaut


def texte_prompt(prompt):
    """Le texte d'un ChatPromptTemplate, pour vérifier qu'un TROU a été remplacé."""
    try:
        return "\n".join(m.prompt.template for m in prompt.messages)
    except Exception:
        return getattr(prompt, "template", str(prompt))
