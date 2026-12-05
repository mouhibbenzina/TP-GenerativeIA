"""rag_outils.py : les briques du RAG (fournies : à lire, pas à écrire).

Un chunk = un Document LangChain : .page_content (texte) et .metadata
(file_name, page_label, type, statut, et score une fois la recherche faite : plus grand = meilleur).
"""
import re
import time
import unicodedata
from collections import Counter, defaultdict


# ---- Modèles ---------------------------------------------------------------
DOSSIER_CACHE = "./cache_llm"   # cache des réponses du modèle (supprimer ce dossier pour le vider)
PAUSE = 2.0                     # secondes minimum entre deux appels au modèle (évite le quota par minute)


def activer_cache():
    """Cache disque : un même prompt (avec le même modèle) n'est envoyé qu'une fois, la réponse est gardée.
    Un mesurer() rejoué, ou repris après un plantage, ne consomme plus de quota pour les appels déjà faits."""
    try:
        import litellm
        from litellm.caching.caching import Cache
        if litellm.cache is None:
            litellm.cache = Cache(type="disk", disk_cache_dir=DOSSIER_CACHE)
    except Exception as e:   # diskcache absent ou autre : on continue sans cache
        print(f"   (cache désactivé : {type(e).__name__})")


def creer_llm(modele="ollama/llama3.2", temperature=0):
    """Le modèle de langage (LiteLLM). Un seul paramètre : « fournisseur/nom »
    (ollama/llama3.2, groq/openai/gpt-oss-120b, openai/gpt-4o-mini). Les réponses sont mises en cache."""
    from langchain_litellm import ChatLiteLLM
    activer_cache()
    return ChatLiteLLM(model=modele, temperature=temperature, model_kwargs={"caching": True})


def embeddings_e5(nom="intfloat/multilingual-e5-small"):
    """Embeddings E5 en local. E5 veut un préfixe : « passage: » pour les textes, « query: » pour la question."""
    from langchain_core.embeddings import Embeddings
    from sentence_transformers import SentenceTransformer

    class E5(Embeddings):
        def __init__(self):
            self.modele = SentenceTransformer(nom)

        def embed_documents(self, textes):
            return self.modele.encode(["passage: " + t for t in textes], normalize_embeddings=True,
                                      show_progress_bar=False).tolist()

        def embed_query(self, texte):
            return self.modele.encode("query: " + texte, normalize_embeddings=True).tolist()

    return E5()


_dernier_appel = 0.0


def avec_reessai(fonction, *args, essais=5, attente=10):
    """Appel au modèle protégé : pause minimale entre deux appels, puis nouvelle tentative avec attente
    croissante (10, 20, 40, 80 s, un peu aléatoire) si le quota est atteint (erreur 429, délai dépassé)."""
    import random
    global _dernier_appel
    for i in range(essais):
        time.sleep(max(0.0, PAUSE - (time.time() - _dernier_appel)))
        try:
            return fonction(*args)
        except Exception as e:
            transitoire = any(m in str(e).lower() for m in ("429", "rate limit", "rate_limit", "too many requests",
                                                              "overloaded", "timeout"))
            if not transitoire or i == essais - 1:
                raise
            pause = round(attente * 2 ** i * random.uniform(0.8, 1.2))
            print(f"   … quota atteint, nouvelle tentative dans {pause} s")
            time.sleep(pause)
        finally:
            _dernier_appel = time.time()


# ---- Lire les documents ----------------------------------------------------
def _cle(ligne):
    """Une ligne sans ses chiffres : « Page 3 sur 40 » et « Page 4 sur 40 » se ressemblent."""
    return re.sub(r"\d+", "#", ligne.strip())


def nettoyer(pages, seuil=0.4):
    """Retire en-têtes, pieds de page et numéros répétés, et normalise les espaces (modifie les pages sur place).
    Une ligne est retirée si, en haut ou en bas des pages, elle revient sur au moins `seuil` des pages d'un fichier.
    Les lignes qui commencent par « Article » ne sont jamais retirées."""
    par_fichier = defaultdict(list)
    for p in pages:
        par_fichier[p.metadata.get("file_name", "?")].append(p)
    for nom, groupe in par_fichier.items():
        retirees = set()
        if len(groupe) >= 4:
            compte = Counter()
            for p in groupe:
                lignes = [l for l in p.page_content.splitlines() if l.strip()]
                compte.update({_cle(l) for l in lignes[:2] + lignes[-2:]})
            retirees = {c for c, m in compte.items() if m / len(groupe) >= seuil and len(c) <= 100
                        and not re.match(r"(?i)^(article|art\.)\b", c)}
        n = 0
        for p in groupe:
            gardees = []
            for l in p.page_content.splitlines():
                if l.strip() and _cle(l) in retirees:
                    n += 1
                else:
                    gardees.append(l)
            texte = re.sub(r"[\u00a0\u202f\u200b]", " ", "\n".join(gardees))
            p.page_content = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", texte)).strip()
        print(f"   {nom:<28} {len(groupe):>4} pages, {n} ligne(s) répétée(s) retirée(s)")
    return pages


# ---- Chunks : scores, affichage, envoi au modèle ---------------------------
def avec_score(doc, score):
    """Copie du chunk avec metadata["score"] = score."""
    from langchain_core.documents import Document
    return Document(page_content=doc.page_content, metadata={**doc.metadata, "score": round(float(score), 4)})


def vers_chunks(resultats):
    """[(chunk, distance)] renvoyé par Chroma -> chunks avec score = 1 - distance cosinus."""
    return [avec_score(d, 1 - dist) for d, dist in resultats]


def formater(chunks):
    """Le texte envoyé au modèle : chaque chunk précédé de sa source, pour que le modèle cite [fichier, page N]."""
    return "\n\n".join(
        f"[{c.metadata.get('file_name', '?')}, page {c.metadata.get('page_label', '-')}] "
        f"(type : {c.metadata.get('type', 'inconnu')}, statut : {c.metadata.get('statut', 'inconnu')})\n{c.page_content}"
        for c in chunks)


def afficher(chunks, longueur=110):
    """Liste compacte : rang, score, source, début du texte."""
    for i, c in enumerate(chunks, 1):
        m = c.metadata
        print(f"#{i}  score={m.get('score', 0):.2f}  {m.get('file_name', '?')} p.{m.get('page_label', '-')} [{m.get('type', '')}]")
        print(f"      {' '.join(c.page_content.split())[:longueur]}…")


# ---- Recherche par les mots exacts (BM25) ----------------------------------
_MOTS_VIDES = set("""le la les l un une des du de d et ou en au aux a à ce ces cette son sa ses leur leurs que qui quoi
dont est sont etre être par pour sur dans avec sans ne pas plus se il elle ils elles on je tu nous vous y mon ma mes
ton ta tes the of and parle moi dit""".split())


def _mots(texte):
    """Minuscules, sans accents, sans mots vides, coupés à 6 lettres. Un mot suivi d'un numéro (« article 7 »)
    devient aussi un seul mot « articl_7 » : sans cela, « 7 » seul se trouve partout (« 7 jours »)."""
    texte = unicodedata.normalize("NFKD", texte.lower()).encode("ascii", "ignore").decode()
    mots = re.findall(r"[a-z0-9]+", texte)
    simples = [m[:6] for m in mots if m not in _MOTS_VIDES]
    couples = [f"{mots[i - 1][:6]}_{m}" for i, m in enumerate(mots) if i > 0 and m.isdigit() and not mots[i - 1].isdigit()]
    return simples + couples


class Bm25:
    """Recherche par les mots (rank_bm25) : un chunk est bien classé s'il contient souvent les mots rares de la question."""

    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.index = BM25Okapi([_mots(c.page_content) for c in chunks]) if chunks else None

    def chercher(self, question, k, types=None, statut=None):
        """Les k meilleurs chunks ayant au moins un mot rare en commun ; mêmes filtres que la recherche par le sens."""
        if self.index is None:
            return []
        scores = self.index.get_scores(_mots(question))
        notes = [(float(s), i) for i, (s, c) in enumerate(zip(scores, self.chunks))
                 if s > 0 and (not types or c.metadata.get("type") in types)
                 and (not statut or c.metadata.get("statut") == statut)]
        return [avec_score(self.chunks[i], s) for s, i in sorted(notes, reverse=True)[:k]]