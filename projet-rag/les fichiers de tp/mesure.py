"""mesure.py : mesurer un assistant RAG (ou un agent). Ce n'est pas du RAG : on le MESURE.

Recherche : rang, hit_at_k, mrr.  Réponse : refus_ok, citations_valides.  Tout rejouer : banc_de_test, tableau.
Option RAGAS (un modèle-juge note les réponses) : donnees_ragas, ajouter_ragas.

Un chunk   : objet avec .page_content (texte) et .metadata (dict : "file_name", "page_label").
Une question : dict {"nom", "question", "preuves": [(fichier, mot), ...]}   ou   {"nom", "question", "refus": True}
"""
import re


def contient(texte, mot):
    """Vrai si le mot (ou groupe de mots) est dans le texte."""
    motif = r"\b" + r"\s+".join(re.escape(m) for m in mot.split()) + r"\b"
    return re.search(motif, texte, re.IGNORECASE) is not None


def rang(chunks, preuves):
    """Rang (1 = premier) du bon chunk ; 0 s'il est absent.
    preuves = [(fichier, mot), ...] : toutes doivent être retrouvées, on rend le rang de la dernière."""
    rangs = [next((i for i, c in enumerate(chunks, 1)
                   if c.metadata["file_name"] == f and contient(c.page_content, m)), 0)
             for f, m in preuves]
    return 0 if 0 in rangs else max(rangs)


def hit_at_k(rangs):
    """Part des questions dont le bon chunk est retrouvé. [1, 0, 2] -> 2/3."""
    return sum(r != 0 for r in rangs) / len(rangs)


def mrr(rangs):
    """Moyenne de 1/rang (un rang 0 compte pour 0). [1, 0, 2] -> (1 + 0 + 0,5) / 3 = 0,5."""
    return sum(1 / r for r in rangs if r != 0) / len(rangs)


def refus_ok(reponse, phrase_refus):
    """Vrai si la réponse contient la phrase de refus attendue."""
    return phrase_refus.lower() in reponse.lower().replace("’", "'")


def citations_valides(reponse, chunks):
    """(valides, total) : combien de [fichier, page N] citées correspondent à un chunk réellement envoyé."""
    envoyes = {(c.metadata["file_name"].lower(), str(c.metadata["page_label"])) for c in chunks}
    citees = re.findall(r"\[([^\[\]]+?),\s*pages?\s*(\w+)\s*\]", reponse)
    return sum((f.strip().lower(), p) in envoyes for f, p in citees), len(citees)


def banc_de_test(nom, chercher, repondre, questions, phrase_refus):
    """Rejoue les questions et renvoie UNE ligne de tableau (un dict).
    chercher(q) -> chunks     repondre(q, chunks) -> texte     (q = le dict de la question)"""
    ligne, rangs, cit_ok, cit_tot = {"Version": nom}, [], 0, 0
    for q in questions:
        chunks = chercher(q)
        reponse = repondre(q, chunks)
        if q.get("refus"):
            ligne[q["nom"]] = "refus OK" if refus_ok(reponse, phrase_refus) else "ÉCHEC"
        else:
            r = rang(chunks, q["preuves"])
            ligne[q["nom"]] = f"rang {r}" if r else "ABSENT"
            rangs.append(r)
            v, t = citations_valides(reponse, chunks)
            cit_ok, cit_tot = cit_ok + v, cit_tot + t
    ligne["hit@k"], ligne["MRR"] = round(hit_at_k(rangs), 2), round(mrr(rangs), 2)
    ligne["Citations"] = f"{cit_ok}/{cit_tot}"
    return ligne


def nom_version(options):
    """Nom de la ligne du tableau : « V2 · seuil + filtre »."""
    court = {"reordonnancement": "rerank", "condensation": "compress.", "decomposition": "décomp."}
    actives = [court.get(o, o) for o, v in options.items() if v]
    return f"V{len(actives)} · " + (" + ".join(actives) if actives else "RAG simple")


def preuves_trouvees(pages, questions):
    """Liste des (question, fichier, mot) dont le mot-preuve est introuvable dans le document : doit être vide.
    Un mot-preuve mal recopié fausserait toute la mesure."""
    return [(q["nom"], f, m) for q in questions for f, m in q.get("preuves", [])
            if not any(contient(p.page_content, m) for p in pages if p.metadata["file_name"] == f)]


def tableau(lignes, ligne, fichier_md=None):
    """Ajoute la ligne au tableau (ou remplace la même version), l'affiche et l'enregistre en Markdown."""
    import pandas as pd
    lignes[:] = [l for l in lignes if l["Version"] != ligne["Version"]] + [ligne]
    df = pd.DataFrame(lignes).set_index("Version")
    if fichier_md:
        cols = ["Version"] + list(df.columns)
        md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join([v] + [str(x) for x in r]) + " |" for v, r in df.iterrows()]
        with open(fichier_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df)
    return df


def donnees_ragas(questions, chercher, repondre):
    """Données pour RAGAS : une ligne par question à réponse (la question « refus » reste évaluée par banc_de_test).
    Même contrat que banc_de_test : chercher(q) -> chunks ; repondre(q, chunks) -> texte."""
    lignes = []
    for q in questions:
        if q.get("refus"):
            continue
        chunks = chercher(q)
        lignes.append({"user_input": q["question"], "retrieved_contexts": [c.page_content for c in chunks],
                       "response": repondre(q, chunks), "reference": q.get("reference")})
    return lignes


def ajouter_ragas(lignes, nom, resultat):
    """Ajoute au tableau RAGAS la moyenne de chaque critère (resultat = ce que renvoie ragas.evaluate)."""
    import pandas as pd
    df = resultat.to_pandas().select_dtypes("number")
    for critere, n in df.isna().sum().items():
        if n:
            print(f"   attention : « {critere} » non calculé pour {int(n)} question(s) sur {len(df)} (le juge a échoué)")
    ligne = {"Version": nom, **{c: round(float(v), 2) for c, v in df.mean().items()}}
    lignes[:] = [l for l in lignes if l["Version"] != nom] + [ligne]
    try:
        from IPython.display import display
        display(pd.DataFrame(lignes).set_index("Version"))
    except ImportError:
        print(pd.DataFrame(lignes).set_index("Version"))
    return ligne
