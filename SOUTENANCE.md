# ClaimGuard AI — Parcours de soutenance technique

## Démonstration avec le ticket fictif de Maya

Le suivi indique une livraison avec signature. Maya déclare qu’elle n’a jamais reçu son ordinateur. Dans Streamlit, le conseiller lance l’analyse, examine les données de commande et consulte les politiques citées avant de traiter le dossier.

| Étape | Code à montrer | Explication |
| --- | --- | --- |
| Lancer le traitement | [app.py](app.py#L366), [claim_agent.py](src/claim_agent.py#L69) | Streamlit transmet la réclamation à `run_claim_agent`, qui coordonne les vérifications, la recherche documentaire et la préparation du dossier. |
| Indexer les politiques | [ingestion.py](src/ingestion.py#L101-L147) | Les PDF sont découpés en segments de 900 caractères avec 120 caractères de chevauchement. Chaque clause du catalogue JSON devient un passage. Qdrant conserve les représentations et les métadonnées de source. |
| Chercher et reclasser | [retriever.py](src/retriever.py#L20-L53), [reranker.py](src/reranker.py#L20-L48) | MiniLM cherche par le sens et BM25 par les termes. La recherche hybride propose 15 candidats. Le Cross-Encoder lit chaque paire question–passage et les reclasse. La recherche interactive conserve 5 passages. |
| Afficher les citations | [retriever.py](src/retriever.py#L55-L89), [tools.py](src/tools.py#L69-L87) | Le dossier affiche 3 extraits avec le nom du fichier et la page du PDF ou la ligne du catalogue. |
| Générer une réponse documentaire | [generation.py](src/generation.py#L6-L19) | GPT-OSS-20B reçoit la question et les extraits. Le prompt lui demande de signaler quand le contexte ne permet pas de répondre. |
| Montrer les appels d’outils | [claim_agent.py](src/claim_agent.py#L49-L66), [demo_mcp_client.py](demo_mcp_client.py#L21-L30) | Dans la revue optionnelle, le modèle peut relancer la recherche documentaire. Le client MCP découvre et appelle quatre outils métier via `list_tools` et `call_tool`. |
| Calculer le risque | [risk_engine.py](src/risk_engine.py#L27-L60), [seuil d’escalade](src/risk_engine.py#L81-L98) | Le dossier de Maya part de 10 points, ajoute 45 pour la livraison contestée malgré la signature et 15 pour la valeur du produit. À 70 points, le code recommande une vérification par un responsable. |

## Vérifier les résultats

- [Benchmark de retrieval](evaluation/03_evaluate_retrieval.py#L21-L47) et [résultats](evaluation/benchmark_results.json). Le script compare six configurations sur 52 questions. Il utilise 20 candidats et calcule la précision, le rappel et le MRR. Avec le reclassement, le MRR@10 de l’hybride passe de 0,7409 à 0,8133.
- [Évaluation des réponses](evaluation/05_evaluate_generation.py#L20-L28) et [juge Ragas](evaluation/06_ragas.py#L32-L72). Le F1 des mots et la similarité cosinus comparent la sortie au corrigé. Ragas évalue aussi la qualité des passages, la fidélité, la pertinence et l’exactitude factuelle.
- [Question 51](evaluation/questions.jsonl#L51). Le bon passage Best Buy figure dans les résultats, mais le modèle applique une règle NovaRetail. Cet exemple motive un filtre par enseigne dès la recherche.
