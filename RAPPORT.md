# ClaimGuard AI — Rapport technique

**TEK-UP University · AI Engineering**
Khawla Hawari, Medamine Ben Fadhel et Khalil Ayeb

## Objectif

Un client affirme que son colis n’est jamais arrivé. Le suivi peut pourtant indiquer une livraison. ClaimGuard présente la déclaration du client, les informations de la commande et les passages des politiques commerciales afin qu’un employé puisse vérifier le dossier et préparer sa réponse.

Le prototype associe une interface Streamlit, des outils LangChain, un serveur MCP et une recherche documentaire Qdrant. Le dossier PDF restitue l’analyse initiale. L’employé peut modifier et télécharger le brouillon. La décision reste dans la session.

## Données et traitement documentaire

Le poste de démonstration contient 1 000 réclamations et 100 commandes. Les identifiants sont comparés en entier. En l’absence de commande ou de date exploitable, l’application demande un justificatif et laisse le score et le montant en attente. Le dépôt inclut quatre tickets fictifs et trois commandes pour reproduire ces deux situations sans partager les coordonnées du fichier local.

Les mesures reposent sur un instantané de 1 105 extraits, dont 105 issus de dix PDF et 1 000 clauses du catalogue. Les identifiants du catalogue de cet instantané diffèrent de ceux du fichier JSON actuel. Une nouvelle indexation peut donc modifier les classements. Les PDF de NovaRetail, Best Buy et Lenovo couvrent notamment les retours, les litiges de livraison et la garantie. La présence de plusieurs enseignes peut faire apparaître des règles contradictoires.

Le chargement reprend le TP 04. PyPDFLoader conserve la page. Le découpage utilise 900 caractères avec un chevauchement de 120. Les métadonnées comprennent le fichier, la page et l’empreinte SHA-256. Les clauses du catalogue utilisent leur numéro de ligne comme repère. Les exports PDF de ces mêmes clauses restent consultables dans la bibliothèque locale. Un second chargement de test a conservé les 1 105 extraits.

## Recherche, génération et outils

La recherche hybride associe MiniLM (`all-MiniLM-L6-v2`) et BM25 dans Qdrant. Le modèle `cross-encoder/ms-marco-MiniLM-L-6-v2` reclasse les candidats. La recherche interactive retient cinq passages parmi quinze candidats. Le dossier en cite trois. Le modèle GPT-OSS-20B, appelé via ChatGroq à température nulle, reçoit la question et les cinq passages. Le prompt du TP 05 lui demande de répondre à partir du contexte ou de signaler son incertitude.

L’option de revue de réclamation reprend la boucle du TP 03. L’assistant peut demander une nouvelle recherche et reçoit le résultat grâce au champ `tool_call_id`. La limite par défaut est de cinq tours. Les données de commande restent dans les vérifications locales. Le texte saisi et les passages accompagnent les appels Groq activés par l’utilisateur.

Le client MCP lance un processus serveur, initialise une session et découvre quatre outils. Il vérifie une commande, consulte sa garantie, recherche une politique et calcule une admissibilité indicative. Le test a exercé les quatre fonctions par le transport standard MCP. La date de référence du calcul est le 20 novembre 2026. Les indicateurs de risque suivent des règles déterministes. Les exemples de dommages sont prédéfinis et les photos importées demandent une inspection humaine.

## Évaluation de la recherche

Le jeu contient 52 questions, chacune avec une réponse de référence, un passage et un fichier source. Le TP 05 définit la pertinence par une suite commune de cinq mots dans le fichier attendu. Les 52 questions ont au moins un identifiant de référence. Cette approximation peut retenir un passage voisin partageant une formulation courante.

Le benchmark du TP compare six configurations sur vingt candidats. Chaque score est une moyenne par question.

- **Précision@5 et rappel@5** mesurent les ensembles de passages. La précision divise le nombre d’extraits pertinents retrouvés par cinq. Le rappel le divise par le nombre total d’extraits pertinents de la question.
- **MRR@10** tient compte du rang. Si le premier passage pertinent occupe le troisième rang, la question vaut 1/3. Elle vaut zéro si aucun des dix premiers passages ne convient.

| Recherche | Précision@5 | Rappel@5 | MRR@10 |
|---|---:|---:|---:|
| Dense | 18,85 % | 77,24 % | 0,6293 |
| Dense avec reclassement | 21,54 % | 86,86 % | 0,7877 |
| BM25 | 23,08 % | 94,55 % | 0,7724 |
| BM25 avec reclassement | 23,08 % | 93,59 % | 0,8136 |
| Hybride | 22,31 % | 90,71 % | 0,7409 |
| Hybride avec reclassement | 23,08 % | 93,59 % | 0,8133 |

Le reclassement hybride améliore le MRR de 0,0724 et le rappel à cinq de 2,88 points. BM25 seul obtient le meilleur rappel à cinq. BM25 avec reclassement arrive en tête pour le MRR, avec un écart de 0,0003 sur la version hybride reclassée. Le jeu de 52 questions reste trop petit pour conclure à une supériorité générale.

## Évaluation de la génération

Les 52 questions passent par la fonction `generate` du TP 05, avec les paramètres de la recherche interactive. Le modèle reçoit uniquement la question et les passages. Les références interviennent dans la notation après génération. Les 52 sorties comprennent 48 réponses et quatre abstentions, Q013, Q030, Q039 et Q052.

| Indicateur sur les 52 sorties | Moyenne | Interprétation |
|---|---:|---|
| F1 des mots distincts | 0,3570 | Deux fois le nombre de mots communs divisé par la somme des tailles des deux ensembles, après passage en minuscules. |
| Similarité cosinus | 0,5241 | Proximité entre les vecteurs MiniLM de la réponse et de la référence. |

Une formulation plus longue peut réduire le F1 même si la durée annoncée est exacte. La similarité cosinus peut rapprocher des phrases contenant des montants différents. Ces deux scores ne suffisent donc pas à établir l’exactitude factuelle.

**Exemple Q039.** La question porte sur l’autorisation exigée au-delà de 75 dollars. Le contexte contient une règle de Best Buy exigeant l’accord écrit du responsable régional de l’expérience client. Le modèle répond « I don't know ». Une règle NovaRetail figure également dans les passages. Cet exemple justifie une vérification de l’enseigne et de la source avant toute décision.

### Échantillon Ragas du TP

Le juge GPT-OSS-120B a évalué les deux premières questions, comme dans la démonstration du TP 05. La précision du contexte, le rappel du contexte et la fidélité atteignent chacun 1,000. La pertinence moyenne des réponses vaut 0,878. Le score d’exactitude factuelle vaut 0,000. Les deux réponses reprennent pourtant les délais de référence de 15 et 60 jours et ajoutent des précisions. Le désaccord avec le juge demande une revue humaine. Deux exemples sur les retours ne permettent pas de généraliser aux autres thèmes.

Les résultats portent sur les questions documentaires. Les brouillons clients, les décisions d’escalade et l’évaluation du risque nécessitent des annotations métier distinctes. L’expérience facultative de fine-tuning utilise les passages de référence comme corpus et se lit séparément.

## Reproduction et soutenance

Les commandes et les correspondances entre le code et les TP figurent dans le [README](README.md). La [présentation exécutable](ClaimGuard_AI_Walkthrough.ipynb) reprend le cas de livraison, les appels MCP et les deux benchmarks.

Résultats vérifiables dans [les six configurations](evaluation/benchmark_results.json), [les 52 réponses et leurs contextes](evaluation/generation_results.json) et [le détail du juge Ragas](evaluation/ragas_results.csv).
