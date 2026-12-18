# ClaimGuard AI — Rapport technique

**TEK-UP University · AI Engineering**
Khawla Hawari, Medamine Ben Fadhel et Khalil Ayeb

## Objectif

Un client affirme que son colis n’est jamais arrivé. Le suivi peut pourtant indiquer une livraison. ClaimGuard présente la déclaration du client, les informations de la commande et les passages des politiques commerciales afin qu’un employé puisse vérifier le dossier et préparer sa réponse.

Le prototype associe une interface Streamlit, des outils LangChain, un serveur MCP et une recherche documentaire Qdrant. Le dossier PDF restitue l’analyse initiale. L’employé peut modifier et télécharger le brouillon. La décision reste dans la session.

## Données et traitement documentaire

Le poste de démonstration contient 1 000 réclamations et 100 commandes. Les identifiants sont comparés en entier. En l’absence de commande ou de date exploitable, l’application demande un justificatif et laisse le score et le montant en attente. Le mode de démonstration utilise 100 tickets fictifs et 99 commandes. Le ticket TCK-4 permet de vérifier le traitement d’une commande introuvable.

Les mesures reposent sur un instantané de 1 105 extraits, dont 105 issus de dix PDF et 1 000 clauses du catalogue. La collection novaretail_policies_ft contient les vecteurs du modèle ajusté. La collection d’origine reste séparée. Les PDF de NovaRetail, Best Buy et Lenovo couvrent notamment les retours, les litiges de livraison et la garantie. La présence de plusieurs enseignes peut faire apparaître des règles contradictoires.

Le chargement reprend le TP 04. PyPDFLoader conserve la page. Le découpage utilise 900 caractères avec un chevauchement de 120. Les métadonnées comprennent le fichier, la page et l’empreinte SHA-256. Les clauses du catalogue utilisent leur numéro de ligne comme repère. Les exports PDF de ces mêmes clauses restent consultables dans la bibliothèque locale. Un second chargement de test a conservé les 1 105 extraits.

## Recherche, génération et outils

La recherche hybride associe MiniLM ajusté et BM25 dans Qdrant. Nous avons entraîné `all-MiniLM-L6-v2` sur 20 paires question-passage pendant trois époques avec MultipleNegativesRankingLoss. Le même modèle encode les passages et les requêtes. Le modèle `cross-encoder/ms-marco-MiniLM-L-6-v2` reclasse les candidats. La recherche interactive retient cinq passages parmi quinze candidats. Le dossier en cite trois. Le modèle GPT-OSS-20B, appelé via ChatGroq à température nulle, reçoit la question et les cinq passages. Le prompt du TP 05 lui demande de répondre à partir du contexte ou de signaler son incertitude.

L’option de revue de réclamation reprend la boucle du TP 03. L’assistant peut demander une nouvelle recherche et reçoit le résultat grâce au champ `tool_call_id`. La limite par défaut est de cinq tours. Les données de commande restent dans les vérifications locales. Le texte saisi et les passages accompagnent les appels Groq activés par l’utilisateur.

Le client MCP lance un processus serveur, initialise une session et découvre quatre outils. Il vérifie une commande, consulte sa garantie, recherche une politique et calcule une admissibilité indicative. Le test a exercé les quatre fonctions par le transport standard MCP. La date de référence du calcul est le 20 novembre 2026. Les indicateurs de risque suivent des règles déterministes. Les exemples de dommages sont prédéfinis et les photos importées demandent une inspection humaine.

## Évaluation de la recherche

Le jeu contient 52 questions, chacune avec une réponse de référence, un passage et un fichier source. Le TP 05 définit la pertinence par une suite commune de cinq mots dans le fichier attendu. Les 52 questions ont au moins un identifiant de référence. Cette approximation peut retenir un passage voisin partageant une formulation courante.

Le benchmark du TP compare six configurations sur vingt candidats. Chaque score est une moyenne par question.

- **Précision@5 et rappel@5** mesurent les ensembles de passages. La précision divise le nombre d’extraits pertinents retrouvés par cinq. Le rappel le divise par le nombre total d’extraits pertinents de la question.
- **MRR@10** tient compte du rang. Si le premier passage pertinent occupe le troisième rang, la question vaut 1/3. Elle vaut zéro si aucun des dix premiers passages ne convient.

| Recherche | Précision@5 | Rappel@5 | MRR@10 |
|---|---:|---:|---:|
| Dense | 19,23 % | 79,17 % | 0,6151 |
| Dense avec reclassement | 21,54 % | 86,86 % | 0,7877 |
| BM25 | 23,08 % | 94,55 % | 0,7724 |
| BM25 avec reclassement | 23,08 % | 93,59 % | 0,8136 |
| Hybride | 22,31 % | 91,67 % | 0,7521 |
| Hybride avec reclassement | 23,08 % | 93,59 % | 0,8133 |

Avec MiniLM ajusté, le reclassement hybride améliore le MRR de 0,0612 et le rappel à cinq de 1,92 point. Après reclassement, le MRR et le rappel à cinq restent identiques à ceux du précédent benchmark hybride. BM25 seul obtient le meilleur rappel à cinq. BM25 avec reclassement arrive en tête pour le MRR, avec un écart de 0,0003 sur la version hybride reclassée. Le jeu de 52 questions reste trop petit pour conclure à une supériorité générale.

## Évaluation de la génération

Les résultats de génération et de Ragas concernent le précédent index MiniLM de base. Les 52 questions passent par la fonction `generate` du TP 05, avec les paramètres de la recherche interactive. Le modèle reçoit uniquement la question et les passages. Les références interviennent dans la notation après génération. Les 52 sorties comprennent 48 réponses et quatre abstentions, Q013, Q030, Q039 et Q052.

Nous avons conservé les [références et résultats initiaux](evaluation/baseline/) puis réécrit les 52 réponses de référence à partir des documents cités. Chaque réponse précise le contexte utile, par exemple le commerçant, le type de contrat, le délai et les conditions applicables. Les questions, les passages de référence, les documents retrouvés et les réponses de GPT-OSS-20B sont identiques dans les deux séries. Aucun nouveau tirage du modèle n’intervient dans cette comparaison.

| Moyenne sur 52 sorties | Références initiales | Références révisées |
|---|---:|---:|
| F1 des mots distincts | 0,3570 | 0,4625 |
| Similarité cosinus MiniLM | 0,5241 | 0,6657 |

Le F1 compare les ensembles de mots après passage en minuscules. La similarité cosinus compare les représentations vectorielles. La hausse mesure la sensibilité des scores à la rédaction des références. Elle ne démontre aucune amélioration du modèle. La révision intervient après examen des deux premiers cas. Un lot indépendant reste nécessaire pour valider la généralisation.

### Comparaison Ragas sur les deux questions initiales

Les cinq métriques du TP 05 utilisent le même juge GPT-OSS-120B. La fidélité vérifie les affirmations par rapport aux passages retrouvés. L’exactitude factuelle compare les affirmations de la réponse à celles de la référence, dans les deux sens. Une référence très courte peut omettre les conditions nécessaires pour reconnaître une réponse exacte.

| Moyenne sur Q001 et Q002 uniquement | Avant | Après |
|---|---:|---:|
| Précision du contexte | 1,000 | 1,000 |
| Rappel du contexte | 1,000 | 1,000 |
| Fidélité | 1,000 | 1,000 |
| Pertinence de la réponse | 0,878 | 0,878 |
| Exactitude factuelle | 0,000 | 0,835 |

Pour Q001, la référence identifie désormais Best Buy, le produit concerné et le point de départ du délai de 15 jours. Le score d’exactitude passe de 0 à 1. Pour Q002, le juge accepte le délai de 60 jours, mais relève que la réponse omet la condition d’adhésion active. Le score passe de 0 à 0,67. Cette condition figure dans le document et reste dans la référence.

### Suivi des 52 questions

Le [bilan Ragas](evaluation/ragas_summary.csv) indique pour chaque métrique le nombre de scores obtenus, la moyenne, les échecs et les calculs en attente. Une valeur absente est exclue de la moyenne. Les moyennes restent provisoires jusqu’à la fin des calculs. Les quatre abstentions restent dans le jeu de test. Les appels identiques peuvent être servis par le cache du TP.

### Vérification des réponses dans les documents

Q003 illustre une limite du juge sur les nouvelles références. La réponse et la référence indiquent toutes deux 14 jours. La réponse précise le départ du délai à la livraison, tandis que la référence précise les clients concernés. Le juge accepte les affirmations au regard des passages (fidélité de 1), puis rejette les formulations dans les deux sens lors de la comparaison avec la référence (exactitude factuelle de 0). La politique de retour confirme le délai et le point de départ pour un colis livré. Nous conservons ce score et documentons le désaccord.

| Question | Observation | Conséquence |
|---|---|---|
| Q009 | La réponse rejette le retour en cas d’accessoire essentiel manquant. Best Buy prévoit une retenue correspondant à la valeur de remplacement. | Identifier l’enseigne avant d’appliquer une règle. |
| Q027 | Le modèle exige un numéro de rapport de police sans citer le seuil de 300 dollars de la règle Best Buy. | Vérifier les seuils et les exceptions. |
| Q031 | Le modèle limite la garantie batterie Geek Squad à 12 mois. Le document applique la règle des 80 % pendant la durée du contrat. | Distinguer le contrat de protection de la garantie constructeur. |
| Q033 | Le modèle cite la réparation puis le remplacement. Il omet le troisième recours, un avoir si aucun modèle équivalent n’est disponible. | Vérifier la liste complète des recours. |
| Q039 | Le document Best Buy exige une autorisation écrite du responsable régional au-delà de 75 dollars. Le modèle répond « I don't know » malgré la présence du passage. | Distinguer une abstention d’un échec de recherche. |
| Q051 | La réponse attribue à Best Buy le délai de 14 jours de NovaRetail. Le document Best Buy prévoit 15 jours pour un téléviseur éligible. | La présence du bon passage ne garantit pas la sélection de la bonne règle. |

Ces exemples décrivent des erreurs de contenu et des omissions dans les sorties enregistrées. Ils ne constituent pas une mesure de précision humaine sur l’ensemble du jeu.

Les résultats portent sur les questions documentaires. Les brouillons clients, les décisions d’escalade et l’évaluation du risque nécessitent des annotations métier distinctes. L’expérience de fine-tuning sur 50 passages de référence se lit séparément. Quatre passages figurent aussi parmi les exemples d’entraînement.

## Reproduction et soutenance

Les commandes et les correspondances entre le code et les TP figurent dans le [README](README.md). La [présentation exécutable](ClaimGuard_AI_Walkthrough.ipynb) reprend le cas de livraison, les appels MCP et les deux benchmarks.

Résultats vérifiables dans [les six configurations](evaluation/benchmark_results.json), [les 52 réponses et leurs contextes](evaluation/generation_results.json) et [le détail du juge Ragas](evaluation/ragas_results.csv).
