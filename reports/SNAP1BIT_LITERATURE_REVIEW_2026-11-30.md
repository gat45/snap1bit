# SNAP1BIT — revue de littérature 1-bit, binaire, ternaire et inference edge

Date : 2026-11-30  
Dépôt : https://github.com/gat45/snap1bit  
Question : quelles méthodes de représentation, quantification et exécution peuvent éclairer Q1_0 sur Hexagon HTP v81 ?  
Mode d'audit : sequential-single-agent. Revue documentaire multi-sources.  
Limite : revue structurée des travaux les plus pertinents identifiés, pas une prétention à l'exhaustivité bibliométrique mondiale. Les nombres de citations n'ont pas été récupérés de façon homogène et ne sont donc pas inventés.

## Sommaire

1. [Lecture rapide](#1-lecture-rapide)
2. [Fondations des LLM binaires et ternaires](#2-fondations-des-llm-binaires-et-ternaires)
3. [Quantification binaire post-training](#3-quantification-binaire-post-training)
4. [Rotations, Hadamard et compensation des erreurs](#4-rotations-hadamard-et-compensation-des-erreurs)
5. [Kernels et systèmes d'inférence low-bit](#5-kernels-et-systèmes-dinférence-low-bit)
6. [Travaux 2025–2026](#6-travaux-2025–2026)
7. [Ressources pédagogiques et industrielles](#7-ressources-pédagogiques-et-industrielles)
8. [Synthèse pour snap1bit](#8-synthèse-pour-snap1bit)
9. [Bibliographie indexée](#9-bibliographie-indexée)

## 1. Lecture rapide

La littérature distingue deux familles qui répondent à des problèmes différents :

- **Modèles entraînés à faible précision** : les poids sont ternaires ou binaires pendant l'entraînement. Le modèle apprend à vivre avec cette représentation.
- **Compression post-training** : un modèle pré-entraîné est converti en binaire/ternaire. La qualité est plus difficile à conserver et nécessite souvent des masques de poids saillants, des résidus, des transformations, une reconstruction ou du fine-tuning.

Le Q1_0 GGML de snap1bit est un format bipolaire post-training ou d'import, avec échelle FP16 par bloc. Il n'est ni BitNet b1.58 ni TQ1_0. L'expérience Nanbeige du dépôt illustre le risque : le chemin HTP peut être numériquement correct et rapide alors que la PPL du modèle quantifié est inutilisable. [snap1bit README](https://github.com/gat45/snap1bit/blob/main/README.md)

La piste la plus utile pour snap1bit n'est donc pas « passer tous les poids à 1 bit ». C'est combiner un format d'exécution Q1_0 correct, une quantification mixte sensible par tenseur, et des kernels adaptés à l'architecture.

## 2. Fondations des LLM binaires et ternaires

### 2.1 BitNet: Scaling 1-bit Transformers for Large Language Models (2023)

Wang et al. introduisent BitNet, une architecture d'entraînement conçue pour les poids binaires. C'est un travail de training-time quantization, pas une recette qui rend Q1_0 PTQ universel.  
Source : https://arxiv.org/abs/2310.11453  
Auteurs : Shuming Ma et collaborateurs, Microsoft Research.  
Année : 2023. Citation count : non collecté dans cet audit.

### 2.2 The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (2024)

Ma et al. introduisent BitNet b1.58, avec poids {-1,0,+1}. Le zéro ajoute une capacité de représentation que Q1_0 n'a pas. Le papier propose une recette de modèle et d'entraînement natif. Il ne valide pas la conversion post-training arbitraire vers Q1_0.  
Source : https://arxiv.org/abs/2402.17764  
Auteurs : Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang, Li Dong, Ruiping Wang, Jilong Xue, Furu Wei.  
Année : 2024. Citation count : non collecté dans cet audit.

Extrait :

~~~text
every single parameter (or weight) of the model is ternary {-1, 0, 1}
~~~

[The Era of 1-bit LLMs (2024/02), abstract]

### 2.3 BitNet b1.58 2B4T Technical Report (2025)

Le modèle public Microsoft a environ 2,4B paramètres et a été entraîné sur 4T tokens. Le model card précise que les poids sont ternaires et que le modèle a été entraîné avec ce schéma ; il ne s'agit pas d'un modèle BF16 quantifié après coup. Les activations sont décrites en W1.58A8.  
Sources : https://arxiv.org/abs/2504.12285 ; https://huggingface.co/microsoft/bitnet-b1.58-2B-4T  
Auteurs : Microsoft Research, voir le rapport technique et model card.  
Année : 2025. Citation count : non collecté dans cet audit.

### 2.4 TernaryLM (2026)

TernaryLM décrit un modèle 132M entraîné nativement en ternaire avec STE et scaling adaptatif par couche. Les résultats portent sur TinyStories et MRPC. L'échelle du modèle et les tâches ne permettent pas de conclure à une qualité comparable sur les LLM 7B–70B ou sur Hexagon.  
Source : https://arxiv.org/abs/2602.07374  
Auteurs : Nisharg Nargund et Priyesh Shukla.  
Année : 2026. Citation count : non collecté dans cet audit.

## 3. Quantification binaire post-training

### 3.1 PB-LLM: Partially Binarized Large Language Models (ICLR 2024)

PB-LLM préserve une fraction de poids saillants en précision supérieure et binarise le reste. Le papier montre que la binarisation naïve peut faire s'effondrer les capacités du modèle. La version PTQ utilise une reconstruction guidée par Hessienne ; la voie QAT gèle les poids saillants.  
Sources : https://arxiv.org/abs/2310.00034 ; https://proceedings.iclr.cc/paper_files/paper/2024/hash/3ab228c4703c4459b1a600ebadc5732c-Abstract-Conference.html  
Auteurs : Yuzhang Shang, Zhihang Yuan, Qiang Wu, Zhen Dong.  
Venue : ICLR 2024. Citation count : non collecté dans cet audit.

**Intérêt pour snap1bit :** tester une sélection de poids saillants et une politique mixte au lieu de convertir tous les tenseurs en Q1_0. Les masques et les opérations supplémentaires ont toutefois un coût runtime qui doit être mesuré sur HTP.

### 3.2 BiLLM: Pushing the Limit of Post-Training Quantization for LLMs (ICML 2024)

BiLLM identifie les poids saillants, puis utilise une approximation résiduelle binaire pour réduire l'erreur. Le papier rapporte une PPL de 8,41 sur LLaMA2-70B à 1,08 bit/poids dans son protocole. Ce résultat ne signifie pas qu'un format Q1_0 GGML simple reproduit BiLLM : le masque, le résidu et le layout font partie de la méthode.  
Sources : https://arxiv.org/abs/2402.04291 ; https://proceedings.mlr.press/v235/huang24q.html  
Auteurs : Wei Huang et al.  
Venue : ICML 2024, PMLR 235. Citation count : non collecté dans cet audit.

**Intérêt pour snap1bit :** concevoir des variantes Q1_0 + résidu ou Q1_0 + outlier tensors. Mesurer si l'économie de mémoire compense le coût de décodage et les accès irréguliers.

### 3.3 OneBit: Towards Extremely Low-bit Large Language Models (2024)

OneBit propose une représentation binaire basée sur décomposition matricielle et initialisation optimisée, puis un cadre d'optimisation/entraînement. Le papier rapporte au moins 81 % de la performance non quantifiée sur les LLaMA évalués. Ce n'est pas un simple repack de blocs bipolaires.  
Source : https://arxiv.org/abs/2402.11295  
Auteurs : Yuzhuang Xu et al.  
Année : 2024. Citation count : non collecté dans cet audit.

### 3.4 ARB-LLM: Alternating Refined Binarizations for Large Language Models (ICLR 2025)

ARB-LLM optimise progressivement les paramètres de binarisation et traite les écarts de colonnes. Les variantes ARB-X et ARB-RC ajoutent des stratégies de calibration et de partition. Le papier indique que sa variante RC avec column-group bitmap dépasse le FP16 de même taille dans les benchmarks étudiés.  
Sources : https://arxiv.org/abs/2410.03129 ; https://proceedings.iclr.cc/paper_files/paper/2025/hash/ea5ffdf7da91256ecd2770f9fd2dade9-Abstract-Conference.html  
Auteurs : Zhiteng Li et al.  
Venue : ICLR 2025. Citation count : non collecté dans cet audit.

**Intérêt pour snap1bit :** la quantification devrait être évaluée avec calibration et recherche des signes/échelles, et non uniquement avec absmean ou RTN.

### 3.5 NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models (2026)

NanoQuant formule la compression binaire comme une factorisation binaire de faible rang. Il combine initialisation ADMM, reconstruction par blocs et reconstruction modèle. Le papier rapporte des compressions sub-1-bit et cite Llama2-70B compressé en 13 heures sur H100. Il s'agit d'une méthode de compression avec représentation/facteurs spécifiques, pas d'un kernel Q1_0 existant.  
Source : https://arxiv.org/abs/2602.06694  
Auteurs : Hyochan Chong, Dongkyu Kim, Changdong Kim, Minseop Choi.  
Année : 2026. Citation count : non collecté dans cet audit.

## 4. Rotations, Hadamard et compensation des erreurs

### 4.1 QuIP: 2-Bit Quantization of Large Language Models With Guarantees (NeurIPS 2023)

QuIP utilise une quantification adaptative guidée par une approximation quadratique et un traitement d'incohérence par rotations orthogonales. Le papier établit des résultats théoriques et empiriques pour la quantification 2-bit. Il ne démontre pas une binarisation Q1_0 sans perte.  
Sources : https://arxiv.org/abs/2307.13304 ; https://papers.neurips.cc/paper_files/paper/2023/hash/0df38cd13520747e1e64e5b123a78ef8-Abstract-Conference.html  
Auteurs : Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, Christopher De Sa.  
Venue : NeurIPS 2023. Citation count : non collecté dans cet audit.

### 4.2 QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks (ICML 2024)

QuIP# utilise une transformation Hadamard aléatoire, des codebooks de réseau E8 et du fine-tuning. Le travail est pertinent pour la distribution des outliers et la qualité low-bit, mais il vise ≤4 bpw avec un pipeline de quantification différent de Q1_0.  
Sources : https://arxiv.org/abs/2402.04396 ; https://proceedings.mlr.press/v235/tseng24a.html  
Auteurs : Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa.  
Venue : ICML 2024. Citation count : non collecté dans cet audit.

### 4.3 SpinQuant: LLM Quantization with Learned Rotations (ICLR 2025)

SpinQuant apprend des rotations qui conservent la sortie du Transformer en pleine précision et améliorent la quantification. Le papier rapporte des gains à 4-bit sur poids, activations et KV cache. Il constitue un point de comparaison pour les transformations, pas une preuve de qualité Q1_0.  
Sources : https://arxiv.org/abs/2405.16406 ; https://proceedings.iclr.cc/paper_files/paper/2025/hash/e5b1c0d4866f72393c522c8a00eed4eb-Abstract-Conference.html  
Auteurs : Zechun Liu et al.  
Venue : ICLR 2025. Citation count : non collecté dans cet audit.

### 4.4 SDQ-LLM: Sigma-Delta Quantization for 1-bit LLMs of any size (ECAI 2025, publication 2026)

SDQ-LLM combine suréchantillonnage, quantification Sigma-Delta, Hadamard smoothing et allocation MultiOSR par couche et par projection. Le ratio OSR offre un compromis continu entre compression et précision. Les évaluations portent sur OPT et LLaMA. Il faut vérifier la disponibilité du code et les coûts de reconstruction avant toute adaptation à HTP.  
Sources : https://arxiv.org/abs/2510.03275 ; https://doi.org/10.3233/FAIA251342  
Auteurs : Junhao Xia, Ming Zhao, Limin Xiao, Xiujun Zhang.  
Venue : ECAI 2025, proceedings publiés en ligne en 2026. Citation count : non collecté dans cet audit.

## 5. Kernels et systèmes d'inférence low-bit

### 5.1 T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge (EuroSys 2025)

T-MAC utilise des lookup tables pour la multiplication matrice mixte poids low-bit × activations plus précises. Il évite la déquantification générale et vise CPU edge. Le dépôt indique aussi une extension de l'idée au NPU, mais les résultats CPU/Surface/Raspberry Pi ne se transfèrent pas automatiquement au Hexagon SM8850.  
Sources : https://arxiv.org/abs/2407.00088 ; https://github.com/microsoft/T-MAC  
Auteurs : Jianyu Wei, Shijie Cao, Ting Cao, Lingxiao Ma, Lei Wang, Yanyong Zhang, Mao Yang.  
Venue : EuroSys 2025. Citation count : non collecté dans cet audit.

### 5.2 Bitnet.cpp: Efficient Edge Inference for Ternary LLMs (ACL 2025)

Bitnet.cpp est un système d'inférence spécialisé dans BitNet b1.58 et les modèles ternaires. Il propose TL et I2_S pour le calcul mixed-precision. Le dépôt Microsoft annonce des kernels CPU et GPU ; le README actuel annonce encore le NPU comme une extension à venir. Ce projet est un excellent point de comparaison pour le ternaire, mais ne valide pas Q1_0 sur HTP.  
Sources : https://arxiv.org/abs/2502.11880 ; https://github.com/microsoft/BitNet  
Auteurs : Jinheng Wang, Hansong Zhou, Ting Song, Shijie Cao, Yan Xia, Ting Cao, Jianyu Wei, Shuming Ma, Hongyu Wang, Furu Wei.  
Venue : ACL 2025. Citation count : non collecté dans cet audit.

### 5.3 MixFold: Sub-4-Bit Mixed-Precision LLM Inference via Output-Channel Grouping on Mobile NPUs (2026)

MixFold est directement pertinent pour le matériel : le papier évalue Snapdragon 8 Elite Gen 5 / SM8850 / Hexagon V81 et compare avec llama.cpp Hexagon. Il traite W2-SEQ et W3, avec sélection de précision par groupes de canaux alignés sur les tuiles HMX. Les auteurs rapportent 1,16–1,41× en decode et 1,5–4,3× tokens/J sur la famille Qwen3. Ce n'est pas Q1_0, mais c'est une source forte pour l'organisation des tuiles et la mesure d'énergie sur la même génération de NPU.  
Source : https://arxiv.org/abs/2611.26976  
Auteurs : Vinnam Kim, Seong Hoon Seo, Junhan Kim, Jaeseong You, An Chen.  
Année : 2026. Citation count : non collecté dans cet audit.

### 5.4 Qualcomm / llama.cpp Q1_0 et Q2_0 (2026)

Les PR upstream #30122 et #30627 sont les sources logicielles les plus directement applicables à ton appareil. Elles ajoutent Q1_0/Q2_0 pour HVX/HMX et les opérations Hadamard/GET_ROWS. Les PR signalent des tests V81 et SM8850. C'est une preuve plus proche de ta cible que les démonstrations BitNet CPU ou GPU.  
Sources : https://github.com/ggml-org/llama.cpp/pull/30122 ; https://github.com/ggml-org/llama.cpp/pull/30627



### 5.5 Systèmes voisins à ne pas confondre

- **ENERZAi BitNet on Hexagon** : article du 17 avril 2026 décrivant BitNet b1.58 2B sur QCS6490 Hexagon via QNN et kernels personnalisés. C'est une preuve de principe sur une autre puce et un autre modèle, pas une preuve Q1_0 sur SM8850. https://enerzai.com/resources/blog/running-bitnet-on-qualcomm-hexagon-with-custom-1.58-kernels
- **HTP-LLM** : portage Bonsai sur Snapdragon X Elite / Hexagon V73. Son plan indique que le golden test n'a pas passé et que l'étape FWHT DSP n'est pas terminée dans la révision décrite. Ce projet n'est donc pas une validation complète sur V81. https://github.com/aakar-mutha/htp-llm/blob/main/docs/ternary-bonsai-htp-port.md
- **QVAC** : runtime BitNet ternaire via Vulkan sur GPU Android Adreno/Mali. Il ne prouve pas le support des metadata Hadamard Prism sur Hexagon. https://github.com/tetherto/qvac-rnd-fabric-llm-bitnet
- **TokForge** : runtime Android pour les modèles Bonsai avec vérification CPU/GPU et mesure par appareil. Les mesures connues de Bonsai 27B ne constituent pas une mesure sur CPH2747/SM8850. https://tokforge.ai/docs/methodology/ ; https://tokforge.ai/leaderboard/
- **PowerBench** : étude comparative des runtimes mobiles CPU/GPU/NPU et de leurs coûts de synchronisation/énergie. Utile pour le protocole de mesure, pas une preuve Q1_0. https://arxiv.org/abs/2607.05475

## 6. Travaux 2025–2026

### 6.1 BTC-LLM: Efficient Sub-1-Bit LLM Quantization via Learnable Transformation and Binary Codebook (ACL 2026)

BTC-LLM combine codebook binaire et transformation apprise, sans masque de sparsité explicite. Le papier rapporte des compressions de 1,11 à 0,7 bit et une perte de 3,1 % en zero-shot sur LLaMA-2-13B à 0,8 bit. Le format n'est pas un bloc Q1_0 simple et les kernels de décompression restent à examiner.  
Sources : https://aclanthology.org/2026.acl-long.1066/ ; https://aclanthology.org/2026.acl-long.1066.pdf  
Auteurs : Hao Gu, Lujun Li, Hao Wang, Lei Wang, Zheyu Wang, Bei Liu, Jiacheng Liu, Qiyuan Zhu, Sirui Han, Yike Guo.  
Venue : ACL 2026. Citation count : non collecté dans cet audit.

### 6.2 Breaking the 1.58-bit Barrier for Ternary LLMs (2026)

Le papier BITCOS étudie la distribution réelle des symboles ternaires et propose bitmap de présence + vecteur de signes compacté. Les auteurs rapportent jusqu'à 1,485 bit/poids sur certains modèles et des gains de decode jusqu'à 1,27× GPU. Cela concerne le packing ternaire avec zéros, pas Q1_0 bipolaire.  
Source : https://arxiv.org/abs/2609.16338  
Auteurs : Evangelos Georganas, Alexander Heinecke, Pradeep Dubey.  
Année : 2026. Citation count : non collecté dans cet audit.

### 6.3 LC-QAT: Data-Efficient 2-Bit QAT for LLMs (2026)

LC-QAT utilise une initialisation vectorielle 2-bit et un fine-tuning QAT plus économe en données. Ce n'est pas un format 1-bit, mais une piste de repli lorsque Q1_0 perd trop de qualité.  
Source : https://arxiv.org/abs/2606.10531  
Auteurs : Haoyu Wang, Xingyu Yu, Haiyan Zhao, Fengxiang Wang, Xu Han.  
Année : 2026. Citation count : non collecté dans cet audit.

### 6.4 AQLM: Extreme Compression of Large Language Models via Additive Quantization (2024)

AQLM utilise une quantification additive multi-codebook pour viser les régimes 2–3 bits. C'est un comparateur utile pour l'objectif précision/RAM : le meilleur compromis global peut être 2 bits plutôt que Q1_0 si la qualité binaire est trop faible.  
Source : https://arxiv.org/abs/2401.06118  
Auteurs : Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh.  
Année : 2024. Citation count : non collecté dans cet audit.

### 6.5 LLM-QAT: Data-Free Quantization Aware Training (ACL Findings 2024)

LLM-QAT montre que les méthodes training-free se dégradent fortement sous les précisions usuelles, et utilise une distillation à partir des générations du modèle pour adapter poids, activations et KV cache. Ses expériences vont jusqu'à 4-bit, pas 1-bit. Il justifie le principe général de QAT, mais ne constitue pas une preuve de performance Q1_0.  
Sources : https://arxiv.org/abs/2305.17888 ; https://aclanthology.org/2024.findings-acl.26/  
Auteurs : Zechun Liu, Barlas Oguz, Changsheng Zhao, Ernie Chang, Pierre Stock, Yashar Mehdad, Yangyang Shi, Raghuraman Krishnamoorthi, Vikas Chandra.  
Venue : Findings of ACL 2024. Citation count : non collecté dans cet audit.

## 7. Ressources pédagogiques et industrielles

### AI by Hand — BitNet by Hand (2024)

L'article de Prof. Tom Yeh explique visuellement que BitNet utilise trois valeurs {-1,0,+1}, donc ≈1,58 bit. C'est utile pour expliquer le calcul et éviter de confondre binaire et ternaire. L'article est une ressource pédagogique payante, pas une source de validation kernel ou de benchmark.  
URL : https://www.byhand.ai/p/29-bitnet  
Auteur : Prof. Tom Yeh. Date : 2024-09-21.

### AI by Hand — MXFP4, FP4, FP8 (2025)

Ressource pédagogique pour comparer les formats FP4 et microscaling. Elle est utile comme contexte sur les layouts low-bit, mais ne porte pas sur Q1_0 ni sur Hexagon.  
URL : https://www.byhand.ai/p/mxfp4-fp4-fp8  
Auteur : Prof. Tom Yeh. Date : 2025-08-14.

### AI by Hand — Inference Batching, Request-vs-Token Level (2025)

Ressource pédagogique sur le batching et les contraintes de l'inférence. Elle peut aider à séparer les performances de prefill et decode, mais n'apporte pas de preuve sur les kernels Q1_0.  
URL : https://www.byhand.ai/p/inference-batching-request-vs-token  
Auteur : Prof. Tom Yeh. Date : 2025-09-16.

### Hugging Face — BitNet model card

La model card Microsoft précise la différence entre les poids BF16 master et les poids ternaires destinés au déploiement, et indique que le modèle est entraîné nativement en b1.58.  
URL : https://huggingface.co/microsoft/bitnet-b1.58-2B-4T

## 8. Synthèse pour snap1bit

| Axe | Ce que la littérature apporte | Application possible | Limite |
|---|---|---|---|
| Binarisation PTQ | PB-LLM, BiLLM, ARB-LLM, OneBit, NanoQuant | masques/outliers, résidu, optimisation des signes, low-rank | format et runtime spécifiques |
| Ternaire natif | BitNet b1.58, Bitnet.cpp, TernaryLM | modèle réellement entraîné avec {-1,0,+1} | différent de Q1_0 |
| Rotations | QuIP, QuIP#, SpinQuant, SDQ-LLM | lisser outliers, préserver les distributions | coût FWHT/rotations et metadata |
| Kernels | T-MAC, Bitnet.cpp, MixFold | LUT, calcul sans expansion, tuiles HMX, énergie | portage HTP à démontrer |
| Packing | BITCOS | étudier le coût réel de stockage et de décompression | exploite les zéros ternaires |
| Compromis | AQLM, LC-QAT, LLM-QAT | comparer 1-bit contre 2–4-bit avec qualité | nécessite une campagne par modèle |

### Recommandations classées

**P0**
1. Partir de la prise en charge upstream Q1_0/Q2_0 fusionnée.
2. Rejouer les tests sur CPH2747 / HTP V81.
3. Ajouter le support de ces états dans Profiler V3.
4. Tester la qualité par tenseur avant de sélectionner Q1_0.

**P1**
1. Comparer le chemin HVX et le chemin HMX FP16 temporaire.
2. Mesurer les coûts DDR et VTCM séparément.
3. Implémenter une quantification mixte informée par activation/outliers.
4. Comparer avec PB-LLM/BiLLM/ARB-LLM/NanoQuant sur un modèle de taille réaliste.

**P2**
1. Étudier une fusion Hadamard → matmul.
2. Mesurer si un chemin HVX direct réduit la conversion VTCM.
3. Évaluer les layouts ternaire BitNet seulement avec un modèle compatible et les metadata nécessaires.

## 9. Bibliographie indexée

- [BitNet, 2023/10] Shuming Ma et al. « BitNet: Scaling 1-bit Transformers for Large Language Models. » arXiv. https://arxiv.org/abs/2310.11453
- [PB-LLM, 2023/09; ICLR 2024] Yuzhang Shang, Zhihang Yuan, Qiang Wu, Zhen Dong. « PB-LLM: Partially Binarized Large Language Models. » https://arxiv.org/abs/2310.00034
- [QuIP, 2023/07; NeurIPS 2023] Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, Christopher De Sa. « QuIP: 2-Bit Quantization of Large Language Models With Guarantees. » https://arxiv.org/abs/2307.13304
- [AQLM, 2024/01] Vage Egiazarian et al. « Extreme Compression of Large Language Models via Additive Quantization. » https://arxiv.org/abs/2401.06118
- [BiLLM, 2024/02; ICML 2024] Wei Huang et al. « BiLLM: Pushing the Limit of Post-Training Quantization for LLMs. » https://arxiv.org/abs/2402.04291
- [BitNet b1.58, 2024/02] Shuming Ma et al. « The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits. » https://arxiv.org/abs/2402.17764
- [OneBit, 2024/02] Yuzhuang Xu et al. « OneBit: Towards Extremely Low-bit Large Language Models. » https://arxiv.org/abs/2402.11295
- [QuIP#, 2024/02; ICML 2024] Albert Tseng et al. « QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks. » https://arxiv.org/abs/2402.04396
- [SpinQuant, 2024/05; ICLR 2025] Zechun Liu et al. « SpinQuant: LLM Quantization with Learned Rotations. » https://arxiv.org/abs/2405.16406
- [T-MAC, 2024/06; EuroSys 2025] Jianyu Wei et al. « T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge. » https://arxiv.org/abs/2407.00088
- [ARB-LLM, 2024/10; ICLR 2025] Zhiteng Li et al. « ARB-LLM: Alternating Refined Binarizations for Large Language Models. » https://arxiv.org/abs/2410.03129
- [LLM-QAT, 2023/05; Findings ACL 2024] Zechun Liu et al. « LLM-QAT: Data-Free Quantization Aware Training for Large Language Models. » https://arxiv.org/abs/2305.17888
- [BitNet a4.8, 2024/11] « BitNet a4.8: 4-bit Activations for 1-bit LLMs. » https://arxiv.org/abs/2411.04965
- [Bitnet.cpp, 2025/02; ACL 2025] Jinheng Wang et al. « Bitnet.cpp: Efficient Edge Inference for Ternary LLMs. » https://arxiv.org/abs/2502.11880
- [BitNet 2B4T, 2025/04] Microsoft Research. « BitNet b1.58 2B4T Technical Report. » https://arxiv.org/abs/2504.12285
- [SDQ-LLM, 2025/09; ECAI 2025] Junhao Xia et al. « Sigma-Delta Quantization for 1-bit LLMs of any size. » https://arxiv.org/abs/2510.03275
- [NanoQuant, 2026/02] Hyochan Chong et al. « Efficient Sub-1-Bit Quantization of Large Language Models. » https://arxiv.org/abs/2602.06694
- [TernaryLM, 2026/02] Nisharg Nargund, Priyesh Shukla. « Memory-Efficient Language Modeling via Native 1-Bit Quantization with Adaptive Layer-wise Scaling. » https://arxiv.org/abs/2602.07374
- [LC-QAT, 2026/06] Haoyu Wang et al. « Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization. » https://arxiv.org/abs/2606.10531
- [BTC-LLM, 2026/07; ACL 2026] Hao Gu et al. « Efficient Sub-1-Bit LLM Quantization via Learnable Transformation and Binary Codebook. » https://aclanthology.org/2026.acl-long.1066/
- [BITCOS, 2026/09] Evangelos Georganas, Alexander Heinecke, Pradeep Dubey. « Breaking the 1.58-bit Barrier for Ternary LLMs. » https://arxiv.org/abs/2609.16338
- [MixFold, 2026/11] Vinnam Kim et al. « Sub-4-Bit Mixed-Precision LLM Inference via Output-Channel Grouping on Mobile NPUs. » https://arxiv.org/abs/2611.26976
- [Qualcomm Hexagon Q1_0, 2026/10] Todor Boinovski et al. « llama.cpp PR #30122: add support for Q1_0 and Q2_0. » https://github.com/ggml-org/llama.cpp/pull/30122
- [Qualcomm Hexagon Hadamard, 2026/10] Todor Boinovski et al. « llama.cpp PR #30627: Hadamard MUL_MAT and GET_ROWS for Q1_0/Q2_0. » https://github.com/ggml-org/llama.cpp/pull/30627
