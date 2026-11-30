# SNAP1BIT — audit croisé technique et état des preuves

Date de l'audit : 2026-11-30  
Dépôt cible : https://github.com/gat45/snap1bit  
HEAD snap1bit : 2e9573ceccd7011152acaec4a66a9adb2edd05f8  
Périmètre : Q1_0 GGML, exécution Hexagon HTP v81 / SM8850, Stage 1 et Stage 2, fork JZ, profiler-v3, upstream llama.cpp, littérature 1-bit/ternaire et kernels mobiles.  
Mode d'audit : sequential-single-agent. Les dépôts, sources web, PR et papiers ont été examinés séquentiellement.  
Nature : audit documentaire et recoupement de code public. Aucun build ni test sur le OnePlus 15 n'a été exécuté pendant cet audit.

## Sommaire

1. [Verdict exécutif](#1-verdict-exécutif)
2. [Référentiels Git et commits](#2-référentiels-git-et-commits)
3. [Formats : Q1_0, binaire, ternaire et Prism](#3-formats--q1_0-binaire-ternaire-et-prism)
4. [Audit du dépôt snap1bit](#4-audit-du-dépôt-snap1bit)
5. [Nouveauté majeure : support Q1_0 upstream](#5-nouveauté-majeure--support-q1_0-upstream)
6. [Comparaison des layouts et coût mémoire](#6-comparaison-des-layouts-et-coût-mémoire)
7. [Croisement avec ggml-hexagon et profiler-v3](#7-croisement-avec-ggml-hexagon-et-profiler-v3)
8. [Qualité modèle et interprétation des benchmarks](#8-qualité-modèle-et-interprétation-des-benchmarks)
9. [Plan de validation expérimental](#9-plan-de-validation-expérimental)
10. [Risques et limites](#10-risques-et-limites)
11. [Références primaires](#11-références-primaires)

## 1. Verdict exécutif

**Résultat principal : le Stage 1 de snap1bit a une valeur historique et expérimentale, mais son chemin de repack Q4_0 n'est plus la meilleure base technique à poursuivre.** Depuis octobre 2026, llama.cpp upstream contient une implémentation Q1_0/Q2_0 pour Hexagon, puis un suivi qui ajoute les opérations Hadamard et GET_ROWS pour Q1_0/Q2_0. La PR upstream indique des validations sur V73, V75, V79 et V81, dont SM8850/V81. [llama.cpp PR #30122 (2026/10), description et vérification](https://github.com/ggml-org/llama.cpp/pull/30122) [llama.cpp PR #30627 (2026/10), description](https://github.com/ggml-org/llama.cpp/pull/30627)

La PR #30122 annonce 128/128 tests Q1_0 et 128/128 tests Q2_0, avec prise en charge MUL_MAT HVX et activation du chemin HMX 2D. La PR #30627 ajoute le traitement Hadamard et GET_ROWS pour les variantes flat et tiled. Son auteur indique que Bonsai-2 Q1 et Q2 deviennent utilisables, avec des optimisations DDR encore nécessaires. Ce sont des déclarations dans les PR fusionnées, pas une reproduction indépendante faite dans cet audit. [PR #30122](https://github.com/ggml-org/llama.cpp/pull/30122) [PR #30627](https://github.com/ggml-org/llama.cpp/pull/30627)

Conséquences immédiates :

- **Stage 1** : utile comme preuve d'intégration et comme historique de correction du repack/inverse-repack. Il transforme Q1_0 en tuiles Q4_0 et multiplie par quatre le stockage des poids dans le buffer repacké. [snap1bit Stage 1](https://github.com/gat45/snap1bit/blob/main/docs/STAGE1.md)
- **Stage 2** : son layout de recherche 32×32 de 192 octets, aligné à 256 octets, est désormais dépassé comme candidat de stockage DDR par le layout upstream Q1_0 32×128 de 576 octets, aligné à 640 octets. L'upstream partage les échelles sur 128 colonnes. [Stage 2 source](https://github.com/gat45/snap1bit/blob/main/stage2/s21_q1_0_native_tiled.c) [upstream htp-tensor.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/htp-tensor.h) [upstream htp-repack.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp-repack.cpp)
- **Nouveau chantier** : porter ou rebaser proprement le support upstream dans ton environnement JZ, comparer le chemin upstream au Stage 1, puis mesurer l'intérêt d'un kernel HVX qui évite l'expansion temporaire vers FP16/VTCM. [PR #30122](https://github.com/ggml-org/llama.cpp/pull/30122) [PR #30627](https://github.com/ggml-org/llama.cpp/pull/30627)
- **Qualité** : un kernel Q1_0 exact ne répare pas une quantification Q1_0 naïve qui détruit les logits. Ton rapport Nanbeige montre précisément cette séparation. [snap1bit README](https://github.com/gat45/snap1bit/blob/main/README.md)

Extrait upstream :

~~~text
Q1_0 support: 128/128 tests passed.
Q2_0 support: 128/128 tests passed.
~~~

[llama.cpp PR #30122 (2026/10), Verification]

## 2. Référentiels Git et commits

| Dépôt | Référence observée | Ce que cela prouve | URL |
|---|---|---|---|
| gat45/snap1bit | HEAD 2e9573ceccd7011152acaec4a66a9adb2edd05f8, 2026-09-30 | Documentation Stage 1, prototype Stage 2, patches, sonde et test host | https://github.com/gat45/snap1bit |
| gat45/ggml-hexagon | branche self-build-jz, HEAD 7211903b4d313e15f2a4d26e160c4840e56bfffe, 2026-08-22 | Fork JZ public et correctif MBUF ~3.5 GiB ; pas de Q1_0 trouvé par recherche de code | https://github.com/gat45/ggml-hexagon/tree/self-build-jz |
| gat45/profiler-v3 | HEAD e4f450f63357541f33301dd664896038ce9d9b38, 2026-09-19 | Catalogue Q1_0, mais capacités HTP locales Q1_0=false | https://github.com/gat45/profiler-v3 |
| gat45/htp-npu-runtime | HEAD observé aee98caa13de7be4cf85cd8d521daaef226fd038, 2026-09-02 | Archives et protocoles de benchmark HTP/GPU/MTP, pas une preuve Q1_0 | https://github.com/gat45/htp-npu-runtime |
| ggml-org/llama.cpp | master 779b413a673d8c05b3be7c7108bf5d5e45841f9b, 2026-11-30 | Upstream actuel consulté ; comprend les changements Q1_0 et Hadamard fusionnés | https://github.com/ggml-org/llama.cpp |

Le README de snap1bit indique que son Stage 1 a été construit sur la base JZ b11855 / commit abrégé 37f752b. Ce SHA abrégé n'est pas le HEAD public actuel de gat45/ggml-hexagon. Il faut donc conserver le manifeste de build historique et ne pas assimiler automatiquement les deux arbres. [snap1bit README](https://github.com/gat45/snap1bit/blob/main/README.md) [branche JZ publique](https://github.com/gat45/ggml-hexagon/tree/self-build-jz)

La branche publique self-build-jz est restée sur le commit MBUF du 22 août dans l'état observé. L'upstream a fusionné Q1_0 le 17 octobre et Hadamard le 18 octobre. Ce décalage signifie que le fork public et la base upstream ont divergé sur cette fonctionnalité. [commit gat45/ggml-hexagon](https://github.com/gat45/ggml-hexagon/commit/7211903b4d313e15f2a4d26e160c4840e56bfffe) [merge Q1_0](https://github.com/ggml-org/llama.cpp/commit/797de63b2fa7396dcc8caca76834c699ac84e1c3) [merge Hadamard](https://github.com/ggml-org/llama.cpp/commit/848bbda9041decd87904f7eb5a2990863ecce03b)

## 3. Formats : Q1_0, binaire, ternaire et Prism

Ces formats ne sont pas interchangeables.

| Format | Valeurs | Description | Coût nominal |
|---|---|---|---:|
| GGML Q1_0 | −d ou +d | Binaire bipolaire, échelle FP16 par bloc de 128 | 18 octets / 128 = 1,125 bpw |
| BitNet b1.58 | −1, 0, +1 | Ternaire appris pendant l'entraînement, activations généralement W1.58A8 dans le modèle Microsoft | ≈1,585 bit théorique, dépend du packing |
| GGML TQ1_0 | −1, 0, +1 | Format GGML ternaire distinct de Q1_0 | 54 octets / 256 = 1,6875 bpw |
| GGML TQ2_0 | ternaire compacté | Format GGML ternaire distinct | 66 octets / 256 = 2,0625 bpw |
| Prism PQ2_0 / PTQ1_0 | dépend du format Prism | Packing Prism et métadonnées Hadamard ; ne pas assimiler à GGML Q1_0 | voir le dépôt/modèle exact |

Q1_0 encode un bit de signe par poids et une échelle FP16 pour 128 valeurs. Les poids sont bipolaires : il n'existe pas d'état zéro dans ce format. [GGML quantization source](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) [snap1bit Stage 1](https://github.com/gat45/snap1bit/blob/main/docs/STAGE1.md)

BitNet b1.58 n'est pas un modèle BF16 converti naïvement en Q1_0. Le modèle Microsoft est entraîné nativement avec des poids ternaires et des activations 8-bit. [BitNet b1.58 paper](https://arxiv.org/abs/2402.17764) [model card](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T)

Le dépôt snap1bit documente correctement cette distinction. Elle doit aussi être appliquée dans les noms de tests, les rapports PPL, les tableaux de mémoire et le profiler.

## 4. Audit du dépôt snap1bit

### 4.1 Stage 1

Le Stage 1 ajoute GGML_TYPE_Q1_0 au backend JZ par conversion sans perte vers le layout tiled Q4_0 existant. Il couvre les chemins dspqueue et FastRPC/mempool selon le rapport. [snap1bit Stage 1](https://github.com/gat45/snap1bit/blob/main/docs/STAGE1.md)

La représentation source est constituée de blocs de 128 éléments : 16 octets de bits et une échelle FP16. Le repack encode le signe dans un nibble Q4_0 : 7 pour −1 et 9 pour +1. Le kernel Q4_0 peut alors réutiliser sa voie de calcul. [snap1bit Stage 1](https://github.com/gat45/snap1bit/blob/main/docs/STAGE1.md)

Les corrections fix6 à fix8 sont importantes. Elles portent sur le type physique communiqué au DSP, le type utilisé pour les paramètres HVX/HMX et la reconstruction inverse dans get_tensor. Le rapport identifie aussi un défaut de memset qui effaçait des blocs déjà écrits, puis une garde qui confondait les tuiles de 32 avec les blocs Q1_0 de 128. [snap1bit patches](https://github.com/gat45/snap1bit/tree/main/patches)

Résultats consignés :

- 32/32 tests Q1_0 MUL_MAT.
- 796/796 tests MUL_MAT complets.
- Tests host d'identité du repack Q1_0 vers l'équivalent Q4_0 tiled.
- Nanbeige 4.2-3B Q1_0 : 15,42 t/s decode HTP contre 6,05 t/s CPU.
- Prompt 512 : 923,97 t/s HTP contre 8,66 t/s CPU.

Ces résultats sont documentés, pas relancés ici. Le rapport signale aussi des filtres Q4_K et Q6_K en 0/0 : ces formats ne doivent pas être déclarés validés par cette campagne. [snap1bit Stage 1](https://github.com/gat45/snap1bit/blob/main/docs/STAGE1.md)

### 4.2 Stage 2

Le Stage 2 vise un layout compact de 32 lignes × 32 colonnes : 128 octets de bits et 64 octets d'échelles, soit 192 octets, puis padding à 256 octets. Le code source contient le repack host et un squelette de calcul, mais le document Stage 2 indique explicitement HOLD et non déployable. [Stage 2 README](https://github.com/gat45/snap1bit/blob/main/stage2/README.md) [Stage 2 C source](https://github.com/gat45/snap1bit/blob/main/stage2/s21_q1_0_native_tiled.c)

La fonction de calcul contient encore un TODO dans la boucle d'expansion/accumulation. Le layout ne doit donc pas être traité comme un kernel DSP terminé. [Stage 2 C source](https://github.com/gat45/snap1bit/blob/main/stage2/s21_q1_0_native_tiled.c)

### 4.3 Sonde et tests

Les fichiers présents permettent de reprendre le travail : patchs réexécutables, sonde HTP-vs-CPU, test de repack host et prototype Stage 2. Ils ne constituent pas, à eux seuls, une reproduction des tests sur une nouvelle révision du fork. [arborescence snap1bit](https://github.com/gat45/snap1bit/tree/main)

## 5. Nouveauté majeure : support Q1_0 upstream

### 5.1 PR #30122 — Q1_0 et Q2_0

La PR #30122 a été fusionnée le 17 octobre 2026. Elle ajoute Q1_0 et Q2_0 au backend Hexagon, avec layouts HVX et HMX. La description indique :

- MUL_MAT Q1_0 et Q2_0 via HVX.
- Expansion directe des valeurs {-1,+1} avec activations Q8_0 tiled.
- Workers 32×1, 32×2, 2D, 4D et matvec.
- Repack host exact et readback de plages d'octets.
- Activation des poids Q1_0 et Q2_0 dans le chemin HMX 2D.
- Builds V73, V75, V79 et V81 validés.
- Tests sur SM8850 / V81.
- 128/128 tests Q1_0 et 128/128 tests Q2_0.

Ces résultats sont rapportés par l'auteur de la PR fusionnée. [PR #30122](https://github.com/ggml-org/llama.cpp/pull/30122) [commit fusionné](https://github.com/ggml-org/llama.cpp/commit/797de63b2fa7396dcc8caca76834c699ac84e1c3)

### 5.2 Layout upstream réel

Le code upstream définit Q1_0 avec K_cols=128 et une tuile 32×128 de 576 octets : 512 octets de bits plus 64 octets d'échelles FP16, une échelle par ligne. La taille padded utilisée par le runtime est 640 octets. [htp-tensor.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/htp-tensor.h) [developer guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md)

Le repack utilise une transposition de bits vers l'ordre HVX/vrmpy. Le chemin inverse reconstruit les blocs Q1_0. Cette implémentation ne réutilise donc pas le layout Q4_0 élargi du Stage 1. [htp-repack.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp-repack.cpp)

Pour HMX FP16, le code HVX décompresse une tuile Q1_0 en quatre tuiles FP16 32×32 dans VTCM. Cela signifie que le poids reste compact dans son stockage tiled DDR, mais qu'une représentation FP16 temporaire est construite pour le calcul HMX. Il faut mesurer le coût de cette expansion et l'occupation VTCM. [hmx-mm-f16-kernels.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-mm-f16-kernels.h) [matmul-hmx-f16.c](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/matmul-hmx-f16.c)

### 5.3 PR #30627 — Hadamard et GET_ROWS

La PR #30627 a été fusionnée le 18 octobre. Elle ajoute le support Hadamard MUL_MAT et GET_ROWS pour les formats Q1_0/Q2_0 flat et tiled. L'auteur indique que Bonsai-2 Q1 et Q2 sont alors utilisables, tout en signalant que des optimisations restent nécessaires pour réduire l'empreinte DDR. [PR #30627](https://github.com/ggml-org/llama.cpp/pull/30627) [commit fusionné](https://github.com/ggml-org/llama.cpp/commit/848bbda9041decd87904f7eb5a2990863ecce03b)

C'est un point majeur pour le travail Bonsai : l'upstream prend désormais en charge les opérations Hadamard liées à ces formats. Cela ne prouve pas que le fork JZ public, le build local du OnePlus ou le profiler-v3 ont reçu ces changements.

## 6. Comparaison des layouts et coût mémoire

Comparaison pour une matrice logique de 32 lignes × 128 colonnes, soit 4 096 poids :

| Chemin | Stockage par 32×128 | Coût effectif | Statut |
|---|---:|---:|---|
| Q1_0 GGUF source | 32 × 18 = 576 o | 1,125 bpw | Format source |
| snap1bit Stage 1, repack Q4_0 | 4 × 576 = 2 304 o | 4,5 bpw | Mesuré/documenté |
| snap1bit Stage 2, 4 tuiles 192 o | 768 o théoriques | 1,5 bpw | Prototype host |
| snap1bit Stage 2, 4 tuiles alignées 256 o | 1 024 o | 2,0 bpw | Padding déclaré dans le prototype |
| upstream Q1_0 tiled | 576 o | 1,125 bpw | Code fusionné |
| upstream Q1_0 tiled, stride aligné 640 o | 640 o | 1,25 bpw | Taille padded utilisée |

Le layout upstream est plus compact que le layout Stage 2 actuel. Il regroupe quatre plages K de 32 dans une tuile de 128 colonnes et amortit les 32 échelles FP16 sur toute la largeur. Le layout Stage 2 actuel répète la réserve d'échelles sur quatre tuiles 32×32. [Stage 2 C source](https://github.com/gat45/snap1bit/blob/main/stage2/s21_q1_0_native_tiled.c) [upstream htp-repack.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp-repack.cpp)

La comparaison ne signifie pas que le chemin upstream est optimal en calcul. Le chemin HMX matérialise 8 192 octets FP16 temporaires pour les quatre sous-tuiles 32×32. Le coût DDR persistant et le coût VTCM temporaire sont deux métriques différentes. [upstream HMX kernel](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-mm-f16-kernels.h)

**Conclusion layout :** ne pas continuer à optimiser le layout 192/256 octets Stage 2 comme s'il était la meilleure représentation de poids. Faire d'abord une comparaison A/B avec le layout upstream 576/640 octets. Une future Stage 2 pourrait plutôt étudier un kernel HVX direct qui consomme le layout upstream sans conversion temporaire, ou une nouvelle disposition démontrée meilleure sur la bande passante et VTCM.

## 7. Croisement avec ggml-hexagon et profiler-v3

### 7.1 Fork JZ

Le fork public gat45/ggml-hexagon est sur self-build-jz, HEAD 7211903b4d313e15f2a4d26e160c4840e56bfffe. Le dernier commit public visible ajoute GGML_HEXAGON_MBUF pour plafonner le mempool face à la limite de mapping DSP rapportée à environ 3,5 GiB. La recherche de code dans ce fork public n'a pas trouvé GGML_TYPE_Q1_0. [branche JZ](https://github.com/gat45/ggml-hexagon/tree/self-build-jz) [commit MBUF](https://github.com/gat45/ggml-hexagon/commit/7211903b4d313e15f2a4d26e160c4840e56bfffe)

Le support upstream Q1_0 ne doit pas être confondu avec le support présent dans ce fork public. Il faut porter les commits upstream et reconstruire le skel correspondant, ou créer une branche de portage dédiée. Aucun merge ni portage n'a été effectué pendant cet audit.

### 7.2 Profiler V3

Le catalogue quant_formats.py connaît Q1_0 (type 41, bloc 128, 18 octets, 1,125 bpw), mais n'indique pas de chemin HTP explicite : le défaut du descripteur est unknown. La capability_db.py du dépôt indique Q1_0=false pour MUL_MAT HTP. [quant_formats.py](https://github.com/gat45/profiler-v3/blob/main/quant_formats.py) [capability_db.py](https://github.com/gat45/profiler-v3/blob/main/capability_db.py)

Cette capacité est une description de la révision locale du fork prise en compte par Profiler V3 en septembre. Elle n'est pas une vérité universelle sur l'upstream du 30 novembre. Le profiler doit distinguer au minimum :

- Q1_0 Stage 1 : conversion_lossless vers Q4_0 tiled.
- Q1_0 upstream : native_tiled, stockage Q1_0 conservé.
- Q1_0 HMX : déquantification HVX temporaire vers FP16/VTCM.
- Q1_0 HVX : voie de calcul Q1_0 annoncée dans la PR, à qualifier par forme et opération.
- Q1_0 Hadamard : chemin distinct, ajouté par PR #30627.
- GET_ROWS : état de support distinct de MUL_MAT.

Ne pas mettre un seul booléen Q1_0_supported. Utiliser une matrice format × opération × shape × backend × version avec des états séparés : verified_in_code, upstream_merged, tested_on_device, golden_passed, observed_trace, unknown.

### 7.3 HTP runtime archive

Le dépôt htp-npu-runtime contient des rapports et une archive runtime datés de septembre 2026, notamment des résultats HTP, GPU, MTP et thermiques. Ces données aident à définir les protocoles de benchmark et les contrôles de température. Elles ne constituent pas une mesure de Q1_0 et ne doivent pas être réutilisées comme résultat Q1_0. [rapport archive](https://github.com/gat45/htp-npu-runtime/blob/main/RAPPORT_ARCHIVE_RUNTIME_16TPS_20260902.md) [README runtime](https://github.com/gat45/htp-npu-runtime/blob/main/README.md)



### 7.4 Systèmes voisins : preuve de principe, pas équivalence

| Projet | Cible / format | Ce qu'il démontre | Ce qu'il ne démontre pas | Source |
|---|---|---|---|---|
| ENERZAi BitNet | QCS6490 Hexagon via QNN, BitNet b1.58 2B | Des kernels ternaires personnalisés peuvent être exécutés sur une génération Qualcomm Hexagon | Pas SM8850/V81, pas Q1_0 GGML, pas le même modèle ni le même runtime | https://enerzai.com/resources/blog/running-bitnet-on-qualcomm-hexagon-with-custom-1.58-kernels |
| HTP-LLM | Snapdragon X Elite, Hexagon V73, Bonsai | Portage expérimental Bonsai vers HTP et analyse des étapes Hadamard | La documentation indique golden test non passé et FWHT DSP non achevée ; pas de modèle end-to-end validé dans cet état | https://github.com/aakar-mutha/htp-llm |
| QVAC | Android Adreno/Mali et Vulkan, BitNet TQ1/TQ2 | Runtime Vulkan low-bit sur GPU mobile | Pas de preuve de support des metadata Hadamard Prism ni de calcul Hexagon HTP | https://github.com/tetherto/qvac-rnd-fabric-llm-bitnet |
| TokForge | Android, Adreno/Vulkan et CPU, modèles Bonsai | Route Android de test Bonsai et mesure GPU/CPU par téléphone | Les mesures Bonsai 27B connues ne sont pas sur CPH2747/SM8850 ; ce n'est pas le kernel HTP Q1_0 | https://tokforge.ai/docs/methodology/ |
| MixFold | SM8850 / Hexagon V81, W2-SEQ/W3 | Résultats publiés de quantification mixte et kernels mobiles sur la même génération de SoC | Ce n'est pas Q1_0 ni un runtime BitNet/Bonsai | https://arxiv.org/abs/2611.26976 |

Ces systèmes sont des points de comparaison. Ils ne doivent pas être regroupés sous « support 1-bit HTP ». Il faut enregistrer séparément SoC, version HTP, format, activations, layout, runtime, modèle et preuve de test.

Références complémentaires :
- ENERZAi, article du 17 avril 2026 : https://enerzai.com/resources/blog/running-bitnet-on-qualcomm-hexagon-with-custom-1.58-kernels
- HTP-LLM, README et plan : https://github.com/aakar-mutha/htp-llm/blob/main/docs/ternary-bonsai-htp-port.md
- QVAC : https://github.com/tetherto/qvac-fabric-llm.cpp
- TokForge : https://tokforge.ai/docs/how-to/ et https://tokforge.ai/leaderboard/
- Qualcomm QAIRT / QNN overview : https://docs.qualcomm.com/nav/home/QNN_general_overview.html?product=924033590759186372

## 8. Qualité modèle et interprétation des benchmarks

Le README snap1bit indique que Nanbeige 4.2-3B quantifié naïvement en Q1_0 atteint environ 2,1×10^8 de perplexité sur CPU et HTP, tandis que le contrôle Q4_K_M est proche de 40 dans le protocole WikiText-2 court utilisé. L'accord CPU/HTP pointe vers une perte de qualité de quantification, pas vers une divergence de kernel. [snap1bit README](https://github.com/gat45/snap1bit/blob/main/README.md)

La séparation est essentielle :

1. **Exactitude du stockage** : le repack/inverse-repack restitue les mêmes bits et scales.
2. **Exactitude du kernel** : les sorties HTP correspondent au CPU sur les mêmes poids quantifiés.
3. **Qualité du quantizer** : les poids Q1_0 conservent une approximation utile du modèle original.
4. **Qualité du modèle** : PPL, logits, tâches et génération restent acceptables.
5. **Performance** : tokens/s, latence, énergie, trafic mémoire et température.

Un test-backend-ops vert ne valide pas les niveaux 3 et 4. Une bonne PPL CPU ne prouve pas que le HTP a utilisé le bon kernel. Une accélération ne prouve pas que le modèle est utile.

Pour un modèle dense pré-entraîné arbitraire, Q1_0 doit rester opt-in et évalué par tenseur. Les travaux PB-LLM, BiLLM, ARB-LLM, OneBit et NanoQuant montrent que les méthodes binaires PTQ ont besoin de mécanismes spécifiques : préservation des poids saillants, résidu, optimisation alternée, facteurisation ou reconstruction. [PB-LLM](https://arxiv.org/abs/2310.00034) [BiLLM](https://arxiv.org/abs/2402.04291) [ARB-LLM](https://arxiv.org/abs/2410.03129) [OneBit](https://arxiv.org/abs/2402.11295) [NanoQuant](https://arxiv.org/abs/2602.06694)

## 9. Plan de validation expérimental

### P0 — comparer Stage 1 à upstream

1. Geler le build Stage 1 existant : commit exact, diff, NDK, skel SHA256, .so SHA256, mode dspqueue/mempool.
2. Construire une branche basée sur l'upstream master 779b413a673d8c05b3be7c7108bf5d5e45841f9b.
3. Confirmer le commit de merge Q1_0 797de63b2fa7396dcc8caca76834c699ac84e1c3 et le commit Hadamard 848bbda9041decd87904f7eb5a2990863ecce03b.
4. Exécuter les tests Q1_0 et Q2_0 upstream sur CPH2747.
5. Comparer les résultats Stage 1 et upstream pour les mêmes formes, poids, activations, prompt et paramètres.
6. Contrôler get_tensor/readback, valeurs, scales, padding, offsets et plages partielles.

### P0 — exactitude numérique

- Générer des poids de signes déterministes : tous +1, tous −1, alternés, aléatoires et distributions biaisées.
- Comparer le repack host à l'upstream.
- Comparer logits CPU et HTP, pas uniquement la sortie de test-backend-ops.
- Tester K = 128, 256, 512, grandes dimensions et N non multiple de 32.
- Tester les offsets et tailles de lecture non alignés, ainsi que les dernières lignes/paddings.
- Mesurer l'erreur max, RMS, cosine, NMSE, NaN/Inf et divergence logit.

### P1 — Hadamard / Bonsai

- Tester FWHT isolée CPU vs HTP.
- Tester taille de bloc et signes exacts du modèle.
- Tester le graphe complet avec metadata Hadamard.
- Comparer logits et PPL au runtime CPU de référence.
- Vérifier GET_ROWS, MUL_MAT, MoE et toutes les formes réellement utilisées par le modèle.
- Ne pas déclarer Bonsai fonctionnel à partir de la seule présence du code FWHT.

### P1 — mémoire et performances

Pour chaque version, collecter :

- mémoire DDR persistante, taille réelle et taille padded ;
- pic VTCM par opération et par worker ;
- cycles HVX/HMX, occupation, stalls et DMA ;
- bytes lus depuis DDR par token ;
- coût repack au chargement ;
- temps prefill et decode ;
- latence de synchronisation/polling ;
- énergie/token et température initiale/finale ;
- débit long (au moins plusieurs centaines de tokens) et variance.

### P1 — qualité Q1_0

- Évaluer PPL sur WikiText-2 et C4 avec protocole identique.
- Capturer logits de référence et logits quantifiés.
- Mesurer par couche et par tenseur.
- Tester les matrices de sensibilité, les outliers et les poids saillants.
- Construire un plan mixte : garder les tenseurs sensibles en Q4/Q5/Q8 ou FP16, utiliser Q1_0 uniquement quand les tests le justifient.
- Optimiser l'objectif précision / RAM / tokens/s / énergie, pas uniquement le bpw.

### P2 — Profiler V3

- Ajouter les états distincts Stage 1, upstream HVX, upstream HMX, Hadamard et GET_ROWS.
- Importer les tailles de tuiles et alignements upstream.
- Générer une prédiction DDR/VTCM et la confronter à la télémétrie.
- Associer chaque résultat à HEAD, skel, .so, GGUF SHA256, paramètres et température.

## 10. Risques et limites

- La PR upstream rapporte des tests sur V81/SM8850, mais ce n'est pas une validation du build local, de son firmware ou de son skel.
- La déclaration « Bonsai-2 Q1/Q2 fully usable » est celle de l'auteur de la PR #30627. Il faut reproduire le modèle et les opérations sur le OnePlus.
- Le layout upstream 576 octets n'élimine pas la conversion temporaire HMX en FP16/VTCM.
- Le Stage 2 192/256 octets est un prototype. Il est inférieur au layout upstream en densité mémoire pour une tuile logique 32×128.
- Le fork public JZ et Profiler V3 sont plus anciens que les merges upstream Q1_0/Hadamard.
- Les chiffres Stage 1 et les chiffres issus d'autres rapports sont des résultats consignés dans les dépôts. Aucun n'a été rejoué pendant cet audit.
- Les compteurs de citations académiques n'ont pas été collectés : ils varient selon les bases et ne sont pas nécessaires pour établir la validité technique des implémentations.
- Cette revue couvre les travaux majeurs et les résultats trouvés jusqu'au 30 novembre 2026 ; elle ne prétend pas contenir chaque publication mondiale sur la quantification binaire.

## 11. Références primaires

- [snap1bit, 2026/09] gat45. « snap1bit — Experimental Q1_0 execution support for Hexagon HTP v81. » https://github.com/gat45/snap1bit
- [Stage 1, 2026/09] gat45. « Q1_0 Stage 1 — kernel HTP v81. » https://github.com/gat45/snap1bit/blob/main/docs/STAGE1.md
- [Stage 2, 2026/09] gat45. « Kernel HVX natif Q1_0 — recherche, non déployable. » https://github.com/gat45/snap1bit/blob/main/stage2/README.md
- [Stage 2 source, 2026/09] gat45. « s21_q1_0_native_tiled.c. » https://github.com/gat45/snap1bit/blob/main/stage2/s21_q1_0_native_tiled.c
- [JZ fork, 2026/08] gat45. « self-build-jz, commit 7211903. » https://github.com/gat45/ggml-hexagon/commit/7211903b4d313e15f2a4d26e160c4840e56bfffe
- [Profiler V3, 2026/09] gat45. « quant_formats.py. » https://github.com/gat45/profiler-v3/blob/main/quant_formats.py
- [Profiler V3, 2026/09] gat45. « capability_db.py. » https://github.com/gat45/profiler-v3/blob/main/capability_db.py
- [Upstream PR #30122, 2026/10] Todor Boinovski et Qualcomm. « hexagon: add support for Q1_0 and Q2_0. » https://github.com/ggml-org/llama.cpp/pull/30122
- [Upstream merge #30122, 2026/10] ggml-org. « 797de63b2f. » https://github.com/ggml-org/llama.cpp/commit/797de63b2fa7396dcc8caca76834c699ac84e1c3
- [Upstream PR #30627, 2026/10] Todor Boinovski et Qualcomm. « add support for hadamard MUL_MAT and GET_ROW for flat and tiled Q1_0 and Q2_0. » https://github.com/ggml-org/llama.cpp/pull/30627
- [Upstream merge #30627, 2026/10] ggml-org. « 848bbda. » https://github.com/ggml-org/llama.cpp/commit/848bbda9041decd87904f7eb5a2990863ecce03b
- [Upstream layout, 2026/11] ggml-org. « Snapdragon backend developer guide. » https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md
- [Upstream repack, 2026/11] ggml-org. « htp-repack.cpp. » https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp-repack.cpp
- [Upstream HMX, 2026/11] ggml-org. « hmx-mm-f16-kernels.h. » https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-mm-f16-kernels.h
- [Runtime archive, 2026/09] gat45. « RAPPORT_ARCHIVE_RUNTIME_16TPS_20260902.md. » https://github.com/gat45/htp-npu-runtime/blob/main/RAPPORT_ARCHIVE_RUNTIME_16TPS_20260902.md
