# Segmentation sémantique de scènes de conduite

<p>
<img alt="Deep Learning" src="https://img.shields.io/badge/Deep%20Learning-6A4CE2?style=flat-square">
<img alt="Vision par ordinateur" src="https://img.shields.io/badge/Vision%20par%20ordinateur-257DE0?style=flat-square">
<img alt="Segmentation sémantique" src="https://img.shields.io/badge/Segmentation%20s%C3%A9mantique-00B894?style=flat-square">
<img alt="Transfer learning" src="https://img.shields.io/badge/Transfer%20learning-E24D8B?style=flat-square">
<img alt="Découpage par véhicule" src="https://img.shields.io/badge/D%C3%A9coupage%20par%20v%C3%A9hicule-EC4647?style=flat-square">
<img alt="Évaluation de modèles" src="https://img.shields.io/badge/%C3%89valuation%20de%20mod%C3%A8les-008A17?style=flat-square">
<img alt="Bootstrap" src="https://img.shields.io/badge/Bootstrap-1F5FAD?style=flat-square">
<img alt="Détection de voies" src="https://img.shields.io/badge/D%C3%A9tection%20de%20voies-D28E05?style=flat-square">
<img alt="Quantification int8" src="https://img.shields.io/badge/Quantification%20int8-F47230?style=flat-square">
<img alt="Temps réel sur CPU" src="https://img.shields.io/badge/Temps%20r%C3%A9el%20sur%20CPU-9887EF?style=flat-square">
</p>
<p>
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white">
<img alt="torchvision" src="https://img.shields.io/badge/torchvision-EE4C2C?style=flat-square">
<img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-005CED?style=flat-square&amp;logo=onnx&amp;logoColor=white">
<img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white">
<img alt="Pillow" src="https://img.shields.io/badge/Pillow-2C7A7B?style=flat-square">
<img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square">
<img alt="Plotly" src="https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&amp;logo=plotly&amp;logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&amp;logo=streamlit&amp;logoColor=white">
<img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&amp;logo=pytest&amp;logoColor=white">
<img alt="GitHub Actions" src="https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&amp;logo=githubactions&amp;logoColor=white">
</p>

Le projet consiste à découper automatiquement les images d'une caméra embarquée en zones utiles pour la conduite. C'est un problème de segmentation sémantique : pour chaque pixel d'une photo prise derrière le pare-brise, le modèle doit dire s'il appartient à la route, à un marquage au sol, à une zone non roulable (trottoir, bâtiments, végétation, ciel), à un objet mobile (véhicule, piéton) ou au capot de la voiture qui filme. Les images viennent de comma10k, près de 10 000 photos de dashcam annotées à la main pixel par pixel. J'entraîne et je compare trois réseaux de neurones en PyTorch, du plus léger, LR-ASPP MobileNetV3 conçu pour les téléphones, aux plus précis, U-Net et DeepLabv3+ sur ResNet18, face à une carte de fréquences qui ne regarde pas l'image.

L'essentiel du travail porte sur l'évaluation et sur la vitesse. Je découpe les données par véhicule pour tester sur des conducteurs absents de l'entraînement, je calcule les scores à la résolution d'origine avec des intervalles de confiance obtenus en tirant des véhicules, et je regarde à part la nuit, les images dégradées et les petites classes comme les marquages. À partir du masque prédit, un algorithme simple retrouve les deux lignes de la voie et la position de la voiture dans sa voie. Enfin, j'exporte les modèles en ONNX, je les quantifie en int8 et je mesure la chaîne complète sur un CPU sans GPU, avec un objectif de 30 images par seconde. Une application Streamlit permet de tester le modèle retenu.

![Exemples de prédictions sur des véhicules absents de l'entraînement](docs/img/exemples.png)

## Résultats

Scores sur le test principal, 1 030 images de 69 véhicules qu'aucun modèle n'a vus à l'entraînement, calculés à la résolution d'origine de 874 x 1164 pixels. Le mIoU est la moyenne sur les 5 classes de l'IoU, c'est-à-dire des pixels communs à la prédiction et à l'annotation divisés par les pixels de leur union. L'intervalle de confiance à 95 % vient d'un bootstrap sur les véhicules.

| Modèle | Paramètres | mIoU | IC 95 % | Pixels bien classés | Entraînement |
|---|---|---|---|---|---|
| U-Net ResNet18 | 14,3 M | 81,04 % | 79,64 à 82,13 | 96,9 % | 89 min |
| DeepLabv3+ ResNet18 | 16,6 M | 80,84 % | 79,61 à 81,77 | 97,0 % | 119 min |
| LR-ASPP MobileNetV3 | 3,2 M | 76,39 % | 75,37 à 77,16 | 96,5 % | 36 min |
| Carte de fréquences | 0 | 48,26 % | 46,53 à 49,41 | 88,9 % | quelques secondes |

IoU par classe, en % :

| Modèle | Route | Marquage | Non roulable | Mobile | Mon véhicule |
|---|---|---|---|---|---|
| U-Net ResNet18 | 89,1 | 48,0 | 96,3 | 74,5 | 97,3 |
| DeepLabv3+ ResNet18 | 89,2 | 45,3 | 96,5 | 75,6 | 97,6 |
| LR-ASPP MobileNetV3 | 87,5 | 30,4 | 96,1 | 70,7 | 97,2 |
| Carte de fréquences | 65,7 | 0,0 | 87,9 | 0,0 | 87,7 |

![IoU par classe](docs/img/iou_classes.png)

Ce que je retiens, avec des écarts appariés mesurés sur les mêmes véhicules tirés :

1. La part de pixels bien classés est trompeuse ici. La carte de fréquences en classe déjà 88,9 % sans regarder l'image, parce que le capot, le décor et le milieu de la route sont presque toujours au même endroit. Elle n'a pourtant aucun pixel juste sur les marquages et les objets mobiles. Le mIoU donne le même poids aux 5 classes et sépare beaucoup mieux les modèles.
2. U-Net et DeepLabv3+ sont à égalité sur le mIoU : 0,20 point d'écart, avec un intervalle de -0,46 à +0,10 pour la différence DeepLabv3+ moins U-Net. Ils ne gagnent pas sur les mêmes classes. Le U-Net est meilleur sur les marquages de 2,7 points (1,8 à 3,5), le DeepLabv3+ sur les objets mobiles de 1,2 point (0,3 à 2,4). La sortie à pleine résolution du U-Net aide pour les lignes fines, le contexte large de l'ASPP aide pour les véhicules.
3. Le LR-ASPP est 4,65 points sous le U-Net (4,06 à 5,21), et presque tout l'écart vient des marquages : 17,6 points de moins (15,3 à 19,8). Sa sortie est à 1/8 de la résolution, soit une case pour 36 x 36 pixels de l'image d'origine, alors qu'une ligne de marquage fait souvent moins de 20 pixels de large. Sur la route, le décor et le capot, il est à moins de 2 points des grands modèles avec 4 à 5 fois moins de paramètres.
4. Le marquage reste la classe la plus difficile pour tous les modèles, avec 48 % d'IoU au mieux. Il ne couvre que 0,58 % des pixels, les lignes sont fines et souvent effacées, et une erreur d'un ou deux pixels sur le bord d'une ligne coûte déjà beaucoup d'IoU.

### Variantes du LR-ASPP

Je fais varier un réglage à la fois autour du LR-ASPP de base, le modèle le plus rapide à entraîner. Les écarts sont appariés sur les mêmes véhicules.

| Variante | mIoU | Écart au LR-ASPP de base | IC 95 % de l'écart | IoU marquage | Entraînement |
|---|---|---|---|---|---|
| LR-ASPP de base, 192 x 256 | 76,39 % | | | 30,4 % | 36 min |
| Image en 288 x 384 | 79,93 % | +3,54 | +3,30 à +3,79 | 39,6 % | 82 min |
| Image en 144 x 192 | 73,87 % | -2,52 | -2,73 à -2,33 | 24,6 % | 19 min |
| Entropie croisée seule, sans Dice | 73,47 % | -2,92 | -3,10 à -2,72 | 16,2 % | 31 min |
| Sans pré-entraînement COCO | 73,08 % | -3,31 | -3,94 à -2,81 | 29,9 % | 32 min |
| Graine 1 | 76,49 % | +0,10 | -0,04 à +0,26 | 30,7 % | 31 min |
| Graine 2 | 76,53 % | +0,14 | 0,00 à +0,27 | 30,6 % | 31 min |

1. La résolution est le réglage qui pèse le plus. En 288 x 384, le LR-ASPP gagne 9,2 points sur les marquages et 5,4 points sur les objets mobiles, et arrive à 1,1 point du U-Net avec 4,5 fois moins de paramètres. Le prix se paie en vitesse, ce que mesure la partie sur l'export.
2. Le Dice apporte 2,9 points, et presque tout vient des marquages : sans lui, leur IoU tombe de 30,4 à 16,2 %, alors qu'aucune autre classe ne bouge de plus de 0,8 point. Avec l'entropie croisée seule, les pixels de marquage ne font que 0,58 % des termes de la perte, et le réseau gagne plus à les classer en route qu'à risquer de les prédire.
3. Le pré-entraînement COCO apporte 3,3 points, surtout sur les objets mobiles, qui perdent 10 points sans lui (8,3 à 12,1). COCO contient des voitures, des camions et des piétons, mais pas de marquages au sol, et l'écart sur les marquages n'est pas significatif (-0,5 point, de -1,2 à +0,1). Sans pré-entraînement, la première époque finit à 25,6 % de mIoU de validation au lieu de 70,9 %.
4. Trois graines différentes donnent 76,39, 76,49 et 76,53 %, soit un écart type de 0,07 point. Le hasard de l'entraînement pèse donc beaucoup moins que les effets mesurés au-dessus. L'écart de 0,20 point entre U-Net et DeepLabv3+ reste en revanche proche de ce bruit, ce qui confirme qu'on ne peut pas les départager.

### Courbes d'apprentissage

![mIoU de validation par époque](docs/img/courbes.png)

Les courbes se tassent sur les deux dernières époques, où le mIoU de validation ne gagne plus que 0 à 0,4 point par époque. Le planning OneCycle ramène le taux d'apprentissage presque à zéro en fin d'entraînement, ce qui explique en partie ce plateau. Avec plus d'époques, les scores monteraient sans doute un peu, mais 10 époques étaient le maximum raisonnable sur CPU.

### Véhicules connus et inconnus

| Modèle | Véhicules inconnus | Véhicules connus | Écart |
|---|---|---|---|
| U-Net ResNet18 | 81,04 % | 82,06 % | +1,02 |
| DeepLabv3+ ResNet18 | 80,84 % | 81,47 % | +0,62 |
| LR-ASPP MobileNetV3 | 76,39 % | 77,11 % | +0,72 |
| Carte de fréquences | 48,26 % | 47,40 % | -0,86 |

Le test sur véhicules connus reproduit la situation du découpage officiel. Le gain apparent n'est que de 0,6 à 1 point. La segmentation d'une scène de route dépend peu du véhicule, contrairement à ce que je craignais avec le capot et le support de caméra, que les réseaux segmentent déjà à plus de 97 % sur des véhicules inconnus. La carte de fréquences, qui ne peut rien retenir d'un véhicule, perd 0,9 point : les deux tests n'ont pas exactement la même difficulté, donc l'écart mesure la fuite de façon approximative.

### Jour et nuit

mIoU par moment de la journée, selon la luminosité du haut de l'image :

| Modèle | Jour (809 images) | Crépuscule (56) | Nuit (165) |
|---|---|---|---|
| U-Net ResNet18 | 81,15 % | 77,77 % | 79,65 % |
| DeepLabv3+ ResNet18 | 80,98 % | 77,84 % | 79,34 % |
| LR-ASPP MobileNetV3 | 76,58 % | 73,65 % | 74,66 % |

La nuit ne coûte que 1,5 à 2 points. Le crépuscule est le moment le plus difficile, avec 3 points de moins que le jour, mais sur seulement 56 images. Sur les marquages, les modèles font même mieux de nuit que de jour (53,8 % contre 46,9 % pour le U-Net), probablement parce que la peinture réfléchissante éclairée par les phares ressort nettement sur une route noire.

### Erreurs par classe

![Matrice de confusion du meilleur modèle](docs/img/confusion.png)

Chaque ligne donne la classe prédite par le U-Net pour les pixels d'une classe réelle. Presque toutes les erreurs se font entre classes qui se touchent dans l'image. Pour savoir où elles tombent, j'ai mesuré sur 300 images de test la distance de chaque pixel mal classé au bord de son objet dans l'annotation.

1. Sur les marquages, le U-Net retrouve 58,8 % des pixels et en classe 38,3 % en route. Les lignes sont si fines que la moitié de leurs pixels sont à 2 pixels ou moins d'un bord, mais c'est le cas de 75 % des pixels de marquage classés en route. L'erreur porte surtout sur l'épaisseur des lignes, que l'annotation trace elle aussi à quelques pixels près.
2. Sur les objets mobiles, 83,1 % des pixels sont retrouvés et 14,0 % sont classés en zone non roulable. Ces erreurs touchent surtout les petits objets et les contours : 24 % tombent dans des objets qui couvrent moins de 0,5 % de l'image, contre 7 % des pixels bien classés, et 46 % sont à 10 pixels ou moins du bord de l'objet, contre 26 %.
3. La route, le décor et le capot sont retrouvés à 94,9 %, 98,5 % et 98,0 %. Les pixels de route classés en non roulable sont à 65 % dans une bande de 10 pixels le long du bord de la chaussée, qui ne contient que 21 % de la route.

### Robustesse

mIoU sur 400 images du test inconnu quand on dégrade l'image d'entrée. Les perturbations sont appliquées à l'image déjà réduite, celle que voit le réseau, puis le score est calculé à la résolution d'origine comme partout ailleurs.

| Perturbation | LR-ASPP MobileNetV3 | U-Net ResNet18 | DeepLabv3+ ResNet18 |
|---|---|---|---|
| aucune | 76,61 % | 81,03 % | 80,93 % |
| image 2 fois plus sombre | 76,33 % | 80,56 % | 80,53 % |
| image 4 fois plus sombre | 75,28 % | 78,91 % | 79,16 % |
| surexposition x 1,8 | 76,26 % | 80,86 % | 80,64 % |
| bruit gaussien, écart type 10 | 66,38 % | 72,31 % | 72,63 % |
| bruit gaussien, écart type 25 | 41,22 % | 45,32 % | 51,68 % |
| flou gaussien, sigma 1 pixel | 75,75 % | 79,00 % | 79,07 % |
| flou gaussien, sigma 2 pixels | 70,27 % | 60,88 % | 60,42 % |
| JPEG qualité 30 | 71,19 % | 73,01 % | 73,25 % |
| JPEG qualité 10 | 59,54 % | 59,08 % | 56,29 % |

![Robustesse aux perturbations](docs/img/robustesse.png)

1. La lumière gêne peu. Une image 4 fois plus sombre coûte 1,3 à 2,1 points, une surexposition moins de 0,4 point. L'augmentation de luminosité et les 14 % d'images de nuit de l'entraînement ont visiblement suffi.
2. Le bruit est le vrai point faible : 8 à 10 points de perte dès un écart type de 10, et les modèles s'effondrent à 25. Ni l'augmentation ni le jeu de données ne contiennent de bruit marqué. Les objets mobiles souffrent le plus, avec 15 à 24 points d'IoU perdus à l'écart type 10.
3. Le flou de sigma 2 pixels retourne le classement. Le U-Net et le DeepLabv3+ perdent 20 points, le LR-ASPP seulement 6 et devient le meilleur des trois. Sur une image de 192 x 256, ce flou équivaut à un flou de sigma 9 pixels environ sur l'image d'origine. Les deux grands modèles perdent alors plus de la moitié de leur IoU sur les objets mobiles (52 et 57 points), alors que le LR-ASPP, qui travaille déjà sur une carte 8 fois plus petite, n'en perd que 18.
4. La compression JPEG forte détruit surtout les marquages : à la qualité 10, leur IoU tombe à 10 % pour le U-Net et 5 % pour le DeepLabv3+, contre 19 % pour le LR-ASPP. Dans l'image réduite, une ligne ne fait qu'environ 4 pixels de large en médiane, la moitié d'un bloc de 8 x 8 pixels du JPEG, et la compression la fond dans la route.

Pour une caméra réelle, ces résultats disent qu'il faudrait ajouter du bruit, du flou et de la compression à l'augmentation avant de déployer, surtout pour la nuit où les capteurs sont plus bruités.

### Lignes de la voie

L'algorithme de voie est appliqué au masque prédit, agrandi à 874 x 1164, et comparé à ce qu'il donne sur le masque annoté de la même image. Sur les 1 030 images du test inconnu, 414 donnent deux lignes nettes de part et d'autre de la voiture dans l'annotation, et seules celles-là comptent. La mesure dit donc ce que les erreurs de segmentation coûtent à la voie, pas si la voie trouvée sur l'annotation est juste.

| Modèle | Deux lignes trouvées | Écart médian par ligne | IC 95 % de la médiane | Images à moins de 20 px | Erreur médiane du décalage |
|---|---|---|---|---|---|
| U-Net ResNet18 | 77,5 % | 4,3 px | 4,0 à 4,6 | 81,3 % | 0,4 % de la voie |
| DeepLabv3+ ResNet18 | 74,9 % | 3,8 px | 3,5 à 4,2 | 84,5 % | 0,4 % de la voie |
| LR-ASPP MobileNetV3 | 56,8 % | 6,2 px | 5,8 à 6,8 | 72,8 % | 0,6 % de la voie |
| Carte de fréquences | 0 % | | | | |

L'écart d'une ligne est la distance horizontale moyenne entre les deux ajustements sur 20 hauteurs, entre l'horizon et le capot. La colonne « images à moins de 20 px » compte, parmi les images où les deux lignes sont trouvées, celles où aucune des deux ne s'écarte de plus de 20 pixels.

![Voies retrouvées par le U-Net](docs/img/voies.png)

La figure montre 4 images tirées au hasard parmi les voies retrouvées par le U-Net et 2 parmi les voies manquées.

1. La voie dépend presque entièrement de la classe marquage, et le classement suit son IoU. Le LR-ASPP, qui perd 17 points sur les marquages, ne retrouve les deux lignes que sur 57 % des images, contre 78 % pour le U-Net.
2. Quand les deux lignes sont trouvées, elles sont proches de celles de l'annotation : 4,3 pixels d'écart médian pour le U-Net, sur une image de 1 164 pixels de large. L'erreur sur la position de la voiture dans sa voie est de 0,4 % de la largeur de la voie en médiane, soit à peine plus d'un centimètre pour une voie de 3,5 m, et reste sous 1,6 % pour 90 % de ces images.
3. Sur les 93 voies manquées par le U-Net, 76 n'ont qu'une des deux lignes et 17 aucune. Les échecs sont rares de nuit, sur 7 % des images contre 26 % de jour, ce qui va avec le meilleur IoU des marquages la nuit. La carte de fréquences ne prédit jamais de marquage, donc jamais de voie.

### Vitesse sur CPU

Latence médiane du réseau seul, une image à la fois, en millisecondes, sur le CPU de 4 cœurs qui a servi aux entraînements :

| Modèle | PyTorch, 4 fils | ONNX float32, 1 fil | ONNX float32, 4 fils | ONNX int8, 1 fil | ONNX int8, 4 fils |
|---|---|---|---|---|---|
| LR-ASPP en 144 x 192 | 7,6 | 4,5 | 2,4 | 4,1 | 3,1 |
| LR-ASPP en 192 x 256 | 9,0 | 7,5 | 3,1 | 7,0 | 4,8 |
| LR-ASPP en 288 x 384 | 13,8 | 18,9 | 5,6 | 14,9 | 9,2 |
| U-Net ResNet18 | 22,4 | 54,7 | 16,4 | 21,0 | 10,7 |
| DeepLabv3+ ResNet18 | 30,8 | 84,2 | 23,0 | 26,9 | 8,9 |

Taille du fichier et mIoU sur le test inconnu avant et après quantification :

| Modèle | Taille float32 | Taille int8 | mIoU float32 | mIoU int8 | Écart |
|---|---|---|---|---|---|
| LR-ASPP en 144 x 192 | 12,9 Mo | 3,7 Mo | 73,87 % | 72,36 % | -1,51 |
| LR-ASPP en 192 x 256 | 12,9 Mo | 3,7 Mo | 76,39 % | 74,77 % | -1,62 |
| LR-ASPP en 288 x 384 | 12,9 Mo | 3,7 Mo | 79,93 % | 78,24 % | -1,69 |
| U-Net ResNet18 | 57,3 Mo | 14,5 Mo | 81,04 % | 81,09 % | +0,05 |
| DeepLabv3+ ResNet18 | 66,4 Mo | 16,8 Mo | 80,84 % | 80,77 % | -0,07 |

![Compromis précision et vitesse](docs/img/pareto.png)

1. ONNX Runtime en float32 donne le même mIoU que PyTorch au centième près et va 1,3 à 3,2 fois plus vite sur 4 fils.
2. L'int8 divise la taille par 4 pour tous les modèles, mais ne fait pas gagner du temps partout. Sur les deux modèles ResNet18, il est nettement plus rapide (de 16,4 à 10,7 ms pour le U-Net, de 23,0 à 8,9 ms pour le DeepLabv3+ sur 4 fils, 2,6 à 3,1 fois plus vite sur 1 fil) sans perte mesurable de mIoU. Sur le LR-ASPP, il est plus lent sur 4 fils, seulement 7 à 27 % plus rapide sur 1 fil, et coûte 1,5 à 1,7 point. Je pense que ça vient de l'architecture : le MobileNetV3 est fait de convolutions par canal et d'activations hard-swish, déjà très légères en float32, et les conversions entre int8 et float32 autour de ces couches coûtent plus qu'elles ne rapportent.
3. Pour le U-Net, j'ai comparé cinq calibrations int8 : min max, entropie, percentile 99,99 % par tenseur, percentile 99,999 % et 99,99 % par canal. Elles donnent toutes entre 80,98 et 81,09 % de mIoU, le U-Net est donc insensible au choix de calibration.

Chaîne complète du modèle de la démo sur 100 images de 874 x 1164, en millisecondes :

| Version | Réduction et normalisation | Réseau et argmax | Voie | Total | Images par seconde |
|---|---|---|---|---|---|
| U-Net ONNX int8, 4 fils | 4,8 | 11,5 | 0,9 | 17,3 | 58 |
| U-Net ONNX int8, 1 fil | 5,0 | 23,6 | 0,9 | 29,4 | 34 |
| U-Net ONNX float32, 4 fils | 4,9 | 17,6 | 0,9 | 23,5 | 43 |
| U-Net ONNX float32, 1 fil | 5,3 | 56,5 | 1,0 | 62,8 | 16 |

La règle de choix de la démo classe les versions exportées par mIoU et garde la première dont la chaîne dépasse 30 images par seconde sur 4 fils. Le U-Net int8 est à la fois le meilleur mIoU (81,09 %) et assez rapide, il est donc retenu dès le premier essai. Il traite 58 images par seconde sur 4 fils et 34 sur un seul cœur. La réduction de l'image d'origine prend alors plus d'un quart du temps total, et l'ajustement de la voie moins d'une milliseconde.

## Données

| | |
|---|---|
| Source | [comma10k](https://github.com/commaai/comma10k), images de dashcam annotées à la main par la communauté comma.ai |
| Licence | MIT |
| Version | commit `6c205fe4` figé dans `segconduite/telechargement.py` |
| Volume | 9 888 images PNG en 874 x 1164 pixels, chacune avec son masque couleur |
| Classes | route, marquage au sol, zone non roulable, objet mobile (véhicules, piétons), capot de la voiture qui filme |
| Véhicules | 779 boîtiers différents, de 1 à 200 images chacun (5 en médiane) |
| Années | 2018 (6 737 images), 2019 (3 135), 2020 et 2021 (16) |

Le nom de chaque fichier contient l'identifiant du boîtier qui a filmé, la date et le numéro de segment du trajet. C'est ce qui permet de grouper les images par véhicule et par trajet. Je ne garde que les dossiers `imgs/` et `masks/`, la seule série entièrement annotée. La série `imgs2/` couplée à une caméra fisheye n'est pas terminée, et `imgsd/` filme l'intérieur de l'habitacle.

Les classes sont très déséquilibrées. À 192 x 256 pixels, la zone non roulable couvre 51,9 % des pixels, le capot 25,2 %, la route 19,4 %, les objets mobiles 2,9 % et les marquages seulement 0,58 %. Les marquages sont pourtant présents dans 89,9 % des images, et les objets mobiles dans 93,2 %. Le jeu ne contient pas de flèches ni de passages piétons dans la classe marquage.

`python -m segconduite preparer` réduit une fois pour toutes les images et les masques aux trois résolutions d'entraînement et les range dans des tableaux NumPy en mémoire mappée (3 min 15 s sur 4 cœurs). Les images sont réduites en bilinéaire. Pour les masques, chaque pixel réduit prend la classe majoritaire dans la zone qu'il couvre, ce qui évite les classes inventées par une interpolation. Le script calcule aussi la luminosité moyenne du tiers haut de chaque image, qui sert à séparer le jour, le crépuscule et la nuit.

## Découpages et fuite

Le dépôt comma10k propose un découpage officiel : les images dont le nom finit par 9 servent de validation. Ce découpage mélange les véhicules. 98,7 % des images de test viennent d'un boîtier déjà vu à l'entraînement, et 13,8 % d'un trajet déjà vu, souvent quelques secondes avant ou après. Le modèle peut alors reconnaître le capot, le support de la caméra ou la route du trajet plutôt que d'apprendre à segmenter.

J'utilise donc un découpage par véhicule. Les boîtiers sont mélangés puis affectés entiers à la validation ou au test jusqu'à environ 10 % des images chacun. Le reste sert à l'entraînement, sauf les images de ces véhicules dont le nom finit par 9, que je garde comme second test.

| Partie | Images | Véhicules | Véhicule vu à l'entraînement | Trajet vu à l'entraînement |
|---|---|---|---|---|
| Entraînement | 7 081 | 625 | | |
| Validation | 997 | 85 | 0 % | 0 % |
| Test, véhicules inconnus | 1 030 | 69 | 0 % | 0 % |
| Test, véhicules connus | 780 | 271 | 100 % | 15,4 % |

Le test sur véhicules inconnus est le test principal. Le test sur véhicules connus reproduit la situation du découpage officiel et sert à mesurer ce que la fuite fait gagner. Le test inconnu contient 809 images de jour, 165 de nuit et 56 de crépuscule.

## Modèles

| Modèle | Encodeur | Pré-entraînement | Paramètres | Sortie du réseau |
|---|---|---|---|---|
| Carte de fréquences | aucun | aucun | 0 | classe la plus fréquente à chaque position |
| LR-ASPP MobileNetV3 | MobileNetV3 Large | COCO (torchvision) | 3,2 M | 1/8 de la résolution, remontée en bilinéaire |
| U-Net ResNet18 | ResNet18 | ImageNet | 14,3 M | pleine résolution |
| DeepLabv3+ ResNet18 | ResNet18 dilaté | ImageNet | 16,6 M | 1/4 de la résolution, remontée en bilinéaire |

La carte de fréquences sert de référence sans apprentissage profond. Pour chaque pixel de l'image réduite, elle compte la classe la plus fréquente à cette position sur l'entraînement et la prédit toujours. Sur des images de dashcam, elle trouve déjà le capot en bas, la route au milieu et le décor en haut. Tout ce qui dépasse ce score vient de ce que le réseau voit vraiment dans l'image.

Le LR-ASPP vient de torchvision avec ses poids COCO. Je remplace seulement les deux convolutions finales de la tête pour passer de 21 à 5 classes. C'est le modèle conçu pour les téléphones dans l'article MobileNetV3, donc le candidat naturel pour le temps réel sur CPU.

Le U-Net et le DeepLabv3+ sont écrits dans `segconduite/modeles.py` autour du ResNet18 de torchvision. Le décodeur du U-Net remonte par cinq étages de 256, 128, 64, 32 et 16 canaux, chacun recevant la carte de l'encodeur à la même résolution. Le DeepLabv3+ garde la dernière couche du ResNet18 à 1/16 de la résolution en remplaçant le pas de 2 par une dilatation, puis applique un ASPP avec des taux de 3, 6 et 9 au lieu des 6, 12 et 18 de l'article, parce que la carte ne fait que 12 x 16 cases à 192 x 256 pixels. Sa sortie est fusionnée avec la carte à 1/4 de l'encodeur avant la classification.

## Entraînement

| Réglage | Valeur |
|---|---|
| Résolution | 192 x 256 (variantes du LR-ASPP en 144 x 192 et 288 x 384) |
| Optimiseur | AdamW, taux d'apprentissage 1e-3, weight decay 1e-4 |
| Planning | OneCycle sur 10 époques, 10 % de montée |
| Lot | 16 images |
| Perte | entropie croisée plus Dice moyen sur les 5 classes |
| Augmentation | symétrie gauche droite, zoom de 1 à 1,3 avec recadrage, luminosité de 0,6 à 1,4, contraste de 0,7 à 1,3, saturation de 0,7 à 1,3 |
| Normalisation | moyenne et écart type ImageNet |
| Modèle gardé | époque au meilleur mIoU de validation |

Le Dice est ajouté à l'entropie croisée pour les petites classes. L'entropie croisée est dominée par la zone non roulable et le capot, qui font les trois quarts des pixels, alors que le Dice donne le même poids à chaque classe. La variante `lraspp_ce` mesure ce que ça change. L'augmentation de luminosité vise les images de nuit, qui font 14 % du jeu.

Tout tourne sur un CPU de 4 cœurs sans GPU. Les tenseurs sont en format `channels_last`, nettement plus rapide pour les convolutions sur CPU. J'ai dû forcer ce format aussi avant l'`argmax` des logits : sur un tenseur NCHW classique, l'`argmax` sur l'axe des classes était 50 fois plus lent et prenait plus de temps que le réseau lui-même.

## Méthodes d'évaluation

1. Toutes les métriques sont calculées à la résolution d'origine, 874 x 1164. Les logits du modèle sont agrandis en bilinéaire avant l'`argmax`, puis comparés au masque annoté d'origine. Les scores ne dépendent donc pas de la résolution de travail du modèle, et les variantes en 144 x 192 ou 288 x 384 sont comparables entre elles.
2. La métrique principale est le mIoU, la moyenne sur les 5 classes de l'IoU (pixels communs à la prédiction et à l'annotation, divisés par les pixels de leur union). Je donne aussi l'IoU de chaque classe et la part de pixels bien classés, qui est facile à lire mais dominée par les grandes classes.
3. Je garde une matrice de confusion par image. Les intervalles de confiance à 95 % viennent d'un bootstrap qui tire les véhicules et non les images (1 000 tirages), parce que les images d'un même véhicule se ressemblent.
4. Les écarts entre deux modèles sont calculés sur les mêmes tirages, ce qui donne un intervalle sur la différence elle-même.
5. Les variantes du LR-ASPP (résolution, perte, pré-entraînement) sont comparées au LR-ASPP de base. Trois graines différentes mesurent la variation due au hasard de l'entraînement.
6. Les scores sont aussi séparés par moment de la journée, selon la luminosité du tiers haut de l'image : nuit sous 25, crépuscule de 25 à 45, jour au-dessus.

## Détection des voies

`segconduite/voies.py` part du masque prédit et en tire les deux lignes qui bordent la voie de la voiture, puis la position de la voiture dans cette voie. Il n'y a pas de second réseau : tout se fait sur les pixels de la classe marquage.

1. Le bas utile de l'image est la première ligne, en partant du bas, où le capot couvre moins de la moitié de la bande centrale.
2. L'horizon est la première ligne où la route occupe au moins 5 % de la largeur, plus une marge de 4 % de la hauteur, bornée entre 30 et 60 % de la hauteur.
3. Entre l'horizon et le capot, un histogramme par colonne des pixels de marquage du tiers bas donne le point de départ de chaque ligne : le pic le plus proche du centre de chaque côté.
4. 24 fenêtres glissantes remontent de bas en haut, chacune large de 12 % de l'image et recentrée sur les pixels qu'elle contient. Quand une fenêtre est vide, elle continue dans la direction des précédentes.
5. Une ligne est gardée si elle réunit assez de pixels et couvre au moins 30 % de la hauteur utile. Elle est ajustée par un polynôme de degré 2, x en fonction de y.
6. Le décalage est l'écart entre le centre de l'image et le milieu de la voie au bas utile, divisé par la largeur de la voie. 0 veut dire que la caméra est au milieu de la voie.

Les seuils sont exprimés en proportion de l'image, donc le même code tourne sur le masque du modèle ou sur le masque annoté en pleine résolution. Pour évaluer, j'applique l'algorithme au masque annoté de chaque image de test. Quand il y trouve les deux lignes, je compare avec ce qu'il trouve sur la prédiction du modèle agrandie à 874 x 1164 : taux de détection, écart moyen en pixels entre les lignes sur 20 hauteurs, et erreur sur le décalage. Les images où même l'annotation ne donne pas deux lignes sont exclues de cette mesure (414 images sur 1 030 sont gardées).

## Export et temps réel

Chaque modèle est exporté en ONNX (opset 17) puis quantifié en int8 statique avec ONNX Runtime, au format QDQ : poids en int8 par canal, activations en uint8 calibrées sur 64 images d'entraînement avec la méthode percentile à 99,99 %. Pour chaque version (PyTorch, ONNX float32, ONNX int8), je mesure la taille du fichier, le mIoU sur le test inconnu à pleine résolution et la latence médiane du réseau seul, une image à la fois, sur 1 et 4 fils.

La latence du réseau ne suffit pas pour parler de temps réel. `segconduite/inference.py` mesure aussi la chaîne complète d'une image de 874 x 1164 : réduction et normalisation, réseau, `argmax`, ajustement des voies. Le modèle de la démo est choisi par une règle fixée avant de lancer l'export : le meilleur mIoU parmi les versions exportées dont la chaîne complète dépasse 30 images par seconde sur 4 fils.

## Démo

L'application Streamlit charge le modèle retenu par la règle des 30 images par seconde, le U-Net ResNet18 quantifié en int8, et 12 images du test sur véhicules inconnus livrées dans `demo/` : 8 de jour, 2 au crépuscule et 2 de nuit. Elle se lance donc sans télécharger comma10k. On choisit un exemple ou on charge sa propre photo de caméra avant. L'application superpose les classes à l'image, trace la voie détectée et affiche le décalage de la voiture dans sa voie, le temps de chaque étape et la part de l'image occupée par chaque classe. Un second onglet reprend les résultats et les figures du rapport.

![Application Streamlit](docs/img/demo.png)

## Reproduire

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m segconduite telecharger
python -m segconduite preparer
python -m segconduite decouper
python -m segconduite experiences
python -m segconduite synthese
python -m segconduite robustesse
python -m segconduite voies
python -m segconduite exporter
python -m segconduite demo
python -m segconduite figures
streamlit run app.py
```

Le téléchargement clone comma10k au commit figé, environ 6,7 Go. Sur un CPU de 4 cœurs sans GPU, la préparation prend un peu plus de 3 min et les 10 expériences environ 8 h au total : 19 min pour le LR-ASPP en 144 x 192, 31 à 36 min pour un LR-ASPP en 192 x 256, 82 min en 288 x 384, 1 h 30 pour le U-Net et 2 h pour le DeepLabv3+. `python -m segconduite experiences unet deeplabv3plus` ne lance que les expériences nommées, et une expérience déjà terminée n'est pas relancée. Sur la même machine, la synthèse prend quelques secondes, la robustesse environ 9 min, les voies 2 min, l'export avec les calibrations et la mesure de la chaîne environ 13 min, et les figures moins d'une minute. Les résultats bruts et les modèles restent dans `travail/`, qui n'est pas versionné. Les synthèses utilisées par le README sont dans `reports/`.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `segconduite/telechargement.py` | téléchargement de comma10k au commit figé et vérification |
| `segconduite/donnees.py` | couleurs et classes, réduction des images et des masques, tableaux en mémoire mappée |
| `segconduite/decoupage.py` | découpages officiel et par véhicule, mesure de la fuite |
| `segconduite/modeles.py` | carte de fréquences, LR-ASPP, U-Net et DeepLabv3+ |
| `segconduite/entrainement.py` | augmentation, perte, boucle d'entraînement et validation |
| `segconduite/metriques.py` | matrices de confusion, IoU, bootstrap par véhicule |
| `segconduite/evaluation.py` | évaluation à pleine résolution |
| `segconduite/experiences.py` | plan des expériences et lancement |
| `segconduite/analyses.py` | comparaisons appariées, luminosité, perturbations, évaluation des voies |
| `segconduite/voies.py` | ajustement des lignes de voie et décalage |
| `segconduite/export.py` | export ONNX, quantification int8, latence |
| `segconduite/inference.py` | chaîne complète sur une image |
| `segconduite/rapport.py` | synthèses de `reports/`, choix du modèle de la démo |
| `segconduite/figures.py` | figures du README |
| `segconduite/application.py`, `app.py` | application Streamlit |

## Tests et CI

La suite compte 26 tests et tourne en moins de 10 secondes sur CPU, sans télécharger comma10k. Les tests fabriquent de petites images et de petits masques synthétiques. Ils couvrent la conversion des couleurs en classes, la réduction des masques, les découpages et la mesure de la fuite, les trois architectures et la carte de fréquences, une étape d'entraînement, les métriques et le bootstrap, l'ajustement des voies sur des lignes dessinées à la main, l'export ONNX et la quantification int8, le choix du modèle de la démo et les fonctions de l'application. La CI GitHub Actions installe le projet sous Python 3.12 puis lance `ruff check`, `ruff format --check` et `pytest`.

## Limites

1. Toutes les images viennent du même type de boîtier, filmant à travers le pare-brise, et 99,8 % datent de 2018 et 2019. Sur une autre caméra, avec un autre cadrage ou une autre optique, les scores baisseraient sans réentraînement.
2. Les masques sont annotés par des bénévoles. Les bords des objets et les lignes effacées ne sont pas toujours tracés de la même façon, ce qui limite l'IoU atteignable, surtout sur les marquages.
3. Le jeu n'a qu'une classe pour tout ce qui bouge, sans séparer voitures, piétons et vélos, et la classe marquage ne contient ni flèches ni passages piétons.
4. Les voies sont tirées du masque par un algorithme géométrique qui suppose deux lignes visibles de part et d'autre de la voiture. Les images de comma10k sont isolées, donc il n'y a pas de suivi d'une image à la suivante, qui stabiliserait beaucoup les lignes sur une vraie vidéo.
5. Les entraînements sont limités à 10 époques et aux résolutions réduites à cause du CPU. Les latences dépendent de la machine : elles sont mesurées sur 4 cœurs, une image à la fois.
6. Le jour, le crépuscule et la nuit sont séparés par un seuil de luminosité sur le haut de l'image, pas par une annotation, donc quelques images peuvent être mal rangées, par exemple dans un tunnel ou sous un ciel très couvert.

## Licence, données et citations

Le code est sous licence MIT. Le jeu comma10k est distribué sous licence MIT, Copyright (c) 2020, Comma.ai, Inc. Les 12 images de `demo/images` en sont extraites et sont accompagnées de cette licence dans `demo/LICENSE_comma10k`. Les poids pré-entraînés viennent de torchvision : COCO pour le LR-ASPP, ImageNet pour le ResNet18.

1. comma.ai. comma10k: 10k crowdsourced images for training segnets. 2020. https://github.com/commaai/comma10k
2. A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, H. Adam. Searching for MobileNetV3. ICCV, 2019.
3. O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 2015.
4. L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, H. Adam. Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation. ECCV, 2018.
5. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016.
6. F. Milletari, N. Navab, S.-A. Ahmadi. V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation. 3DV, 2016.
