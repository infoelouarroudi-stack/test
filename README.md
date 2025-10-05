# 📚 Résumé Deep Learning - Guide de Révision

---

## 1️⃣ Introduction : Qu'est-ce que l'apprentissage ?

### Objectif Principal
Apprendre une fonction **f(·)** qui transforme :
```
Entrée (x) ──[fonction f]──> Sortie (y)
```

### Les 3 Objectifs Clés
- ✅ **Mémorisation** : se souvenir des exemples d'entraînement
- ✅ **Généralisation** : bien prédire sur de nouvelles données
- ✅ **Qualités** : explicable, équitable, robuste, efficace

### Types d'Apprentissage

#### 🔵 Apprentissage Supervisé
On a des paires (x, y) - entrée ET sortie connue

**Régression** : prédire valeur continue
```
Exemple : Surface (x) → Prix maison (y = 250 000€)
```

**Classification** : prédire catégorie
```
Exemple : Image (x) → Classe (y = "chat" ou "chien")
```

#### 🟢 Apprentissage Non-Supervisé
On a seulement x, pas de y

- Clustering (regroupement)
- Réduction de dimensionnalité

---

## 2️⃣ Le Neurone Artificiel

### Schéma du Neurone
```
Entrées          Poids       Somme      Activation    Sortie
                                           
x₁ ──┐                                      
     ├──> w₁ ──┐                           
x₂ ──┤          ├──> Σ ──> φ(·) ──> ŷ
     ├──> w₂ ──┘                           
x₃ ──┘                                      
```

### Calcul Mathématique
```
1. Produits : x₁×w₁, x₂×w₂, x₃×w₃
2. Somme : z = x₁w₁ + x₂w₂ + x₃w₃
3. Activation : ŷ = φ(z)
```

---

## 3️⃣ Le Perceptron (1957)

### Principe
Classificateur binaire avec fonction de seuil

```
      │
  1   │        ┌─────────
      │        │
  ŷ   │        │ si z ≥ θ → ŷ = 1
      │        │ si z < θ → ŷ = 0
  0   │────────┘
      └────────────────── z
              θ
```

### Règle d'Apprentissage
```
Δwᵢ = η × xᵢ × (y - ŷ)
      │    │     └─> Erreur
      │    └──────> Entrée
      └───────────> Learning rate
```

**Intuition :**
- Si ŷ > y : on RÉDUIT les poids
- Si ŷ < y : on AUGMENTE les poids

### ⚠️ Limitations du Perceptron
❌ Classification binaire uniquement  
❌ Données doivent être linéairement séparables  
❌ Mises à jour brutales  

---

## 4️⃣ Descente de Gradient (SGD)

### Principe Général
Minimiser la fonction de coût J en suivant la pente

```
        Coût J
         │
    ┌────┼────┐
   ╱     │     ╲
  ╱   ↓  │  ↓   ╲
 ╱       │       ╲
╱        ●        ╲  ← On descend !
         │
    ─────┴───────── w
       minimum
```

### Formule de Mise à Jour
```
w(nouveau) = w(ancien) - η × ∇J(w)
                         │      └─> Gradient (pente)
                         └────────> Learning rate
```

### Les 3 Variantes

| Type | Calcul sur | Vitesse | Précision |
|------|-----------|---------|-----------|
| **Batch GD** | TOUT le dataset | 🐌 Lent | ⭐⭐⭐ Précis |
| **Online GD** | 1 seul exemple | 🚀 Rapide | ⭐ Bruité |
| **Mini-batch GD** | Sous-ensemble | ⚡ Équilibré | ⭐⭐ Bon compromis |

### Fonction de Coût : MSE (Mean Squared Error)

**❌ Mauvais choix** : Erreur moyenne
```
J = (1/n) Σ (y - ŷ)
Problème : +10 et -10 s'annulent ! = 0
```

**✅ Bon choix** : Erreur quadratique
```
J = (1/2n) Σ (y - ŷ)²
Avantage : toujours positif, pénalise grosses erreurs
```

---

## 5️⃣ Multi-Layer Perceptron (MLP)

### Pourquoi Plusieurs Couches ?
Le perceptron simple ne peut apprendre que des fonctions **LINÉAIRES**

```
Perceptron simple :          MLP :
     
  o → o                    o ╲  
                           o ─┼─ o ╲
Fonction linéaire          o ╱  │  ├─ o
                                o ╱  
                           
                           Fonction NON-LINÉAIRE !
```

### Architecture MLP
```
Couche         Couches           Couche
d'entrée       cachées           de sortie
                                 
  x₁ ──┐                         
       ├──> (●) ──┐              
  x₂ ──┤          ├──> (●) ──> ŷ
       ├──> (●) ──┘              
  x₃ ──┘                         
```

### Fonction d'Activation : Sigmoid

```
σ(x) = 1/(1 + e⁻ˣ)

  1 ┤         ╭────
    │       ╱
0.5 ┤     ╱
    │   ╱
  0 ┤─╯─────────── x
   -6  0  6

Transforme n'importe quelle valeur en [0,1]
```

### Les 2 Phases d'Apprentissage

#### Phase 1 : Forward Propagation (→)
```
Entrée → Couche 1 → Couche 2 → Sortie → Calcul Loss
  x        z⁽¹⁾       z⁽²⁾       ŷ         L
```

#### Phase 2 : Backpropagation (←)
Calcul des gradients en sens inverse avec **règle de la chaîne**

```
∂L/∂w₁⁽¹⁾ = ∂L/∂ŷ × ∂ŷ/∂z⁽²⁾ × ∂z⁽²⁾/∂a⁽¹⁾ × ∂a⁽¹⁾/∂z⁽¹⁾ × ∂z⁽¹⁾/∂w₁⁽¹⁾
           └────┬────┘   └────┬────┘   └─────────┬─────────┘
              Couche 2      Couche 1        Poids à modifier
```

### 🎯 Propriété Importante
Les MLP sont des **approximateurs universels** :
- Peuvent approximer N'IMPORTE QUELLE fonction continue
- À condition d'avoir assez de neurones/couches

---

## 6️⃣ Réseaux Convolutifs (CNN)

### Problème avec Images + MLP

```
Image 1000×1000 pixels = 1 000 000 dimensions !
→ Nombre ÉNORME de poids à apprendre
→ Ignore la structure spatiale
```

**Problème de translation :**
```
🐱        ≠      🐱
(chat gauche)   (chat droite)
```
Pour un MLP, ce sont des images complètement différentes !

### Solution : La Convolution

#### Opération de Convolution
```
Image               Filtre (kernel)         Résultat
┌─────────┐         ┌───┐                  
│ 1 2 3 4 │         │ 1 0│                  
│ 5 6 7 8 │    ×    │ 0 1│    =    ?
│ 9 1 2 3 │         └───┘                  
└─────────┘         2×2                    

Étape 1 : Position (0,0)
┌───┐
│1 2│ × [1 0] = 1×1 + 2×0 + 5×0 + 6×1 = 7
│5 6│   [0 1]
└───┘

On fait glisser sur toute l'image !
```

#### Visualisation du Glissement
```
Étape 1      Étape 2      Étape 3
┌──┐         ┌──┐         ┌──┐
│░░│ │ │     │ │░░│ │     │ │ │░░│
│░░│ │ │     │ │░░│ │     │ │ │░░│
└──┘         └──┘         └──┘
│ │ │ │      │ │ │ │      │ │ │ │
```

### Paramètres Importants

#### Padding : Ajouter des zéros autour
```
Sans padding :          Avec padding=1 :
┌───┐                   ┌─────┐
│ X │ → rétrécit        │0 0 0│
└───┘                   │0 X 0│ → garde taille
                        │0 0 0│
                        └─────┘
```

#### Stride : Pas de déplacement
```
Stride = 1 :            Stride = 2 :
┌─┬─┬─┐                ┌─┬─┬─┐
│░│→│ │                │░│ │→│
└─┴─┴─┘                └─┴─┴─┘
  1 pixel                2 pixels
```

### Formule de Taille de Sortie
```
W_out = ⌊(W_in + 2×padding - kernel_size) / stride⌋ + 1

Exemple :
- Image : 32×32
- Kernel : 3×3
- Padding : 1
- Stride : 1

W_out = ⌊(32 + 2×1 - 3) / 1⌋ + 1 = 32 ✓
```

### Couche de Pooling

#### Max Pooling (2×2)
```
Entrée :             Sortie :
┌────────┐           ┌───┐
│ 1  3 │2  4│        │ 3│4│
│ 2  3 │1  2│   →    │ 7│9│
├────────┤           └───┘
│ 5  6 │7  8│        On garde
│ 4  7 │9  1│        le MAX !
└────────┘
```

#### Average Pooling
```
┌────────┐           ┌─────┐
│ 4  4 │8  8│        │ 4│8│
│ 4  4 │8  8│   →    │ 4│8│
└────────┘           └─────┘
Moyenne de chaque bloc
```

### Architecture CNN Typique
```
Entrée    Conv+ReLU    Pooling    Conv+ReLU    Pooling    MLP    Sortie
                                                                  
[Image] → [Features] → [Réduit] → [Features] → [Réduit] → [●]→ Classe
32×32     32×32×64     16×16×64   16×16×128    8×8×128    
```

### Exemples Célèbres

**AlexNet (2012)** : 8 couches, a lancé le deep learning  
**VGG16 (2014)** : 16 couches, architecture très régulière

---

## 7️⃣ Autres Architectures

### Réseaux Récurrents (RNN)
Pour données **séquentielles** : texte, audio, séries temporelles

```
   t=1      t=2      t=3
   
   [●]  →  [●]  →  [●]
    ↑       ↑       ↑
   mot1    mot2    mot3

A une "mémoire" du contexte précédent !
```

**Applications** : traduction, génération de texte, analyse sentiment

### Autoencodeurs (AE)
Architecture : **Encodeur → Code latent → Décodeur**

```
Image → [Encode] → [Code] → [Decode] → Image reconstruite
28×28      ↓       10D        ↑           28×28
         Compression      Décompression
```

**Applications :**
- Débruitage d'images
- Compression
- Détection d'anomalies (si reconstruction mauvaise = anomalie)

### GAN (Réseaux Adverses)
Deux réseaux en compétition !

```
Générateur (G)              Discriminateur (D)
     
Bruit → [G] → Fausse image → [D] → Vrai/Faux ?
                                       
Vraie image ─────────────────→ [D] → Vrai !

G essaie de tromper D
D essaie de détecter les fausses images
```

**Application** : Génération d'images ultra-réalistes

---

## 8️⃣ Deep Learning en Pratique

### Prétraitement des Données

#### Normalisation
```
Avant :                  Après :
x = [1, 100, 1000]      x_norm = [-0.5, 0, 0.5]
                        
x_norm = (x - moyenne) / écart-type
```

#### Augmentation de Données (Images)
```
Image originale → Rotation → Zoom → Couleur modifiée
     🐱      →     🐱↻   →  🐱🔍  →      🐱⚙
```

### Fonctions d'Activation Modernes

```
Sigmoid :               ReLU (le plus utilisé) :
  1 ┤    ╭───            ┤      ╱
    │  ╱                 │    ╱
  0 ┤╯───                │  ╱
   -6  6                 └─────
                         0

Problème : vanishing     Avantage : simple,
gradient                 pas de vanishing
```

### Fonctions de Perte

**Régression** : MSE
```
L = (1/2) Σ (y - ŷ)²
```

**Classification** : Cross-Entropy
```
L = -Σ log(P(classe correcte))
```

### Régularisation : Éviter Overfitting

#### Dropout
```
Entraînement :          Test :
[●]─[●]─[●]            [●]─[●]─[●]
 │   ✗   │              │   │   │
[●]─[●]─[●]            [●]─[●]─[●]

Désactive aléatoirement  Tous actifs
certains neurones
```

### Overfitting vs Underfitting

```
Underfitting           Bon fit            Overfitting
(trop simple)         (équilibré)        (trop complexe)
    
  ╱                    ╱⌒╲              ╱⎺╲╱╲⌒╲╱╲
 ╱  • •   •          ╱  •• •           ╱•──•──•──•
╱                   ╱                 ╱•────•────•
      
Erreur train : ⬆️      Erreur train : ⬇️    Erreur train : ⬇️⬇️
Erreur test : ⬆️       Erreur test : ⬇️     Erreur test : ⬆️⬆️
```

### Early Stopping
```
Loss │
     │ Train ─────╲___
     │              ╲
     │ Valid ────╲  ╲___
     │             ╲    
     │              ▲
     └──────────────┼──── Epochs
            STOP ICI !
```

---

## 9️⃣ Limitations du Deep Learning

### 1. Surapprentissage Possible
Les réseaux peuvent mémoriser même des données aléatoires

### 2. Biais Algorithmiques
```
Dataset biaisé → Modèle biaisé
                    ↓
        Discrimination dans prédictions
```

### 3. Impact Environnemental

**Quelques chiffres :**
- Entraînement GPT-3 : ~500 tonnes CO₂
- ChatGPT par jour : ~220 tonnes CO₂
- Digital global : 1.5-4% émissions mondiales

---

## 🎯 Points Clés pour l'Examen

### À Savoir Absolument

✅ **Perceptron** : apprentissage des poids, limitations  
✅ **MLP** : backpropagation (principe général)  
✅ **CNN** : pourquoi pour les images ? convolution, pooling  
✅ **Fonctions de perte** : MSE (régression) vs Cross-Entropy (classification)  
✅ **Overfitting** : reconnaître et solutions (dropout, early stopping)  

### Formules Importantes

```
1. Neurone : ŷ = φ(Σ wᵢxᵢ)

2. SGD : w ← w - η∇J(w)

3. MSE : J = (1/2n) Σ (y - ŷ)²

4. Taille CNN : W_out = ⌊(W_in + 2p - k) / s⌋ + 1
```

---

## 📝 Astuces de Révision

1. **Dessinez** les schémas vous-même
2. **Expliquez** à voix haute comme si vous enseigniez
3. **Faites des exemples** numériques simples
4. **Comprenez l'intuition** avant les maths
5. **Faites des liens** entre les concepts

**Bon courage pour l'examen ! 💪**
