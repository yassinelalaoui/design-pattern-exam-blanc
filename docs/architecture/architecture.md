# Architecture Logicielle — Réseau de Neurones Artificiels

## 1. Analyse du cahier des charges

Le système à concevoir est un framework orienté objet en Java 21 permettant de construire, configurer, entraîner et interroger des réseaux de neurones artificiels multicouches.

### 1.1. Entités métier fondamentales
- **`NeuralNetwork`** : Point d'entrée principal. Contient une liste ordonnée de couches (`InputLayer`, zéro ou plusieurs `HiddenLayer`, `OutputLayer`), gère son état courant (`NetworkState`), notifie ses observateurs (`NetworkObserver`) et expose les opérations `fit(...)`, `train(...)` et `predict(double[])`.
- **`Layer`** : Abstraction d'une couche de neurones. Gère la liste de ses neurones, la propagation avant (*forward pass*) et les connexions vers la couche suivante.
  - `InputLayer` : Reçoit les entrées brutes du vecteur d'entrée.
  - `HiddenLayer` : Effectue les calculs intermédiaires avec fonctions d'activation non linéaires.
  - `OutputLayer` : Produit le vecteur de sortie final (incluant le support vectoriel pour Softmax).
- **`Neuron`** : Unité de calcul élémentaire identifiée par un `id`, possédant un biais `b`, une stratégie d'activation `ActivationFunction`, une liste de connexions entrantes/sortantes et sa dernière valeur activée.
- **`Connection`** : Lien dirigé entre un neurone source (`source`) et un neurone destination (`target`), pondéré par un poids `weight` initialisé dans $[0, 1]$.

### 1.2. Fonctionnement mathématique
Pour chaque neurone non-entrée :
$$S = \sum_{i=1}^{n} (X_i \cdot W_i) + b$$
$$Y = f(S)$$
Pour la couche de sortie utilisant **Softmax**, la normalisation porte sur l'ensemble du vecteur des sommes pondérées $\mathbf{S} = (S_1, \dots, S_k)$ :
$$\text{Softmax}(S_j) = \frac{e^{S_j - \max(\mathbf{S})}}{\sum_{m=1}^{k} e^{S_m - \max(\mathbf{S})}}$$

---

## 2. Justification des Design Patterns

### 2.1. Strategy (`activation`)
- **Problème** : Chaque neurone doit pouvoir changer dynamiquement de fonction d'activation sans modifier la classe `Neuron`, et de nouvelles fonctions doivent pouvoir être ajoutées sans modifier le code existant (principe Ouvert/Fermé).
- **Solution** : Interface `ActivationFunction` définissant `activate(double x)` et `derivative(double x)`. Pour les fonctions vectorielles comme `SoftmaxActivation`, une méthode dédiée `activateLayer(double[] inputs)` (ou interface étendue `LayerActivationFunction`) permet à la couche d'appliquer une normalisation globale cohérente plutôt qu'un calcul neurone par neurone.

### 2.2. Adapter (`activation.adapter`)
- **Problème** : Intégrer une fonction d'activation historique (`LegacyActivation`) dont la signature diffère (`computeActivation(double value, double[] parameters)`).
- **Solution** : `LegacyActivationAdapter` implémente `ActivationFunction` et délègue les appels vers l'instance de `LegacyActivation` en adaptant les paramètres et la dérivée numérique si nécessaire.

### 2.3. State (`state`)
- **Problème** : Le réseau suit un cycle de vie strict (`Construction` → `Training` → `Trained`) où certaines méthodes sont interdites selon l'état (ex. `predict()` interdit avant `Trained`, modifications structurelles interdites pendant `Training` ou `Trained`).
- **Solution** : Interface `NetworkState` implémentée par `ConstructionState`, `TrainingState` et `TrainedState`. Chaque état encapsule les règles d'autorisation et lève une `InvalidNetworkStateException` en cas d'opération illégale.
- **Résolution de l'ambiguïté `fit()` vs `train()`** : Le cahier des charges mentionne `fit()` depuis l'état `Construction` ainsi que `train()`. Conformément aux exigences, nous conservons strictement les **3 états** (`Construction`, `Training`, `Trained`). `fit(double[][] inputs, double[][] targets, int epochs, double learningRate)` configure le jeu de données d'entraînement et les hyperparamètres en état `Construction`, puis délègue l'exécution à `train()`, qui effectue la transition `Construction` → `Training` → `Trained`.

### 2.4. Observer (`observer`)
- **Problème** : Un tableau de bord (`DashboardObserver`) et d'autres composants tiers doivent être informés en temps réel des changements d'état et des métriques du réseau sans couplage fort avec `NeuralNetwork`.
- **Solution** : `NetworkSubject` maintient une liste de `NetworkObserver`. `NeuralNetwork` notifie les observateurs lors des transitions d'état et des mises à jour d'entraînement (époque, perte, nombre de couches, neurones, connexions).

### 2.5. Decorator (`layers.decorators`)
- **Problème** : Enrichir dynamiquement le comportement d'une couche (normalisation des activations, dropout) sans multiplier les sous-classes statiques.
- **Solution** : `LayerDecorator` étend/implémente le contrat de `Layer` en encapsulant une couche déléguée.
  - `NormalizationLayerDecorator` : Normalise les sorties de la couche (centrage-réduction ou mise à l'échelle Min-Max / Z-score avec gestion de la variance nulle).
  - `DropoutLayerDecorator` : Désactive aléatoirement des neurones avec probabilité $p$ uniquement en mode entraînement (`isTraining == true`), et applique la mise à l'échelle appropriée (ou propagation intacte en *inverted dropout*) lors de la prédiction.

### 2.6. Factory Method (`factory`) & Builder (`builder`)
- **Factory Method** : `NeuralComponentFactory` et `DefaultNeuralComponentFactory` encapsulent la création des couches (`InputLayer`, `HiddenLayer`, `OutputLayer`), des neurones et des connexions.
- **Builder** : `NeuralNetworkBuilder` offre une API fluide (`addInputLayer`, `addHiddenLayer`, `addOutputLayer`, `build`) garantissant la cohérence topologique (ex. réseau 3-5-2 à 25 connexions) dès la construction.

### 2.7. Composite (`core` & `layers`)
- La hiérarchie `NeuralNetwork` → `Layer` → `Neuron` modélise naturellement un arbre de composition où le réseau délègue le calcul et l'agrégation aux couches, qui elles-mêmes délèguent aux neurones.

### 2.8. AOP — Logging & Security (`aspects`, `security`)
- **LoggingAspect** : Intercepte les opérations critiques (construction, ajout de couches/neurones/connexions, transitions d'état, `train()`, `predict()`) pour produire des journaux horodatés sans polluer le code métier.
- **SecurityAspect** : Vérifie le rôle courant via `SecurityContext` (`ADMIN`, `TRAINER`, `USER`) et l'annotation `@RequireRole`.
  - `ADMIN` : modifications structurelles, entraînement, prédiction.
  - `TRAINER` : entraînement (`fit`, `train`), prédiction (`predict`).
  - `USER` : prédiction (`predict`) uniquement.
  - *Note architecturale* : Cet aspect assure un contrôle d'accès applicatif (RBAC) au niveau des appels de méthodes Spring, mais ne remplace pas à lui seul une infrastructure de sécurité complète (authentification TLS, gestion de sessions/JWT, durcissement réseau).

---

## 3. Structure des packages

```text
com.neuralnetwork
├── core          (NeuralNetwork, Neuron, Connection)
├── layers        (Layer, InputLayer, HiddenLayer, OutputLayer, decorators/)
├── activation    (ActivationFunction, Sigmoid, Identity, ReLU, Softmax, adapter/)
├── state         (NetworkState, ConstructionState, TrainingState, TrainedState)
├── observer      (NetworkSubject, NetworkObserver, DashboardObserver)
├── factory       (NeuralComponentFactory, DefaultNeuralComponentFactory)
├── builder       (NeuralNetworkBuilder)
├── training      (Trainer, BackpropagationTrainer, LossFunction, CrossEntropyLoss, MseLoss)
├── security      (Role, SecurityContext, RequireRole)
├── aspects       (LoggingAspect, SecurityAspect)
├── exceptions    (InvalidNetworkStateException, UnauthorizedAccessException, InvalidArchitectureException)
└── config        (NeuralNetworkConfig)
```

