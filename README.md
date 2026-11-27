# Réseau de Neurones Artificiels en Java (OOP, Design Patterns & Spring AOP)

Projet universitaire de conception et d'implémentation orientée objet d'un réseau de neurones artificiels (Artificial Neural Network) en **Java 21**, **Maven**, **Spring Boot / Spring AOP** et **JUnit 5**.

> **État du projet :** Étape 1/10 — Analyse et conception initiale terminée.

---

## 1. Contexte du projet

L'objectif est de modéliser et d'implémenter un réseau de neurones artificiels multicouches (Multi-Layer Perceptron) en appliquant rigoureusement les principes **SOLID**, les **Design Patterns GoF** et la programmation orientée aspect (**Spring AOP**).

Un réseau (`NeuralNetwork`) est structuré hiérarchiquement :
- Un ensemble ordonné de couches (`InputLayer`, `HiddenLayer`, `OutputLayer`).
- Chaque couche contient un ensemble de neurones (`Neuron`).
- Chaque neurone possède un identifiant, un biais $b$, une fonction d'activation (`ActivationFunction`) et des connexions (`Connection`) pondérées ($W \in [0, 1]$ initialement) vers d'autres neurones.

Le calcul de chaque neurone suit le modèle mathématique :
$$S = \sum_{i} (X_i \times W_i) + b, \quad Y = f(S)$$

Le réseau supporte également l'apprentissage par **rétropropagation du gradient** (Backpropagation) et **descente de gradient**, démontré notamment sur le problème classique **XOR** ainsi que sur une architecture de référence **3-5-2** (25 connexions).

---

## 2. Design Patterns utilisés

| Pattern | Rôle dans l'architecture | Composants principaux |
| :--- | :--- | :--- |
| **Strategy** | Encapsuler et rendre interchangeables les fonctions d'activation | `ActivationFunction`, `SigmoidActivation`, `IdentityActivation`, `ReLUActivation`, `SoftmaxActivation` |
| **Adapter** | Intégrer une ancienne fonction d'activation à interface incompatible | `LegacyActivation`, `LegacyActivationAdapter` |
| **State** | Gérer le cycle de vie (`Construction`, `Training`, `Trained`) et les opérations autorisées | `NetworkState`, `ConstructionState`, `TrainingState`, `TrainedState` |
| **Observer** | Notifier les composants dépendants lors des transitions d'état et métriques | `NetworkSubject`, `NetworkObserver`, `DashboardObserver` |
| **Decorator** | Ajouter dynamiquement des comportements aux couches (normalisation, dropout) | `LayerDecorator`, `NormalizationLayerDecorator`, `DropoutLayerDecorator` |
| **Factory Method** | Centraliser et découpler la création des couches, neurones et connexions | `NeuralComponentFactory`, `DefaultNeuralComponentFactory` |
| **Builder** | Construire de manière fluide des architectures de réseaux complexes | `NeuralNetworkBuilder` |
| **Composite** | Représenter la hiérarchie `NeuralNetwork` → `Layer` → `Neuron` | `NeuralNetwork`, `Layer`, `Neuron` |
| **AOP (Logging)** | Journaliser de manière transversale les opérations métier et exceptions | `LoggingAspect` |
| **AOP (Security)** | Contrôler l'accès par rôles (`ADMIN`, `TRAINER`, `USER`) aux opérations sensibles | `SecurityAspect`, `SecurityContext`, `Role`, `@RequireRole` |

---

## 3. Technologies

- **Langage :** Java 21 (LTS)
- **Build & Dépendances :** Apache Maven
- **Framework :** Spring Boot / Spring AOP (`spring-boot-starter-aop`, `spring-boot-starter-security` ou contexte de sécurité dédié)
- **Tests :** JUnit 5 (Jupiter), Mockito, JaCoCo (couverture de code)
- **Modélisation :** PlantUML

---

## 4. Structure des packages (cible)

```text
src/main/java/com/neuralnetwork/
├── core/           # NeuralNetwork, Neuron, Connection
├── layers/         # Layer, InputLayer, HiddenLayer, OutputLayer, decorators/
├── activation/     # ActivationFunction, implémentations, adapter/
├── state/          # NetworkState, ConstructionState, TrainingState, TrainedState
├── observer/       # NetworkSubject, NetworkObserver, DashboardObserver
├── factory/        # Fabriques de couches, neurones et connexions
├── builder/        # NeuralNetworkBuilder
├── training/       # Rétropropagation, descente de gradient, fonctions de perte
├── security/       # Role, SecurityContext, RequireRole
├── aspects/        # LoggingAspect, SecurityAspect
├── exceptions/     # Exceptions métier et de sécurité
└── config/         # Configuration Spring

docs/
├── architecture/   # Documentation d'architecture (architecture.md)
├── uml/            # Diagrammes PlantUML et exports SVG/PNG
└── report/         # Rapport académique et sources éditables
```

---

## 5. Prérequis, compilation et tests

*(Les commandes d'exécution complètes seront activées à partir de l'étape 2 lors de l'initialisation Maven.)*

- **JDK :** Java 21+
- **Maven :** 3.9+ (ou Maven Wrapper `./mvnw`)

```bash
# Compiler le projet
mvn clean compile

# Exécuter les tests unitaires
mvn clean test

# Exécuter les tests d'intégration et vérifications (JaCoCo)
mvn clean verify
```

---

## 6. Documentation

- [Architecture détaillée](docs/architecture/architecture.md)
- [Diagramme de classes UML (PlantUML)](docs/uml/class-diagram.puml)
- [Suivi de progression](PROGRESS.md)

