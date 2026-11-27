package com.neuralnetwork.core;

import com.neuralnetwork.exceptions.InvalidArchitectureException;
import com.neuralnetwork.layers.HiddenLayer;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.Layer;
import com.neuralnetwork.layers.OutputLayer;
import com.neuralnetwork.layers.decorators.LayerDecorator;
import com.neuralnetwork.observer.NetworkObserver;
import com.neuralnetwork.observer.NetworkSubject;
import com.neuralnetwork.security.RequireRole;
import com.neuralnetwork.security.Role;
import com.neuralnetwork.state.ConstructionState;
import com.neuralnetwork.state.NetworkState;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.UUID;
import java.util.function.DoubleSupplier;

/**
 * Représente un réseau de neurones artificiels multicouches.
 * <p>
 * Gère la composition des couches ({@link InputLayer}, {@link HiddenLayer}, {@link OutputLayer}),
 * le cycle de vie via le pattern State ({@link NetworkState}) et la notification
 * des observateurs ({@link NetworkObserver}).
 * </p>
 */
public class NeuralNetwork implements NetworkSubject {

    private final String id;
    private final List<Layer> layers = new ArrayList<>();
    private final List<NetworkObserver> observers = new ArrayList<>();
    private NetworkState currentState = new ConstructionState();
    private boolean connected = false;
    private double[][] configuredInputs;
    private double[][] configuredTargets;
    private int epochsCompleted = 0;
    private double lastLoss = 0.0;

    public NeuralNetwork() {
        this(UUID.randomUUID().toString());
    }

    public NeuralNetwork(String id) {
        if (id == null || id.isBlank()) {
            throw new InvalidArchitectureException("L'identifiant du réseau ne peut pas être vide.");
        }
        this.id = id;
    }

    /**
     * Ajoute une couche au réseau selon l'état courant.
     */
    @RequireRole({Role.ADMIN})
    public void addLayer(Layer layer) {
        currentState.addLayer(this, layer);
    }

    /**
     * Exécute l'ajout effectif d'une couche (délégué par {@link ConstructionState}).
     */
    public void performAddLayer(Layer layer) {
        Objects.requireNonNull(layer, "La couche à ajouter ne peut pas être null.");
        if (layer.getSize() == 0) {
            throw new InvalidArchitectureException("La couche '" + layer.getId() + "' doit contenir au moins un neurone.");
        }

        Layer baseLayer = LayerDecorator.unwrap(layer);
        if (layers.isEmpty()) {
            if (!(baseLayer instanceof InputLayer)) {
                throw new InvalidArchitectureException("La première couche du réseau doit être une InputLayer.");
            }
        } else {
            Layer lastBaseLayer = LayerDecorator.unwrap(layers.get(layers.size() - 1));
            if (lastBaseLayer instanceof OutputLayer) {
                throw new InvalidArchitectureException("Aucune couche ne peut être ajoutée après la OutputLayer.");
            }
            if (baseLayer instanceof InputLayer) {
                throw new InvalidArchitectureException("Le réseau ne peut contenir qu'une seule InputLayer en première position.");
            }
            if (!(baseLayer instanceof HiddenLayer) && !(baseLayer instanceof OutputLayer)) {
                throw new InvalidArchitectureException("Type de couche non supporté : " + baseLayer.getClass().getSimpleName());
            }
        }

        layers.add(layer);
        connected = false;
        notifyObservers("LAYER_ADDED:" + layer.getId());
    }

    /**
     * Établit les connexions complètes entre couches consécutives avec un poids par défaut de 0.5.
     */
    @RequireRole({Role.ADMIN})
    public void connectLayers() {
        connectLayers(() -> 0.5);
    }

    /**
     * Établit les connexions complètes entre couches consécutives selon l'état courant.
     */
    @RequireRole({Role.ADMIN})
    public void connectLayers(DoubleSupplier weightSupplier) {
        currentState.connectLayers(this, weightSupplier);
    }

    /**
     * Exécute le câblage effectif des couches (délégué par {@link ConstructionState}).
     */
    public void performConnectLayers(DoubleSupplier weightSupplier) {
        Objects.requireNonNull(weightSupplier, "Le fournisseur de poids ne peut pas être null.");
        validateStructure();
        if (connected) {
            throw new InvalidArchitectureException("Les couches du réseau sont déjà connectées.");
        }

        for (int i = 0; i < layers.size() - 1; i++) {
            layers.get(i).connectTo(layers.get(i + 1), weightSupplier);
        }
        connected = true;
        notifyObservers("LAYERS_CONNECTED");
    }

    /**
     * Configure les données d'entraînement et lance l'apprentissage en déléguant à {@code train()}.
     */
    @RequireRole({Role.ADMIN, Role.TRAINER})
    public void fit(double[][] inputs, double[][] targets, int epochs, double learningRate) {
        currentState.fit(this, inputs, targets, epochs, learningRate);
    }

    /**
     * Entraîne le réseau de neurones sur les données fournies.
     */
    @RequireRole({Role.ADMIN, Role.TRAINER})
    public void train(double[][] inputs, double[][] targets, int epochs, double learningRate) {
        currentState.train(this, inputs, targets, epochs, learningRate);
    }

    /**
     * Prédit le vecteur de sortie pour un vecteur d'entrée donné.
     * Uniquement autorisé lorsque le réseau est dans l'état {@code Trained}.
     */
    @RequireRole({Role.ADMIN, Role.TRAINER, Role.USER})
    public double[] predict(double[] input) {
        return currentState.predict(this, input);
    }

    /**
     * Enregistre les données d'entraînement configurées par {@code fit()}.
     */
    public void configureTrainingData(double[][] inputs, double[][] targets) {
        validateTrainingInputs(inputs, targets);
        this.configuredInputs = inputs;
        this.configuredTargets = targets;
        notifyObservers("TRAINING_DATA_CONFIGURED");
    }

    /**
     * Vérifie que le réseau est structurellement prêt pour l'entraînement.
     */
    public void validateReadyForTraining() {
        validateStructure();
        if (!connected) {
            throw new InvalidArchitectureException("Les couches doivent être connectées avant l'entraînement.");
        }
    }

    /**
     * Exécute la boucle d'entraînement et met à jour les métriques.
     */
    public void performTraining(double[][] inputs, double[][] targets, int epochs, double learningRate) {
        validateTrainingInputs(inputs, targets);
        if (epochs <= 0) {
            throw new InvalidArchitectureException("Le nombre d'époques doit être strictement positif.");
        }
        if (learningRate <= 0.0 || Double.isNaN(learningRate)) {
            throw new InvalidArchitectureException("Le taux d'apprentissage doit être strictement positif.");
        }

        setLayersTrainingMode(true);
        double mse = 0.0;
        try {
            for (int epoch = 1; epoch <= epochs; epoch++) {
                double totalSquaredError = 0.0;
                for (int sample = 0; sample < inputs.length; sample++) {
                    double[] predicted = propagateForward(inputs[sample]);
                    double[] target = targets[sample];
                    if (predicted.length != target.length) {
                        throw new InvalidArchitectureException(
                                "Dimension cible invalide : attendu " + predicted.length + ", reçu " + target.length);
                    }
                    for (int j = 0; j < predicted.length; j++) {
                        double diff = predicted[j] - target[j];
                        totalSquaredError += diff * diff;
                    }
                }
                mse = totalSquaredError / inputs.length;
                this.epochsCompleted = epoch;
                this.lastLoss = mse;
            }
        } finally {
            setLayersTrainingMode(false);
        }
        notifyObservers("TRAINING_COMPLETED");
    }

    private void setLayersTrainingMode(boolean trainingMode) {
        for (Layer layer : layers) {
            layer.setTrainingMode(trainingMode);
        }
    }

    /**
     * Effectue une propagation avant (forward pass) à travers toutes les couches du réseau.
     */
    public double[] propagateForward(double[] input) {
        validateStructure();
        if (!connected) {
            throw new InvalidArchitectureException("Les couches doivent être connectées avant la propagation.");
        }
        double[] currentSignal = input;
        for (Layer layer : layers) {
            currentSignal = layer.forward(currentSignal);
        }
        return currentSignal;
    }

    /**
     * Vérifie que le réseau possède une structure valide (au moins une InputLayer et une OutputLayer).
     */
    public void validateStructure() {
        if (layers.size() < 2) {
            throw new InvalidArchitectureException("Le réseau doit contenir au moins une InputLayer et une OutputLayer.");
        }
        if (!(LayerDecorator.unwrap(layers.get(0)) instanceof InputLayer)) {
            throw new InvalidArchitectureException("La première couche doit être une InputLayer.");
        }
        if (!(LayerDecorator.unwrap(layers.get(layers.size() - 1)) instanceof OutputLayer)) {
            throw new InvalidArchitectureException("La dernière couche doit être une OutputLayer.");
        }
    }

    private void validateTrainingInputs(double[][] inputs, double[][] targets) {
        if (inputs == null || targets == null || inputs.length == 0 || inputs.length != targets.length) {
            throw new InvalidArchitectureException(
                    "Les jeux de données d'entrée et de sortie doivent être non vides et de même taille.");
        }
    }

    public void setState(NetworkState newState) {
        this.currentState = Objects.requireNonNull(newState, "L'état ne peut pas être null.");
        notifyObservers("STATE_CHANGED:" + newState.getStateName());
    }

    public NetworkState getState() {
        return currentState;
    }

    public String getStateName() {
        return currentState.getStateName();
    }

    @Override
    public void attach(NetworkObserver observer) {
        Objects.requireNonNull(observer, "L'observateur ne peut pas être null.");
        if (!observers.contains(observer)) {
            observers.add(observer);
        }
    }

    @Override
    public void detach(NetworkObserver observer) {
        observers.remove(observer);
    }

    @Override
    public void notifyObservers(String event) {
        for (NetworkObserver observer : List.copyOf(observers)) {
            observer.update(this, event);
        }
    }

    public String getId() {
        return id;
    }

    public List<Layer> getLayers() {
        return Collections.unmodifiableList(layers);
    }

    public boolean isConnected() {
        return connected;
    }

    public int getTotalNeurons() {
        return layers.stream().mapToInt(Layer::getSize).sum();
    }

    public int getTotalConnections() {
        return layers.stream()
                .flatMap(layer -> layer.getNeurons().stream())
                .mapToInt(neuron -> neuron.getOutgoingConnections().size())
                .sum();
    }

    public int getEpochsCompleted() {
        return epochsCompleted;
    }

    public double getLastLoss() {
        return lastLoss;
    }

    public double[][] getConfiguredInputs() {
        return configuredInputs;
    }

    public double[][] getConfiguredTargets() {
        return configuredTargets;
    }
}
