package com.neuralnetwork.observer;

import com.neuralnetwork.core.NeuralNetwork;

/**
 * Observateur concret représentant un tableau de bord de suivi du réseau.
 * <p>
 * Affiche et conserve l'état courant, le nombre de couches, de neurones,
 * de connexions et les métriques d'entraînement.
 * </p>
 */
public class DashboardObserver implements NetworkObserver {

    private String currentState = "Unknown";
    private int layerCount;
    private int neuronCount;
    private int connectionCount;
    private int epochsCompleted;
    private double lastLoss;
    private String lastEvent = "";
    private int notificationCount = 0;

    @Override
    public void update(NeuralNetwork network, String event) {
        this.currentState = network.getStateName();
        this.layerCount = network.getLayers().size();
        this.neuronCount = network.getTotalNeurons();
        this.connectionCount = network.getTotalConnections();
        this.epochsCompleted = network.getEpochsCompleted();
        this.lastLoss = network.getLastLoss();
        this.lastEvent = event;
        this.notificationCount++;
    }

    /**
     * Retourne une représentation formatée du tableau de bord.
     */
    public String formatDashboard() {
        return String.format(
                "[Dashboard] État=%s | Couches=%d | Neurones=%d | Connexions=%d | Époques=%d | Perte=%.6f | Événement=%s",
                currentState, layerCount, neuronCount, connectionCount, epochsCompleted, lastLoss, lastEvent);
    }

    public void displayDashboard() {
        System.out.println(formatDashboard());
    }

    public String getCurrentState() {
        return currentState;
    }

    public int getLayerCount() {
        return layerCount;
    }

    public int getNeuronCount() {
        return neuronCount;
    }

    public int getConnectionCount() {
        return connectionCount;
    }

    public int getEpochsCompleted() {
        return epochsCompleted;
    }

    public double getLastLoss() {
        return lastLoss;
    }

    public String getLastEvent() {
        return lastEvent;
    }

    public int getNotificationCount() {
        return notificationCount;
    }
}

