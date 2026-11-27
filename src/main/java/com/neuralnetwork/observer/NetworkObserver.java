package com.neuralnetwork.observer;

import com.neuralnetwork.core.NeuralNetwork;

/**
 * Interface Observer recevant les notifications de changement d'état et
 * d'avancement d'entraînement d'un {@link NeuralNetwork}.
 */
public interface NetworkObserver {

    /**
     * Méthode appelée par le sujet lors d'un événement significatif.
     *
     * @param network réseau observé
     * @param event   description de l'événement (ex. transition d'état, fin d'époque)
     */
    void update(NeuralNetwork network, String event);
}

