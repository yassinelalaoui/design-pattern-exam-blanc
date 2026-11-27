package com.neuralnetwork.observer;

/**
 * Interface Subject (Pattern Observer) permettant d'enregistrer, de retirer
 * et de notifier des observateurs.
 */
public interface NetworkSubject {

    void attach(NetworkObserver observer);

    void detach(NetworkObserver observer);

    void notifyObservers(String event);
}

