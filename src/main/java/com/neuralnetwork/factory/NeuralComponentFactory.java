package com.neuralnetwork.factory;

import com.neuralnetwork.activation.ActivationFunction;
import com.neuralnetwork.core.Connection;
import com.neuralnetwork.core.Neuron;
import com.neuralnetwork.layers.HiddenLayer;
import com.neuralnetwork.layers.InputLayer;
import com.neuralnetwork.layers.OutputLayer;

/**
 * Fabrique abstraite (Pattern Factory Method) responsable de la création cohérente
 * des couches, neurones et connexions d'un réseau de neurones.
 */
public interface NeuralComponentFactory {

    /**
     * Crée une couche d'entrée contenant {@code size} neurones.
     *
     * @param size nombre de neurones d'entrée (strictement positif)
     * @return la couche d'entrée initialisée
     */
    InputLayer createInputLayer(int size);

    /**
     * Crée une couche cachée contenant {@code size} neurones dotés de la fonction d'activation donnée.
     *
     * @param id         identifiant de la couche
     * @param size       nombre de neurones (strictement positif)
     * @param activation stratégie d'activation des neurones
     * @return la couche cachée initialisée
     */
    HiddenLayer createHiddenLayer(String id, int size, ActivationFunction activation);

    /**
     * Crée une couche de sortie contenant {@code size} neurones.
     * Si {@code activation.isVectorFunction()} est vrai (ex. Softmax), l'activation est
     * configurée au niveau vectoriel de la couche.
     *
     * @param id         identifiant de la couche
     * @param size       nombre de neurones (strictement positif)
     * @param activation stratégie d'activation
     * @return la couche de sortie initialisée
     */
    OutputLayer createOutputLayer(String id, int size, ActivationFunction activation);

    /**
     * Crée un neurone unitaire.
     *
     * @param id         identifiant du neurone
     * @param bias       biais initial
     * @param activation fonction d'activation
     * @return le neurone créé
     */
    Neuron createNeuron(String id, double bias, ActivationFunction activation);

    /**
     * Crée une connexion pondérée entre deux neurones.
     *
     * @param source neurone source
     * @param target neurone cible
     * @param weight poids initial dans [0, 1]
     * @return la connexion créée
     */
    Connection createConnection(Neuron source, Neuron target, double weight);
}

