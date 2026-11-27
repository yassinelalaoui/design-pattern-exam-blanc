package com.neuralnetwork.aspects;

import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Aspect transversal de journalisation des opérations critiques du réseau de neurones
 * (construction, ajout de couches/neurones/connexions, transitions d'état, entraînement, prédiction).
 */
@Aspect
@Order(1)
@Component
public class LoggingAspect {

    private static final Logger LOGGER = LoggerFactory.getLogger(LoggingAspect.class);
    private static final DateTimeFormatter FORMATTER = DateTimeFormatter.ISO_LOCAL_DATE_TIME;

    private final List<String> recordedLogs = new CopyOnWriteArrayList<>();

    @Around("execution(* com.neuralnetwork.core.NeuralNetwork.*(..)) "
            + "|| execution(* com.neuralnetwork.layers.Layer.addNeuron(..)) "
            + "|| execution(* com.neuralnetwork.layers.Layer.connectTo(..)) "
            + "|| execution(* com.neuralnetwork.factory.NeuralComponentFactory.*(..)) "
            + "|| execution(* com.neuralnetwork.builder.NeuralNetworkBuilder.build(..))")
    public Object logOperation(ProceedingJoinPoint joinPoint) throws Throwable {
        String timestamp = LocalDateTime.now().format(FORMATTER);
        String className = joinPoint.getTarget() != null
                ? joinPoint.getTarget().getClass().getSimpleName()
                : joinPoint.getSignature().getDeclaringType().getSimpleName();
        String methodName = joinPoint.getSignature().getName();
        String operationType = resolveOperationType(methodName);

        try {
            Object result = joinPoint.proceed();
            String formattedResult = formatResult(result);
            String entry = String.format("[%s] [%s] %s.%s() -> SUCCÈS (%s)",
                    timestamp, operationType, className, methodName, formattedResult);
            recordedLogs.add(entry);
            LOGGER.info(entry);
            return result;
        } catch (Throwable ex) {
            String entry = String.format("[%s] [%s] %s.%s() -> EXCEPTION %s: %s",
                    timestamp, operationType, className, methodName,
                    ex.getClass().getSimpleName(), ex.getMessage());
            recordedLogs.add(entry);
            LOGGER.error(entry);
            throw ex;
        }
    }

    private String resolveOperationType(String methodName) {
        return switch (methodName) {
            case "build", "createInputLayer", "createHiddenLayer", "createOutputLayer",
                    "createNeuron", "createConnection" -> "CONSTRUCTION";
            case "addLayer", "performAddLayer" -> "AJOUT_COUCHE";
            case "addNeuron" -> "AJOUT_NEURONE";
            case "connectLayers", "performConnectLayers", "connectTo" -> "AJOUT_CONNEXION";
            case "setState" -> "CHANGEMENT_ETAT";
            case "fit", "train", "performTraining" -> "ENTRAINEMENT";
            case "predict", "propagateForward" -> "PREDICTION";
            default -> "OPERATION";
        };
    }

    private String formatResult(Object result) {
        if (result == null) {
            return "void";
        }
        if (result instanceof double[] arr) {
            return Arrays.toString(arr);
        }
        return result.getClass().getSimpleName();
    }

    public List<String> getRecordedLogs() {
        return Collections.unmodifiableList(recordedLogs);
    }

    public void clearLogs() {
        recordedLogs.clear();
    }
}

