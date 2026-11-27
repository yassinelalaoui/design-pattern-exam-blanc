package com.neuralnetwork.aspects;

import com.neuralnetwork.exceptions.UnauthorizedAccessException;
import com.neuralnetwork.security.RequireRole;
import com.neuralnetwork.security.Role;
import com.neuralnetwork.security.SecurityContext;
import org.aspectj.lang.JoinPoint;
import org.aspectj.lang.annotation.Aspect;
import org.aspectj.lang.annotation.Before;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;

import java.util.Arrays;

/**
 * Aspect responsable du contrôle d'accès aux opérations sensibles du réseau.
 * <p>
 * Vérifie que le rôle présent dans {@link SecurityContext} figure parmi les rôles
 * déclarés par {@link RequireRole}. Ce mécanisme constitue une couche d'autorisation
 * applicative (RBAC) et doit être complété par une authentification réelle en production.
 * </p>
 */
@Aspect
@Order(2)
@Component
public class SecurityAspect {

    @Before("@annotation(requireRole)")
    public void checkAccess(JoinPoint joinPoint, RequireRole requireRole) {
        Role currentRole = SecurityContext.getCurrentRole();
        String methodName = joinPoint.getSignature().getName();

        if (currentRole == null) {
            throw new UnauthorizedAccessException(
                    "Accès refusé à '" + methodName + "' : aucun rôle authentifié dans SecurityContext.");
        }

        boolean authorized = Arrays.asList(requireRole.value()).contains(currentRole);
        if (!authorized) {
            throw new UnauthorizedAccessException(
                    "Accès refusé à '" + methodName + "' pour le rôle " + currentRole
                            + ". Rôles requis : " + Arrays.toString(requireRole.value()));
        }
    }
}

