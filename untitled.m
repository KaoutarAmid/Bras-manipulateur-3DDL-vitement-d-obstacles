% ==================================================
% Projet : Évitement d'obstacles d'un bras manipulateur 3DDL
% Utilisation de la modélisation géométrique inverse et des réseaux de neurones
% ==================================================

%% 1. Définir les paramètres du bras robotique
L1 = 1;  % Longueur du premier segment
L2 = 1;  % Longueur du deuxième segment
L3 = 1;  % Longueur du troisième segment

% Position de l'obstacle (plus loin du bras)
obstacle_position = [1.8, 1.8, 1.8];  % Coordonnées (x, y, z)
obstacle_radius = 0.2;  % Rayon de l'obstacle
safety_margin = 0.5;  % Marge de sécurité pour éviter les collisions

%% 2. Générer des données d'entraînement avec évitement d'obstacles
num_samples = 30000;  % Nombre d'échantillons
[inputs, outputs] = generate_training_data_with_avoidance(num_samples, L1, L2, L3, obstacle_position, obstacle_radius, safety_margin);

%% 3. Créer et entraîner le réseau de neurones
hiddenLayerSize = [30, 20];  % Deux couches cachées avec 30 et 20 neurones
net = create_and_train_neural_network(inputs, outputs, hiddenLayerSize);

%% 4. Utiliser le réseau pour de nouvelles prédictions
new_inputs = [0.6, 0.7, 0.8, 1.8, 1.8, 1.8;  % Nouvelles coordonnées du point d'arrivée et de l'obstacle
              0.4, 0.3, 0.2, 1.8, 1.8, 1.8]; % Autre exemple
new_outputs = predict_with_neural_network(net, new_inputs);

%% 5. Animation 3D du Bras Robotique avec évitement d'obstacle
animate_robot_arm_with_avoidance(new_outputs, L1, L2, L3, obstacle_position, obstacle_radius, safety_margin);
%% 8. Exporter le réseau de neurones vers Simulink
gensim(net);

%% Fonctions auxiliaires

function [inputs, outputs] = generate_training_data_with_avoidance(num_samples, L1, L2, L3, obstacle_position, obstacle_radius, safety_margin)
    % Générer des points d'arrivée aléatoires dans l'espace de travail
    random_arrival_points = rand(num_samples, 3) .* [2, 2, 2];  % [x, y, z] dans une plage de 0 à 2
    
    % Générer des positions d'obstacles aléatoires
    random_obstacle_positions = rand(num_samples, 3) .* [2, 2, 2];  % [x, y, z] dans une plage de 0 à 2
    
    % Combiner les points d'arrivée et les positions d'obstacles
    inputs = [random_arrival_points, random_obstacle_positions];
    
    % Calculer les angles d'articulation pour chaque échantillon avec évitement d'obstacle
    outputs = zeros(num_samples, 3);  % [theta1, theta2, theta3]
    valid_samples = 0;  % Compteur pour les échantillons valides
    
    for i = 1:num_samples
        x = inputs(i, 1);  % Coordonnée x du point d'arrivée
        y = inputs(i, 2);  % Coordonnée y du point d'arrivée
        z = inputs(i, 3);  % Coordonnée z du point d'arrivée
        
        % Vérifier si la position est atteignable
        D = (x^2 + y^2 + z^2 - L1^2 - L2^2 - L3^2) / (2 * L2 * L3);
        
        if abs(D) <= 1  % La position est atteignable
            valid_samples = valid_samples + 1;
            
            % Cinématique inverse
            [theta1, theta2, theta3] = inverse_kinematics(x, y, z, L1, L2, L3);
            
            % Vérifier si le bras entre en collision avec l'obstacle
            P1 = [L1 * cos(theta1), L1 * sin(theta1), 0];
            P2 = [P1(1) + L2 * cos(theta1 + theta2), P1(2) + L2 * sin(theta1 + theta2), 0];
            P3 = [P2(1) + L3 * cos(theta1 + theta2 + theta3), P2(2) + L3 * sin(theta1 + theta2 + theta3), 0];
            
            distances = [norm(P1 - obstacle_position), norm(P2 - obstacle_position), norm(P3 - obstacle_position)];
            if any(distances < obstacle_radius + safety_margin)
                % Ajuster les angles pour éviter l'obstacle
                [theta1, theta2, theta3] = avoid_obstacle(theta1, theta2, theta3, obstacle_position, L1, L2, L3, safety_margin);
            end
            
            outputs(valid_samples, :) = [theta1, theta2, theta3];
        else
            % Ignorer les positions non atteignables
            disp(['Position non atteignable : (', num2str(x), ', ', num2str(y), ', ', num2str(z), ')']);
        end
    end
    
    % Supprimer les lignes vides dans les sorties
    outputs = outputs(1:valid_samples, :);
    
    % Transposer les données pour le réseau de neurones
    inputs = inputs(1:valid_samples, :)';  % Données d'entrée
    outputs = outputs'; % Données de sortie
end

function net = create_and_train_neural_network(inputs, outputs, hiddenLayerSize)
    net = fitnet(hiddenLayerSize, 'trainlm');  % Réseau de neurones avec plusieurs couches
    
    % Diviser les données en ensembles d'entraînement, validation et test
    net.divideParam.trainRatio = 70/100;
    net.divideParam.valRatio = 15/100;
    net.divideParam.testRatio = 15/100;
    
    % Entraîner le réseau
    [net, ~] = train(net, inputs, outputs);
end

function new_outputs = predict_with_neural_network(net, new_inputs)
    new_x = new_inputs';
    new_outputs = net(new_x);
    
    % Afficher les sorties prédites
    disp('Sorties prédites pour les nouvelles entrées :');
    disp(new_outputs');
end

function animate_robot_arm_with_avoidance(new_outputs, L1, L2, L3, obstacle_position, obstacle_radius, safety_margin)
    figure;
    hold on;
    grid on;
    axis equal;
    xlabel('X');
    ylabel('Y');
    zlabel('Z');
    title('Animation 3D du Bras Robotique avec Obstacle');
    
    % Tracer l'obstacle
    [X_obstacle, Y_obstacle, Z_obstacle] = sphere;
    surf(X_obstacle * obstacle_radius + obstacle_position(1), ...
         Y_obstacle * obstacle_radius + obstacle_position(2), ...
         Z_obstacle * obstacle_radius + obstacle_position(3), ...
         'FaceColor', 'red', 'EdgeColor', 'none', 'FaceAlpha', 0.5);
    
    % Boucle d'animation
    for t = 0:0.1:10  % Simuler pendant 10 secondes avec un pas de 0.1 seconde
        try
            % Calculer les angles d'articulation (exemple)
            theta1 = new_outputs(1, 1) + 0.1 * sin(t);  % Angle de la première articulation
            theta2 = new_outputs(2, 1) + 0.1 * cos(t);  % Angle de la deuxième articulation
            theta3 = new_outputs(3, 1) + 0.1 * sin(t + pi/4);  % Angle de la troisième articulation
            
            % Calculer les positions des articulations
            P0 = [0, 0, 0];  % Base
            P1 = [L1 * cos(theta1), L1 * sin(theta1), 0];  % Articulation 1
            P2 = [P1(1) + L2 * cos(theta1 + theta2), P1(2) + L2 * sin(theta1 + theta2), 0];  % Articulation 2
            P3 = [P2(1) + L3 * cos(theta1 + theta2 + theta3), P2(2) + L3 * sin(theta1 + theta2 + theta3), 0];  % Effecteur
            
            % Effacer le bras précédent
            if exist('h1', 'var')
                delete(h1);
                delete(h2);
                delete(h3);
            end
            
            % Tracer le bras robotique
            h1 = plot3([P0(1), P1(1)], [P0(2), P1(2)], [P0(3), P1(3)], 'b-o', 'LineWidth', 2);
            h2 = plot3([P1(1), P2(1)], [P1(2), P2(2)], [P1(3), P2(3)], 'r-o', 'LineWidth', 2);
            h3 = plot3([P2(1), P3(1)], [P2(2), P3(2)], [P2(3), P3(3)], 'g-o', 'LineWidth', 2);
            
            % Vérifier la distance à l'obstacle avec une marge de sécurité
            distances = [norm(P1 - obstacle_position), norm(P2 - obstacle_position), norm(P3 - obstacle_position)];
            disp(['Distances : ', num2str(distances)]);
            
            if any(distances < obstacle_radius + safety_margin)
                disp('Attention : Collision détectée !');
                % Ajuster les angles pour éviter l'obstacle
                [theta1, theta2, theta3] = avoid_obstacle(theta1, theta2, theta3, obstacle_position, L1, L2, L3, safety_margin);
            else
                disp('Aucune collision détectée.');
            end
            
            % Pause pour contrôler la vitesse de l'animation
            pause(0.1);
        catch ME
            disp('Une erreur s''est produite :');  % Correction ici
            disp(ME.message);
            break;
        end
    end
    
    hold off;
end

function [theta1, theta2, theta3] = avoid_obstacle(theta1, theta2, theta3, obstacle_position, L1, L2, L3, safety_margin)
    % Logique d'évitement d'obstacle
    % Ajuster les angles pour éloigner le bras de l'obstacle
    theta1 = theta1 + 0.5;  % Ajustement plus important pour éviter la collision
    theta2 = theta2 - 0.5;
    theta3 = theta3 + 0.5;
    
    % Recalculer les positions des articulations après ajustement
    P1 = [L1 * cos(theta1), L1 * sin(theta1), 0];
    P2 = [P1(1) + L2 * cos(theta1 + theta2), P1(2) + L2 * sin(theta1 + theta2), 0];
    P3 = [P2(1) + L3 * cos(theta1 + theta2 + theta3), P2(2) + L3 * sin(theta1 + theta2 + theta3), 0];
    
    % Vérifier à nouveau les distances après ajustement
    distances = [norm(P1 - obstacle_position), norm(P2 - obstacle_position), norm(P3 - obstacle_position)];
    if any(distances < obstacle_radius + safety_margin)
        % Si la collision persiste, ajuster davantage
        theta1 = theta1 + 0.5;
        theta2 = theta2 - 0.5;
        theta3 = theta3 + 0.5;
    end
end

function [theta1, theta2, theta3] = inverse_kinematics(x, y, z, L1, L2, L3)
    % Calculer theta1 (rotation autour de l'axe Z)
    theta1 = atan2(y, x);
    
    % Calculer theta2 et theta3 (rotations autour des axes X/Y)
    D = (x^2 + y^2 + z^2 - L1^2 - L2^2 - L3^2) / (2 * L2 * L3);
    if abs(D) > 1
        error('Position non atteignable : D = %f', D);
    end
    theta3 = atan2(sqrt(1 - D^2), D);
    theta2 = atan2(z, sqrt(x^2 + y^2)) - atan2(L3 * sin(theta3), L2 + L3 * cos(theta3));
end