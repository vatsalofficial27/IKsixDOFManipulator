%% 6-DOF Serial Manipulator Numerical IK 

clc; clear; close all;

%% ================== Robot Parameters ==================
% Link lengths
a = [0.1 0.1 0.1 0.1 0.1 0.1]'; %m

% Twist angles
alpha = [ pi/2; -pi/2; pi/2; -pi/2; pi/2; 0];

% Offsets
d = zeros(6,1);

% Initial guess
theta = deg2rad([10; 25; -10; 10; 5; 0]);

q_min = deg2rad([-180 -180 -180 -180 -180 -180]');
q_max = deg2rad([ 180  180  180  180  180  180]');


%% ================= Desired End-Effector Pose ================
% Set desired target
p_des = [0.3858;-0.0308;0.3624];          % desired XYZ position (these values were computed by solving the forward Kinematics for the case theta = deg2rad([30; 45; -30; 20; -10; 0]))
R_des = [0.5379 -0.8423 0.0339; -0.3974 -0.2889 -0.8710; 0.7435 0.4550 -0.4901]; %desired orientation (found these values by solving the forward Kinematics as mentioned above)
T_des = [R_des p_des; 0 0 0 1];

max_iters = 1000;
tol = 1e-2;
lambda = 0.5;      % damping for LM


%% ======================= IK Loop =============================

for iter = 1:max_iters

    % Forward kinematics using DH method
    T_all = forwardKinematics(theta, a, alpha, d);
    T6 = T_all(:,:,7);     % end-effector
    p = T6(1:3,4);
    R = T6(1:3,1:3);

    % Position error
    e_p = p_des - p;

    % Orientation error (small-angle approx)
    R_err = R_des * R';
    e_o = 0.5 * [R_err(3,2)-R_err(2,3);
                 R_err(1,3)-R_err(3,1);
                 R_err(2,1)-R_err(1,2)];

    % Full 6x1 error
    e = [e_p; e_o];

    % Stop condition
    if norm(e_p) < tol && norm(e_o) < tol
        disp("IK converged.");
        break;
    end

    % Compute Jacobian
    J = computeJacobian(theta, a, alpha, d, T_all);
    
    % Damped least squares (Levenberg-Marquardt)
    dq = (J'*J + lambda^2 * eye(6)) \ (J' * e);

    % Update
    step_size = 0.5;   
    theta = theta + step_size * dq;

    theta = max(min(theta, q_max), q_min);
end


disp("Final joint angles (deg):");
disp(rad2deg(theta));

disp("Final end-effector pose:");
disp(T6);


%% ===================== FK FUNCTION ==========================
function T_all = forwardKinematics(theta, a, alpha, d)

    T_all = zeros(4,4,7);
    T = eye(4);
    T_all(:,:,1) = T; % base

    for i = 1:6
        A = computeTransformationMatrix(a(i), alpha(i), d(i), theta(i));
        T = T * A;
        T_all(:,:,i+1) = T;
    end
end


%% ===================== Jacobian FUNCTION ====================
function J = computeJacobian(theta, a, alpha, d, T_all)

    % Extract z and p vectors
    z = zeros(3,7);
    p = zeros(3,7);

    for i = 1:7
        T = T_all(:,:,i);
        z(:,i) = T(1:3,3);
        p(:,i) = T(1:3,4);
    end

    p_end = p(:,7);

    J = zeros(6,6);

    for i = 1:6
        J(1:3,i) = cross(z(:,i), p_end - p(:,i));
        J(4:6,i) = z(:,i);
    end
end


%% ============= DH Transform Function =======
function matOut = computeTransformationMatrix(a,alpha,d,theta)
    matOut = [cos(theta) -sin(theta)*cos(alpha)  sin(theta)*sin(alpha)  a*cos(theta);...
              sin(theta)  cos(theta)*cos(alpha) -cos(theta)*sin(alpha)  a*sin(theta);...
              0           sin(alpha)             cos(alpha)             d;...
              0           0                      0                      1];
end
