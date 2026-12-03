import numpy as np
from quaternion import q_from_axis_angle, q_conjugate, q_normalize, q_rotate_vector, qmul, q_to_dcm, skew, q_dot, rk4_step, dcm_to_q
from simulate import omega_true, simulate_truth, simulate_sensors, magnetic_field_world, simulate_magnetometer
from ekf import predict, propagate_P, update, q_angle_deg, run_filter, attitude_errors
from triad import triad_frame, triad

result = q_from_axis_angle([0, 0, 1], 90)
expected = np.array([0.7071, 0, 0, 0.7071])
print("Test 1:", result, np.allclose(result, expected, atol= 1e-4))


result = q_from_axis_angle([0, 0, 1], 0)
expected = np.array([1, 0, 0, 0])
print("Test 2:", result, np.allclose(result, expected, atol=1e-4))

result = q_from_axis_angle([0, 0, 5], 90)
expected = np.array([0.7071, 0, 0, 0.7071])
print("Test 3:", result, np.allclose(result, expected, atol=1e-4))

result = q_from_axis_angle([1, 0, 0], 180)
expected = np.array([0, 1, 0, 0])
print("Test 4:", result, np.allclose(result, expected, atol=1e-4))

result = q_conjugate(q_from_axis_angle([0, 0, 1], 90))
expected = np.array([0.7071, 0, 0, -0.7071])
print("Test 5:", result, np.allclose(result, expected, atol=1e-4))

result = q_normalize([2, 0, 0, 0])
expected = np.array([1, 0, 0, 0])
print("Test 6:", result, np.allclose(result, expected, atol=1e-4))

result = qmul(q_from_axis_angle([0,0,1], 90), q_from_axis_angle([1,0,0], 90))
expected = np.array([0.5, 0.5, 0.5, 0.5])
print("Test 7:", result, np.allclose(result, expected, atol=1e-4))

result = q_rotate_vector(q_from_axis_angle([0, 0, 1], 30), [1, 0, 0])
expected = np.array([0.8660254, 0.5, 0])
print("Test 8:", result, np.allclose(result, expected, atol=1e-4))

result = q_to_dcm(q_from_axis_angle([0,0,1], 30))
expected = np.array([[0.8660254, -0.5, 0], [0.5, 0.8660254, 0], [0, 0, 1]])
print("Test 9:", np.allclose(result, expected, atol=1e-4))

q = q_from_axis_angle([1, 2, 3], 47)
v = np.array([0.3, -0.7, 1.1])
print("Test 10:", np.allclose(q_rotate_vector(q, v), q_to_dcm(q) @ v))

result = skew([1, 2, 3])@ [1,2,3]
print("Test 11:", np.allclose(result, [0,0,0]))

q = q_dot([1,0,0,0], [0,0,0])
print("Test 12:", np.allclose(q, [0,0,0,0]))

q = q_dot([1,0,0,0], np.radians([0,0,10]))
print("Test 13:", np.allclose(q,[0, 0, 0, 0.5*np.radians(10)]))

f = lambda t, s: np.array([2.0, -1.0])
result = rk4_step(f, 0, np.array([0.0, 0.0]), 0.5)
print("Test 14:", np.allclose(result, [1.0, -0.5]))


om = lambda t: np.array([0.35*np.sin(0.4*t), 0.25, 0.20*np.cos(0.3*t)])
ts, qs, ws = simulate_truth(om)
print("Test 19:", ts.shape == (2001,) and qs.shape == (2001,4) and ws.shape == (2001,3))

print("Test 20:", np.allclose(qs[0], [1,0,0,0]))

print("Test 21:", np.abs(np.linalg.norm(qs, axis=1) - 1).max() < 1e-12)

ts, qs, ws = simulate_truth(lambda t: np.zeros(3), T=5.0)
print("Test 22:", np.allclose(qs, [1,0,0,0]))

ts, qs, ws = simulate_truth(lambda t: np.array([0, 0, np.radians(10.0)]), T=9.0)
print("Test 23:", np.allclose(qs[-1], q_from_axis_angle([0,0,1], 90)))

ts, qs, ws = simulate_truth(om)
print("Test 24:", np.allclose(qs[1000], [0.0666, 0.2136, 0.8986, 0.3775], atol=1e-4))

om = lambda t: np.array([0.35*np.sin(0.4*t), 0.25, 0.20*np.cos(0.3*t)])
ts, qs, ws = simulate_truth(om)
dt = 0.01
gyro, accel, bias_true = simulate_sensors(qs, ws, dt)


print("Test 25:", gyro.shape == (2001,3) and accel.shape == (2001,3) and bias_true.shape == (2001,3))
print("Test 26:", np.allclose(bias_true[0], [0.02, -0.015, 0.01]))


g2, a2, b2 = simulate_sensors(qs, ws, dt, seed=42)
print("Test 27:", np.allclose(gyro, g2) and np.allclose(accel, a2))
print(gyro, accel, bias_true)

g3, _, _ = simulate_sensors(qs, ws, dt, seed=7)
print("Test 28:", not np.allclose(gyro, g3))

x = np.array([1.0, 0, 0, 0,  0, 0, 0])
out = predict(x, np.radians([0, 0, 10]), 1.0)
print("Test 30:", np.allclose(out[:4], q_from_axis_angle([0, 0, 1], 10)))

b = np.array([0.02, -0.015, 0.01])
x = np.concatenate(([1.0, 0, 0, 0], b))
out = predict(x, b, 1.0)
print("Test 31:", np.allclose(out[:4], [1, 0, 0, 0]), out[:4])

x = np.array([1.0, 0, 0, 0,  0, 0, 0])
out = predict(x, np.radians([30, -50, 70]), 0.5)
n = np.linalg.norm(out[:4])
print("Test 32:", np.isclose(n, 1.0), n)

# Test 40: P stays symmetric after many steps
P = np.diag([1, 2, 3, 4, 5, 6]) * 1e-4
x = np.array([1.0, 0, 0, 0,  0, 0, 0])
for i in range(100):
    P = propagate_P(P, x, np.array([0.3, -0.2, 0.5]), 0.01)
print("Test 40:", np.allclose(P, P.T))

# Test 41: start with no doubt -> one step adds exactly Q
P = propagate_P(np.zeros((6, 6)), x, np.zeros(3), 0.01)
expected = np.diag([0.01**2 * 0.01**2] * 3 + [0.0005**2 * 0.01] * 3)
print("Test 41:", np.allclose(P, expected), P.diagonal())

# Test 42: bias doubt leaks into attitude doubt (no noise)
P0 = np.diag([0, 0, 0, 4e-4, 4e-4, 4e-4])
P = propagate_P(P0, x, np.zeros(3), 0.01, sigma_gyro=0, sigma_bias=0)
print("Test 42:", np.isclose(P[0, 0], 4e-8) and np.isclose(P[0, 3], -4e-6),
      P[0, 0], P[0, 3])

# Test 50: perfect reading -> no correction, but the doubt shrinks
x = np.array([1.0, 0, 0, 0,  0, 0, 0])
P0 = np.diag([0.1**2]*3 + [0.02**2]*3)
x1, P1 = update(x, P0, np.array([0, 0, -1.0]))
print("Test 50:", np.allclose(x1, x) and np.trace(P1) < np.trace(P0))


# Test 51: the accelerometer is blind to a turn about "down"
q_yaw = q_from_axis_angle([0, 0, 1], 30)
a_yaw = q_rotate_vector(q_conjugate(q_yaw), [0, 0, -1.0])
x1, P1 = update(x, P0, a_yaw)
print("Test 51:", np.allclose(x1, x), a_yaw)

# Test 53: full filter on the simulated data beats gyro-only
ts, qs, ws = simulate_truth(omega_true)
dt = 0.01
gyro, accel, bias_true = simulate_sensors(qs, ws, dt)
xs, Ps = run_filter(gyro, accel, dt, x, P0)
err_filter = q_angle_deg(xs[-1, :4], qs[-1])
x_g = x.copy()
for k in range(len(gyro) - 1):
    x_g = predict(x_g, gyro[k], dt)
err_gyro = q_angle_deg(x_g[:4], qs[-1])
print("Test 53:", err_filter < 5 and err_gyro > 15, err_filter, err_gyro)


# Test 60: belief = truth -> zero error
q_a = q_from_axis_angle([1, 2, 3], 40)
tilt, yaw = attitude_errors(np.array([q_a]), np.array([q_a]))
print("Test 60:", np.allclose([tilt[0], yaw[0]], [0, 0]))

# Test 61: belief is 10 deg off about "down" -> all yaw, no tilt
q_yaw = q_from_axis_angle([0, 0, 1], 10)
tilt, yaw = attitude_errors(np.array([q_yaw]), np.array([[1.0, 0, 0, 0]]))
print("Test 61:", np.allclose([tilt[0], yaw[0]], [0, 10]), tilt[0], yaw[0])

# Test 62: belief is 10 deg off about x -> all tilt, no yaw
q_roll = q_from_axis_angle([1, 0, 0], 10)
tilt, yaw = attitude_errors(np.array([q_roll]), np.array([[1.0, 0, 0, 0]]))
print("Test 62:", np.allclose([tilt[0], yaw[0]], [10, 0]), tilt[0], yaw[0])

# Test 63: on the simulated run, tilt is much better than yaw
ts, qs, ws = simulate_truth(omega_true)
dt = 0.01
gyro, accel, bias_true = simulate_sensors(qs, ws, dt)
x0 = np.array([1.0, 0, 0, 0,  0, 0, 0])
P0 = np.diag([0.1**2]*3 + [0.02**2]*3)
xs, Ps = run_filter(gyro, accel, dt, x0, P0)
tilt, yaw = attitude_errors(xs[:, :4], qs)
print("Test 63:", tilt[-500:].max() < 1.0 and yaw[-500:].max() > tilt[-500:].max(),
      tilt[-500:].max(), yaw[-500:].max())


# Test 70: the field points north and down, length 1
m = magnetic_field_world(67.0)
print("Test 70:", np.isclose(np.linalg.norm(m), 1.0) and m[0] > 0 and m[2] < 0, m)

# Test 71: level body facing north, no noise -> reading = world field
qs_one = np.array([[1.0, 0, 0, 0]])
mag = simulate_magnetometer(qs_one, sigma_mag=0)
print("Test 71:", np.allclose(mag[0], m), mag[0])

# Test 72: body turned 90 deg about "up" (z), no noise -> north moves to the side
q90 = q_from_axis_angle([0, 0, 1], 90)
mag = simulate_magnetometer(np.array([q90]), sigma_mag=0)
print("Test 72:", np.allclose(mag[0], [0, -m[0], m[2]]), mag[0])

# Test 73: the angle between "down" and the field never changes, whatever the attitude
q_any = q_from_axis_angle([1, 2, 3], 77)
mag = simulate_magnetometer(np.array([q_any]), sigma_mag=0)[0]
down = q_rotate_vector(q_conjugate(q_any), [0, 0, -1.0])
print("Test 73:", np.isclose(mag @ down, np.sin(np.radians(67))), mag @ down)

# Test 74: shape and noise on the full simulated run
ts, qs, ws = simulate_truth(omega_true)
mag = simulate_magnetometer(qs)
print("Test 74:", mag.shape == (2001, 3) and abs(np.linalg.norm(mag, axis=1).mean() - 1) < 0.01)



# ---------- F2: TRIAD ----------


down_w = np.array([0.0, 0.0, -1.0])
m_w = magnetic_field_world()

# Test 75: dcm_to_q undoes q_to_dcm, also for a 180 deg turn
ok = True
for axis, ang in [([1, 2, 3], 40), ([0, 0, 1], 90), ([1, 0, 0], 180), ([0, 1, 1], 179)]:
    q = q_from_axis_angle(axis, ang)
    ok = ok and q_angle_deg(dcm_to_q(q_to_dcm(q)), q) < 1e-6
print("Test 75:", ok)

# Test 76: the triad frame is a proper rotation (3 unit arrows, all at 90 deg, right-handed)
M = triad_frame(down_w, m_w)
print("Test 76:", np.allclose(M.T @ M, np.eye(3)) and np.isclose(np.linalg.det(M), 1.0))

# Test 77: level body facing north, no noise -> TRIAD says "no turn"
q = triad(down_w, m_w, down_w, m_w)
print("Test 77:", np.allclose(q, [1, 0, 0, 0]), q)

# Test 78: body turned 90 deg about z (pure yaw), no noise -> TRIAD finds the 90 deg yaw
q_true = q_from_axis_angle([0, 0, 1], 90)
b1 = q_rotate_vector(q_conjugate(q_true), down_w)
b2 = q_rotate_vector(q_conjugate(q_true), m_w)
q_est = triad(b1, b2, down_w, m_w)
print("Test 78:", q_angle_deg(q_est, q_true) < 1e-6, q_est)

# Test 79: full noisy run -> TRIAD every step, compare tilt and yaw error
ts, qs, ws = simulate_truth(omega_true)
gyro, accel, _ = simulate_sensors(qs, ws, dt=0.01)
mag = simulate_magnetometer(qs)
qs_triad = np.array([triad(accel[i], mag[i], down_w, m_w) for i in range(len(qs))])
tilt, yaw = attitude_errors(qs_triad, qs)
print("Test 79:", np.abs(tilt).mean() < np.abs(yaw).mean() < 10,
      "mean tilt %.2f deg, mean yaw %.2f deg" % (np.abs(tilt).mean(), np.abs(yaw).mean()))
