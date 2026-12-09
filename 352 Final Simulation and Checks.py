import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# list of all needed parameters

params = {
    'm': 2,
    'W': 2*9.81,
    'g': 9.81,
    'n_rots': 4,
    't_coeff': (0.1222*1.225*0.2032**4)/(4*np.pi**2),
}

hover_t_per_motor = params['W'] / params['n_rots']
hover_speed = np.sqrt(hover_t_per_motor / params['t_coeff'])

print(f'Hover thrust per motor: {hover_t_per_motor} N')
print(f'Hover speed per motor: {hover_speed:.3f} rad/s')

params['arm_length'] = 0.1509
params['d_t_coeff'] = (0.0626*1.225*0.2032**5)/(8*np.pi**3)

offset = params['arm_length'] / np.sqrt(2)

params['rotor_xy'] = offset* np.array([ [1,-1], # front right
                                        [-1,-1], # back right
                                        [-1,1], # back left
                                        [1,1] ]) # front left

params['yaw_signs'] = np.array([1,-1,1,-1])

def rotor_loads(rotor_speeds,params):
    v_sq = np.asarray(rotor_speeds)**2
    ts = params['t_coeff'] * v_sq
    x, y = params['rotor_xy'].T

    roll_moment = np.sum(y * ts)
    pitch_moment = -np.sum(x * ts)
    yaw_moment = np.sum( params['yaw_signs'] * params['d_t_coeff'] * v_sq )

    return ts.sum(), np.array([roll_moment, pitch_moment, yaw_moment])

hover_rot_speed = np.full(params['n_rots'], hover_speed)
t_tot, moms = rotor_loads(hover_rot_speed,params)

print(f'Total thrust: {t_tot:.3f} N')
print('Roll, pitch and yaw [Nm]:', moms)

def mixer(t_tot, tx, ty, tz, params):
    x,y = params['rotor_xy'].T
    k_t = params['t_coeff']
    k_q = params['d_t_coeff']

    mm = np.array([ [k_t,k_t,k_t,k_t], k_t*y, -k_t*x, k_q*params['yaw_signs']])

    s_sq = np.linalg.solve(mm, np.array([ t_tot, tx, ty, tz]))

    return np.sqrt(np.maximum(s_sq,0.0))

params['body_inertia'] = np.array([0.00635243,0.00574355,0.01108013])

def model_EOMs(t, state, params, control):
    v = state[3:6]
    phi, theta, psi = state[6:9]
    body_rates = state[9:12]

    rot_speeds = control(t,state,params)   
    thrust,body_moms = rotor_loads(rot_speeds, params)

    thrust_dir = np.array([ np.cos(psi)*np.sin(theta)*np.cos(phi) + np.sin(psi)*np.sin(phi), np.sin(psi)*np.sin(theta)*np.cos(phi) - np.cos(psi)*np.sin(phi), np.cos(theta)*np.cos(phi)])

    grav = np.array([0,0,params['g']])
    a = (thrust/params['m']) * thrust_dir - grav

    euler_rate = np.array([ [ 1,np.sin(phi)*np.tan(theta),np.cos(phi)*np.tan(theta)], [0, np.cos(phi), -np.sin(phi)], [0, np.sin(phi)/np.cos(theta), np.cos(phi)/np.cos(theta)]])

    euler_rates = euler_rate @ body_rates

    inertia = params['body_inertia']
    angular_mom = inertia * body_rates
    body_rate_dots = (body_moms - np.cross(body_rates, angular_mom))/inertia

    return np.concatenate((v,a,euler_rates,body_rate_dots))

# goal 1, hover at 1m

def ref_hover(t):
    return np.array([0,0,1]),np.zeros(3),0

def ctrl(t,state,params, ref_func=ref_hover):
    pos = state[0:3]
    v = state[3:6]
    phi, theta, psi = state[6:9]
    body_rates = state[9:12]

    pos_ref, v_ref, yaw_ref = ref_func(t)
    g = params['g']

    kp_pos = np.array([2,2,4])
    kd_pos = np.array([2,2,4])

    ax,ay,az = (kp_pos * (pos_ref - pos) + kd_pos * (v_ref - v))

    thrust = params['m'] * max(0,g+az)
    theta_cmd = (ax*np.cos(psi) + ay*np.sin(psi)) / g
    phi_cmd = (ax*np.sin(psi) - ay*np.cos(psi)) / g

    tilt_lim = np.deg2rad(25)
    phi_cmd, theta_cmd = np.clip([phi_cmd,theta_cmd], -tilt_lim, tilt_lim)

    kp_attitude = 36
    kd_attitude = 12
    Ixx, Iyy, Izz = params['body_inertia']
    p, q, r = body_rates

    tx = Ixx * (kp_attitude * (phi_cmd - phi) - kd_attitude * p)
    ty = Iyy * (kp_attitude * (theta_cmd - theta) - kd_attitude * q)
    tz = Izz * (kp_attitude * (yaw_ref - psi) - kd_attitude * r)

    return mixer(thrust, tx, ty, tz, params)

def run_sim(ref_func, initial_state, duration):
    def controller( t, state, params ):
        return ctrl(t, state, params, ref_func)

    def rhs(t, state):
        return model_EOMs(t, state, params, controller)

    return solve_ivp(rhs, t_span=(0,duration), y0=initial_state, t_eval=np.linspace(0,duration, 10*duration+1),rtol=1e-6,atol=1e-8)

#state order; x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r

initial_state = np.zeros(12)
initial_state[2] = 1

hover_6dof = run_sim(ref_hover, initial_state, duration=120)

plt.plot(hover_6dof.t, hover_6dof.y[2], label='Actual', linewidth=3)

plt.axhline(1.0, color='red', label='Goal')

plt.ylim(0, 1.5)
plt.xlabel('Time (s)')
plt.ylabel('Altitude (m)')
plt.title('Case 1: Hovering at 1m Altitude')
plt.legend()

# Goal 2: Circular Flight

c_rad = 2
c_speed = 0.5
c_w = c_speed / c_rad

def ref_circle(t):
    angle = c_w * t
    pos_ref = np.array([ c_rad*np.cos(angle), c_rad*np.sin(angle), 1])
    v_ref = np.array([ -c_rad*c_w*np.sin(angle), c_rad*c_w*np.cos(angle), 0])
    yaw_ref = 0.0

    return pos_ref, v_ref, yaw_ref

s0_circle = np.zeros(12)
s0_circle[0] = c_rad
s0_circle[2] = 1
s0_circle[4] = c_speed

circle_6dof = run_sim(ref_circle, s0_circle, duration = 60)

# actual vs goal path

c_times = np.linspace(0,60,601)
c_ref = np.array([ref_circle(t)[0] for t in c_times])

plt.plot(c_ref[:,0], c_ref[:,1], label='Goal')
plt.plot(circle_6dof.y[0], circle_6dof.y[1], label='Actual')

plt.xlabel('X Position (m)')
plt.ylabel('Y Position (m)')
plt.title('Drone Circular Flight Path')
plt.axis('equal')
plt.legend()

# circle velocity check
t = circle_6dof.t

vx = circle_6dof.y[3]
vy = circle_6dof.y[4]

horizontal_speed = np.sqrt(vx**2 + vy**2)

average_speed = np.trapezoid(horizontal_speed, t) / (t[-1] - t[0])
min_speed = np.min(horizontal_speed)
max_speed = np.max(horizontal_speed)

print("PG2 CIRCULAR FLIGHT SPEED")
print("Required speed: 0.5 m/s")
print("Average speed:", average_speed, "m/s")
print("Minimum speed:", min_speed, "m/s")
print("Maximum speed:", max_speed, "m/s")
plt.plot(t, horizontal_speed, label="Actual Horizontal Speed")
plt.axhline(0.5, linestyle="--", color="red", label="Required Speed (0.5 m/s)")
plt.ylim(0,1)
plt.xlabel("Time (s)")
plt.ylabel("Horizontal Speed (m/s)")
plt.title("PG2: Horizontal Speed During Circular Flight")
plt.legend()

# position vs time graphs

fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

position_labels = ['X Position (m)', 'Y Position (m)', 'Z Position (m)']

for i in range(3):
    axs[i].plot(circle_6dof.t, circle_6dof.y[i], label='Actual')
    axs[i].plot(c_times, c_ref[:, i], label='Goal')
    axs[i].set_ylabel(position_labels[i])
    axs[i].legend()

axs[2].set_xlabel('Time (s)')
axs[2].set_ylim(0,1.5)
fig.suptitle('Drone Position During Circular Flight')
plt.tight_layout()
plt.show()

# euler angles vs time plots

plt.plot(circle_6dof.t, np.rad2deg(circle_6dof.y[6]), label='Roll')
plt.plot(circle_6dof.t, np.rad2deg(circle_6dof.y[7]), label='Pitch')
plt.plot(circle_6dof.t, np.rad2deg(circle_6dof.y[8]), label='Yaw')

plt.xlabel('Time (s)')
plt.ylabel('Angle (degrees)')
plt.title('Drone Euler Angles During Circular Flight')
plt.grid(True)
plt.legend()
plt.show()

# Goal 3: Takeoff, Linear Flight, Yaw, Linear FLight, Land

def smooth_step(u):
    return 3*u**2 - 2*u**3

def smooth_step_d(u):
    return 6*u - 6*u**2

def ref_mission(t):
    # this mission is split by times into each individual section
    
    # takeoff portion
    if t<3:
        u = t/3
        z = smooth_step(u)
        vz = smooth_step_d(u) / 3

        pos_ref = np.array([0,0,z])
        v_ref = np.array([0,0,vz])
        yaw_ref = 0

    # first linear flight
    elif t<8:
        u = (t-3)/5
        x = 5*smooth_step(u)
        vx = smooth_step_d(u)

        pos_ref = np.array([x,0,1])
        v_ref = np.array([vx,0,0])
        yaw_ref = 0

    # first hover
    elif t<13:
        pos_ref = np.array([5,0,1])
        v_ref = np.zeros(3)
        yaw_ref = 0

    # yaw 90 degrees left
    elif t<16:
        pos_ref = np.array([5,0,1])
        v_ref = np.zeros(3)
        yaw_ref = 0

    # second linear flight
    elif t<21:
        u = (t-16)/5
        y = 5*smooth_step(u)
        vy = smooth_step_d(u)

        pos_ref = np.array([5,y,1])
        v_ref = np.array([0,vy,0])
        yaw_ref = np.pi / 2

    # second hover
    elif t<26:
        pos_ref = np.array([5,5,1])
        v_ref = np.zeros(3)
        yaw_ref = np.pi/2

    # land
    else:
        u = min((t-26) / 25,1)
        z = 1- smooth_step(u)
        vz = -smooth_step_d(u) / 25

        pos_ref = np.array([5,5,z])
        v_ref = np.array([0,0,vz])
        yaw_ref = np.pi/2

    return pos_ref, v_ref, yaw_ref

s0_mission = np.zeros(12)

mission_6dof = run_sim( ref_mission, s0_mission, duration=51)

mission_t = np.linspace(0,51,300)

mission_ref = np.array([ref_mission(t)[0] for t in mission_t])

fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

ax.plot(mission_ref[:,0],mission_ref[:,1],mission_ref[:,2], label='Goal')
ax.plot(mission_6dof.y[0],mission_6dof.y[1],mission_6dof.y[2], label='Actual')

ax.set_xlabel('X Position (m)')
ax.set_ylabel('Y Position (m)')
ax.set_zlabel('Z Position (m)')
ax.set_title('Drone Straight-Line Flight and Landing')
ax.legend()

# position vs time graphs

fig, axs = plt.subplots(3,1, figsize=(10,8), sharex=True)

labels = ['X Position (m)', 'Y Position (m)', 'Z Position (m)']

for i in range(3):
    axs[i].plot(mission_6dof.t,mission_6dof.y[i],label='Actual')

    axs[i].plot(mission_t,mission_ref[:, i],label='Desired')

    axs[i].set_ylabel(labels[i])
    axs[i].legend()

axs[2].set_xlabel('Time (s)')
fig.suptitle('Drone Position During Mission')

# Euler angles vs time graphs

plt.figure(figsize=(10, 6))

plt.plot(mission_6dof.t,np.rad2deg(mission_6dof.y[6]),label='Roll')

plt.plot(mission_6dof.t,np.rad2deg(mission_6dof.y[7]),label='Pitch')

plt.plot(mission_6dof.t,np.rad2deg(mission_6dof.y[8]),label='Yaw')

plt.xlabel('Time (s)')
plt.ylabel('Angle (degrees)')
plt.title('Drone Euler Angles During Mission')
plt.legend()

t = mission_6dof.t

vx = mission_6dof.y[3]
vy = mission_6dof.y[4]

horizontal_speed = np.sqrt(vx**2 + vy**2)

mask = (t >= 3) & (t <= 8)
average_speed = np.trapezoid(horizontal_speed[mask], t[mask]) / (t[mask][-1] - t[mask][0])
print("Average horizontal speed (first):", average_speed, "m/s")

mask = (t >= 16) & (t <= 21)
average_speed = np.trapezoid(horizontal_speed[mask], t[mask]) / (t[mask][-1] - t[mask][0])
print("Average horizontal speed (first):", average_speed, "m/s")

final_velocity = mission_6dof.y[3:6, -1]
landing_speed = np.linalg.norm(final_velocity)

print(f'Landing speed: {landing_speed:.4f} m/s')

print('Final velocity components:', final_velocity)
print(f'X velocity: {final_velocity[0]:.5f} m/s')
print(f'Y velocity: {final_velocity[1]:.5f} m/s')
print(f'Z velocity: {final_velocity[2]:.5f} m/s')

print(f'Final altitude: {mission_6dof.y[2,-1]:.5f} m')
print(f'Final vertical velocity: {mission_6dof.y[5,-1]:.5f} m/s')

z = mission_6dof.y[2]

# finding where altitude crosses zero
i = np.where((z[:-1] > 0) & (z[1:] <= 0))[0][0]

# finding touchdown velocity
fraction = z[i] / (z[i] - z[i+1])

touchdown_velocity = (mission_6dof.y[3:6, i] + fraction * (mission_6dof.y[3:6, i+1] - mission_6dof.y[3:6, i]))
touchdown_speed = np.linalg.norm(touchdown_velocity)

print(f'Touchdown time: {mission_6dof.t[i] + fraction*(mission_6dof.t[i+1]-mission_6dof.t[i]):.3f} s')
print(f'Touchdown velocity: {touchdown_velocity}')
print(f'Touchdown speed: {touchdown_speed:.5f} m/s')
print(f'Touchdown speed: {touchdown_speed*100:.3f} cm/s')
print('PASS' if touchdown_speed <= 0.01 else 'FAIL')



