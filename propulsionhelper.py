import numpy as np

#This file takes the hardcoded function from "352_ProjectPropulsion"
#and makes a helper function that displays the current used


#BATTERY PARAMETERS
Vbatt = 11.7 #V
capacity = 5 #ah

#ESC PARAMETERS
etaESC = 0.9 #tenative estimate

#MOTOR PARAMETERS:
kv = 1083
R = 0.018
Io = 1

kv_rad = kv * 2*np.pi/60   # rad/s/V
kt = 1 / kv_rad            # N·m/A
ke = kt

# APC static data (V = 0 rows only), SI columns
rpm_tab    = np.array([8000,   9000,   10000,  11000,   12000])     # RPM
thrust_tab = np.array([4.602,  5.836,  7.221,  8.759,   10.451])    # N
power_tab  = np.array([50.498, 71.472, 97.613, 129.528, 167.843])   # W (shaft power)
ct_tab     = np.array([0.1238, 0.1241, .1244, .1247, 0.1250])    # APC convention
cp_tab     = np.array([0.0502, 0.0499, .0496, .0495, 0.0494])    # APC convention

# Torque from power: more precise than the 3-decimal N-m column
omega_tab  = rpm_tab * 2*np.pi/60                  # rad/s
torque_tab = power_tab / omega_tab                 # N·m

# --- Interpolate in RPM^2, since T and Q scale with RPM^2 ---
def rpm_from_thrust(T_needed):
    return np.sqrt(np.interp(T_needed, thrust_tab, rpm_tab**2))

def torque_from_rpm(rpm):
    return np.interp(rpm**2, rpm_tab**2, torque_tab)


#---------------------------------------------------------------------

def powerUsage(thrust):
    req_RPM = rpm_from_thrust(thrust)
    omega = req_RPM * 2*np.pi/60      
    Q = torque_from_rpm(req_RPM)
    f_motor = kt * Io * np.tanh(omega/5) 

    Imotor = (Q + f_motor)/(kt)
    
    #print("Motor Current Draw: ", Imotor, "A")

    Vmotor = Imotor * R + omega * ke
    Pelec = Vmotor * Imotor


    Pbatt = (4 * Pelec)/etaESC 
    Ibatt = Pbatt/Vbatt 

    #print("Battery Current Draw:" ,Ibatt ,"A")

    results = [Q, Ibatt,Imotor]
    return results
